"""NCCL calibration and randomized scheduler comparison worker."""
import argparse
import datetime
import itertools
import json
import os
import random
import statistics
import time
from pathlib import Path
import torch
import torch.distributed as dist
from scheduling import birkhoff, topology, traffic, validate, permutations

p = argparse.ArgumentParser()
p.add_argument('--mode', choices=['calibrate','evaluate'], required=True)
p.add_argument('--output', required=True)
p.add_argument('--model')
p.add_argument('--trials', type=int, default=5)
p.add_argument('--iterations', type=int, default=20)
p.add_argument('--label', default='')
p.add_argument('--ablation', action='store_true')
p.add_argument('--validation', action='store_true')
a = p.parse_args()
rank = int(os.environ['RANK']); local = int(os.environ['LOCAL_RANK'])
mapping = list(map(int, os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
torch.cuda.set_device(local)
dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=120), device_id=torch.device('cuda',local))
dist.barrier()
n = dist.get_world_size()
rows = []

def checkpoint():
    if rank == 0:
        Path(a.output).write_text(json.dumps(dict(mode=a.mode, label=a.label, mapping=mapping, torch=torch.__version__, cuda=torch.version.cuda,
              nccl=torch.cuda.nccl.version(), timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), iterations=a.iterations, results=rows), indent=2)+'\n')

def maximum(values):
    x = torch.tensor(values, device='cuda', dtype=torch.float64)
    dist.all_reduce(x, op=dist.ReduceOp.MAX)
    return x.cpu().tolist()

def measure(fn, iterations, warmup=4):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(iterations):
        dist.barrier(); torch.cuda.synchronize()
        start = time.perf_counter_ns(); fn(); torch.cuda.synchronize()
        values.append((time.perf_counter_ns()-start)/1000)
    return maximum(values)

def verify(valid):
    flag = torch.tensor(int(valid), device='cuda'); dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if not flag.item(): raise RuntimeError('Payload verification failed')

if a.mode == 'calibrate':
    buf = torch.full((4194304,), rank, dtype=torch.int32, device='cuda')
    recv = torch.empty_like(buf)
    conditions = []
    for src in range(n):
        for dst in range(n):
            if src != dst:
                for count in ((8192,524288,2097152) if a.validation else (256,4096,65536,262144,1048576,4194304)):
                    conditions.append(('pair',[(src,dst,count)]))
    # Include every non-self full permutation, covering simultaneous directed flows.
    for perm in permutations(n):
        if all(i != j for i,j in enumerate(perm)):
            for count in ((524288,) if a.validation else (65536,1048576,4194304)):
                conditions.append(('concurrent',[(i,j,count) for i,j in enumerate(perm)]))
    random.Random(2026).shuffle(conditions)
    for kind,stage in conditions:
        def transfer():
            ops = []
            for src,dst,count in stage:
                if rank == src: ops.append(dist.P2POp(dist.isend,buf[:count],dst))
                if rank == dst: ops.append(dist.P2POp(dist.irecv,recv[:count],src))
            if ops:
                for work in dist.batch_isend_irecv(ops): work.wait()
        transfer(); torch.cuda.synchronize()
        sender = next((src for src,dst,count in stage if dst == rank), None)
        verify(sender is None or bool(torch.all(recv[:stage[0][2]] == sender).item()))
        samples = measure(transfer, a.iterations)
        rows.append(dict(kind=kind, edges=[[mapping[i],mapping[j],4*q] for i,j,q in stage], samples_us=samples, median_us=statistics.median(samples), verified=True))
        checkpoint()
    if rank == 0: print(f'Calibration {mapping}: {len(rows)} conditions verified', flush=True)
else:
    model = json.loads(Path(a.model).read_text())
    methods = ['nccl','birkhoff','topology']
    if a.ablation: methods += ['topology_no_contention']
    conditions = [(trial,pattern,count,method) for trial in range(a.trials) for pattern in ['balanced','hotspot_4','hotspot_16','zipf','random','sparse'] for count in [4096,262144,4194304] for method in methods]
    random.Random(314159).shuffle(conditions)
    for trial,pattern,count,method in conditions:
        seed = 1000+trial
        t = traffic(n,count,pattern,seed)
        sends = t[rank]; recvs = [t[i][rank] for i in range(n)]
        source = torch.cat([torch.full((q,),rank*n+j,dtype=torch.int32,device='cuda') for j,q in enumerate(sends)])
        target = torch.full((sum(recvs),),-1,dtype=torch.int32,device='cuda')
        so = [sum(sends[:j]) for j in range(n)]; ro = [sum(recvs[:i]) for i in range(n)]
        def plan():
            if method == 'nccl': return None
            if method == 'birkhoff': return birkhoff(t)
            return topology(t,mapping,model,contention=method != 'topology_no_contention')
        planning = []
        for _ in range(10):
            start = time.perf_counter_ns(); stages = plan(); planning.append((time.perf_counter_ns()-start)/1000)
        planning = maximum(planning)
        if stages is not None: validate(t,stages)
        def execute(ss):
            if method == 'nccl':
                dist.all_to_all_single(target,source,output_split_sizes=recvs,input_split_sizes=sends)
                return
            target[ro[rank]:ro[rank]+recvs[rank]].copy_(source[so[rank]:so[rank]+sends[rank]])
            offsets = [[0]*n for _ in range(n)]
            for stage in ss:
                ops = []
                for i,j,q in stage:
                    offset = offsets[i][j]
                    if i == rank: ops.append(dist.P2POp(dist.isend,source[so[j]+offset:so[j]+offset+q],j))
                    if j == rank: ops.append(dist.P2POp(dist.irecv,target[ro[i]+offset:ro[i]+offset+q],i))
                    offsets[i][j] += q
                if ops:
                    for work in dist.batch_isend_irecv(ops): work.wait()
                # Global stage fence ensures all ranks advance in the same order.
                # This is charged to staged methods, including idle ranks.
                dist.barrier()
        execute(stages); torch.cuda.synchronize()
        valid = all(bool(torch.all(target[ro[i]:ro[i]+recvs[i]] == i*n+rank).item()) for i in range(n))
        verify(valid)
        samples = measure(lambda: execute(stages), a.iterations)
        # Dynamic path recomputes the full traffic matrix from local row metadata.
        # all_gather overhead is included for all methods, including NCCL.
        local_row = torch.tensor(t[rank],dtype=torch.int64,device='cuda')
        gathered = [torch.empty_like(local_row) for _ in range(n)]
        def dynamic():
            global t
            dist.all_gather(gathered,local_row)
            t = [x.cpu().tolist() for x in gathered]
            execute(plan())
        dynamic_samples = measure(dynamic, max(5,a.iterations//2), warmup=2)
        remote = 4*sum(t[i][j] for i in range(n) for j in range(n) if i != j)
        rows.append(dict(trial=trial,seed=seed,pattern=pattern,elements_per_rank=count,method=method,traffic_bytes=[[4*q for q in r] for r in t],
                         samples_us=samples,dynamic_samples_us=dynamic_samples,decision_samples_us=planning,median_us=statistics.median(samples),dynamic_median_us=statistics.median(dynamic_samples),
                         decision_median_us=statistics.median(planning),remote_bytes=remote,stages=0 if stages is None else len(stages),verified=True))
        checkpoint()
        if rank == 0 and len(rows)%30 == 0: print(f'{a.label} {mapping}: {len(rows)}/{len(conditions)} verified',flush=True)
dist.destroy_process_group()
