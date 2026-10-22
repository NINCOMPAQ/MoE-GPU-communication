"""Directed, isolated NCCL P2P calibration within an explicitly selected GPU subset."""
import datetime
import json
import os
import statistics
import time
from pathlib import Path
import torch
import torch.distributed as dist

rank = int(os.environ['RANK'])
torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=120), device_id=torch.device('cuda', int(os.environ['LOCAL_RANK'])))
n = dist.get_world_size()
buf = torch.full((4194304,), rank, device='cuda', dtype=torch.int32)
recv = torch.empty_like(buf)
rows = []
for src in range(n):
    for dst in range(n):
        if src == dst:
            continue
        for count in [1024, 262144, 4194304]:
            def transfer():
                if rank == src:
                    ops = [dist.P2POp(dist.isend, buf[:count], dst)]
                    for work in dist.batch_isend_irecv(ops):
                        work.wait()
                elif rank == dst:
                    ops = [dist.P2POp(dist.irecv, recv[:count], src)]
                    for work in dist.batch_isend_irecv(ops):
                        work.wait()
            samples = []
            for step in range(25):
                dist.barrier()
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                transfer()
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns()-start)/1000
                if step >= 5:
                    samples.append(elapsed if rank in (src, dst) else 0.)
            valid = rank != dst or bool(torch.all(recv[:count] == src).item())
            flag = torch.tensor(int(valid), device='cuda')
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            assert flag.item(), 'Pair payload check failed'
            times = torch.tensor(samples, dtype=torch.float64, device='cuda')
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            values = times.cpu().tolist()
            rows.append(dict(src=src, dst=dst, bytes=count*4, median_us=statistics.median(values), samples_us=values, verified=True))
if rank == 0:
    Path('experiments/results/pairs-2-3-6.json').write_text(json.dumps(dict(visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], torch=torch.__version__, measurement='NCCL send/recv host completion, max endpoints; isolated within subset', results=rows), indent=2)+'\n')
    print('Saved 18 directed pair/size measurements, all payload checks passed.', flush=True)
dist.destroy_process_group()
