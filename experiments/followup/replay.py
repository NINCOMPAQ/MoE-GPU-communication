"""Measured fence/cache/prebuilt ablations on recorded Mixtral traffic sizes."""
import argparse,datetime,json,os,random,statistics,time
from pathlib import Path
import torch
import torch.distributed as dist
from engine import Engine,MODES
p=argparse.ArgumentParser();p.add_argument('--label',required=True);p.add_argument('--iterations',type=int,default=5);a=p.parse_args()
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=datetime.timedelta(seconds=90));dist.barrier()
mapping=list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')));n=len(mapping)
engine=Engine(mapping,json.load(open('experiments/results/full/model.json')))
records=json.load(open('experiments/results/rl/trained-traces.json'))['records']
# Disjoint existing held-out inputs; exact stored routing, grouped for three ranks.
eligible=[r for r in records if r['split']=='test']
cases=[]
for phase in ('prefill','decode'):
    candidates=[r for r in eligible if r['inference_phase']==phase]
    cases+=random.Random(109 if phase=='prefill' else 110).sample(candidates,8)
groups=[[0,1],[2],[3]] if n==3 else [[0],[1],[2],[3]]
methods=(*MODES,'birkhoff_prebuilt','topology_prebuilt')
conditions=[(trial,index,scale,cache_state,method) for trial in range(3) for index in range(len(cases)) for scale in (1,4,8) for cache_state in ('cold','warm') for method in methods]
random.Random(502).shuffle(conditions);rows=[];gathered=[torch.empty(n,dtype=torch.int64,device='cuda') for _ in range(n)]
out=Path(f'experiments/results/followup/{a.label}.json')

def save(status):
    if rank==0:
        out.write_text(json.dumps(dict(status=status,mapping=mapping,groups=groups,model='mistralai/Mixtral-8x7B-v0.1',source='experiments/results/rl/trained-traces.json',trained_weights_used_in_this_job=False,
            description='Communication-only FP16 replay of actual trained routes, with explicit aggregation for three ranks. Scales >1 are controlled volume scaling, not measured model batches.',iterations=a.iterations,cases=cases,results=rows),indent=2)+'\n')

def check(target,t):
    offset=0;valid=True
    for sender in range(n):
        q=t[sender][rank];valid &= bool(torch.all(target[offset:offset+q]==sender*n+rank).item());offset+=q
    flag=torch.tensor(int(valid),device='cuda');dist.all_reduce(flag,op=dist.ReduceOp.MIN)
    if not flag.item():raise RuntimeError('Recorded-route replay mismatch')

for trial,index,scale,cache_state,method in conditions:
    record=cases[index]
    t=[[sum(record['traffic_bytes'][i][j] for i in g for j in h)//2*scale for h in groups] for g in groups]
    source=torch.cat([torch.full((q,),rank*n+j,device='cuda',dtype=torch.float16) for j,q in enumerate(t[rank])])
    target=torch.empty(sum(t[i][rank] for i in range(n)),device='cuda',dtype=torch.float16)
    local_row=torch.tensor(t[rank],device='cuda',dtype=torch.int64)
    engine.cache.clear();prepared=None
    if method.endswith('_prebuilt'):
        plan,_=engine.plan(t,method.split('_')[0],False);prepared=engine.prepare_ops(source,target,plan)
    def invoke():
        dist.all_gather(gathered,local_row);actual=[v.cpu().tolist() for v in gathered]
        return engine.exchange(source,actual,method,target=target,prepared=prepared)
    for _ in range(2):invoke()
    torch.cuda.synchronize();check(target,t)
    values=[];planning=[];hits=[]
    for _ in range(a.iterations):
        if cache_state=='cold':engine.cache.clear()
        dist.barrier();torch.cuda.synchronize();start=time.perf_counter_ns()
        _,meta=invoke();torch.cuda.synchronize();values.append((time.perf_counter_ns()-start)/1000)
        planning.append(meta['planning_us']);hits.append(meta['cache_hit'])
    times=torch.tensor(values,dtype=torch.float64,device='cuda');dist.all_reduce(times,op=dist.ReduceOp.MAX);values=times.cpu().tolist()
    rows.append(dict(trial=trial,case=index,scale=scale,cache_state=cache_state,method=method,phase=record['inference_phase'],context=record['input_context'],layer=record['layer'],direction=record['direction'],traffic_bytes=[[q*2 for q in row] for row in t],samples_us=values,median_us=statistics.median(values),planning_us=planning,cache_hits=hits,verified=True))
    if len(rows)%100==0:
        save('running')
        if rank==0:print(f'{a.label}: {len(rows)}/{len(conditions)} verified conditions',flush=True)
save('complete');dist.destroy_process_group()
