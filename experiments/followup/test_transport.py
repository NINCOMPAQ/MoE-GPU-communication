"""Unique-element correctness under changing sparse/skewed recorded traffic.

No model weights are created or benchmarked. Inputs are trained Mixtral counts.
"""
import datetime,json,os,random
from pathlib import Path
import torch
import torch.distributed as dist
from engine import Engine,MODES
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=datetime.timedelta(seconds=45));dist.barrier()
mapping=list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')));n=len(mapping)
engine=Engine(mapping,json.load(open('experiments/results/full/model.json')))
traces=json.load(open('experiments/results/rl/trained-traces.json'))['records']
cases=[]
for r in random.Random(7).sample(traces,40):
    # Aggregating original source/destination ranks preserves recorded demand.
    groups=[[0,1],[2],[3]] if n==3 else [[0],[1],[2],[3]]
    cases.append([[sum(r['traffic_bytes'][i][j] for i in g for j in h)//(2*4096) for h in groups] for g in groups])
cases += [[[0]*n for _ in range(n)], [[(i+1)*(j+3) if j==0 else 0 for j in range(n)] for i in range(n)], [[17 if j==(i+1)%n else 0 for j in range(n)] for i in range(n)]]
# int64 exact identities make wrong chunk offsets/order detectable.
for index,t in enumerate(cases):
    source=torch.cat([torch.arange(q,device='cuda',dtype=torch.int64)+(rank*n+j)*1000000 for j,q in enumerate(t[rank])])
    expected=torch.cat([torch.arange(t[i][rank],device='cuda',dtype=torch.int64)+(i*n+rank)*1000000 for i in range(n)])
    for mode in MODES:
        actual,_=engine.exchange(source,t,mode);torch.cuda.synchronize()
        flag=torch.tensor(int(torch.equal(actual,expected)),device='cuda');dist.all_reduce(flag,op=dist.ReduceOp.MIN)
        if not flag.item():raise RuntimeError(f'Incorrect transport: case {index}, {mode}')
if rank==0:
    Path(f'experiments/results/followup/transport-check-{n}.json').write_text(json.dumps(dict(status='complete',mapping=mapping,cases=len(cases),methods=MODES,checks=len(cases)*len(MODES),exact_integer_payloads=True,passed=True),indent=2)+'\n')
    print(f'All {len(cases)*len(MODES)} exact-element transport checks passed',flush=True)
dist.destroy_process_group()
