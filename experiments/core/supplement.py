"""Supplementary validation, contention ablation, and process-repeat jobs."""
import json
import os
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
OUT=Path('experiments/results/full')
plan=json.loads((OUT/'placements.json').read_text())

def job(mapping,name,script,args):
    status=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    for line in status.splitlines():
        g,m,u=map(int,line.split(','))
        if g in mapping and (m>100 or u>10):raise RuntimeError(f'GPU busy: {line}')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,mapping)),NCCL_IB_DISABLE='1',OMP_NUM_THREADS='1')
    cmd=[str(ROOT/'bin/python'),'-m','torch.distributed.run','--standalone',f'--nproc-per-node={len(mapping)}',f'experiments/core/{script}',*args]
    print(f'Launching {name}: {mapping}',flush=True)
    with (OUT/f'{name}.log').open('w') as f: subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1800)

job([2,3,4,5],'validation','worker.py',['--mode','calibrate','--validation','--output',str(OUT/'validation.json')])
for n in (3,4):
    job(plan[str(n)]['exhaustive'],f'ablation-{n}','worker.py',['--mode','evaluate','--ablation','--model',str(OUT/'model.json'),'--output',str(OUT/f'ablation-{n}.json')])
    job(plan[str(n)]['default'],f'repeat-{n}','worker.py',['--mode','evaluate','--model',str(OUT/'model.json'),'--output',str(OUT/f'repeat-{n}.json')])
print('Supplement complete',flush=True)
