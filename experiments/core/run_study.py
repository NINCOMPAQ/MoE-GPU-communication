"""Sequential jobs use <=4 GPUs, with idle checks and durable logs/checkpoints."""
import json
import os
import subprocess
import sys
from pathlib import Path
from model import fit, placements

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
OUT = Path('experiments/results/full'); OUT.mkdir(exist_ok=True)
python = str(ROOT/'bin/python')

def launch(gpus, mode, name, extra=()):
    output = OUT/f'{name}.json'
    if output.exists():
        data = json.loads(output.read_text())
        expected = (len(gpus)*(len(gpus)-1)*6 + (9 if len(gpus)==4 else 2)*3) if mode == 'calibrate' else 5*6*3*3
        if len(data['results']) == expected:
            print(f'Reusing completed {name}',flush=True); return output
    status = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    for line in status.splitlines():
        gpu,memory,util = map(int,line.split(','))
        if gpu in gpus and (memory > 100 or util > 10):
            raise RuntimeError(f'Selected GPU {gpu} is busy: {line}; refusing to interfere')
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,gpus)),OMP_NUM_THREADS='1',MALLOC_ARENA_MAX='2',NCCL_IB_DISABLE='1')
    cmd = [python,'-m','torch.distributed.run','--standalone',f'--nproc-per-node={len(gpus)}','experiments/core/worker.py','--mode',mode,'--output',str(output),'--label',name,*extra]
    print(f'Launching {name} on {gpus}',flush=True)
    with (OUT/f'{name}.log').open('w') as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3600)
    return output

calibrations = [launch(gpus,'calibrate',f'calibration-{k}') for k,gpus in enumerate([[2,3,4,5],[2,3,6,7],[4,5,6,7]])]
modelpath = OUT/'model.json'; model = fit(calibrations,modelpath)
plan = {str(n):placements(model,[2,3,4,5,6,7],n) for n in (3,4)}
(OUT/'placements.json').write_text(json.dumps(plan,indent=2)+'\n')
for n in (3,4):
    seen = {}
    for label in ['default','heuristic','exhaustive','worst']:
        mapping = plan[str(n)][label]
        key = tuple(mapping)
        if key in seen:
            print(f'{n}-{label} duplicates {seen[key]}: {mapping}',flush=True); continue
        seen[key] = label
        launch(mapping,'evaluate',f'evaluation-{n}-{label}',extra=['--model',str(modelpath)])
print('Core study complete',flush=True)
