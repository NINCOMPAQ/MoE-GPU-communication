"""Run pretrained Mixtral sequentially on four GPUs, with availability checks."""
import json
import os
import subprocess
import time
from pathlib import Path
root=Path(__file__).resolve().parents[2];os.chdir(root)
out=Path('experiments/results/mixtral');out.mkdir(exist_ok=True)
python=str(root/'bin/python')
# Download must finish before CUDA processes allocate weights.
while True:
    state=json.loads((out/'checkpoint.json').read_text())
    if state['status']=='downloaded':break
    print('Waiting for pretrained checkpoint download...',flush=True)
    time.sleep(30)
for label,mapping in [('trained-best',[4,7,6,5]),('trained-default',[2,3,4,5])]:
    output=out/f'{label}.json'
    if output.exists() and json.loads(output.read_text()).get('status')=='complete':
        print(f'Reusing completed {label}',flush=True);continue
    status=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    for line in status.splitlines():
        gpu,memory,util=map(int,line.split(','))
        if gpu in mapping and (memory>100 or util>10):raise RuntimeError(f'Selected GPU busy: {line}')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,mapping)),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NCCL_IB_DISABLE='1',TOKENIZERS_PARALLELISM='false')
    command=[python,'-m','torch.distributed.run','--standalone','--nproc-per-node=4','experiments/mixtral/benchmark.py','--label',label]
    # Reference layer checks are run on both mappings; no reuse of unverified data.
    print(f'Launching {label} on GPUs {mapping}',flush=True)
    with (out/f'{label}.log').open('w') as log:
        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=10800)
print('Pretrained Mixtral experiments complete',flush=True)
