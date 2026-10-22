"""Finish core first, then capture, train, freeze, evaluate, and deploy policies."""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);OUT=Path('experiments/results/rl');OUT.mkdir(exist_ok=True)
python=str(ROOT/'bin/python')
for name in ('trained-best','trained-default'):
    d=json.load(open(f'experiments/results/mixtral/{name}.json'))
    assert d['status']=='complete' and len(d['results'])==54 and all(r['verified'] for r in d['results']),'Core experiment incomplete'
(OUT/'design.json').write_text(json.dumps(dict(precondition='both core pretrained runs complete before RL training',algorithm='one-step contextual actor-critic, measured communication latency reward, gamma=0',actions=['nccl','birkhoff','topology'],seeds=[11,23,47],variants=['history','static'],training_steps_per_seed_variant_placement=2000,training_placements=['best','default'],training_input_trials=[10,11,12],heldout_input_trials=[20,21,22],heldout_replay_cases_per_placement=200,full_model_deployment_seed=11,full_model_deployment_seed_selection='predeclared, not selected from held-out results'),indent=2)+'\n')

def launch(mapping,name,script,args):
    for attempt in range(20):
        status=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        busy=[line for line in status.splitlines() if (lambda g,m,u:g in mapping and (m>100 or u>10))(*map(int,line.split(',')))]
        if not busy:break
        time.sleep(3)
    if busy:raise RuntimeError(f'Selected devices remain busy: {busy}')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,mapping)),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NCCL_IB_DISABLE='1',TOKENIZERS_PARALLELISM='false')
    print(f'Launching {name} on {mapping}',flush=True)
    with (OUT/f'{name}.log').open('w') as log:subprocess.run([python,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',script,*args],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=10800)

if not (OUT/'capture-complete.json').exists():
    launch([4,7,6,5],'capture','experiments/mixtral/capture.py',[])
    captured=json.load(open(OUT/'trained-traces.json'))
    assert len(captured['records'])==4224
    (OUT/'capture-complete.json').write_text(json.dumps(dict(records=4224,completed=True))+'\n')
for label,mapping in [('best',[4,7,6,5]),('default',[2,3,4,5])]:
    launch(mapping,f'train-{label}','experiments/rl/experiment.py',['--mode','train','--placement',label])
# Frozen agents are evaluated only after BOTH training placements have completed.
for label,mapping in [('best',[4,7,6,5]),('default',[2,3,4,5])]:
    path=OUT/f'evaluation-{label}.json'
    if not path.exists() or json.load(open(path)).get('status')!='complete':
        launch(mapping,f'evaluate-{label}','experiments/rl/experiment.py',['--mode','evaluate','--placement',label])
launch([4,7,6,5],'full-model-policy','experiments/mixtral/benchmark.py',['--label','rl-integration','--trials','3','--input-trial-offset','20','--rl-agent-dir',str(OUT),'--methods','nccl','rl_history','rl_static'])
print('RL training, held-out replay, and actual pretrained full-model policy evaluation complete',flush=True)
