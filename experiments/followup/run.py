"""Detached resource-aware follow-up queue. Admits shared devices only with enough measured free memory."""
import datetime,fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);OUT=Path('experiments/results/followup');OUT.mkdir(exist_ok=True)
python=str(ROOT/'bin/python')
queue_lock=(OUT/'queue.lock').open('w')
fcntl.flock(queue_lock,fcntl.LOCK_EX | fcntl.LOCK_NB)

def saved_complete(label):
    try:return json.load(open(OUT/f'{label}.json')).get('status')=='complete'
    except (OSError,ValueError):return False

def inventory():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,memory.free','--format=csv,noheader,nounits'],text=True)
    return [dict(zip(('gpu','memory_mib','utilization','free_mib'),map(int,line.split(',')))) for line in raw.splitlines()]

def status(stage,**extra):
    data=dict(stage=stage,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),runner_pid=os.getpid(),**extra)
    (OUT/'STATUS.json').write_text(json.dumps(data,indent=2)+'\n')

def wait_free(required=None,shared=False):
    polls=0
    while True:
        current=inventory();free=[r['gpu'] for r in current if r['gpu'] in [2,3,4,5,6,7] and ((r['free_mib']>=16500) if shared else (r['memory_mib']<100 and r['utilization']<=10))]
        if required is not None and all(g in free for g in required):return required
        if required is None and len(free)>=4:
            if shared:
                healthy=[r['gpu'] for r in current if r['gpu'] in free and r['free_mib']>=31000]
                constrained=[r['gpu'] for r in current if r['gpu'] in free and r['gpu'] not in healthy]
                if len(healthy)>=3 and constrained:return [constrained[0]]+healthy[:3]
                if len(healthy)>=4:return healthy[:4]
                time.sleep(30);continue
            preferred=[4,7,6,5]
            return preferred if set(preferred)<=set(free) else free[:4]
        status('waiting_for_idle_GPUs',required=required or 'any four from GPUs 2–7',idle_gpus=free,inventory=current)
        if polls%5==0:print(f'Waiting: idle={free}; need {required or "four GPUs"}',flush=True)
        time.sleep(30);polls+=1


def launch(mapping,label,script,args,shared=False):
    if saved_complete(label):print(f'Reusing {label}',flush=True);return
    wait_free(mapping,shared=shared);status('running',job=label,mapping=mapping,shared=shared,inventory=inventory())
    (OUT/f'{label}-admission.json').write_text(json.dumps(dict(mapping=mapping,shared=shared,inventory=inventory()),indent=2)+'\n')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,mapping)),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NCCL_IB_DISABLE='1',TOKENIZERS_PARALLELISM='false')
    command=[python,'-m','torch.distributed.run','--standalone',f'--nproc-per-node={len(mapping)}',script,*args]
    (OUT/f'{label}-source.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('experiments/followup').glob('*.py')},indent=2)+'\n')
    print(f'Launching {label} on {mapping}',flush=True)
    for attempt in range(1,4):
        try:
            with (OUT/f'{label}.log').open('a') as log:
                log.write(f'\nAttempt {attempt}\n');log.flush()
                subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=7200)
            if not saved_complete(label):raise RuntimeError(f'{label} exited without a complete checkpoint')
            break
        except (subprocess.SubprocessError,RuntimeError) as error:
            status('job_failed',job=label,attempt=attempt,error=str(error))
            print(f'{label} attempt {attempt} failed: {error}',flush=True)
            if attempt==3:raise
            time.sleep(30);wait_free(mapping,shared=shared)
    subprocess.run([python,'experiments/followup/analyze.py'],check=True)

# Main communication replay was launched interactively; wait for its checkpoint.
while not saved_complete('replay-three'):
    status('waiting_for_three_rank_replay');time.sleep(10)
subprocess.run([python,'experiments/followup/analyze.py'],check=True)
# A memory-admitted shared-GPU run proceeds before the larger idle-GPU study.
if not saved_complete('full-adaptive'):
    mapping=wait_free(shared=True)
    launch(mapping,'transport-check-4','experiments/followup/test_transport.py',[],shared=True)
    launch(mapping,'full-adaptive','experiments/followup/full_model.py',['--label','full-adaptive','--shape-profile','shared','--skip-hf-reference','--adaptive-placement','--methods','nccl','nccl_fastmeta','birkhoff_cached','topology_cached'],shared=True)
# Larger actual prefill batches using the placement that fits shared capacity.
if not saved_complete('full-adaptive-batches'):
    mapping=wait_free(shared=True)
    launch(mapping,'full-adaptive-batches','experiments/followup/full_model.py',['--label','full-adaptive-batches','--shape-profile','ablation','--skip-hf-reference','--adaptive-placement','--methods','nccl','nccl_fastmeta','birkhoff_cached','topology_cached'],shared=True)
# Correctness and full-model scheduling/batch study when a fourth GPU becomes idle.
if not saved_complete('full-ablation'):
    mapping=wait_free()
    launch(mapping,'transport-check-4','experiments/followup/test_transport.py',[])
    launch(mapping,'full-ablation','experiments/followup/full_model.py',['--label','full-ablation'])
# Alternating ABBA order controls some sequential placement/time confounding.
for index,mapping in enumerate(([2,3,4,5],[4,7,6,5],[4,7,6,5],[2,3,4,5])):
    launch(mapping,f'full-placement-{index}','experiments/followup/full_model.py',['--label',f'full-placement-{index}','--methods','nccl','--shape-profile','placement'])
subprocess.run([python,'experiments/followup/analyze.py'],check=True)
status('complete',message='Replay ablations, full pretrained ablations/larger batches, and ABBA placement repeats complete')
print('Follow-up experiment queue complete',flush=True)
