"""Full pretrained follow-up: endpoint dependencies, plan reuse, larger batches."""
import argparse,datetime,json,os,random,sys,statistics,time,subprocess
from pathlib import Path
import torch
import torch.distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mixtral'))
from runtime import Runtime,load_expert_parallel
if "--adaptive-placement" in sys.argv:
    from adaptive_runtime import Runtime,load_expert_parallel
from engine import Engine,MODES
p=argparse.ArgumentParser();p.add_argument('--label',required=True);p.add_argument('--trials',type=int,default=3);p.add_argument('--methods',nargs='+',default=list(MODES));p.add_argument('--shape-profile',choices=['ablation','placement','shared'],default='ablation');p.add_argument('--adaptive-placement',action='store_true');p.add_argument('--skip-hf-reference',action='store_true');a=p.parse_args()
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=datetime.timedelta(minutes=10));dist.barrier()
mapping=list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')));assert len(mapping)==4
checkpoint=json.load(open('experiments/results/mixtral/checkpoint.json'));cost=json.load(open('experiments/results/full/model.json'))
runtime=Runtime(mapping,cost);engine=Engine(mapping,cost,cache_entries=1024)
model,loading=load_expert_parallel(checkpoint['path'],runtime)
# The original decoder/router/experts are unchanged. Only transfer execution changes.
def exchange(source,t):return engine.exchange(source,t,'nccl' if runtime.method=='nccl_fastmeta' else runtime.method)
runtime.exchange=exchange
raw=json.load(open('experiments/results/mixtral/input-tokens.json'));tokens=raw.pop('tokens')
rows=[];checks=[dict(kind='reference_policy',fresh_independent_HF_check=not a.skip_hf_reference,reason='Shared-memory run uses prior independent pretrained validation and current NCCL logits as its reference' if a.skip_hf_reference else 'Fresh independent HF validation')];out=Path(f'experiments/results/followup/{a.label}.json')
def save(status):
    if rank==0:out.write_text(json.dumps(dict(status=status,adaptive_placement=a.adaptive_placement,placement_description='One expert on rank 0; three/two/two rotate across ranks 1–3 by layer' if a.adaptive_placement else 'Two experts per rank',model=checkpoint,trained=True,mapping=mapping,loading=loading,dataset=raw,results=rows,verification=checks,cache_entries=1024,method_definitions={m:('strict global stages' if m.endswith('fenced') else 'endpoint-ordered stages with overlap' if m!='nccl' else 'NCCL all_to_all_single') for m in MODES}),indent=2)+'\n')
def maximum(values):
    x=torch.tensor(values,dtype=torch.float64,device='cuda');dist.all_reduce(x,op=dist.ReduceOp.MAX);return x.cpu().tolist()
def ids_for(trial,batch,length):
    ids=[tokens[220000+trial*20000+rank*5000+b*1100:220000+trial*20000+rank*5000+b*1100+length] for b in range(batch)]
    assert all(len(r)==length for r in ids)
    return torch.tensor(ids,dtype=torch.long,device='cuda')
# Verify actual pretrained layers with independent unmodified HF MoE before timing.
runtime.verify_layers=set() if a.skip_hf_reference else {0,15,31};runtime.method='nccl'
with torch.inference_mode():initial=model(ids_for(0,1,32),use_cache=False)
del initial
refchecks=[None]*4;dist.all_gather_object(refchecks,runtime.reference_checks);checks.append(dict(kind='HF_layer_reference',by_rank=refchecks))
shapes=[(1,128),(1,512),(1,1024),(2,512),(2,1024),(4,512)] if a.shape_profile=='ablation' else ([(1,128),(1,512)] if a.shape_profile=='shared' else [(1,128),(1,1024),(2,1024)])
blocks=[(trial,b,s) for trial in range(a.trials) for b,s in shapes];random.Random(440).shuffle(blocks)
for trial,batch,length in blocks:
    if rank==0:checks.append(dict(kind='contention_snapshot',trial=trial,batch=batch,length=length,gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)))
    torch.cuda.empty_cache()
    ids=ids_for(trial,batch,length);runtime.method='nccl'
    with torch.inference_mode():reference=model(ids,use_cache=False).logits
    methods=a.methods[:];random.Random(trial*100+batch*10+length).shuffle(methods)
    for method in methods:
        runtime.method=method;engine.cache.clear()
        with torch.inference_mode():actual=model(ids,use_cache=False).logits
        relative=((actual-reference).float().norm()/reference.float().norm().clamp_min(1e-6)).item();agree=(actual.argmax(-1)==reference.argmax(-1)).float().mean().item()
        valid=torch.tensor(int(torch.isfinite(actual).all().item() and relative<.01 and agree>.99),device='cuda');dist.all_reduce(valid,op=dist.ReduceOp.MIN)
        if not valid.item():raise RuntimeError(f'Full model mismatch {method}')
        del actual
        # Cached modes now contain plans from the verified warmup. No hit is assumed:
        # measure actual hit counts, then vary inputs in the cold/changing call below.
        samples=[];hit_before=engine.hits;miss_before=engine.misses
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            dist.barrier();torch.cuda.synchronize();start=time.perf_counter_ns()
            with torch.inference_mode():result=model(ids,use_cache=False)
            torch.cuda.synchronize();samples.append((time.perf_counter_ns()-start)/1e6);del result
        samples=maximum(samples)
        rows.append(dict(phase='prefill',trial=trial,batch_per_rank=batch,sequence_length=length,method=method,cache_state='repeated_input',samples_ms=samples,tokens=4*batch*length,tokens_s=4*batch*length/(statistics.median(samples)/1000),cache_hits=engine.hits-hit_before,cache_misses=engine.misses-miss_before,peak_gib=torch.cuda.max_memory_allocated()/2**30,relative_logits_error=relative,argmax_agreement=agree,verified=True))
        # A strictly cold schedule-cache call is measured separately; it never
        # benefits from a prior identical matrix. This brackets changing routing.
        if method.endswith('_cached'):
            engine.cache.clear();dist.barrier();torch.cuda.synchronize();start=time.perf_counter_ns()
            with torch.inference_mode():result=model(ids,use_cache=False)
            torch.cuda.synchronize();cold=maximum([(time.perf_counter_ns()-start)/1e6]);del result
            rows.append(dict(phase='prefill',trial=trial,batch_per_rank=batch,sequence_length=length,method=method,cache_state='cold_call',samples_ms=cold,tokens=4*batch*length,tokens_s=4*batch*length/(cold[0]/1000),verified=True))
        save('running')
        if rank==0:print(f'{a.label} {method} batch={batch} seq={length} trial={trial}: {statistics.median(samples):.1f} ms',flush=True)
    del reference,ids
save('complete');dist.destroy_process_group()
