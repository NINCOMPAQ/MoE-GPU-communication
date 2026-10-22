"""Real pretrained Mixtral prefill, decoding, and layer communication experiment."""
import argparse
import datetime
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
import torch
import torch.distributed as dist
from transformers import AutoTokenizer
from runtime import Runtime,load_expert_parallel

p=argparse.ArgumentParser()
p.add_argument('--label',required=True)
p.add_argument('--trials',type=int,default=5)
p.add_argument('--iterations',type=int,default=3)
p.add_argument('--lengths',type=int,nargs='+',default=[128,512,1024])
p.add_argument('--decode-steps',type=int,default=32)
p.add_argument('--skip-reference',action='store_true')
p.add_argument('--methods',nargs='+',default=['nccl','birkhoff','topology'])
p.add_argument('--rl-agent-dir')
p.add_argument('--input-trial-offset',type=int,default=0)
a=p.parse_args()
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);mapping=list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
torch.cuda.set_device(local)
dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=datetime.timedelta(minutes=20));dist.barrier()
assert len(mapping)==4
OUT=Path('experiments/results/mixtral');OUT.mkdir(exist_ok=True)
checkpoint=json.loads((OUT/'checkpoint.json').read_text());assert checkpoint['status']=='downloaded'
runtime=Runtime(mapping,json.loads(Path('experiments/results/full/model.json').read_text()))
start=time.perf_counter();model,loading=load_expert_parallel(checkpoint['path'],runtime)
loading['seconds']=time.perf_counter()-start
if a.rl_agent_dir:
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rl'))
    from controller import install
    install(runtime,a.rl_agent_dir,seed=11)
all_loading=[None]*4;dist.all_gather_object(all_loading,loading)
tokenizer=AutoTokenizer.from_pretrained(checkpoint['path'],local_files_only=True)
data=json.loads((OUT/'input-tokens.json').read_text());all_tokens=data.pop('tokens')
rows=[];profiles=[];verification=[];generation=[]


def checkpoint_results(status='running'):
    if rank==0:
        payload=dict(status=status,model=checkpoint,trained=True,quantization=None,dtype='float16',mapping=mapping,experts_per_rank=2,
                     attention='replicated HF SDPA',expert_parallel_size=4,torch=torch.__version__,cuda=torch.version.cuda,nccl=torch.cuda.nccl.version(),
                     transport={'NCCL_IB_DISABLE':os.environ.get('NCCL_IB_DISABLE')},timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                     dataset=data,loading=all_loading,arguments=vars(a),results=rows,profiles=profiles,verification=verification,generation=generation)
        (OUT/f'{a.label}.json').write_text(json.dumps(payload,indent=2)+'\n')


def maximum(values):
    x=torch.tensor(values,dtype=torch.float64,device='cuda');dist.all_reduce(x,op=dist.ReduceOp.MAX)
    return x.cpu().tolist()


def verify_flag(valid,message):
    flag=torch.tensor(int(valid),device='cuda');dist.all_reduce(flag,op=dist.ReduceOp.MIN)
    if not flag.item():raise RuntimeError(message)


def tokens_for(trial,length):
    offset=1000+(trial+a.input_trial_offset)*(9000 if a.input_trial_offset else 18000)+rank*(1500 if a.input_trial_offset else 2500)
    ids=all_tokens[offset:offset+length]
    assert len(ids)==length
    return torch.tensor([ids],device='cuda',dtype=torch.long),offset

@torch.inference_mode()
def prefill(ids):return model(input_ids=ids,use_cache=False,return_dict=True)

# Untimed independent unmodified Hugging Face MoE checks using real model states.
if not a.skip_reference:runtime.verify_layers={0,15,31}
ids,_=tokens_for(0,32)
with torch.inference_mode():output=prefill(ids)
verify_flag(torch.isfinite(output.logits).all().item(),'Nonfinite initial pretrained logits')
checks=[None]*4;dist.all_gather_object(checks,runtime.reference_checks)
verification.append(dict(kind='independent_HF_MoE_layers',by_rank=checks,skipped=a.skip_reference))
del output
checkpoint_results()
if rank==0:print('Loaded trained model and passed independent HF layer checks',flush=True)

# Conditions are matched by trial and context. Method order is randomized per block.
blocks=[(trial,length) for trial in range(a.trials) for length in a.lengths]
random.Random(850).shuffle(blocks)
for trial,length in blocks:
    ids,offset=tokens_for(trial,length)
    runtime.method='nccl';runtime.record=False;runtime.profile=False
    with torch.inference_mode():reference=prefill(ids).logits.detach()
    # Keep GPU reference logits for an independent transport comparison. Expert
    # math and checkpoint remain identical across methods; no random weights.
    methods=a.methods[:];random.Random(3000+trial*100+length).shuffle(methods)
    for method in methods:
        runtime.method=method;runtime.record=False;runtime.profile=False
        with torch.inference_mode():actual=prefill(ids).logits
        rel_l2=((actual.float()-reference.float()).norm()/reference.float().norm().clamp_min(1e-6)).item()
        agreement=(actual.argmax(-1)==reference.argmax(-1)).float().mean().item()
        verify_flag(torch.isfinite(actual).all().item() and rel_l2<.01 and agreement>.99,'Pretrained full-model cross-transport mismatch')
        verification.append(dict(kind='full_model_transport',trial=trial,length=length,method=method,local_relative_l2=rel_l2,local_argmax_agreement=agreement,passed=True))
        del actual
        # Untimed checked pass above also supplies warmup for this condition.
        samples=[]
        torch.cuda.reset_peak_memory_stats()
        for repetition in range(a.iterations):
            dist.barrier();torch.cuda.synchronize();start=time.perf_counter_ns()
            with torch.inference_mode():out=prefill(ids)
            torch.cuda.synchronize();samples.append((time.perf_counter_ns()-start)/1e6)
            del out
        samples=maximum(samples)
        # Compute loss outside timing, using actual consecutive WikiText tokens.
        with torch.inference_mode():
            ref_loss=torch.nn.functional.cross_entropy(reference[:,:-1,:].reshape(-1,reference.shape[-1]),ids[:,1:].reshape(-1)).item()
        losses=[None]*4;dist.all_gather_object(losses,ref_loss)
        rows.append(dict(phase='prefill',trial=trial,sequence_length=length,batch_per_rank=1,method=method,samples_ms=samples,
                         processed_prompt_tokens=4*length,throughput_samples_tokens_s=[4*length/(x/1000) for x in samples],
                         wikitext_mean_nll=sum(losses)/4,input_offset_rank0=offset if rank==0 else None,
                         peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,verified=True))
        # Separate instrumented pass: explicit synchronization for phase times;
        # never mix its runtime into the throughput samples above.
        if trial==0:
            runtime.profile=True;runtime.record=True;runtime.traces=[]
            with torch.inference_mode():out=prefill(ids)
            torch.cuda.synchronize()
            traces=[None]*4;dist.all_gather_object(traces,runtime.traces)
            profiles.append(dict(phase='prefill',sequence_length=length,method=method,traces_by_rank=traces))
            del out
            runtime.profile=False;runtime.record=False;runtime.traces=[]
        checkpoint_results()
        if rank==0:print(f'Prefill {method} trial={trial} length={length}: {sum(samples)/len(samples):.1f} ms',flush=True)
    del reference,ids

# Autoregressive continuation with real KV caches, fixed 32 steps, no EOS stop.
# Report decode and prompt processing separately; generated tokens/s counts only
# tokens produced after prefill. Different ranks use distinct natural prompts.
for trial in range(min(a.trials,3)):
    ids,_=tokens_for(trial,128)
    methods=a.methods[:];random.Random(1900+trial).shuffle(methods)
    expected_tokens=None
    # NCCL provides an untimed token-sequence correctness reference.
    def decode(method,timed):
        runtime.method=method
        with torch.inference_mode():
            pre=model(input_ids=ids,use_cache=True,return_dict=True)
            cache=pre.past_key_values;next_token=pre.logits[:,-1,:].argmax(-1,keepdim=True)
            generated=[]
            dist.barrier();torch.cuda.synchronize();start=time.perf_counter_ns()
            for step in range(a.decode_steps):
                out=model(input_ids=next_token,past_key_values=cache,use_cache=True,return_dict=True)
                cache=out.past_key_values;next_token=out.logits[:,-1,:].argmax(-1,keepdim=True)
                generated.append(next_token)
            torch.cuda.synchronize();ms=(time.perf_counter_ns()-start)/1e6
            seq=torch.cat(generated,dim=1)
            del pre,out,cache
        return seq,ms
    reference_tokens,_=decode('nccl',False)
    for method in methods:
        actual,ms=decode(method,True)
        verify_flag(torch.equal(actual,reference_tokens),'Greedy continuation mismatch across communication methods')
        ms=maximum([ms])[0]
        rows.append(dict(phase='decode',trial=trial,prompt_length=128,batch_per_rank=1,method=method,decode_steps=a.decode_steps,
                         generated_tokens=4*a.decode_steps,samples_ms=[ms],throughput_samples_tokens_s=[4*a.decode_steps/(ms/1000)],verified=True))
        texts=[None]*4;dist.all_gather_object(texts,tokenizer.decode(actual[0].cpu().tolist()))
        generation.append(dict(trial=trial,method=method,continuations=texts))
        checkpoint_results()
        if rank==0:print(f'Decode {method} trial={trial}: {4*a.decode_steps/(ms/1000):.2f} generated tokens/s',flush=True)
checkpoint_results('complete')
dist.destroy_process_group()
