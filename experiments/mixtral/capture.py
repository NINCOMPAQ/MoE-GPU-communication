"""Capture disjoint real pretrained routing streams for optional RL experiments."""
import datetime,json,os
from pathlib import Path
import torch
import torch.distributed as dist
from runtime import Runtime,load_expert_parallel
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=datetime.timedelta(minutes=20));dist.barrier()
OUT=Path('experiments/results/rl');OUT.mkdir(exist_ok=True)
checkpoint=json.load(open('experiments/results/mixtral/checkpoint.json'))
runtime=Runtime(list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(','))),json.load(open('experiments/results/full/model.json')))
model,loading=load_expert_parallel(checkpoint['path'],runtime)
data=json.load(open('experiments/results/mixtral/input-tokens.json'));tokens=data['tokens']
records=[]
for split,trials in [('train',[10,11,12]),('test',[20,21,22])]:
    for trial in trials:
        for length in (128,512,1024):
            offset=1000+trial*9000+rank*1500
            ids=torch.tensor([tokens[offset:offset+length]],dtype=torch.long,device='cuda')
            runtime.record=True;runtime.profile=False;runtime.traces=[]
            with torch.inference_mode():out=model(ids,use_cache=True,return_dict=True)
            phases=[('prefill',0,runtime.traces)]
            if length==128:
                cache=out.past_key_values;next_token=out.logits[:,-1,:].argmax(-1,keepdim=True)
                for step in range(8):
                    runtime.traces=[]
                    with torch.inference_mode():out=model(next_token,past_key_values=cache,use_cache=True,return_dict=True)
                    cache=out.past_key_values;next_token=out.logits[:,-1,:].argmax(-1,keepdim=True)
                    phases.append(('decode',step,runtime.traces))
                del cache
            for phase,step,traces in phases:
                assert len(traces)==32
                for t in traces:
                    for direction in ('dispatch','combine'):
                        records.append(dict(split=split,input_trial=trial,input_context=length,inference_phase=phase,decode_step=step,layer=t['layer'],direction=direction,traffic_bytes=t[f'{direction}_bytes']))
            del out
            if rank==0:print(f'Captured pretrained routing: {split} input={trial} length={length}',flush=True)
if rank==0:
    (OUT/'trained-traces.json').write_text(json.dumps(dict(model=checkpoint,trained=True,provenance='actual full pretrained Mixtral forwards on disjoint WikiText inputs; no invented matrices',source_mapping=runtime.mapping,input_offset_formula='1000 + trial*9000 + rank*1500',training_input_trials=[10,11,12],heldout_input_trials=[20,21,22],core_input_trials=list(range(5)),records=records),indent=2)+'\n')
    print(f'Saved {len(records)} actual dispatch/combine matrices',flush=True)
dist.destroy_process_group()
