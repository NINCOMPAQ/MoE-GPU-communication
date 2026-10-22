"""Tiny model loader/attention/KV integration test; not benchmark data."""
import datetime,json,os,tempfile
from pathlib import Path
import torch
import torch.distributed as dist
from transformers import MixtralConfig,MixtralForCausalLM
from runtime import Runtime,load_expert_parallel
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=datetime.timedelta(seconds=120));dist.barrier()
torch.manual_seed(123)
config=MixtralConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,num_local_experts=8,num_experts_per_tok=2,max_position_embeddings=2048)
config._attn_implementation='sdpa'
full=MixtralForCausalLM(config).half().eval()
checkpoint=Path('experiments/results/mixtral/validation-only-tiny-checkpoint')
if rank==0:full.save_pretrained(checkpoint,max_shard_size='50KB')
dist.barrier();full=full.cuda()
mapping=list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
runtime=Runtime(mapping,json.load(open('experiments/results/full/model.json')))
ep,loading=load_expert_parallel(checkpoint,runtime)
torch.manual_seed(100+rank);ids=torch.randint(0,64,(1,11+rank),device='cuda')
for method in ('nccl','birkhoff','topology'):
    runtime.method=method
    with torch.inference_mode():
        ref=full(ids,use_cache=True);actual=ep(ids,use_cache=True)
        valid=torch.allclose(ref.logits,actual.logits,atol=.003,rtol=.01)
        for step in range(3):
            token=ref.logits[:,-1,:].argmax(-1,keepdim=True)
            ref=full(token,past_key_values=ref.past_key_values,use_cache=True)
            actual=ep(token,past_key_values=actual.past_key_values,use_cache=True)
            valid &= torch.allclose(ref.logits,actual.logits,atol=.003,rtol=.01)
    flag=torch.tensor(int(valid),device='cuda');dist.all_reduce(flag,op=dist.ReduceOp.MIN)
    assert flag.item(),method
    if rank==0:print(f'PASS complete model+KV cache: {method}',flush=True)
dist.destroy_process_group()
