"""Runtime validation only; tiny random weights are NOT research measurements."""
import copy
import datetime
import json
import os
import torch
import torch.distributed as dist
from torch import nn
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralSparseMoeBlock
from runtime import Runtime
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=datetime.timedelta(seconds=120));dist.barrier()
mapping=list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
runtime=Runtime(mapping,json.load(open('experiments/results/full/model.json')))
config=MixtralConfig(hidden_size=32,intermediate_size=64,num_local_experts=8,num_experts_per_tok=2)
for scenario in ('unequal','hotspot','empty_source'):
    torch.manual_seed(17)
    full=MixtralSparseMoeBlock(config).half().cuda().eval()
    if scenario=='hotspot':
        with torch.no_grad():
            full.gate.weight.zero_();full.gate.weight[0].fill_(2);full.gate.weight[1].fill_(1)
    block=copy.deepcopy(full);block.experts=nn.ModuleDict({str(e):block.experts[e] for e in runtime.local_experts});block.layer_index=0
    torch.manual_seed(100+rank)
    x=torch.randn(1,10+rank,32,device='cuda',dtype=torch.float16)
    if scenario=='hotspot':x=x.abs()
    if scenario=='empty_source' and rank==3:x=x[:,:0]
    with torch.inference_mode():expected,expected_logits=full(x)
    for method in ('nccl','birkhoff','topology'):
        runtime.method=method
        with torch.inference_mode():actual,logits=runtime.forward(block,x)
        valid=torch.allclose(actual,expected,rtol=.005,atol=.002) and torch.equal(logits,expected_logits)
        flag=torch.tensor(int(valid),device='cuda');dist.all_reduce(flag,op=dist.ReduceOp.MIN)
        assert flag.item(),(scenario,method,rank)
        if rank==0:print(f'PASS {scenario}: {method}, independent HF output match',flush=True)
dist.destroy_process_group()
