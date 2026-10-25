"""Pretrained Mixtral expert-parallel inference using public HF decoder modules.

Adaptive placement assigns 1 expert/layer to the constrained rank and rotates 3/2/2 across the other ranks. Attention, embeddings, normalization, router,
and LM head are replicated. No quantization, token drops, or CPU offload at runtime.
FP16 preserves trained checkpoint values subject to BF16->FP16 conversion.
"""
import json
import sys
import time
import types
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch import nn
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
from transformers import MixtralForCausalLM, MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralSparseMoeBlock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from scheduling import birkhoff,topology,validate


class Runtime:
    def __init__(self, mapping, cost_model):
        self.rank=dist.get_rank();self.n=dist.get_world_size()
        assert self.n==4, 'Adaptive placement requires four expert-parallel ranks'
        self.mapping=mapping;self.local_experts=list(range(self.rank*2,(self.rank+1)*2))
        self.experts_for_layer=lambda i: ([0] if self.rank==0 else list(range(1+sum(3 if r==1+i%3 else 2 for r in range(1,self.rank)),1+sum(3 if r==1+i%3 else 2 for r in range(1,self.rank+1)))))
        self.method='nccl';self.profile=False;self.record=False;self.traces=[];self.reference_checks=[]
        # scheduling.py models 4-byte elements; actual tensors here are 2-byte FP16.
        self.cost_model=json.loads(json.dumps(cost_model))
        for pair in self.cost_model['pairs'].values():pair['us_per_byte']*=.5
        self.verify_layers=set();self.checkpoint=None;self.config=None

    def tick(self):
        if self.profile:torch.cuda.synchronize()
        return time.perf_counter_ns()

    def elapsed(self,start):
        if self.profile:torch.cuda.synchronize()
        return (time.perf_counter_ns()-start)/1000

    def exchange(self, source, matrix):
        sends=matrix[self.rank];recvs=[matrix[i][self.rank] for i in range(self.n)]
        target=torch.empty(sum(recvs),dtype=source.dtype,device=source.device)
        start=time.perf_counter_ns()
        if self.method=='nccl':stages=None
        elif self.method=='birkhoff':stages=birkhoff(matrix)
        elif self.method=='topology':stages=topology(matrix,self.mapping,self.cost_model)
        else:raise ValueError(self.method)
        decision=(time.perf_counter_ns()-start)/1000
        start=self.tick()
        if stages is None:
            dist.all_to_all_single(target,source,input_split_sizes=sends,output_split_sizes=recvs)
        else:
            so=[sum(sends[:j]) for j in range(self.n)];ro=[sum(recvs[:i]) for i in range(self.n)]
            target[ro[self.rank]:ro[self.rank]+recvs[self.rank]].copy_(source[so[self.rank]:so[self.rank]+sends[self.rank]])
            offsets=[[0]*self.n for _ in range(self.n)]
            if self.record:validate(matrix,stages)
            for stage in stages:
                ops=[]
                for i,j,q in stage:
                    k=offsets[i][j]
                    if i==self.rank:ops.append(dist.P2POp(dist.isend,source[so[j]+k:so[j]+k+q],j))
                    if j==self.rank:ops.append(dist.P2POp(dist.irecv,target[ro[i]+k:ro[i]+k+q],i))
                    offsets[i][j]+=q
                if ops:
                    for work in dist.batch_isend_irecv(ops):work.wait()
                dist.barrier()
        communication=self.elapsed(start) if self.profile else None
        return target,dict(decision_us=decision,communication_us=communication,stages=0 if stages is None else len(stages))

    def forward(self, block, hidden_states):
        self.local_experts=self.experts_for_layer(block.layer_index)
        shape=hidden_states.shape;h=hidden_states.reshape(-1,shape[-1]);hidden=h.shape[-1]
        start=self.tick()
        logits=block.gate(h)
        weights,selected=torch.topk(F.softmax(logits,dim=1,dtype=torch.float32),2,dim=-1)
        weights=(weights/weights.sum(dim=-1,keepdim=True)).to(h.dtype)
        expert_ids=selected.reshape(-1)
        owners=torch.empty(8,dtype=torch.long,device=h.device)
        for r in range(self.n):
            start=0 if r==0 else 1+sum(3 if j==1+block.layer_index%3 else 2 for j in range(1,r))
            count=1 if r==0 else (3 if r==1+block.layer_index%3 else 2)
            owners[start:start+count]=r
        order=(owners[expert_ids]*8+expert_ids).argsort(stable=True)
        token_ids=torch.arange(h.shape[0],device=h.device).repeat_interleave(2)
        packed=h[token_ids[order]].contiguous()
        counts=torch.bincount(expert_ids,minlength=8)
        routing_us=self.elapsed(start) if self.profile else None
        start=self.tick()
        if self.method=='nccl_fastmeta':
            all_counts=torch.empty(self.n*8,dtype=counts.dtype,device=counts.device)
            dist.all_gather_into_tensor(all_counts,counts.contiguous())
            counts_cpu=all_counts.view(self.n,8).cpu().tolist()
        else:
            all_counts=[torch.empty_like(counts) for _ in range(self.n)]
            dist.all_gather(all_counts,counts)
            counts_cpu=[x.cpu().tolist() for x in all_counts]
        owner_cpu=owners.cpu().tolist()
        matrix=[[sum(row[e] for e in range(8) if owner_cpu[e]==j)*hidden for j in range(self.n)] for row in counts_cpu]
        metadata_us=self.elapsed(start) if self.profile else None
        incoming,dispatch=self.exchange(packed.view(-1),matrix)
        incoming=incoming.view(-1,hidden)
        start=self.tick()
        # Sender-major receive order, with expert-major segments within each sender.
        segments={e:[] for e in self.local_experts};offset=0
        for sender in range(self.n):
            for e in self.local_experts:
                q=counts_cpu[sender][e]
                segments[e].append((offset,q));offset+=q
        assert offset==incoming.shape[0]
        processed=torch.empty_like(incoming)
        for e in self.local_experts:
            spans=segments[e]
            joined=torch.cat([incoming[k:k+q] for k,q in spans],dim=0)
            if joined.shape[0]:result=block.experts[str(e)](joined)
            else:result=joined
            pos=0
            for k,q in spans:
                processed[k:k+q].copy_(result[pos:pos+q]);pos+=q
        expert_us=self.elapsed(start) if self.profile else None
        reverse=[list(row) for row in zip(*matrix)]
        combined,combine=self.exchange(processed.contiguous().view(-1),reverse)
        start=self.tick()
        restored=torch.empty_like(packed);restored[order]=combined.view(-1,hidden)
        result=(restored.view(h.shape[0],2,hidden)*weights.unsqueeze(-1)).sum(dim=1).reshape(shape)
        unpack_us=self.elapsed(start) if self.profile else None
        layer=block.layer_index
        if self.record:
            self.traces.append(dict(layer=layer,local_tokens=h.shape[0],expert_counts=counts_cpu,
                dispatch_bytes=[[q*2 for q in row] for row in matrix],combine_bytes=[[q*2 for q in row] for row in reverse],
                routing_us=routing_us,metadata_us=metadata_us,expert_us=expert_us,unpack_us=unpack_us,dispatch=dispatch,combine=combine))
        if layer in self.verify_layers:
            self.verify_reference(block,hidden_states,result)
        return result,logits

    @torch.inference_mode()
    def verify_reference(self,block,hidden_states,result):
        # Instantiate the independent, unmodified HF MoE forward for this layer.
        # Temporary remote experts fit in remaining memory; verification is untimed.
        layer=block.layer_index
        with init_empty_weights():reference=MixtralSparseMoeBlock(self.config)
        reference.gate=block.gate
        for e in self.local_experts:reference.experts[e]=block.experts[str(e)]
        prefix=f'model.layers.{layer}.block_sparse_moe.'
        index=json.loads((self.checkpoint/'model.safetensors.index.json').read_text())['weight_map']
        needed={name:file for name,file in index.items() if name.startswith(prefix+'experts.') and int(name[len(prefix+'experts.'):].split('.')[0]) not in self.local_experts}
        for filename in sorted(set(needed.values())):
            with safe_open(self.checkpoint/filename,framework='pt',device='cpu') as f:
                for name in sorted(k for k,v in needed.items() if v==filename):
                    set_module_tensor_to_device(reference,name[len(prefix):],torch.cuda.current_device(),value=f.get_tensor(name),dtype=torch.float16)
        reference.eval()
        expected,_=reference(hidden_states)
        torch.cuda.synchronize()
        delta=(result.float()-expected.float())
        rel_l2=(delta.norm()/expected.float().norm().clamp_min(1e-6)).item()
        max_abs=delta.abs().max().item()
        normalized_max=max_abs/max(expected.float().abs().max().item(),1e-6)
        valid=bool(torch.isfinite(result).all().item()) and rel_l2<.01 and normalized_max<.01
        check=torch.tensor(int(valid),device=result.device);dist.all_reduce(check,op=dist.ReduceOp.MIN)
        self.reference_checks.append(dict(layer=layer,relative_l2=rel_l2,max_abs=max_abs,normalized_max=normalized_max,passed=bool(check.item())))
        del reference,expected,delta
        torch.cuda.empty_cache()
        if not check.item():raise RuntimeError(f'Independent HF layer check failed: {self.reference_checks[-1]}')
        self.verify_layers.remove(layer)


def load_expert_parallel(checkpoint,runtime):
    checkpoint=Path(checkpoint);config=MixtralConfig.from_pretrained(checkpoint)
    config._attn_implementation='sdpa';config.use_cache=False
    with init_empty_weights():model=MixtralForCausalLM(config)
    runtime.config=config;runtime.checkpoint=checkpoint
    for i,layer in enumerate(model.model.layers):
        block=layer.block_sparse_moe
        runtime.local_experts=runtime.experts_for_layer(i)
        block.experts=nn.ModuleDict({str(e):block.experts[e] for e in runtime.local_experts})
        block.layer_index=i
        block.forward=types.MethodType(lambda block,x:runtime.forward(block,x),block)
    needed=set(dict(model.named_parameters()))
    index=json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    assert needed<=set(index),'Missing pretrained parameter names'
    loaded=set()
    for filename in sorted(set(index[k] for k in needed)):
        with safe_open(checkpoint/filename,framework='pt',device='cpu') as f:
            for name in sorted(k for k in needed if index[k]==filename):
                set_module_tensor_to_device(model,name,torch.cuda.current_device(),value=f.get_tensor(name),dtype=torch.float16)
                loaded.add(name)
        print(f'Rank {runtime.rank}: loaded {filename}; allocated {torch.cuda.memory_allocated()/2**30:.2f} GiB',flush=True)
    assert loaded==needed
    for name,buffer in list(model.named_buffers()):
        set_module_tensor_to_device(model,name,torch.cuda.current_device(),value=buffer)
    assert all(p.device.type=='cuda' and p.dtype==torch.float16 for p in model.parameters())
    assert not any(p.is_meta for p in model.parameters())
    model.eval()
    return model,dict(parameters_on_rank=sum(p.numel() for p in model.parameters()),loaded_tensors=len(loaded),allocated_gib=torch.cuda.memory_allocated()/2**30)
