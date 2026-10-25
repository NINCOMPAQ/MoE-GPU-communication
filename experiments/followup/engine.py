"""Scheduling/execution ablations with explicit cache and dependency semantics."""
import sys,time
from collections import OrderedDict
from pathlib import Path
import torch
import torch.distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from scheduling import birkhoff,topology,validate

MODES=('nccl','birkhoff_fenced','topology_fenced','birkhoff_endpoint','topology_endpoint','birkhoff_cached','topology_cached')

class Engine:
    def __init__(self,mapping,cost_model,cache_entries=512):
        self.mapping=mapping;self.n=len(mapping);self.rank=dist.get_rank()
        self.model=__import__('copy').deepcopy(cost_model)
        for pair in self.model['pairs'].values():pair['us_per_byte']*=.5
        self.cache=OrderedDict();self.limit=cache_entries;self.hits=0;self.misses=0

    def plan(self,t,algorithm,cached):
        key=(algorithm,tuple(tuple(row) for row in t))
        if cached and key in self.cache:
            self.hits+=1;self.cache.move_to_end(key);return self.cache[key],True
        self.misses+=1
        stages=birkhoff(t) if algorithm=='birkhoff' else topology(t,self.mapping,self.model)
        validate(t,stages)
        sends=t[self.rank];recvs=[row[self.rank] for row in t]
        so=[sum(sends[:j]) for j in range(self.n)];ro=[sum(recvs[:i]) for i in range(self.n)]
        offsets=[[0]*self.n for _ in range(self.n)];commands=[]
        for stage in stages:
            commands.append([])
            for i,j,q in stage:
                offset=offsets[i][j]
                if i==self.rank:commands[-1].append(('send',j,so[j]+offset,q))
                if j==self.rank:commands[-1].append(('recv',i,ro[i]+offset,q))
                offsets[i][j]+=q
        result=(commands,so[self.rank],ro[self.rank],sends[self.rank])
        if cached:
            self.cache[key]=result
            if len(self.cache)>self.limit:self.cache.popitem(last=False)
        return result,False

    def prepare_ops(self,source,target,plan):
        commands,source_self,target_self,count=plan
        batches=[]
        for stage in commands:
            batches.append([dist.P2POp(dist.isend if kind=='send' else dist.irecv,(source if kind=='send' else target)[offset:offset+q],peer) for kind,peer,offset,q in stage])
        return batches,source_self,target_self,count

    def execute_prepared(self,source,target,prepared,fenced):
        batches,so,ro,count=prepared
        target[ro:ro+count].copy_(source[so:so+count])
        for ops in batches:
            if ops:
                for work in dist.batch_isend_irecv(ops):work.wait()
            # Endpoint mode keeps the matching order at every endpoint, and waits
            # for its own stage work. Idle endpoints may advance; global stages
            # can overlap. This is a different execution model, not strict fences.
            if fenced:dist.barrier()

    def exchange(self,source,t,mode,target=None,prepared=None):
        sends=t[self.rank];recvs=[row[self.rank] for row in t]
        if target is None:target=torch.empty(sum(recvs),dtype=source.dtype,device=source.device)
        start=time.perf_counter_ns();hit=False;stages=0
        if mode=='nccl':
            planning_us=(time.perf_counter_ns()-start)/1000
            dist.all_to_all_single(target,source,input_split_sizes=sends,output_split_sizes=recvs)
        else:
            algorithm=mode.split('_')[0];cached=mode.endswith('_cached')
            if prepared is None:
                plan,hit=self.plan(t,algorithm,cached);prepared=self.prepare_ops(source,target,plan)
            planning_us=(time.perf_counter_ns()-start)/1000;stages=len(prepared[0])
            self.execute_prepared(source,target,prepared,mode.endswith('_fenced'))
        return target,dict(planning_us=planning_us,cache_hit=hit,stages=stages)
