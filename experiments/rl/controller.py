"""Inference-only contextual policy controller for the full pretrained runtime."""
import sys,time
from pathlib import Path
import torch
import torch.distributed as dist
from policy import ACTIONS,features,load_policy


def install(runtime,directory,seed=11):
    original=runtime.exchange
    base_model=__import__('json').load(open('experiments/results/full/model.json'))
    agents={};histories={}
    for variant in ('history','static'):
        agent,payload=load_policy(Path(directory)/f'agent-{variant}-{seed}.pt')
        agents[f'rl_{variant}']=(agent,payload);histories[f'rl_{variant}']=[1000.]*3
    def controlled(source,matrix):
        label=runtime.method
        if label not in agents:return original(source,matrix)
        agent,payload=agents[label];history=histories[label]
        start=time.perf_counter_ns()
        if runtime.rank==0:
            with torch.inference_mode():chosen=int(agent(features(matrix,runtime.mapping,base_model,history,payload['use_history']))[0].argmax().item())
        else:chosen=0
        action=torch.tensor(chosen,device=source.device,dtype=torch.int64);dist.broadcast(action,src=0);chosen=int(action.item())
        decision=(time.perf_counter_ns()-start)/1000
        runtime.method=ACTIONS[chosen]
        try:target,metrics=original(source,matrix)
        finally:runtime.method=label
        # Recent measured completion state is collective and consistent across ranks.
        # Its synchronization/feedback cost is charged to actual full-model timing.
        if payload['use_history']:
            torch.cuda.synchronize();observed=(time.perf_counter_ns()-start)/1000
            recent=torch.tensor(observed,device=source.device,dtype=torch.float64);dist.all_reduce(recent,op=dist.ReduceOp.MAX)
            history[chosen]=.9*history[chosen]+.1*float(recent.item())
        metrics.update(policy_action=ACTIONS[chosen],policy_decision_us=decision,uses_history=payload['use_history'])
        return target,metrics
    runtime.exchange=controlled
    return agents
