"""Online contextual actor-critic training and held-out measured trace replay."""
import argparse,datetime,json,math,os,random,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mixtral'))
from runtime import Runtime
from policy import ActorCritic,ACTIONS,features,load_policy
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['train','evaluate'],required=True);p.add_argument('--placement',required=True);p.add_argument('--steps',type=int,default=2000);p.add_argument('--cases',type=int,default=200);a=p.parse_args()
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local);torch.set_num_threads(1)
dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=datetime.timedelta(minutes=10));dist.barrier()
mapping=list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
OUT=Path('experiments/results/rl');traces=json.load(open(OUT/'trained-traces.json'))
base_model=json.load(open('experiments/results/full/model.json'));runtime=Runtime(mapping,base_model)
records=[r for r in traces['records'] if r['split']==('train' if a.mode=='train' else 'test')]
gathered=[torch.empty(4,dtype=torch.int64,device='cuda') for _ in range(4)]

def setup(record):
    t=[[q//2 for q in row] for row in record['traffic_bytes']]
    source=torch.cat([torch.full((q,),rank*4+j,device='cuda',dtype=torch.float16) for j,q in enumerate(t[rank])])
    local_row=torch.tensor(t[rank],device='cuda',dtype=torch.int64)
    return source,local_row


def measured(source,local_row,method,history,agent=None,use_history=True,training=False):
    dist.barrier();torch.cuda.synchronize();start=time.perf_counter_ns()
    dist.all_gather(gathered,local_row);t=[x.cpu().tolist() for x in gathered]
    decision_start=time.perf_counter_ns();distribution=None;value=None
    if agent is not None:
        if rank==0:
            state=features(t,mapping,base_model,history,use_history)
            if training:
                logits,value=agent(state);distribution=torch.distributions.Categorical(logits=logits)
                chosen=int(distribution.sample().item())
            else:
                with torch.inference_mode():chosen=int(agent(state)[0].argmax().item())
        else:chosen=0
        action=torch.tensor(chosen,device='cuda',dtype=torch.int64);dist.broadcast(action,src=0);chosen=int(action.item())
        method=ACTIONS[chosen]
    else:chosen=ACTIONS.index(method)
    decision_us=(time.perf_counter_ns()-decision_start)/1000
    runtime.method=method;target,_=runtime.exchange(source,t)
    torch.cuda.synchronize();before_feedback_us=(time.perf_counter_ns()-start)/1000
    if agent is not None and use_history:
        recent=torch.tensor(before_feedback_us-(decision_start-start)/1000,device='cuda',dtype=torch.float64);dist.all_reduce(recent,op=dist.ReduceOp.MAX)
        history[chosen]=.9*history[chosen]+.1*float(recent.item())
    elapsed=(time.perf_counter_ns()-start)/1000
    # Final reporting reduction is after timing for all modes.
    final=torch.tensor(elapsed,device='cuda',dtype=torch.float64);dist.all_reduce(final,op=dist.ReduceOp.MAX);elapsed=float(final.item())
    return elapsed,target,t,chosen,decision_us,distribution,value


def verify(target,t):
    recvs=[t[i][rank] for i in range(4)];offset=0;valid=True
    for sender,q in enumerate(recvs):
        valid &= bool(torch.all(target[offset:offset+q]==sender*4+rank).item());offset+=q
    flag=torch.tensor(int(valid),device='cuda');dist.all_reduce(flag,op=dist.ReduceOp.MIN)
    if not flag.item():raise RuntimeError('RL replay payload verification failed')

if a.mode=='train':
    histories={};training_rows=[];whole_start=time.perf_counter()
    for variant,use_history in [('history',True),('static',False)]:
        for seed in (11,23,47):
            path=OUT/f'agent-{variant}-{seed}.pt';torch.manual_seed(seed)
            if path.exists():
                agent,payload=load_policy(path)
                if any(r['placement']==a.placement and r['steps']==a.steps for r in payload['training']):
                    if rank==0:print(f'Reusing trained {a.placement} {variant} seed={seed}',flush=True)
                    continue
            else:agent=ActorCritic();payload=dict(seed=seed,variant=variant,training=[])
            optimizer=torch.optim.Adam(agent.parameters(),lr=.002)
            if 'optimizer' in payload:optimizer.load_state_dict(payload['optimizer'])
            agent.train();history=[1000.]*3;order_rng=random.Random(seed+sum(mapping)*31)
            policy_rows=[];start=time.perf_counter()
            for step in range(a.steps):
                index=order_rng.randrange(len(records));record=records[index];source,local_row=setup(record)
                elapsed,target,t,chosen,decision,distribution,value=measured(source,local_row,None,history,agent,use_history,True)
                if step%100==0:verify(target,t)
                reward=-math.log(max(elapsed,1.))
                if rank==0:
                    advantage=torch.tensor(reward)-value
                    loss=-distribution.log_prob(torch.tensor(chosen))*advantage.detach()+.5*advantage.square()-.02*distribution.entropy()
                    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(agent.parameters(),1.);optimizer.step()
                    policy_rows.append(dict(step=step,record_index=index,input_trial=record['input_trial'],selected=ACTIONS[chosen],latency_us=elapsed,reward=reward,decision_us=decision))
                if step%500==499 and rank==0:print(f'Training {a.placement} {variant} seed={seed}: {step+1}/{a.steps}',flush=True)
            dist.barrier();seconds=time.perf_counter()-start
            if rank==0:
                payload.update(state_dict=agent.state_dict(),optimizer=optimizer.state_dict(),actions=ACTIONS,use_history=use_history,training=payload['training']+[dict(placement=a.placement,mapping=mapping,steps=a.steps,wall_seconds=seconds,input_trials=[10,11,12])])
                torch.save(payload,path)
                (OUT/f'training-{a.placement}-{variant}-{seed}.json').write_text(json.dumps(dict(variant=variant,seed=seed,mapping=mapping,steps=a.steps,wall_seconds=seconds,records=policy_rows),indent=2)+'\n')
            dist.barrier()
    if rank==0:print(f'Training on {a.placement} complete in {time.perf_counter()-whole_start:.1f}s',flush=True)
else:
    agents={};metadata={}
    for variant in ('history','static'):
        for seed in (11,23,47):
            name=f'rl_{variant}_{seed}';agents[name],metadata[name]=load_policy(OUT/f'agent-{variant}-{seed}.pt')
    modes=list(ACTIONS)+list(agents)
    # Stratified held-out sampling: input trials 20,21,22 never occur in training.
    indices=[]
    for trial in (20,21,22):
        eligible=[i for i,r in enumerate(records) if r['input_trial']==trial]
        indices+=random.Random(1200+trial).sample(eligible,a.cases//3+(trial==20)*(a.cases%3))
    random.Random(42).shuffle(indices)
    history={name:[1000.]*3 for name in modes};results=[]
    for case,index in enumerate(indices):
        record=records[index];source,local_row=setup(record)
        order=modes[:];random.Random(5000+case).shuffle(order)
        for mode in order:
            samples=[];choices=[];decisions=[]
            for repetition in range(3):
                elapsed,target,t,chosen,decision,_,_=measured(source,local_row,mode if mode in ACTIONS else None,history[mode],agents.get(mode),metadata.get(mode,{}).get('use_history',False),False)
                samples.append(elapsed);choices.append(ACTIONS[chosen]);decisions.append(decision)
            verify(target,t)
            results.append(dict(case=case,record_index=index,input_trial=record['input_trial'],inference_phase=record['inference_phase'],context=record['input_context'],layer=record['layer'],direction=record['direction'],mode=mode,samples_us=samples,choices=choices,decision_us=decisions,verified=True))
        if rank==0 and case%25==24:
            print(f'Held-out {a.placement}: {case+1}/{len(indices)} cases, all methods verified',flush=True)
            (OUT/f'evaluation-{a.placement}.json').write_text(json.dumps(dict(status='running',mapping=mapping,test_input_trials=[20,21,22],cases=len(indices),results=results),indent=2)+'\n')
    if rank==0:(OUT/f'evaluation-{a.placement}.json').write_text(json.dumps(dict(status='complete',mapping=mapping,test_input_trials=[20,21,22],cases=len(indices),results=results),indent=2)+'\n')
dist.destroy_process_group()
