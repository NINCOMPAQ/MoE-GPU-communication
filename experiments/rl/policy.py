"""Small contextual policy-gradient agent: choose a valid communication backend."""
import math
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from scheduling import pair_cost
ACTIONS=('nccl','birkhoff','topology')
INPUT=39

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(INPUT,32),nn.Tanh())
        self.actor=nn.Linear(32,len(ACTIONS));self.critic=nn.Linear(32,1)
    def forward(self,x):
        h=self.body(x);return self.actor(h),self.critic(h).squeeze(-1)


def features(matrix,mapping,model,history,use_history=True):
    t=np.asarray(matrix,dtype=np.float64);total=max(t.sum(),1.)
    # Matrix entries are FP16 elements, whereas the base fitted model uses bytes.
    costs=np.array([[pair_cost(model,mapping[i],mapping[j],float(t[i,j])*.5) for j in range(4)] for i in range(4)])
    row=t.sum(axis=1);col=t.sum(axis=0)
    state=np.concatenate([t.reshape(-1)/total*4,np.log1p(costs.reshape(-1))/10,
           np.log1p(np.asarray(history))/10 if use_history else np.zeros(3),
           [math.log1p(total*2)/25,row.max()/max(row.mean(),1)/4,col.max()/max(col.mean(),1)/4,np.mean(t>0)]])
    assert len(state)==INPUT
    return torch.tensor(state,dtype=torch.float32)


def load_policy(path):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    agent=ActorCritic();agent.load_state_dict(payload['state_dict']);agent.eval()
    return agent,payload
