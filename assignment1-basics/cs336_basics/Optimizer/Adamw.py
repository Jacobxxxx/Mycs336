import torch
from torch import optim
from jaxtyping import Bool, Float, Int
from einops import einsum,rearrange
from torch import Tensor

class Adamw(optim.Optimizer):
    def __init__(self,params,lr,betas,eps,weight_decay):
        defaults=dict(lr=lr,betas=betas,eps=eps,weight_decay=weight_decay)
        super().__init__(params, defaults)
    
    def step(self):
        for groups in self.param_groups:
            for p in groups['params']:
                if p.grad is None:
                    continue
                grad=p.grad.data
                state=self.state[p]
                if len(state)==0:
                    state['step']=0
                    state['m']=torch.zeros_like(p.data)
                    state['v']=torch.zeros_like(p.data)
                    

                
                m,v=state['m'],state['v']
                beta1,beta2=groups['betas']
                state['step']+=1

                lr=groups['lr']
                eps=groups['eps']
                weight_decay=groups['weight_decay']

                m.mul_(beta1).add_(grad,alpha=1-beta1)
                v.mul_(beta2).addcmul_(grad,grad,value=1-beta2)
                bias_coreection1=1-beta1**state['step']
                bias_coreection2=1-beta2**state['step']
                step_size=lr/bias_coreection1
                denom=(v/bias_coreection2).sqrt().add_(eps)
                p.data.addcdiv_(-step_size,m,denom)

                p.data.add_(p.data,alpha=-weight_decay*lr)