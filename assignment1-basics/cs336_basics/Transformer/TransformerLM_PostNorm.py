import torch
from torch import nn
from jaxtyping import Bool, Float, Int
from einops import einsum,rearrange
from torch import Tensor
from .TransformerBlock_PostNorm import TransformerBlockWithRope_PostNorm
from .Embeddingmoudle import EmbeddingModule
from .RMSNorm import RMSNorm

class TransformerLM_PostNorm(nn.Module):
    def __init__(self,vocab_size:int,context_length:int,d_model:int,
                 num_layers:int,num_heads:int,d_ff:int,rope_theta:float,device:torch.device|None=None):
        super().__init__()
        self.vocab_size=vocab_size
        self.context_length=context_length
        self.d_model=d_model
        self.num_layers=num_layers
        self.num_heads=num_heads
        self.d_ff=d_ff
        self.rope_theta=rope_theta
        self.device=device
        self.embedding=EmbeddingModule(self.vocab_size,self.d_model,device=self.device)
        self.linear=nn.Linear(self.d_model,self.vocab_size,bias=False,device=self.device)
        self.blocks=nn.ModuleList([TransformerBlockWithRope_PostNorm(self.d_model,self.num_heads,self.d_ff,self.context_length,self.rope_theta,device=self.device)for _ in range(self.num_layers)])
        self.ln_final = RMSNorm(d_model, eps=1e-5, device=self.device)

    def forward(self,x:Int[Tensor,"batch seq"])->Float[Tensor,"batch seq vocab_size"]:
        x=self.embedding(x)
        for block in self.blocks:
            x=block(x)
        x=self.ln_final(x)
        x=self.linear(x)
        return x

