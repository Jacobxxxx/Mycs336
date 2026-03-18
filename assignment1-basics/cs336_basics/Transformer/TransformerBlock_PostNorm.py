import torch
from torch import nn
from jaxtyping import Bool, Float, Int
from einops import einsum,rearrange
from torch import Tensor
from .CasualMultiHeadAttention import CasualMultiHeadAttentionWithRope
from .RMSNorm import RMSNorm
from .SwiGLU import SwiGLU

class TransformerBlockWithRope_PostNorm(nn.Module):
    def __init__(self,d_model:int,num_heads:int,d_ff:int,max_seq_len:int,theta:float,device:torch.device|None=None):
        super().__init__()
        self.d_model=d_model
        self.num_heads=num_heads
        self.head_dim=d_model//num_heads
        self.d_ff=d_ff
        self.max_seq_len=max_seq_len
        self.theta=theta
        self.device=device
        self.rms1=RMSNorm(d_model=self.d_model,device=self.device)
        self.rms2=RMSNorm(d_model=self.d_model,device=self.device)
        self.swiglu=SwiGLU(d_model=self.d_model,d_ff=self.d_ff)
        self.casual_multi_head_attention=CasualMultiHeadAttentionWithRope(d_model=self.d_model,n_heads=self.num_heads,max_seq_len=self.max_seq_len,theta=self.theta,device=self.device)

    
    def forward(self,in_features:Float[Tensor,"batch seq dm"])->Float[Tensor,"batch seq dm"]:
        token_positions=torch.arange(in_features.shape[1],device=in_features.device)
        x=self.casual_multi_head_attention(x,token_positions)
        x=x+in_features
        x=self.rms1(in_features)
        out=self.swiglu(x)
        out=out+x
        out=self.rms2(out)
        return out










