import torch
from torch import nn
from jaxtyping import Bool, Float, Int
from einops import einsum
from torch import Tensor

class RMSNorm(nn.Module):
    def __init__(self,d_model: int,eps: float=1e-5,device: torch.device | None = None,dtype: torch.dtype | None = None):
        super().__init__()
        self.eps=eps
        self.weight:Float[Tensor,"dm"]=nn.Parameter(torch.ones(d_model,device=device,dtype=dtype))

    def forward(self,x:Float[Tensor,"... dm"]):#x:Float[Tensor,"batch seq dm"]
        input_dtype=x.dtype
        x=x.to(torch.float32)
        RMS=x.pow(2).mean(dim=-1,keepdim=True)
        x=x*torch.rsqrt(RMS+self.eps)
        x=x*self.weight
        return x.to(input_dtype)





