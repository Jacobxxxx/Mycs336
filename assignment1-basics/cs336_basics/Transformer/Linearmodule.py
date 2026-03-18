import torch
from torch import nn
from jaxtyping import Bool, Float, Int
from einops import einsum
from torch import Tensor


class LinearModule(nn.Module):
    def __init__(self, in_features:int,out_features:int,device:torch.device|None=None,dtype: torch.dtype | None = None):
        super().__init__()
        self.in_features=in_features
        self.out_features=out_features
        self.device=device
        self.dtype=dtype
        self.weight:Float[Tensor,"d_out d_in"]=nn.Parameter(torch.empty(self.out_features,self.in_features,device=self.device,dtype=self.dtype))
        std=(2/(self.in_features+self.out_features))**0.5
        nn.init.trunc_normal_(self.weight,std=std,a=-3*std,b=3*std)

    def forward(self,x:Float[Tensor,"... d_in"])->Float[Tensor,"... d_out"]:
        return einsum(x,self.weight,"... d_in,d_out d_in->... d_out")

