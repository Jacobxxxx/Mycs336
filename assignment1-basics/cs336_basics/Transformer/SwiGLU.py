import torch
from torch import nn
from jaxtyping import Bool, Float, Int
from einops import einsum
from torch import Tensor

class SwiGLU(nn.Module):
    def __init__(self, d_model:int=512,d_ff:int=1344):
        super().__init__()
        self.d_model=d_model
        self.d_ff=d_ff
        self.w1=nn.Linear(self.d_model,self.d_ff,bias=False)
        self.w3=nn.Linear(self.d_model,self.d_ff,bias=False)
        self.w2=nn.Linear(self.d_ff,self.d_model,bias=False)

    def silu(self,x:Float[Tensor,"..."])->Float[Tensor,"..."]:#x:Float[Tensor,"batch seq d"]
        return x*torch.sigmoid(x)
    
    def forward(self,x:Float[Tensor,"..."])->Float[Tensor,"..."]:
        return self.w2(self.silu(self.w1(x))*self.w3(x))
    

        