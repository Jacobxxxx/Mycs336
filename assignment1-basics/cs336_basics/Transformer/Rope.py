import torch
from torch import nn
from jaxtyping import Bool, Float, Int
from einops import einsum
from torch import Tensor

class Rope(nn.Module):
    def __init__(self, theta:float,d_k:int,max_seq_len:int,device:torch.device|None=None):
        super().__init__()
        self.theta=theta
        self.d_k=d_k
        self.max_seq_len=max_seq_len
        self.device=device

        freqs=1.0/(self.theta**(torch.arange(0,self.d_k,2,device=self.device).float()/self.d_k))
        positions=torch.arange(self.max_seq_len,device=self.device).float()
        sinusoids=torch.outer(positions,freqs)
        self.register_buffer("cos_cache",sinusoids.cos(),persistent=False)
        self.register_buffer("sin_cache",sinusoids.sin(),persistent=False)
    
    def forward(self,x:Float[Tensor,"... seq dk"],token_positions:Float[Tensor,"... seq"]):#x[(batch_size, n_heads, seq_len, head_dim)]
        cos = self.cos_cache[token_positions]
        sin = self.sin_cache[token_positions]

        x1 = x[..., 0::2] # 偶数位 q_{2k-1}
        x2 = x[..., 1::2] # 奇数位 q_{2k}

        part1 = x1 * cos - x2 * sin
        part2 = x2 * cos + x1 * sin


        out = torch.stack([part1, part2], dim=-1).flatten(-2)
        return out




