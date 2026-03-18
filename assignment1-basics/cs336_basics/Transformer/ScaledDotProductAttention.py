import torch
from torch import nn
from jaxtyping import Bool, Float, Int
from einops import einsum,rearrange
from torch import Tensor
import math

class ScaledDotProductAttention(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self,Q:Float[Tensor,"... qseq d"],K:Float[Tensor,"... kseq d"],V:Float[Tensor,"... kseq d"],mask:Bool[Tensor,"... qseq kseq"]|None=None):
        d=Q.shape[-1]
        scores=einsum(Q,K,"... qseq d,... kseq d->... qseq kseq")/math.sqrt(d)
        if mask is not None:
            scores=scores.masked_fill(mask==0,-1e9)
        attn_weight=torch.softmax(scores,dim=-1)
        return einsum(attn_weight,V,"... qseq kseq,... kseq d->... qseq d")
        



