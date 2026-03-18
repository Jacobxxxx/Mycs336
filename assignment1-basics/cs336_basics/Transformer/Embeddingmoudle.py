import torch
from torch import nn
from jaxtyping import Bool, Float, Int
from einops import einsum
from torch import Tensor

class EmbeddingModule(nn.Module):

    def __init__(self,num_embeddings:int,embedding_dim:int,device:torch.device|None=None,dtype:torch.dtype|None=None):
        super().__init__()
        self.num_embeddings=num_embeddings
        self.embedding_dim=embedding_dim
        self.device=device
        self.dtype=dtype
        self.embedding_matrix:Float[Tensor,"vocab_size d_model"]=nn.Parameter(torch.empty(self.num_embeddings,self.embedding_dim,device=self.device,dtype=self.dtype))
        std=1
        nn.init.trunc_normal_(self.embedding_matrix,std=std,a=-3*std,b=3*std)
    
    def forward(self,token_ids:Int[Tensor,"..."])->Float[Tensor,"... d_model"]:
        return self.embedding_matrix[token_ids.long()]




