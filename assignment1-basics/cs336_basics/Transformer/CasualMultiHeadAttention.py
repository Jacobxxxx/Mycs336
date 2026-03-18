import torch
from torch import nn
from jaxtyping import Bool, Float, Int
from einops import einsum,rearrange
from torch import Tensor
from cs336_basics.Transformer.Rope import Rope
import math

class CasualMultiHeadAttentionWithRope(nn.Module):
    def __init__(self, d_model:int, n_heads:int, max_seq_len:int, theta:float,device=None):
        super().__init__()
        self.d_model=d_model
        self.n_heads=n_heads
        self.head_dim=d_model//n_heads
        self.max_seq_len=max_seq_len
        self.theta=theta
        self.device=device
        self.rope=Rope(theta=self.theta,d_k=self.head_dim,max_seq_len=self.max_seq_len,device=self.device)   

        self.wq=nn.Linear(self.d_model,self.d_model,bias=False)
        self.wk=nn.Linear(self.d_model,self.d_model,bias=False)
        self.wv=nn.Linear(self.d_model,self.d_model,bias=False)
        self.wo=nn.Linear(self.d_model,self.d_model,bias=False)
    
    def attention(self,Q:Float[Tensor,"... qseq d"],K:Float[Tensor,"... kseq d"],V:Float[Tensor,"... kseq d"],mask:Bool[Tensor,"... qseq kseq"]|None=None)->Float[Tensor,"... qseq d"]:
        dk=Q.shape[-1]
        scores=einsum(Q,K,"... qseq d, ... kseq d->... qseq kseq")/math.sqrt(dk)
        if mask is not None:
            scores=scores.masked_fill(mask,-1e9)
        atten_weight=torch.softmax(scores,dim=-1)
        return einsum(atten_weight,V,"... qseq kseq, ... kseq d->... qseq d")

    def forward(self,x:Float[Tensor,"... seq dm"],token_position:Int[Tensor,"... seq"]):
        q=self.wq(x)
        k=self.wk(x)
        v=self.wv(x)
        q=rearrange(q,"... seq (n_head d_head)->... n_head seq d_head",n_head=self.n_heads)
        k=rearrange(k,"... seq (n_head d_head)->... n_head seq d_head",n_head=self.n_heads)
        v=rearrange(v,"... seq (n_head d_head)->... n_head seq d_head",n_head=self.n_heads)       
        q=self.rope(q,token_position)
        k=self.rope(k,token_position)
        seq=x.shape[-2]
        mask=torch.triu(torch.ones(seq,seq,device=x.device,dtype=torch.bool),diagonal=1)
        out=self.attention(q,k,v,mask)
        out=rearrange(out,"... n_head seq d_head->... seq (n_head d_head)",n_head=self.n_heads)
        return self.wo(out)



class CasualMultiHeadAttention_Rope_test(nn.Module):
    def __init__ (self, d_model:int, n_heads:int, max_seq_len:int, theta:float,device=None):
        super().__init__()
        self.d_model=d_model
        self.n_heads=n_heads
        self.head_dim=d_model//n_heads
        self.max_seq_len=max_seq_len
        self.theta=theta
        self.device=device
        self.rope=Rope(theta=self.theta,d_k=self.head_dim,max_seq_len=self.max_seq_len,device=self.device)

    def attention(self,Q:Float[Tensor,"... qseq d"],K:Float[Tensor,"... kseq d"],V:Float[Tensor,"... kseq d"],mask:Bool[Tensor,"... qseq kseq"]|None=None)->Float[Tensor,"... qseq d"]:
        dk=Q.shape[-1]
        scores=einsum(Q,K,"... qseq d, ... kseq d->... qseq kseq")/math.sqrt(dk)
        if mask is not None:
            scores=scores.masked_fill(mask,-1e9)
        atten_weight=torch.softmax(scores,dim=-1)
        return einsum(atten_weight,V,"... qseq kseq, ... kseq d->... qseq d")
    
    def forward(self,x:Float[Tensor,"... seq dm"],wq:Float[Tensor,"dm dm"],
                wk:Float[Tensor,"dm dm"],wv:Float[Tensor,"dm dm"],
                wo:Float[Tensor," dm dm"],token_position:Int[Tensor,"... seq"]):
        q=einsum(x,wq,"... seq dm, dout dm->... seq dout")
        k=einsum(x,wk,"... seq dm, dout dm->... seq dout")
        v=einsum(x,wv,"... seq dm, dout dm->... seq dout")
        q=rearrange(q,"... seq (n_head d_head)->... n_head seq d_head",n_head=self.n_heads)
        k=rearrange(k,"... seq (n_head d_head)->... n_head seq d_head",n_head=self.n_heads)
        v=rearrange(v,"... seq (n_head d_head)->... n_head seq d_head",n_head=self.n_heads)
        
        q=self.rope(q,token_position)
        k=self.rope(k,token_position)

        seq=x.shape[-2]
        mask=torch.triu(torch.ones(seq,seq,device=x.device,dtype=torch.bool),diagonal=1)
        out=self.attention(q,k,v,mask)
        out=rearrange(out,"... n_head seq d_head->... seq (n_head d_head)",n_head=self.n_heads)
        return einsum(out,wo,"... seq dm, dout dm->... seq dout")
        

class CasualMultiHeadAttention_test(nn.Module):
    def __init__ (self, d_model:int, n_heads:int):
        super().__init__()
        self.d_model=d_model
        self.n_heads=n_heads
        self.head_dim=d_model//n_heads

    def attention(self,Q:Float[Tensor,"... qseq d"],K:Float[Tensor,"... kseq d"],V:Float[Tensor,"... kseq d"],mask:Bool[Tensor,"... qseq kseq"]|None=None)->Float[Tensor,"... qseq d"]:
        dk=Q.shape[-1]
        scores=einsum(Q,K,"... qseq d, ... kseq d->... qseq kseq")/math.sqrt(dk)
        if mask is not None:
            scores=scores.masked_fill(mask,-1e9)
        atten_weight=torch.softmax(scores,dim=-1)
        return einsum(atten_weight,V,"... qseq kseq, ... kseq d->... qseq d")
    
    def forward(self,x:Float[Tensor,"... seq dm"],wq:Float[Tensor,"dm dm"],
                wk:Float[Tensor,"dm dm"],wv:Float[Tensor,"dm dm"],
                wo:Float[Tensor," dm dm"]):
        q=einsum(x,wq,"... seq dm, dout dm->... seq dout")
        k=einsum(x,wk,"... seq dm, dout dm->... seq dout")
        v=einsum(x,wv,"... seq dm, dout dm->... seq dout")
        q=rearrange(q,"... seq (n_head d_head)->... n_head seq d_head",n_head=self.n_heads)
        k=rearrange(k,"... seq (n_head d_head)->... n_head seq d_head",n_head=self.n_heads)
        v=rearrange(v,"... seq (n_head d_head)->... n_head seq d_head",n_head=self.n_heads)

        seq=x.shape[-2]
        mask=torch.triu(torch.ones(seq,seq,device=x.device,dtype=torch.bool),diagonal=1)
        out=self.attention(q,k,v,mask)
        out=rearrange(out,"... n_head seq d_head->... seq (n_head d_head)",n_head=self.n_heads)
        return einsum(out,wo,"... seq dm, dout dm->... seq dout")
        


