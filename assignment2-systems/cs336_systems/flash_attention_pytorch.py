import math
import math
import torch
import torch.nn.functional as F 
from jaxtyping import Float,Bool
from torch import Tensor
from einops import rearrange,reduce

class FlashAttentionPytorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx,Q:Float[Tensor,"B Nq d"],K:Float[Tensor,"B Nk d"],V:Float[Tensor,"B Nk d"],is_causal:bool=False):
        B,Nq,d=Q.shape
        Nk=K.shape[1]
        Bq,Bk=32,32
        Tq=math.ceil(Nq/Bq)
        Tk=math.ceil(Nk/Bk)
        scale=1.0/math.sqrt(d)
        O:Float[Tensor,"B Nq d"]=torch.zeros_like(Q,device=Q.device,dtype=Q.dtype)
        L:Float[Tensor,"B Nq"]=torch.zeros(B,Nq,device=Q.device,dtype=Q.dtype)

        for i in range(Tq):
            q_start=i*Bq
            q_end=min(i*Bq+Bq,Nq)
            bq=q_end-q_start
            Qi:Float[Tensor,"B bq d"]=Q[:,q_start:q_end,:]
            Oi:Float[Tensor,"B bq d"]=torch.zeros(B, bq, d, device=Q.device, dtype=Q.dtype)
            l:Float[Tensor,"B bq"]=torch.zeros(B,bq,device=Q.device,dtype=Q.dtype)
            m:Float[Tensor,"B bq"]=torch.full((B,bq),float('-inf'),device=Q.device,dtype=Q.dtype)

            for j in range(Tk):
                k_start=j*Bk
                k_end=min(j*Bk+Bk,Nk)
                Ki:Float[Tensor,"B bk d"]=K[:,k_start:k_end,:]
                Vi:Float[Tensor,"B bk d"]=V[:,k_start:k_end,:]
                Sij:Float[Tensor,"B bq bk"]=torch.bmm(Qi,Ki.transpose(-1,-2))*scale
                
                m_new:Float[Tensor,"B bq"]=torch.maximum(m,reduce(Sij,"B bq bk->B bq","max"))
                P_tidle:Float[Tensor,"B bq bk"]=torch.exp(Sij-m_new[:,:,None])
                alpha=torch.exp(m-m_new)
                l=alpha*l+reduce(P_tidle,"B bq bk->B bq","sum")
                Oi=alpha[:,:,None]*Oi+torch.bmm(P_tidle,Vi)
                m=m_new

            O[:,q_start:q_end,:]=Oi/l[:,:,None]
            L[:,q_start:q_end]=m+torch.log(l)
        
        ctx.save_for_backward(Q,K,V,O,L)
        ctx.is_causal=is_causal
        return O
    
    @staticmethod
    def backward(ctx,dO:Float[Tensor,"B Nq d"]):
        Q,K,V,O,L=ctx.saved_tensors
        B,Nq,d=Q.shape
        Nk=K.shape[1]
        Bq,Bk=32,32
        Tq=math.ceil(Nq/Bq)
        Tk=math.ceil(Nk/Bk)
        scale=1.0/math.sqrt(d)
        dQ:Float[Tensor,"B Nq d"]=torch.zeros_like(Q)
        dK:Float[Tensor,"B,Nk,d"]=torch.zeros_like(K)
        dV:Float[Tensor,"B,Nk,d"]=torch.zeros_like(V)
        D:Float[Tensor,"B Nq"]=reduce(dO*O,"B N d->B N","sum")
        for i in range(Tq):
            q_start=i*Bq
            q_end=min(i*Bq+Bq,Nq)
            bq=q_end-q_start
            Qi:Float[Tensor,"B bq d"]=Q[:,q_start:q_end,:]
            dOi:Float[Tensor,"B bq d"]=dO[:,q_start:q_end,:]
            Li:Float[Tensor,"B bq"]=L[:,q_start:q_end]
            Di:Float[Tensor,"B bq"]=D[:,q_start:q_end]

            for j in range(Tk):
                k_start=j*Bk
                k_end=min(j*Bk+Bk,Nk)
                Ki:Float[Tensor,"B bk d"]=K[:,k_start:k_end,:]
                Vi:Float[Tensor,"B bk d"]=V[:,k_start:k_end,:]
                Sij:Float[Tensor,"B bq bk"]=torch.bmm(Qi,Ki.transpose(-1,-2))*scale

                P_tidle:Float[Tensor,"B bq bk"]=torch.exp(Sij-Li[:,:,None])
                dV[:,k_start:k_end,:]+=torch.bmm(P_tidle.transpose(-1,-2),dOi)
                dP:Float[Tensor,"B bq bk"]=torch.bmm(dOi,Vi.transpose(-1,-2))
                dS:Float[Tensor,"B bq bk"]=P_tidle*(dP-Di[:,:,None])
                dK[:,k_start:k_end,:]+=torch.bmm(dS.transpose(-1,-2),Qi)*scale
                dQ[:,q_start:q_end,:]+=torch.bmm(dS,Ki)*scale
        return dQ,dK,dV,None
