
import torch
class CrossEntropy:
    def __init__(self):
        """
        inputs: [batch, seq, vocab]
        targets: [batch, seq]
        """
        pass
    def logsoftmax(self,inputs): 
        inputs = inputs - torch.max(inputs,-1,keepdim=True)[0] #减去最大值，防止溢出
        # return torch.log(softmax(inputs,1))
        return inputs - torch.log(torch.sum(torch.exp(inputs),-1,keepdim=True)) #logsumexp
    def nll_loss(self,inputs,targets):
        return torch.mean(-inputs[range(inputs.shape[0]),targets]) #花式索引，range(inputs.shape[0])是行索引，targets是列索引，找到对应位置的值也就是概率，这里使用的是one-hot编码，所以直接找到对应位置的值
    
    def forward(self,inputs,targets):
        batch, seq, vocab = inputs.shape
        #先把原始输入展平为二维，然后计算log_softmax，最后计算nll_loss
        inputs = inputs.view(batch*seq, vocab)      # [batch*seq, vocab]
        targets = targets.view(batch*seq)           # [batch*seq]
        log_probs = self.logsoftmax(inputs)
        return self.nll_loss(log_probs,targets)



# import torch
# from torch import nn
# from jaxtyping import Bool, Float, Int
# from einops import einsum,rearrange
# from torch import Tensor

# class CrossEntropy:
#     def __init__(self,inputs: Float[torch.Tensor, " batch_size vocab_size"], 
#                  targets: Int[torch.Tensor, " batch_size"]):
#         self.inputs=inputs
#         self.targets=targets
#         self.batch_size=inputs.shape[0]
#         self.vocab_size=inputs.shape[1]
        
    
#     def forward(self):
#         max_val=self.inputs.max(dim=1,keepdim=True).values

#         log_sum_exp=max_val+(self.inputs-max_val).exp().sum(dim=1,keepdim=True).log()
#         target_logits=self.inputs[torch.arange(self.batch_size),self.targets]
#         loss=log_sum_exp.squeeze()-target_logits
#         return loss.mean()










