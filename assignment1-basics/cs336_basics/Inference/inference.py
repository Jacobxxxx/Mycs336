import torch

def temperature_scaling(logits,temperature):
    return torch.softmax(logits[:,-1,:]/temperature,dim=-1)

def top_p_sampling(probabilities, top_p=0.9):
    sort_probabilities,idx=torch.sort(probabilities,dim=-1,descending=True)
    cumsum_probabilities=torch.cumsum(sort_probabilities,dim=-1)
    mask=cumsum_probabilities>top_p
    mask[..., 1:] = mask[..., :-1].clone() # 将mask向右移动一个位置，确保起码有一个token的概率大于threshold
    mask[..., 0] = 0
    sort_probabilities[mask]=0
    sort_probabilities.div_(sort_probabilities.sum(dim=-1,keepdim=True))
    next_token_id=torch.multinomial(sort_probabilities,1)
    next_token_id=torch.gather(idx,-1,index=next_token_id)
    return next_token_id

def decode_token(input_tokens,model,max_tokens_to_generate,top_p=0.9,temperature=1.0):
    """
    解码推理.
    """
    model.eval() # 设置为评估模式不要dropout

    input_tokens = torch.tensor(input_tokens).unsqueeze(0)
    with torch.no_grad():   # 不计算梯度
        for _ in range(max_tokens_to_generate):
            if input_tokens == "<endoftext>":
                break
            logits = model(input_tokens)
            probabilities = temperature_scaling(logits,temperature)
            next_token_idx = top_p_sampling(probabilities,top_p)
            input_tokens = torch.cat([input_tokens,next_token_idx],dim=-1) # 将下一个token添加到input_ids中

    return input_tokens   