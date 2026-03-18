import torch
import random
import numpy as np
from typing import List


class Dataloader:
    def __init__(self,data:List[int],batch_size:int,context_length:int,shuffle=True):
        self.data=data
        self.data_len=len(data)
        self.batch_size=batch_size
        self.context_length=context_length
        self.shuffle=shuffle

    def get_train_batch_data(self):
        idxs=np.random.randint(0,self.data_len-self.context_length,size=self.batch_size)
        X=np.stack([self.data[i:i+self.context_length]for i in idxs])
        Y=np.stack([self.data[i+1:i+self.context_length+1]for i in idxs])
        return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)
    
    def get_valid_batch_iter(self):
        start=(self.data_len-self.context_length-1)//self.batch_size
        for i in range(start):
            bias=i*self.batch_size
            X=np.stack([self.data[bias:bias+self.context_length]for i in range(self.batch_size)])
            Y=np.stack([self.data[bias+1:bias+self.context_length+1]for i in range(self.batch_size)])
            yield torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)
    
    def __len__(self):
        return self.data_len//self.batch_size

        