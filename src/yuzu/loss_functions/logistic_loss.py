import torch

class LogisticRegression(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        # Labels are given as 0 or 1, so change that too -1 and 1
        
        loss = torch.log(1+torch.exp(-((target*2)-1)*input))
        return torch.mean(loss) 