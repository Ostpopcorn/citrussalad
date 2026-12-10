import torch
from torch import nn

class LinearModel(nn.Module):
    network_name = "linear model"
    def __init__(self, feature_space: int | tuple[int], dtype=None):
        super(LinearModel, self).__init__()
        if dtype is None:
            dtype = torch.get_default_dtype()

        x = torch.randn(size=feature_space, dtype=dtype)
        self.X = torch.nn.Parameter(x/torch.norm(x))

    def forward(self, A):
        x = self.X.view(-1)
        v = A@x
        return v


class SingleLayer(nn.Module):
    network_name = "single layer nn"
    # Standard parameters are based on MNIST dataset
    def __init__(self, feature_space, num_classes):
        fs = torch.tensor(feature_space)
        fs = torch.prod((fs.view(-1)), 0)
        super(SingleLayer, self).__init__()
        self.fc1 = nn.Linear(fs, num_classes)

    def forward(self, x):
        # View the tensor such that the first dimension is kept
        num_samples_in_batch = x.shape[0]
        x = self.fc1(x.view(num_samples_in_batch, -1))
        return x


class MLP(nn.Module):
    network_name = "mlp"
    def __init__(self, dim_in, dim_hidden, dim_out):
        super(MLP, self).__init__()
        self.layer_input = nn.Linear(dim_in, dim_hidden)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout()
        self.layer_hidden = nn.Linear(dim_hidden, dim_out)

    def forward(self, x):
        x = x.view(-1, x.shape[1]*x.shape[-2]*x.shape[-1])
        x = self.layer_input(x)
        x = self.dropout(x)
        x = self.relu(x)
        x = self.layer_hidden(x)
        return x