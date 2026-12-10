
import torch
from torch import nn
import torch.nn.functional as F

# LeNet Implementation from
# https://pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html
class LeNet(nn.Module):
    network_name = "lenet"
    
    def __init__(self, feature_space, num_classes):
        super(LeNet, self).__init__()
        # 1 input image channel, 6 output channels, 5x5 square convolution
        # kernel
        if len(feature_space) == 2:
            num_channels = 1
            image_size = feature_space
        elif len(feature_space) == 3:
            num_channels = feature_space[0]
            image_size = feature_space[1:]
        else:
            raise Exception(f"The dimensions don't line up. feature_space={feature_space}")
        self.conv1 = nn.Conv2d(num_channels, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        # an affine operation: y = Wx + b
        num_first_linear_layer = torch.tensor(image_size)
        num_first_linear_layer = num_first_linear_layer-4  # Conv1
        num_first_linear_layer = torch.floor(
            num_first_linear_layer/2)  # Maxpool2d
        num_first_linear_layer = num_first_linear_layer-4  # Conv2
        num_first_linear_layer = torch.floor(
            num_first_linear_layer/2)  # Maxpool2d
        num_first_linear_layer = torch.prod(
            num_first_linear_layer.view(-1), dim=0)
        # 5*5 from image dimension
        self.fc1 = nn.Linear(16 * num_first_linear_layer.to(int), 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, input):
        # Convolution layer C1: 1 input image channel, 6 output channels,
        # 5x5 square convolution, it uses RELU activation function, and
        # outputs a Tensor with size (N, 6, 28, 28), where N is the size of the batch
        c1 = F.relu(self.conv1(input))
        # Subsampling layer S2: 2x2 grid, purely functional,
        # this layer does not have any parameter, and outputs a (N, 6, 14, 14) Tensor
        s2 = F.max_pool2d(c1, (2, 2))
        # Convolution layer C3: 6 input channels, 16 output channels,
        # 5x5 square convolution, it uses RELU activation function, and
        # outputs a (N, 16, 10, 10) Tensor
        c3 = F.relu(self.conv2(s2))
        # Subsampling layer S4: 2x2 grid, purely functional,
        # this layer does not have any parameter, and outputs a (N, 16, 5, 5) Tensor
        s4 = F.max_pool2d(c3, 2)
        # Flatten operation: purely functional, outputs a (N, 400) Tensor
        s4 = torch.flatten(s4, 1)
        # Fully connected layer F5: (N, 400) Tensor input,
        # and outputs a (N, 120) Tensor, it uses RELU activation function
        f5 = F.relu(self.fc1(s4))
        # Fully connected layer F6: (N, 120) Tensor input,
        # and outputs a (N, 84) Tensor, it uses RELU activation function
        f6 = F.relu(self.fc2(f5))
        # Gaussian layer OUTPUT: (N, 84) Tensor input, and
        # outputs a (N, 10) Tensor
        output = self.fc3(f6)
        return output
