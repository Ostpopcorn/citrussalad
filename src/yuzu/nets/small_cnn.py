import math

import torch
from torch import nn


class SmallCNN(nn.Module):
    """A small CNN, the one of the LEAF benchmark's CelebA task.

    Four blocks of (3x3 conv with 32 filters → BatchNorm → 2x2 max-pool → ReLU),
    then a single linear layer. Pooling uses ``ceil_mode`` to match TensorFlow's
    "same" padding in the LEAF reference, so 84x84 inputs end at 6x6.

    Args:
        feature_space: Input shape as (channels, height, width).
        num_classes: Number of output classes.
    """

    network_name = "small_cnn"

    def __init__(self, feature_space, num_classes, num_filters: int = 32, num_blocks: int = 4):
        super().__init__()
        num_channels = feature_space[0]

        blocks = []
        for i in range(num_blocks):
            blocks += [
                nn.Conv2d(num_channels if i == 0 else num_filters, num_filters,
                          kernel_size=3, padding=1),
                nn.BatchNorm2d(num_filters),
                nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True),
                nn.ReLU(inplace=True),
            ]
        self.features = nn.Sequential(*blocks)

        # Padded 3x3 convs keep the size; each ceil-mode pool halves it, rounding up.
        height, width = feature_space[1], feature_space[2]
        for _ in range(num_blocks):
            height, width = math.ceil(height / 2), math.ceil(width / 2)
        self.fc = nn.Linear(num_filters * height * width, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.fc(torch.flatten(x, 1))


class LeafCNN(SmallCNN):
    """SmallCNN under its earlier network_name, which the runs stored with it carry in
    their parameters."""

    network_name = "leaf_cnn"
