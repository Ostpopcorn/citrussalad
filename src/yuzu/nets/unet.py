import torch
from torch import nn


class _DoubleConv(nn.Module):
    """Two consecutive (Conv2d → BatchNorm2d → ReLU) blocks."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Standard U-Net encoder–decoder with skip connections.

    Output spatial size equals input spatial size.

    Args:
        in_channels: Number of input image channels (e.g. 3 for RGB).
        num_classes: Number of output segmentation classes.
        features: Channel counts at each encoder stage (default: [64, 128, 256, 512]).
    """

    network_name = "unet"

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        features: list[int] = [64, 128, 256, 512],
    ):
        super().__init__()

        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder path
        prev_channels = in_channels
        for f in features:
            self.encoders.append(_DoubleConv(prev_channels, f))
            prev_channels = f

        # Bottleneck
        self.bottleneck = _DoubleConv(features[-1], features[-1] * 2)

        # Decoder path
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for f in reversed(features):
            self.upconvs.append(
                nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
            )
            self.decoders.append(_DoubleConv(f * 2, f))

        # Output head
        self.head = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        # Encoder
        for encoder in self.encoders:
            x = encoder(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        # Decoder
        skip_connections = skip_connections[::-1]
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, skip_connections):
            x = upconv(x)
            # Handle odd input sizes: pad if spatial dims differ
            if x.shape != skip.shape:
                x = nn.functional.pad(
                    x,
                    [0, skip.shape[3] - x.shape[3], 0, skip.shape[2] - x.shape[2]],
                )
            x = torch.cat([skip, x], dim=1)
            x = decoder(x)

        return self.head(x)
