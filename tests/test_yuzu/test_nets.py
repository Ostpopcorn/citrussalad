import pytest
import torch

from yuzu.nets import (
    LinearModel,
    SingleLayer,
    MLP,
    LeNet,
    resnet18,
    resnet34,
    resnet50,
    resnet101,
    resnet152,
    UNet,
    SmallCNN,
    LeafCNN,
)


def test_linear_model_output_shape():
    model = LinearModel((784,))
    assert model(torch.randn(4, 784)).shape == (4,)


@pytest.mark.parametrize("num_classes", [2, 10])
def test_single_layer_output_shape(num_classes):
    model = SingleLayer((1, 28, 28), num_classes)
    assert model(torch.randn(4, 1, 28, 28)).shape == (4, num_classes)


@pytest.mark.parametrize("num_classes", [2, 10])
def test_mlp_output_shape(num_classes):
    model = MLP(784, 200, num_classes)
    assert model(torch.randn(4, 1, 28, 28)).shape == (4, num_classes)


@pytest.mark.parametrize("num_channels,num_classes", [(1, 10), (3, 10)])
def test_lenet_output_shape(num_channels, num_classes):
    model = LeNet((num_channels, 28, 28), num_classes)
    assert model(torch.randn(4, num_channels, 28, 28)).shape == (4, num_classes)


@pytest.mark.parametrize("num_channels,num_classes", [(1, 10), (3, 100)])
def test_resnet18_output_shape(num_channels, num_classes):
    model = resnet18(num_classes=num_classes, num_channels=num_channels)
    assert model(torch.randn(2, num_channels, 32, 32)).shape == (2, num_classes)


@pytest.mark.parametrize("num_channels,num_classes", [(1, 10), (3, 100)])
def test_resnet34_output_shape(num_channels, num_classes):
    model = resnet34(num_classes=num_classes, num_channels=num_channels)
    assert model(torch.randn(2, num_channels, 32, 32)).shape == (2, num_classes)


@pytest.mark.parametrize("num_channels,num_classes", [(1, 10), (3, 100)])
def test_resnet50_output_shape(num_channels, num_classes):
    model = resnet50(num_classes=num_classes, num_channels=num_channels)
    assert model(torch.randn(2, num_channels, 32, 32)).shape == (2, num_classes)


@pytest.mark.parametrize("num_channels,num_classes", [(1, 10), (3, 100)])
def test_resnet101_output_shape(num_channels, num_classes):
    model = resnet101(num_classes=num_classes, num_channels=num_channels)
    assert model(torch.randn(2, num_channels, 32, 32)).shape == (2, num_classes)


@pytest.mark.parametrize("num_channels,num_classes", [(1, 10), (3, 100)])
def test_resnet152_output_shape(num_channels, num_classes):
    model = resnet152(num_classes=num_classes, num_channels=num_channels)
    assert model(torch.randn(2, num_channels, 32, 32)).shape == (2, num_classes)


@pytest.mark.parametrize("in_channels,num_classes,h,w", [
    (1, 2,  128, 128),
    (3, 3,  256, 256),
    (3, 5,  64,  64),
    (3, 3,  240, 240),  # non-power-of-two
])
def test_unet_output_shape(in_channels, num_classes, h, w):
    model = UNet(in_channels=in_channels, num_classes=num_classes)
    assert model(torch.randn(2, in_channels, h, w)).shape == (2, num_classes, h, w)


@pytest.mark.parametrize("size", [84, 64])
def test_small_cnn_output_shape(size):
    model = SmallCNN((3, size, size), 2)
    assert model(torch.randn(4, 3, size, size)).shape == (4, 2)


def test_small_cnn_parameter_count():
    # LEAF's CelebA CNN: 4 conv blocks of 32 filters, 84x84 input → 6x6x32 into the head.
    model = SmallCNN((3, 84, 84), 2)
    assert model.fc.in_features == 32 * 6 * 6
    assert sum(p.numel() for p in model.parameters()) == 31_202


def test_leaf_cnn_is_small_cnn_under_its_earlier_name():
    from yuzu.export.fromtrochmodel import export_model_config
    torch.manual_seed(0)
    small = SmallCNN((3, 84, 84), 2)
    torch.manual_seed(0)
    leaf = LeafCNN((3, 84, 84), 2)
    assert export_model_config(small) == "small_cnn"
    assert export_model_config(leaf) == "leaf_cnn"
    assert all(torch.equal(a, b) for a, b in zip(small.state_dict().values(),
                                                 leaf.state_dict().values()))
