import pytest
import torch
from collections import OrderedDict
from yuzu._splitter import Splitter, TensorProxy


def test_tensor_proxy_basic_attributes():
    """Test that TensorProxy correctly stores tensor attributes."""
    tensor = torch.randn(3, 4, 5)
    proxy = TensorProxy(tensor)

    assert proxy.shape == tensor.shape
    assert proxy.dtype == tensor.dtype
    assert proxy.device == tensor.device
    assert proxy.ndim == 3
    assert proxy.size == tensor.numel()


def test_tensor_proxy_different_shapes():
    """Test TensorProxy with various tensor shapes."""
    test_cases = [
        torch.randn(10),           # 1D
        torch.randn(5, 5),          # 2D
        torch.randn(2, 3, 4),       # 3D
        torch.randn(2, 3, 4, 5),    # 4D
        torch.tensor(5.0),          # Scalar
    ]

    for tensor in test_cases:
        proxy = TensorProxy(tensor)
        assert proxy.shape == tensor.shape
        assert proxy.size == tensor.numel()
        assert proxy.ndim == len(tensor.shape)


def test_splitter_creates_proxy_dict():
    """Test that Splitter converts tensors to proxies."""
    reference_dict = OrderedDict({
        'layer1': torch.randn(3, 4),
        'layer2': torch.randn(5, 6),
    })

    splitter = Splitter(reference_dict)

    # Check that reference dict contains proxies
    assert isinstance(splitter._reference_dict['layer1'], TensorProxy)
    assert isinstance(splitter._reference_dict['layer2'], TensorProxy)

    # Check that proxies have correct attributes
    assert splitter._reference_dict['layer1'].shape == (3, 4)
    assert splitter._reference_dict['layer2'].shape == (5, 6)


def test_splitter_basic_split():
    """Test basic splitting functionality."""
    reference_dict = OrderedDict({
        'conv.weight': torch.randn(64, 3, 3, 3),
        'conv.bias': torch.randn(64),
        'fc.weight': torch.randn(10, 64),
        'fc.bias': torch.randn(10),
    })

    param_dict = OrderedDict({
        'conv.weight': torch.randn(64, 3, 3, 3),
        'conv.bias': torch.randn(64),
        'fc.weight': torch.randn(10, 64),
        'fc.bias': torch.randn(10),
    })

    splitter = Splitter(reference_dict)

    # Register group for conv layers
    splitter.register_group(lambda name, proxy: 'conv' in name, name='conv_layers')

    # Split the parameters
    groups = splitter.split(param_dict)

    # Check that groups are created correctly
    assert 'conv_layers' in groups
    assert 'remainder' in groups
    assert len(groups['conv_layers']) == 2  # conv.weight and conv.bias
    assert len(groups['remainder']) == 2    # fc.weight and fc.bias


def test_splitter_pattern_with_proxy_attributes():
    """Test that pattern functions can access proxy attributes."""
    reference_dict = OrderedDict({
        'layer1': torch.randn(100, 100),  # Large matrix
        'layer2': torch.randn(10),         # Small vector
        'layer3': torch.randn(50, 50),     # Medium matrix
    })

    param_dict = OrderedDict({
        'layer1': torch.randn(100, 100),
        'layer2': torch.randn(10),
        'layer3': torch.randn(50, 50),
    })

    splitter = Splitter(reference_dict)

    # Register group based on proxy size attribute
    splitter.register_group(lambda name, proxy: proxy.size > 1000, name='large_params')

    # Split the parameters
    groups = splitter.split(param_dict)

    # layer1 has 10000 elements, layer3 has 2500 elements
    assert 'layer1' in groups['large_params']
    assert 'layer3' in groups['large_params']
    assert 'layer2' in groups['remainder']


def test_splitter_combine():
    """Test that combine works correctly."""
    reference_dict = OrderedDict({
        'a': torch.randn(3, 3),
        'b': torch.randn(5),
        'c': torch.randn(2, 2),
    })

    param_dict = OrderedDict({
        'a': torch.randn(3, 3),
        'b': torch.randn(5),
        'c': torch.randn(2, 2),
    })

    splitter = Splitter(reference_dict)
    splitter.register_group(lambda name, proxy: proxy.ndim == 2, name='matrices')

    # Split and combine
    groups = splitter.split(param_dict)
    combined = splitter.combine(groups)

    # Check all keys are present
    assert set(combined.keys()) == set(param_dict.keys())

    # Check tensors are the same
    for key in combined:
        assert torch.equal(combined[key], param_dict[key])


def test_splitter_export_config():
    """Test export_config works with proxies."""
    reference_dict = OrderedDict({
        'conv1': torch.randn(64, 3, 3, 3),
        'fc1': torch.randn(128, 64),
        'bias': torch.randn(10),
    })

    splitter = Splitter(reference_dict)
    splitter.register_group(lambda name, proxy: proxy.ndim == 4, name='conv_layers')

    config = splitter.export_config()

    # Check config structure
    assert 'conv_layers' in config
    assert 'remainder' in config

    # Check that conv1 is in conv_layers with correct shape
    conv_layers = {name: shape for name, shape in config['conv_layers']}
    assert 'conv1' in conv_layers
    assert conv_layers['conv1'] == [64, 3, 3, 3]
