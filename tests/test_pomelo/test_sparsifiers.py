import pytest
import torch
import numpy as np
import math
from typing import Literal
from pomelo import (
    UniformSparsifier,
    TopKSparsifier,
    StochasticSparsifier,
    PercentageTopKSparsifier,
    PercentageUniformSparsifier,
    PercentageStochasticSparsifier,
)

# Test data for deterministic TopK tests
topk_testdata = [
    (3,
     torch.tensor([5.0, 1.0, 2.0, 3.0, 4.0]),
     torch.tensor([5.0, 3.0, 4.0]),
     torch.tensor([5.0, 0.0, 0.0, 3.0, 4.0]),
     ),
    (1,
     torch.tensor([5.0, 1.0, 2.0, 3.0, 4.0]),
     torch.tensor([5.0]),
     torch.tensor([5.0, 0.0, 0.0, 0.0, 0.0]),
     ),
    (1,
     torch.tensor([[5.0, 0.0, 1.0], [2.0, 3.0, 4.0]]),
     torch.tensor([5.0]),
     torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
     ),
    (3,
     torch.tensor([[5.0, 0.0, 1.0], [2.0, 3.0, 4.0]]),
     torch.tensor([5.0, 3.0, 4.0]),
     torch.tensor([[5.0, 0.0, 0.0], [0.0, 3.0, 4.0]]),
     ),
    (0,
     torch.tensor([[5.0, 0.0, 1.0], [2.0, 3.0, 4.0]]),
     torch.tensor([]),
     torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
     ),
]

stochastic_uniform_testdata = [
    (3, torch.tensor([5.0, 1.0, 2.0, 3.0, 4.0])),
    (1, torch.tensor([5.0, 1.0, 2.0, 3.0, 4.0])),
    (2, torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])),
]

@pytest.mark.parametrize("l, data, true_compressed, true_decompressed", topk_testdata)
def test_topk_sparsifier_basic(l: int, data: torch.Tensor, true_compressed: torch.Tensor, true_decompressed: torch.Tensor):
    """Test basic TopK sparsifier functionality."""
    c = TopKSparsifier(l)
    
    # Test compression
    compressed = c.compress(data)
    assert compressed.numel() == l
    if l > 0:
        assert torch.count_nonzero(compressed) == l
        assert torch.allclose(compressed, true_compressed)
    
    # Test decompression
    decompressed = c.decompress(compressed)
    assert decompressed.shape == data.shape
    assert torch.count_nonzero(decompressed) == l
    assert torch.allclose(decompressed, true_decompressed)
    
    # Test compress_decompress
    cd_result = c.compress_decompress(data)
    assert torch.allclose(cd_result, true_decompressed)

@pytest.mark.parametrize("l, data, true_compressed, true_decompressed", topk_testdata)
def test_topk_sparsifier_with_shuffle(l: int, data: torch.Tensor, true_compressed: torch.Tensor, true_decompressed: torch.Tensor):
    """Test TopK sparsifier with shuffling enabled."""
    c = TopKSparsifier(l, shuffle_compressed=True)
    
    compressed = c.compress(data)
    assert compressed.numel() == l
    if l > 0:
        assert torch.count_nonzero(compressed) == l
        # With shuffle, compressed values might be permuted, so check sorted values
        assert torch.allclose(torch.sort(compressed)[0], torch.sort(true_compressed)[0])
    
    decompressed = c.decompress(compressed)
    assert decompressed.shape == data.shape
    assert torch.count_nonzero(decompressed) == l
    assert torch.allclose(decompressed, true_decompressed)

@pytest.mark.parametrize("storage_mode", ['auto', 'indices', 'mask'])
@pytest.mark.parametrize("l, data, true_compressed, true_decompressed", topk_testdata) 
def test_storage_modes(storage_mode: Literal['auto', 'indices', 'mask'], l: int, data: torch.Tensor, 
                      true_compressed: torch.Tensor, true_decompressed: torch.Tensor):
    """Test different storage modes produce identical results."""
    c = TopKSparsifier(l, storage_mode=storage_mode)
    
    compressed = c.compress(data)
    decompressed = c.decompress(compressed)
    
    if l > 0:
        # The torch top-k do not preserve order so we add it as a special case
        if storage_mode == "indices":
            assert torch.allclose(compressed.sort().values, true_compressed.sort().values)
        else:
            assert torch.allclose(compressed, true_compressed)

    assert torch.allclose(decompressed, true_decompressed)
    
    # Verify storage mode selection for auto mode
    if storage_mode == 'auto':
        expected_mode = 'indices' if l * 8 <= data.numel() else 'mask'
        assert c.active_storage_mode == expected_mode

@pytest.mark.parametrize("l, data", stochastic_uniform_testdata)
def test_uniform_sparsifier_distribution(l: int, data: torch.Tensor):
    """Test that UniformSparsifier samples uniformly over many runs."""
    selection_counts = torch.zeros_like(data, dtype=torch.float32)
    mc_runs = 1000
    
    for _ in range(mc_runs):
        c = UniformSparsifier(l)
        result = c.compress_decompress(data)
        selection_counts += (result != 0).float()
    
    # Each element should be selected approximately l/data.numel() fraction of the time
    expected_fraction = l / data.numel()
    actual_fractions = selection_counts / mc_runs
    
    # Allow for some statistical variation
    assert torch.allclose(actual_fractions, torch.full_like(actual_fractions, expected_fraction), atol=0.05)

@pytest.mark.parametrize("l, data", stochastic_uniform_testdata)
def test_stochastic_sparsifier_distribution(l: int, data: torch.Tensor):
    """Test that StochasticSparsifier samples according to magnitude."""
    selection_counts = torch.zeros_like(data, dtype=torch.float32)
    mc_runs = 1000
    
    for _ in range(mc_runs):
        c = StochasticSparsifier(l)
        result = c.compress_decompress(data)
        selection_counts += (result != 0).float()
    
    # Elements should be selected proportional to their absolute value
    abs_data = torch.abs(data)
    expected_probs = l * abs_data / torch.sum(abs_data)
    actual_fractions = selection_counts / mc_runs
    
    # Allow for statistical variation
    assert torch.allclose(actual_fractions, expected_probs, atol=0.1)

def test_reference_shape_validation():
    """Test that providing reference tensor enforces shape consistency."""
    reference = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    c = TopKSparsifier(2, reference=reference)
    
    # Should work with same shape
    data_same_shape = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    compressed = c.compress(data_same_shape)
    assert compressed.numel() == 2
    
    # Should raise error with different shape
    data_wrong_shape = torch.tensor([1.0, 2.0, 3.0])
    with pytest.raises(RuntimeError):
        c.compress(data_wrong_shape)

def test_device_movement():
    """Test device movement functionality."""
    c = TopKSparsifier(2)
    data = torch.tensor([1.0, 2.0, 3.0, 4.0])
    
    # Initial device should be CPU
    assert c.device == torch.device('cpu')
    
    # Compress on CPU to create internal tensors
    compressed = c.compress(data)
    
    # Test moving to different device representations
    if torch.cuda.is_available():
        # Test string device
        c_cuda = c.to('cuda')
        assert c_cuda.device.type == 'cuda'
        assert c_cuda is c  # Should return self
        
        # Test torch.device
        c_cuda0 = c.to(torch.device('cuda:0'))
        assert c_cuda0.device == torch.device('cuda:0')
        
        # Test that internal tensors moved
        if c.has_sparsity_pattern():
            if c.active_storage_mode == 'indices':
                assert c.indices.device.type == 'cuda'
            else:
                assert c.mask.device.type == 'cuda'

def test_edge_cases():
    """Test edge cases and error conditions."""
    # Test l=0
    c_zero = TopKSparsifier(0)
    data = torch.tensor([1.0, 2.0, 3.0])
    compressed = c_zero.compress(data)
    assert compressed.numel() == 0
    decompressed = c_zero.decompress(compressed)
    assert torch.allclose(decompressed, torch.zeros_like(data))
    
    # Test l > data.numel()
    c_large = TopKSparsifier(10)
    small_data = torch.tensor([1.0, 2.0])
    with pytest.warns(UserWarning):  # Should warn about sparsity level > data size
        compressed = c_large.compress(small_data)
    
    # Test negative l
    with pytest.raises(ValueError):
        TopKSparsifier(-1)

def test_export_config():
    """Test configuration export functionality."""
    c = TopKSparsifier(5, storage_mode='indices')
    c.include_storage_mode_in_export_config = True
    config = c.export_config()
    
    assert config['l'] == 5
    assert config['storage mode'] == 'indices'
    assert config['method'] == 'topk sparsifier'
    assert 'active storage mode' in config

    c = TopKSparsifier(5, storage_mode='indices')
    # c.include_storage_mode_in_export_config = False
    config = c.export_config()

    assert 'active storage mode' not in config

def test_compress_without_decompress_error():
    """Test that decompress fails without compress being called first."""
    c = TopKSparsifier(2)
    fake_compressed = torch.tensor([1.0, 2.0])
    
    with pytest.raises(RuntimeError, match="Cannot decompress without knowing original tensor shape"):
        c.decompress(fake_compressed)

def test_all_sparsifier_types():
    """Test that all sparsifier types work with the same interface."""
    data = torch.randn(1000)
    l = 100

    sparsifiers = [
        UniformSparsifier(l),
        TopKSparsifier(l)
    ]

    for sparsifier in sparsifiers:
        # Basic functionality
        compressed = sparsifier.compress(data)
        
        assert compressed.numel() == l

        decompressed = sparsifier.decompress(compressed)
        assert decompressed.shape == data.shape

        # Properties work
        assert sparsifier.has_sparsity_pattern()
        assert sparsifier.active_storage_mode in ['indices', 'mask']

        # Export config works
        config = sparsifier.export_config()
        assert 'l' in config
        assert 'method' in config


def test_stochastic_sparsifier_average_size():
    """Test that StochasticSparsifier produces on average l selected elements."""
    data = torch.randn(1000)
    l = 100
    mc_runs = 500

    sparsifier = StochasticSparsifier(l)
    avg_numel = sum(sparsifier.compress(data).numel() for _ in range(mc_runs)) / mc_runs
    assert abs(avg_numel - l) < l * 0.05  # within 5% of l


@pytest.mark.parametrize("device", ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_cross_device_operations(device: str):
    """Test that operations work correctly across devices."""
    c = TopKSparsifier(2)
    data = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    
    # Move compressor to same device
    c = c.to(device)
    
    compressed = c.compress(data)
    assert compressed.device.type == device
    
    decompressed = c.decompress(compressed)
    assert decompressed.device.type == device
    assert decompressed.shape == data.shape

def test_dtype_preservation():
    """Test that data types are preserved through compression/decompression."""
    dtypes_to_test = [torch.float32, torch.float64, torch.int32, torch.int64]
    
    for dtype in dtypes_to_test:
        if dtype.is_floating_point:
            data = torch.tensor([1.5, 2.5, 3.5, 4.5], dtype=dtype)
        else:
            data = torch.tensor([1, 2, 3, 4], dtype=dtype)
        
        c = TopKSparsifier(2)
        compressed = c.compress(data)
        decompressed = c.decompress(compressed)

        assert compressed.dtype == dtype
        assert decompressed.dtype == dtype


# Tests for percentage-based sparsifiers
def test_percentage_topk_computes_l_correctly():
    """Test that PercentageTopKSparsifier computes l from reference correctly."""
    reference = torch.randn(100)  # 100 elements

    # Test with ceil rounding (default)
    sparsifier = PercentageTopKSparsifier(
        percentage=0.1,
        reference=reference,
        rounding_strategy="ceil"
    )
    assert sparsifier.l == 10  # ceil(10.0) = 10

    # Test with ceil rounding on non-round number
    reference = torch.randn(95)  # 95 elements
    sparsifier = PercentageTopKSparsifier(
        percentage=0.1,
        reference=reference,
        rounding_strategy="ceil"
    )
    assert sparsifier.l == 10  # ceil(9.5) = 10

    # Test with floor rounding on same data
    sparsifier = PercentageTopKSparsifier(
        percentage=0.1,
        reference=reference,
        rounding_strategy="floor"
    )
    assert sparsifier.l == 9  # floor(9.5) = 9


def test_percentage_topk_requires_reference():
    """Test that PercentageTopKSparsifier requires a reference to compute l."""
    # Can create without reference, but accessing l will fail
    sparsifier = PercentageTopKSparsifier(percentage=0.1)

    # Accessing l should raise an error
    with pytest.raises(ValueError, match="requires a reference"):
        _ = sparsifier.l


def test_percentage_topk_percentage_setter():
    """Test that changing percentage recomputes l."""
    reference = torch.randn(100)
    sparsifier = PercentageTopKSparsifier(
        percentage=0.1,
        reference=reference,
        rounding_strategy="ceil"
    )
    assert sparsifier.l == 10  # 10% of 100

    # Change percentage
    sparsifier.percentage = 0.2
    assert sparsifier.l == 20  # 20% of 100


def test_percentage_topk_compression():
    """Test that PercentageTopKSparsifier compress/decompress works correctly."""
    reference = torch.randn(100)
    sparsifier = PercentageTopKSparsifier(
        percentage=0.1,
        reference=reference
    )

    data = torch.randn(100)
    compressed = sparsifier.compress(data)
    assert compressed.numel() == 10  # 10% of 100

    decompressed = sparsifier.decompress(compressed)
    assert decompressed.shape == data.shape

    # Verify top-k property: selected elements should be largest magnitude
    selected_mask = (decompressed != 0)
    selected_values = torch.abs(data[selected_mask])
    unselected_values = torch.abs(data[~selected_mask])

    if len(unselected_values) > 0 and len(selected_values) > 0:
        assert torch.min(selected_values) >= torch.max(unselected_values) or \
               torch.isclose(torch.min(selected_values), torch.max(unselected_values), atol=1e-6)


def test_percentage_topk_with_2d_data():
    """Test that PercentageTopKSparsifier works with 2D data."""
    reference = torch.randn(10, 10)  # 100 elements
    sparsifier = PercentageTopKSparsifier(
        percentage=0.2,
        reference=reference
    )

    data = torch.randn(10, 10)
    compressed = sparsifier.compress(data)
    assert compressed.numel() == 20  # 20% of 100

    decompressed = sparsifier.decompress(compressed)
    assert decompressed.shape == data.shape


def test_percentage_uniform_basic():
    """Test basic functionality of PercentageUniformSparsifier."""
    reference = torch.randn(100)
    sparsifier = PercentageUniformSparsifier(
        percentage=0.1,
        reference=reference
    )

    data = torch.randn(100)
    compressed = sparsifier.compress(data)
    assert compressed.numel() == 10  # 10% of 100

    decompressed = sparsifier.decompress(compressed)
    assert decompressed.shape == data.shape

    # Verify exactly 10 non-zero elements
    assert torch.sum(decompressed != 0) == 10


def test_percentage_stochastic_basic():
    """Test basic functionality of PercentageStochasticSparsifier."""
    reference = torch.randn(100)
    sparsifier = PercentageStochasticSparsifier(
        percentage=0.1,
        reference=reference
    )

    data = torch.randn(100)
    avg_numel = sum(sparsifier.compress(data).numel() for _ in range(200)) / 200
    assert abs(avg_numel - 10) < 2  # on average ~10% of 100

    compressed = sparsifier.compress(data)
    decompressed = sparsifier.decompress(compressed)
    assert decompressed.shape == data.shape


def test_percentage_validates_percentage_range():
    """Test that percentage must be between 0 and 1."""
    reference = torch.randn(100)

    # Test invalid percentages
    with pytest.raises(ValueError, match="between 0 and 1"):
        PercentageTopKSparsifier(percentage=0, reference=reference)

    with pytest.raises(ValueError, match="between 0 and 1"):
        PercentageTopKSparsifier(percentage=1.5, reference=reference)

    with pytest.raises(ValueError, match="between 0 and 1"):
        PercentageTopKSparsifier(percentage=-0.1, reference=reference)

    # Test valid edge case
    sparsifier = PercentageTopKSparsifier(percentage=1.0, reference=reference)
    assert sparsifier.l == 100


def test_percentage_validates_rounding_strategy():
    """Test that rounding_strategy must be 'ceil' or 'floor'."""
    reference = torch.randn(100)

    with pytest.raises(ValueError, match="must be 'ceil' or 'floor'"):
        PercentageTopKSparsifier(percentage=0.1, reference=reference, rounding_strategy="round")


def test_percentage_reference_setter():
    """Test that reference setter works correctly."""
    reference1 = torch.randn(100)
    sparsifier = PercentageTopKSparsifier(percentage=0.1, reference=reference1)
    assert sparsifier.l == 10

    # Change reference
    reference2 = torch.randn(200)
    sparsifier.reference = reference2
    assert sparsifier.l == 20  # 10% of 200


def test_percentage_auto_bind_reference():
    """Test that reference auto-binds on first compress."""
    sparsifier = PercentageTopKSparsifier(percentage=0.1)

    # No reference set yet
    with pytest.raises(ValueError, match="requires a reference"):
        _ = sparsifier.l

    # Compress should auto-bind reference
    data = torch.randn(100)
    compressed = sparsifier.compress(data)

    # Now l should work
    assert sparsifier.l == 10
    assert compressed.numel() == 10


@pytest.mark.parametrize("storage_mode", ['auto', 'indices', 'mask'])
@pytest.mark.parametrize("percentage", [0.1, 0.5, 0.9])
def test_percentage_topk_with_storage_modes(storage_mode: Literal['auto', 'indices', 'mask'], percentage: float):
    """Verify PercentageTopKSparsifier works with all storage modes."""
    reference = torch.randn(1000)
    sparsifier = PercentageTopKSparsifier(
        percentage=percentage,
        reference=reference,
        storage_mode=storage_mode
    )

    data = torch.randn(1000)
    compressed = sparsifier.compress(data)
    decompressed = sparsifier.decompress(compressed)

    expected_l = math.ceil(1000 * percentage)
    assert compressed.numel() == expected_l
    assert decompressed.shape == data.shape

    # Verify auto mode selects correctly
    if storage_mode == 'auto':
        indices_cost = expected_l * 8 * data.ndim
        mask_cost = data.numel()
        expected_active = 'indices' if indices_cost <= mask_cost else 'mask'
        assert sparsifier.active_storage_mode == expected_active


@pytest.mark.parametrize("storage_mode", ['auto', 'indices', 'mask'])
def test_percentage_uniform_with_storage_modes(storage_mode: Literal['auto', 'indices', 'mask']):
    """Verify PercentageUniformSparsifier works with all storage modes."""
    reference = torch.randn(1000)
    sparsifier = PercentageUniformSparsifier(
        percentage=0.1,
        reference=reference,
        storage_mode=storage_mode
    )

    data = torch.randn(1000)
    compressed = sparsifier.compress(data)
    decompressed = sparsifier.decompress(compressed)

    assert compressed.numel() == 100
    assert decompressed.shape == data.shape


@pytest.mark.parametrize("storage_mode", ['auto', 'indices', 'mask'])
def test_percentage_stochastic_with_storage_modes(storage_mode: Literal['auto', 'indices', 'mask']):
    """Verify PercentageStochasticSparsifier works with all storage modes."""
    reference = torch.randn(1000)
    sparsifier = PercentageStochasticSparsifier(
        percentage=0.1,
        reference=reference,
        storage_mode=storage_mode
    )

    data = torch.randn(1000)
    avg_numel = sum(sparsifier.compress(data).numel() for _ in range(200)) / 200
    assert abs(avg_numel - 100) < 10  # on average ~10% of 1000

    compressed = sparsifier.compress(data)
    decompressed = sparsifier.decompress(compressed)
    assert decompressed.shape == data.shape


def test_percentage_export_config():
    """Test that percentage sparsifiers export config correctly."""
    reference = torch.randn(100)
    sparsifier = PercentageTopKSparsifier(
        percentage=0.15,
        reference=reference,
        rounding_strategy='floor',
        storage_mode='indices'
    )

    config = sparsifier.export_config()
    assert config['percentage'] == 0.15
    assert config['rounding strategy'] == 'floor'
    assert config['method'] == 'percentage topk sparsifier'


@pytest.mark.parametrize("make_sparsifier", [
    lambda: TopKSparsifier(10),
    lambda: UniformSparsifier(10),
    lambda: StochasticSparsifier(10),
    lambda: PercentageTopKSparsifier(0.5, min_elements=10),
])
@pytest.mark.parametrize("method", ["compress", "compress_decompress"])
def test_too_large_sparsity_level_warns_at_the_caller(make_sparsifier, method):
    sparsifier = make_sparsifier()
    with pytest.warns(UserWarning, match="greater than the length of the data") as record:
        getattr(sparsifier, method)(torch.tensor([1.0, 2.0]))
    assert record[0].filename == __file__
