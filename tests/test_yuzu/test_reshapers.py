import numpy as np
import pytest
from yuzu.advanced_reshapers import reshape_map_numpy, reshape_inverse_map_numpy

def test_basic_1d():
    arr = np.array([1, 2, 3, 4])
    spec = (0,)
    result = reshape_map_numpy(arr, spec)
    np.testing.assert_array_equal(result, arr)
    assert result.shape == (4,)

def test_basic_2d():
    arr = np.array([[1, 2, 3], [4, 5, 6]])
    spec = (1, 0)  # Mixed order
    result = reshape_map_numpy(arr, spec)
    assert result.shape == (3, 2) 

def test_collapse_2d():
    arr = np.array([[1, 2], [3, 4]])
    spec = (0, 0)  # Collapse both dimensions
    result = reshape_map_numpy(arr, spec)
    assert result.shape == (4,)

def test_3d_to_2d():
    arr = np.arange(24).reshape(2, 3, 4)
    spec = (1, 1, 0)  # Mixed order
    result = reshape_map_numpy(arr, spec)
    assert result.shape == (4, 6)  

def test_4d_complex():
    arr = np.random.rand(2, 3, 4, 5)
    spec = (1, 0, 2, 2)  # Collapse last two dims
    result = reshape_map_numpy(arr, spec)
    assert result.shape == (3, 2, 20)  

def test_large_tensor():
    arr = np.random.rand(3, 4, 5, 6, 7, 8)
    spec = (2, 0, 3, 1, 1, 2)  # Mixed mapping
    result = reshape_map_numpy(arr, spec)
    assert result.shape == (4, 42, 24, 5)  

def test_empty_array():
    arr = np.array([])
    spec = ()
    with pytest.raises(Exception):
        reshape_map_numpy(arr, spec)

@pytest.mark.parametrize("shape,spec,expected_shape", [
    ((3, 4, 5), (1, 2, 0), (5, 3, 4)),
    ((2, 3, 4, 5), (3, 0, 1, 2), (3, 4, 5, 2)),
    ((6, 7, 8, 9), (1, 0, 3, 2), (7, 6, 9, 8)),
])
def test_parametrized(shape, spec, expected_shape):
    arr = np.random.rand(*shape)
    result = reshape_map_numpy(arr, spec)
    assert result.shape == expected_shape

def test_reshape_simple():
    arr = np.zeros((3,2,5), order="F")
    slice_1 = np.arange(15).reshape(3,5)
    slice_2 = np.arange(15,30).reshape(3,5)
    arr[:,0,:] = slice_1
    arr[:,1,:] = slice_2

    reshaped = reshape_map_numpy(arr,(1,0,1))
    assert np.all(reshaped[0,:] == slice_1.reshape(-1))
    assert np.all(reshaped[1,:] == slice_2.reshape(-1))

## TORCH VERSIONS

import torch
from yuzu.advanced_reshapers import reshape_map_torch, reshape_inverse_map_torch

def test_torch_basic_1d():
    arr = torch.tensor([1, 2, 3, 4])
    spec = (0,)
    result = reshape_map_torch(arr, spec)
    torch.testing.assert_close(result, arr)
    assert result.shape == (4,)

def test_torch_basic_2d():
    arr = torch.tensor([[1, 2, 3], [4, 5, 6]])
    spec = (1, 0)  # Mixed order
    result = reshape_map_torch(arr, spec)
    assert result.shape == (3, 2)  # Shape should be preserved

def test_torch_collapse_2d():
    arr = torch.tensor([[1, 2], [3, 4]])
    spec = (0, 0)  # Collapse both dimensions
    result = reshape_map_torch(arr, spec)
    assert result.shape == (4,)

def test_torch_3d_to_2d():
    arr = torch.arange(24).reshape(2, 3, 4)
    spec = (1, 1, 0)  # Mixed order
    result = reshape_map_torch(arr, spec)
    assert result.shape == (4, 6)  # 2 * 3 collapsed

def test_torch_4d_complex():
    # Use manual seed for reproducibility
    torch.manual_seed(42)
    arr = torch.rand(2, 3, 4, 5)
    spec = (1, 0, 2, 2)  # Collapse last two dims
    result = reshape_map_torch(arr, spec)
    assert result.shape == (3, 2, 20)  # 4 * 5 collapsed

def test_torch_large_tensor():
    torch.manual_seed(42)
    arr = torch.rand(3, 4, 5, 6, 7, 8)
    spec = (2, 0, 3, 1, 1, 2)  # Mixed mapping
    result = reshape_map_torch(arr, spec)
    assert result.shape == (4, 42, 24, 5)  # Last two collapsed

def test_torch_empty_array():
    arr = torch.tensor([])
    spec = ()
    with pytest.raises(Exception):
        reshape_map_torch(arr, spec)

@pytest.mark.parametrize("shape,spec,expected_shape", [
    ((3, 4, 5), (1, 2, 0), (5, 3, 4)),
    ((2, 3, 4, 5), (3, 0, 1, 2), (3, 4, 5, 2)),
    ((6, 7, 8, 9), (1, 0, 3, 2), (7, 6, 9, 8)),
])
def test_torch_parametrized(shape, spec, expected_shape):
    torch.manual_seed(42)
    arr = torch.rand(*shape)
    result = reshape_map_torch(arr, spec)
    assert result.shape == expected_shape

def test_torch_reshape_simple():
    # Create a tensor in column-major order (equivalent to numpy's order="F")
    arr = torch.zeros(3, 2, 5)
    slice_1 = torch.arange(15).reshape(3, 5)
    slice_2 = torch.arange(15, 30).reshape(3, 5)
    arr[:, 0, :] = slice_1
    arr[:, 1, :] = slice_2

    reshaped = reshape_map_torch(arr, (1, 0, 1))
    assert torch.all(reshaped[0, :] == slice_1.reshape(-1))
    assert torch.all(reshaped[1, :] == slice_2.reshape(-1))

