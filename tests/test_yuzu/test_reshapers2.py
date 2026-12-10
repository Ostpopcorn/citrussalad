import pytest
import numpy as np
import torch
from copy import deepcopy

# Import the functions to test
from yuzu.advanced_reshapers import (
    reshape_map_numpy, reshape_inverse_map_numpy,
    reshape_map_torch, reshape_inverse_map_torch,
    spec_check, find_permutation
)

# Helper function to check if two numpy arrays are equal
def np_equal(arr1, arr2):
    return np.array_equal(arr1, arr2)

# Helper function to check if two torch tensors are equal
def torch_equal(t1, t2):
    return torch.equal(t1, t2)

class TestHelperFunctions:
    def test_spec_check_valid(self):
        # Test valid specs
        assert spec_check((0,))
        assert spec_check((0, 1, 0))
        assert spec_check((0, 1, 2))
        assert spec_check(())  # Empty spec should be valid

    def test_spec_check_invalid(self):
        # Test invalid specs
        with pytest.raises(ValueError):
            spec_check((1, 2))  # Missing 0
        
        with pytest.raises(ValueError):
            spec_check((0, 2))  # Missing 1
        
        with pytest.raises(ValueError):
            spec_check("not a tuple")
        
        with pytest.raises(ValueError):
            spec_check((0, "1"))  # Contains non-integer

    def test_find_permutation(self):
        # Simple test
        assert find_permutation([1, 2, 3], [3, 1, 2]) == [1, 2, 0]
        
        # Test with repeated values
        assert find_permutation([1, 2, 1], [2, 1, 1]) == [1, 0, 2]
        
        # Test with empty lists
        assert find_permutation([], []) == []


class TestNumpyReshapeMap:
    def test_basic_reshape(self):
        # Create a 2x3x4 array
        arr = np.arange(24).reshape(2, 3, 4)
        
        # Spec (0, 0, 1) means merge first two dimensions
        result = reshape_map_numpy(arr, (0, 0, 1))
        
        # Expected: first two dimensions merged (2*3=6), last dimension preserved (4)
        expected = arr.reshape(6, 4)
        assert np_equal(result, expected)
    
    def test_complex_reshape(self):
        # Create a 2x3x4x5 array
        arr = np.arange(120).reshape(2, 3, 4, 5)
        
        # Spec (0, 1, 0, 2) means merge dimensions 0 and 2
        result = reshape_map_numpy(arr, (0, 1, 0, 2))
        
        # Expected result shape: (2*4, 3, 5) = (8, 3, 5)
        # First transpose to (2, 3, 4, 5) -> (0, 2, 1, 3) -> (2, 4, 3, 5)
        # Then reshape to (8, 3, 5)
        expected = np.transpose(arr, (0, 2, 1, 3)).reshape(8, 3, 5)
        assert np_equal(result, expected)
    
    def test_scalar_input(self):
        # Test with scalar input
        arr = np.array(5)
        result = reshape_map_numpy(arr, (), min_output_dim=2)
        assert result.shape == (1, 1)
        assert result[0, 0] == 5
    
    def test_min_output_dim(self):
        # Create a 2x3 array
        arr = np.arange(6).reshape(2, 3)
        
        # Reshape and ensure min_output_dim=4
        result = reshape_map_numpy(arr, (0, 1), min_output_dim=4)
        
        # Expected shape: (2, 3, 1, 1)
        assert result.shape == (2, 3, 1, 1)
    
    def test_all_same_spec(self):
        # When all dimensions have the same spec value
        arr = np.arange(24).reshape(2, 3, 4)
        result = reshape_map_numpy(arr, (0, 0, 0))
        
        # Should collapse to a single dimension
        assert result.shape == (24,)


class TestNumpyReshapeInverseMap:
    def test_basic_inverse_reshape(self):
        # Original array
        original = np.arange(24).reshape(2, 3, 4)
        
        # Forward reshape
        reshaped = reshape_map_numpy(original, (0, 0, 1))
        
        # Inverse reshape
        result = reshape_inverse_map_numpy(reshaped, (0, 0, 1), original)
        
        # Should match original
        assert np_equal(result, original)
    
    def test_complex_inverse_reshape(self):
        # Original array
        original = np.arange(120).reshape(2, 3, 4, 5)
        
        # Forward reshape with complex spec
        spec = (0, 1, 0, 2)
        reshaped = reshape_map_numpy(original, spec)
        
        # Inverse reshape
        result = reshape_inverse_map_numpy(reshaped, spec, original)
        
        # Should match original
        assert np_equal(result, original)
    
    def test_scalar_inverse(self):
        # Original scalar
        original = np.array(5)
        
        # Forward reshape with min_output_dim=2
        reshaped = reshape_map_numpy(original, (), min_output_dim=2)
        
        # Inverse reshape
        result = reshape_inverse_map_numpy(reshaped, (), original, min_output_dim=2)
        
        # Should match original scalar
        assert np_equal(result, original)
    
    def test_min_output_dim_inverse(self):
        # Original array
        original = np.arange(6).reshape(2, 3)
        
        # Forward reshape with min_output_dim=4
        spec = (0, 1)
        reshaped = reshape_map_numpy(original, spec, min_output_dim=4)
        
        # Inverse reshape
        result = reshape_inverse_map_numpy(reshaped, spec, original, min_output_dim=4)
        
        # Should match original
        assert np_equal(result, original)


class TestTorchReshapeMap:
    def test_basic_reshape(self):
        # Create a 2x3x4 tensor
        arr = torch.arange(24).reshape(2, 3, 4)
        
        # Spec (0, 0, 1) means merge first two dimensions
        result = reshape_map_torch(arr, (0, 0, 1))
        
        # Expected: first two dimensions merged (2*3=6), last dimension preserved (4)
        expected = arr.reshape(6, 4)
        assert torch_equal(result, expected)
    
    def test_complex_reshape(self):
        # Create a 2x3x4x5 tensor
        arr = torch.arange(120).reshape(2, 3, 4, 5)
        
        # Spec (0, 1, 0, 2) means merge dimensions 0 and 2
        result = reshape_map_torch(arr, (0, 1, 0, 2))
        
        # Expected result shape: (2*4, 3, 5) = (8, 3, 5)
        expected = arr.permute(0, 2, 1, 3).reshape(8, 3, 5)
        assert torch_equal(result, expected)
    
    def test_scalar_input(self):
        # Test with scalar input
        arr = torch.tensor(5)
        result = reshape_map_torch(arr, (), min_output_dim=2)
        assert result.shape == (1, 1)
        assert result[0, 0] == 5
    
    def test_min_output_dim(self):
        # Create a 2x3 tensor
        arr = torch.arange(6).reshape(2, 3)
        
        # Reshape and ensure min_output_dim=4
        result = reshape_map_torch(arr, (0, 1), min_output_dim=4)
        
        # Expected shape: (2, 3, 1, 1)
        assert result.shape == (2, 3, 1, 1)
    
    def test_all_same_spec(self):
        # When all dimensions have the same spec value
        arr = torch.arange(24).reshape(2, 3, 4)
        result = reshape_map_torch(arr, (0, 0, 0))
        
        # Should collapse to a single dimension
        assert result.shape == (24,)


class TestTorchReshapeInverseMap:
    def test_basic_inverse_reshape(self):
        # Original tensor
        original = torch.arange(24).reshape(2, 3, 4)
        
        # Forward reshape
        reshaped = reshape_map_torch(original, (0, 0, 1))
        
        # Inverse reshape
        result = reshape_inverse_map_torch(reshaped, (0, 0, 1), original)
        
        # Should match original
        assert torch_equal(result, original)
    
    def test_complex_inverse_reshape(self):
        # Original tensor
        original = torch.arange(120).reshape(2, 3, 4, 5)
        
        # Forward reshape with complex spec
        spec = (0, 1, 0, 2)
        reshaped = reshape_map_torch(original, spec)
        
        # Inverse reshape
        result = reshape_inverse_map_torch(reshaped, spec, original)
        
        # Should match original
        assert torch_equal(result, original)
    
    def test_scalar_inverse(self):
        # Original scalar
        original = torch.tensor(5)
        
        # Forward reshape with min_output_dim=2
        reshaped = reshape_map_torch(original, (), min_output_dim=2)
        
        # Inverse reshape
        result = reshape_inverse_map_torch(reshaped, (), original, min_output_dim=2)
        
        # Should match original scalar
        assert torch_equal(result, original)
    
    def test_min_output_dim_inverse(self):
        # Original tensor
        original = torch.arange(6).reshape(2, 3)
        
        # Forward reshape with min_output_dim=4
        spec = (0, 1)
        reshaped = reshape_map_torch(original, spec, min_output_dim=4)
        
        # Inverse reshape
        result = reshape_inverse_map_torch(reshaped, spec, original, min_output_dim=4)
        
        # Should match original
        assert torch_equal(result, original)


class TestCornerCases:
    def test_empty_spec(self):
        # Test empty spec with numpy
        np_arr = np.array(7)
        np_result = reshape_map_numpy(np_arr, ())
        assert np_result.shape == ()
        assert np_result.item() == 7
        
        # Test empty spec with torch
        torch_arr = torch.tensor(7)
        torch_result = reshape_map_torch(torch_arr, ())
        assert torch_result.shape == ()
        assert torch_result.item() == 7
    
    def test_large_min_output_dim(self):
        # Test with numpy
        np_arr = np.array(7)
        np_result = reshape_map_numpy(np_arr, (), min_output_dim=5)
        assert np_result.shape == (1, 1, 1, 1, 1)
        
        # Test with torch
        torch_arr = torch.tensor(7)
        torch_result = reshape_map_torch(torch_arr, (), min_output_dim=5)
        assert torch_result.shape == (1, 1, 1, 1, 1)
    
    def test_single_element_dimension(self):
        # Test with numpy
        np_arr = np.ones((1, 3, 1))
        np_result = reshape_map_numpy(np_arr, (0, 1, 2))
        assert np_result.shape == (1, 3, 1)
        
        # Test with torch
        torch_arr = torch.ones((1, 3, 1))
        torch_result = reshape_map_torch(torch_arr, (0, 1, 2))
        assert torch_result.shape == (1, 3, 1)


class TestRoundTripExamples:
    """Test full roundtrip reshaping with more complex examples."""
    
    @pytest.mark.parametrize("shape,spec", [
        ((2, 3, 4, 5), (0, 1, 0, 2)),
        ((7, 3, 5, 2, 4), (0, 1, 2, 1, 0)),
        ((2, 3, 4, 5, 6), (0, 0, 1, 1, 2)),
        ((10, 10), (0, 0)),
        ((5, 4, 3, 2, 1), (2, 1, 0, 1, 2)),
    ])
    def test_numpy_roundtrip(self, shape, spec):
        original = np.arange(np.prod(shape)).reshape(shape)
        reshaped = reshape_map_numpy(original, spec)
        result = reshape_inverse_map_numpy(reshaped, spec, original)
        assert np_equal(result, original)
    
    @pytest.mark.parametrize("shape,spec", [
        ((2, 3, 4, 5), (0, 1, 0, 2)),
        ((7, 3, 5, 2, 4), (0, 1, 2, 1, 0)),
        ((2, 3, 4, 5, 6), (0, 0, 1, 1, 2)),
        ((10, 10), (0, 0)),
        ((5, 4, 3, 2, 1), (2, 1, 0, 1, 2)),
    ])
    def test_torch_roundtrip(self, shape, spec):
        original = torch.arange(np.prod(shape)).reshape(shape)
        reshaped = reshape_map_torch(original, spec)
        result = reshape_inverse_map_torch(reshaped, spec, original)
        assert torch_equal(result, original)


class TestEdgeCases:
    def test_numpy_error_cases(self):
        # Shape mismatch
        arr = np.zeros((2, 3))
        with pytest.raises(ValueError):
            reshape_map_numpy(arr, (0,))  # Spec length doesn't match array dim
        
        # Empty 0D array
        with pytest.raises(Exception):
            reshape_map_numpy(np.array([]), ())
    
    def test_torch_error_cases(self):
        # Shape mismatch
        arr = torch.zeros((2, 3))
        with pytest.raises(ValueError):
            reshape_map_torch(arr, (0,))  # Spec length doesn't match tensor dim
        
        # Empty 0D tensor
        with pytest.raises(Exception):
            reshape_map_torch(torch.tensor([]), ())
