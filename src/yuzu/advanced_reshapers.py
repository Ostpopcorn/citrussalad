import torch
import numpy as np
from copy import deepcopy
from collections import defaultdict

def find_permutation(sent, received):
    # Create a mapping of values to their indices in received
    index_map = defaultdict(list)
    for i, val in enumerate(received):
        index_map[val].append(i)
    
    # Construct the permutation
    permutation = []
    for val in sent:
        if val in index_map and index_map[val]:
            permutation.append(index_map[val].pop(0))
        else:
            raise ValueError(f"Value {val} from sent not found in received or not enough occurrences")
    return permutation

def spec_check(spec):
    # Ensure spec is a tuple of integers
    if not (isinstance(spec, tuple) and all(isinstance(i, int) for i in spec)):
        raise ValueError("spec must be a tuple of integers")
    
    # Ensure spec contains all integers from 0 to max(spec)
    if len(spec) == 0:
        expected_set = set()
    else:
        expected_set = set(range(max(spec) + 1))

    if set(spec) != expected_set:
        raise ValueError("spec must contain all integers from 0 to max(spec)")
    
    return True

# NumPy functions remain unchanged
def reshape_map_numpy(arr:np.ndarray, spec:tuple, min_output_dim=0):
    spec_check(spec)
    arr_shape = arr.shape
    
    if len(arr_shape) != len(spec):
        raise ValueError("Shape mismatch: arr shape and spec length must match")
    
    if len(spec) == 0 and len(arr.shape) == 0:
        if arr.size == 1: 
            out = np.expand_dims(arr, tuple(range(min_output_dim)))
            return out
        elif arr.size == 0:
            raise Exception("Empty 0D")
    
    current = arr 
    current_spec = deepcopy(spec)
    for i in range(max(spec) + 1):
        axes_to_permute = [axis for axis, val in enumerate(current_spec) if val == i]
        permuted_axes = [axis for axis in range(len(current_spec)) if axis not in axes_to_permute] + axes_to_permute
        
        # Skip if there's only one axis with this value
        if len(axes_to_permute) == 1:
            continue

        # Move these axes to the end
        current = np.transpose(current, permuted_axes)
        
        # Update spec order accordingly
        current_spec = [current_spec[axis] for axis in permuted_axes]
        
        # Determine the split point between preserved and collapsed dimensions
        preserved_dim_count = len(current_spec) - len(axes_to_permute)

        # Collapse selected dimensions into one
        new_shape = current.shape[:preserved_dim_count] + (np.prod(current.shape[preserved_dim_count:]),)
        current = np.reshape(current, new_shape, order="C")

        # Update spec by replacing merged dimensions with a single i
        current_spec = current_spec[:preserved_dim_count] + [i]

    # Final shape check
    if len(current.shape) != max(spec) + 1:
        raise ValueError(f"Final shape mismatch, expected {max(spec) + 1} dimensions but got {len(current.shape)}.")
    
    # Sort the axis
    permutation = find_permutation(tuple(range(max(spec) + 1)), current_spec)
    current = current.transpose(permutation)

    if len(current.shape) < min_output_dim:
        p = tuple(range(len(current.shape), min_output_dim))
        current = np.expand_dims(current, p)

    return current

def reshape_inverse_map_numpy(arr: np.ndarray, spec: tuple, reference: np.ndarray, min_output_dim=0):
    # Validate spec using the helper function
    spec_check(spec)

    if len(spec) == 0:
        if arr.size == 1 and len(arr.shape) >= min_output_dim:
            return np.squeeze(arr, tuple(range(min_output_dim)))
        else:
            raise Exception("must contain one element.")

    if len(arr.shape) > len(spec) and len(arr.shape) >= min_output_dim:
        p = tuple(range(len(spec), min(len(arr.shape), min_output_dim)))
        arr = np.squeeze(arr, p)

    # Get the original shape from reference
    original_shape = reference.shape
    current = arr
    current_spec = list(range(len(arr.shape)))  # Track the current axis positions

    # Reverse tracking order: start from last merged dimension
    for i in reversed(range(max(spec) + 1 if spec else 0)):
        # Locate where in reference the current collapsed dimension should expand
        expand_axes = [axis for axis, val in enumerate(spec) if val == i]
        expand_size = tuple([original_shape[axis] for axis in expand_axes])
        
        # If the len is one the reshape won't invent new dimensions
        if len(expand_axes) == 1:
            continue
            
        # Find index in current_spec that corresponds to i
        collapse_idx = current_spec.index(i)

        # Create permutation to move that axis to the last position
        permuted_axes = [axis for axis in range(len(current_spec)) if axis != collapse_idx] + [collapse_idx]
        current = np.transpose(current, permuted_axes)
        current_spec = [current_spec[axis] for axis in permuted_axes]

        # Reshape the last dimension into its original components
        current = np.reshape(current, current.shape[:-1] + expand_size, order="C")
        current_spec = current_spec[:-1] + ([i]*len(expand_axes))  # Update spec
    
    permutation = find_permutation(spec, current_spec)
    current = np.transpose(current, permutation)

    return current

# Fixed PyTorch functions
def reshape_map_torch(arr: torch.Tensor, spec: tuple, min_output_dim=0):
    spec_check(spec)
    arr_shape = arr.shape
    
    if len(arr_shape) != len(spec):
        raise ValueError("Shape mismatch: arr shape and spec length must match")

    if len(spec) == 0 and len(arr.shape) == 0:
        if arr.numel() == 1: 
            # Handle scalar case
            result = arr
            for _ in range(min_output_dim):
                result = result.unsqueeze(-1)
            return result
        elif arr.numel() == 0:
            raise Exception("Empty 0D")
    
    current = arr
    current_spec = list(spec)  # Changed from deepcopy to list for better clarity
    
    for i in range(max(spec) + 1):
        # Find axes with the current spec value
        axes_to_permute = [axis for axis, val in enumerate(current_spec) if val == i]
        
        # Skip if there's only one axis with this value
        if len(axes_to_permute) <= 1:
            continue
            
        # Create permutation list: non-target axes first, then target axes
        permuted_axes = [axis for axis in range(len(current_spec)) if axis not in axes_to_permute] + axes_to_permute
        
        # Permute the tensor
        current = current.permute(permuted_axes)
        
        # Update the spec to match the new order
        current_spec = [current_spec[axis] for axis in permuted_axes]
        
        # Calculate how many dimensions will remain unchanged
        preserved_dim_count = len(current_spec) - len(axes_to_permute)
        
        # Calculate new shape: preserve dimensions + collapsed dimension
        new_shape = list(current.shape[:preserved_dim_count])
        new_shape.append(-1)  # -1 means "infer this dimension"
        
        # Reshape the tensor
        current = current.reshape(new_shape)
        
        # Update spec: keep preserved specs + single spec value for collapsed dims
        current_spec = current_spec[:preserved_dim_count] + [i]
    
    # Final shape check
    if len(current.shape) != max(spec) + 1:
        raise ValueError(f"Final shape mismatch, expected {max(spec) + 1} dimensions but got {len(current.shape)}.")
    
    # Sort the axis
    permutation = find_permutation(tuple(range(max(spec) + 1)), current_spec)
    current = current.permute(permutation)

    # Add singleton dimensions if needed
    if len(current.shape) < min_output_dim:
        for _ in range(min_output_dim - len(current.shape)):
            current = current.unsqueeze(-1)
    
    return current

def reshape_inverse_map_torch(arr: torch.Tensor, spec: tuple, reference: torch.Tensor, min_output_dim=0):
    spec_check(spec)
    
    if len(spec) == 0:
        if arr.numel() == 1 and len(arr.shape) >= min_output_dim:
            # Handle scalar case
            return arr.squeeze() if min_output_dim > 0 else arr
        else:
            raise Exception("must contain one element.")

    # Remove extra dimensions added for min_output_dim if necessary
    if len(arr.shape) > len(spec) and len(arr.shape) >= min_output_dim:
        extra_dims = tuple(range(len(spec), min(len(arr.shape), min_output_dim)))
        if extra_dims:
            arr = arr.squeeze(extra_dims)
    
    original_shape = reference.shape
    current = arr
    current_spec = list(range(len(arr.shape)))  # Current position of each axis
    
    # Process in reverse order of the original operation
    for i in reversed(range(max(spec) + 1 if spec else 0)):
        # Find axes in original spec with value i
        expand_axes = [axis for axis, val in enumerate(spec) if val == i]
        
        # Skip if only one axis had this value (no merging happened)
        if len(expand_axes) <= 1:
            continue
        
        # Get original dimensions for expansion
        expand_size = tuple(original_shape[axis] for axis in expand_axes)
        
        # Find the axis that corresponds to the collapsed dimension i
        try:
            collapse_idx = current_spec.index(i)
        except ValueError:
            # If not found, skip this step
            continue
        
        # Move the collapsed dimension to the end
        permuted_axes = [axis for axis in range(len(current_spec)) if axis != collapse_idx] + [collapse_idx]
        current = current.permute(permuted_axes)
        
        # Update the spec to reflect the permutation
        current_spec = [current_spec[axis] for axis in permuted_axes]
        
        # Reshape to expand the collapsed dimension
        new_shape = list(current.shape[:-1]) + list(expand_size)
        current = current.reshape(new_shape)
        
        # Update the spec to reflect the expansion
        current_spec = current_spec[:-1] + [i] * len(expand_axes)
    
    # Calculate permutation to restore original ordering
    permutation = find_permutation(spec, current_spec)
    
    # Apply final permutation
    current = current.permute(permutation)
    
    return current
