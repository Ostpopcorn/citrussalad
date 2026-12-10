from abc import abstractmethod
import warnings
from typing import Optional, Union, Literal, Tuple
from collections import namedtuple
import math
import torch
from pomelo import CompressDecompressor

ReferenceInfo = namedtuple('ReferenceInfo', ['shape', 'numel'])

"""Contains definitions for the sparsifier classes."""

StorageMode = Literal['auto', 'indices', 'mask']

class Sparsifier(CompressDecompressor):
    @property
    @abstractmethod
    def l(self) -> int:
        """Return the sparsity level (number of elements to select)."""
        pass

    @property
    def storage_mode(self) -> StorageMode:
        return self._storage_mode_setting

    @property
    def active_storage_mode(self) -> Optional[Literal['indices', 'mask']]:
        return self._active_storage_mode

    @property
    def indices(self) -> Optional[Tuple[torch.Tensor, ...]]:
        if self._active_storage_mode == 'indices':
            return self._indices
        elif self._active_storage_mode == 'mask' and self._mask is not None:
            return torch.where(self._mask)
        return None

    @indices.setter
    def indices(self, new_indices: Tuple[torch.Tensor, ...]) -> None:
        self._validate_indices(new_indices)
        self._indices = tuple(idx.clone() for idx in new_indices)
        self._active_storage_mode = 'indices'

    @indices.deleter
    def indices(self) -> None:
        try:
            del self._indices
        except AttributeError:
            pass

    @property
    def reference(self) -> Optional[ReferenceInfo]:
        """Returns reference information if available."""
        return self._reference

    @reference.setter
    def reference(self, new_reference: torch.Tensor) -> None:
        """Set reference from a tensor (stores only shape and numel)."""
        self._reference = ReferenceInfo(shape=new_reference.shape, numel=new_reference.numel())

    @property
    def mask(self) -> Optional[torch.Tensor]:
        if self._active_storage_mode == 'mask':
            return self._mask
        elif self._active_storage_mode == 'indices' and self._indices is not None:
            if self._reference is None:
                raise RuntimeError("Cannot create mask without knowing tensor shape")
            mask = torch.zeros(self._reference.shape, dtype=torch.bool, device=self._indices[0].device)
            mask[self._indices] = True
            return mask
        return None

    @mask.setter
    def mask(self, new_mask: torch.Tensor) -> None:
        self._validate_mask(new_mask)
        self._mask = new_mask.clone()
        self._active_storage_mode = 'mask'

    @mask.deleter
    def mask(self) -> None:
        try:
            del self._mask
        except AttributeError:
            pass

    def __init__(self, reference: Optional[torch.Tensor] = None, *,
                 shuffle_compressed: bool = False, storage_mode: StorageMode = 'auto') -> None:
        super().__init__()
        self._indices: Optional[Tuple[torch.Tensor, ...]] = None
        self._mask: Optional[torch.Tensor] = None
        self._reference: Optional[ReferenceInfo] = None
        self._storage_mode_setting: StorageMode = storage_mode
        self._active_storage_mode: Optional[Literal['indices', 'mask']] = None
        self.include_storage_mode_in_export_config: bool = False

        if reference is not None:
            self.reference = reference

        if shuffle_compressed:
            self._permutation_vector: Optional[torch.Tensor] = None

    def _decide_storage_mode(self) -> Literal['indices', 'mask']:
        if self._storage_mode_setting == 'indices':
            return 'indices'
        elif self._storage_mode_setting == 'mask':
            return 'mask'
        else:  # 'auto'
            # Memory cost comparison:
            # indices: l * 8 * ndim bytes (int64 for each dimension)
            # mask: tensor.numel() * 1 byte (bool)
            indices_cost = self.l * 8 * len(self._reference.shape)
            mask_cost = self._reference.numel
            return 'indices' if indices_cost <= mask_cost else 'mask'

    def _validate_indices(self, indices: Tuple[torch.Tensor, ...]) -> None:
        if not isinstance(indices, tuple):
            raise RuntimeError(f"Indices must be a tuple of tensors, got {type(indices)}")
        if len(indices) == 0:
            raise RuntimeError("Indices tuple cannot be empty")

        first_len = len(indices[0])
        if not all(len(idx) == first_len for idx in indices):
            lengths = [len(idx) for idx in indices]
            raise RuntimeError(f"All index tensors must have the same length, got lengths: {lengths}")

        if first_len != self.l:
            raise RuntimeError(f"Indices length ({first_len}) must match sparsity level l ({self.l})")

        for i, idx in enumerate(indices):
            if idx.dtype not in [torch.int32, torch.int64, torch.long]:
                raise RuntimeError(f"Index tensor {i} must be integer tensor, got {idx.dtype}")

        if self._reference is not None:
            if len(indices) != len(self._reference.shape):
                raise RuntimeError(f"Number of index tensors ({len(indices)}) must match tensor dimensions ({len(self._reference.shape)})")

            #for i, (idx, dim_size) in enumerate(zip(indices, self._reference.shape)):
            #    if torch.any(idx >= dim_size) or torch.any(idx < 0):
            #        raise RuntimeError(f"Index tensor {i} contains out-of-bounds indices for dimension size {dim_size}")

    def _validate_mask(self, mask: torch.Tensor) -> None:
        if self._reference is not None:
            if self._reference.shape != mask.shape:
                raise RuntimeError(f"Mask shape ({mask.shape}) doesn't match reference shape ({self._reference.shape})")

        if mask.dtype != torch.bool:
            raise RuntimeError(f"Mask must be a bool tensor, got {mask.dtype}")

        if torch.sum(mask) != self.l:
            raise RuntimeError(f"Mask must have exactly {self.l} True values, got {torch.sum(mask)}")

    def has_sparsity_pattern(self) -> bool:
        return self._indices is not None or self._mask is not None

    def _flat_to_indices(self, flat_indices: torch.Tensor, shape: Tuple[int, ...]) -> Tuple[torch.Tensor, ...]:
        return torch.unravel_index(flat_indices, shape)

    @abstractmethod
    def export_config(self) -> dict:
        d = super().export_config()
        d["l"] = self.l
        if self.include_storage_mode_in_export_config:
            d["storage mode"] = self.storage_mode
            d["active storage mode"] = self.active_storage_mode
        d["method"] = "manual sparsifier"
        return d

    @abstractmethod
    def _sample_sparsity_pattern(self, data: torch.Tensor) -> None:
        # Handle reference assignment FIRST: set if None, validate if exists
        if self._reference is None:
            self.reference = data
        elif self._reference.shape != data.shape:
            raise RuntimeError(f"Data shape ({data.shape}) doesn't match reference shape ({self._reference.shape})")

        # Now safe to access self.l (which may depend on reference for percentage sparsifiers)
        if self.l > data.numel():
            # stacklevel 4: this method <- the subclass override <- compress() <- the caller
            warnings.warn("Given sparsity level that is greater than the length of the data.",
                          stacklevel=4)

        self._active_storage_mode = self._decide_storage_mode()

    def compress(self, data: torch.Tensor) -> torch.Tensor:
        self._sample_sparsity_pattern(data=data)
        compressed = data[self._indices] if self._active_storage_mode == 'indices' else data[self._mask]

        #if compressed.numel() < self.l:
        #padding = torch.zeros(self.l - compressed.numel(), dtype=compressed.dtype, device=compressed.device)
        #compressed = torch.cat([compressed, padding])
        #else:
        #    compressed = compressed[:self.l]

        if hasattr(self, "_permutation_vector") and self._permutation_vector is not None:
            self._permutation_vector = torch.randperm(len(compressed), device=data.device)
            compressed = compressed[self._permutation_vector]

        return compressed

    def decompress(self, compressed: torch.Tensor) -> torch.Tensor:
        if self._reference is None:
            raise RuntimeError("Cannot decompress without knowing original tensor shape. Call compress first or set reference.")

        output = torch.zeros(self._reference.shape, dtype=compressed.dtype, device=compressed.device)
        data_to_place = compressed

        if hasattr(self, "_permutation_vector") and self._permutation_vector is not None:
            inv_perm = torch.argsort(self._permutation_vector)
            data_to_place = compressed[inv_perm]

        if self._active_storage_mode == 'indices':
            output[self._indices] = data_to_place
        else:
            output[self._mask] = data_to_place[:torch.sum(self._mask)]

        return output

    def compress_decompress(self, data: torch.Tensor) -> torch.Tensor:
        self._sample_sparsity_pattern(data=data)
        output = torch.zeros_like(data)

        if self._active_storage_mode == 'indices':
            output[self._indices] = data[self._indices]
        else:
            output[self._mask] = data[self._mask]

        return output

    def to(self, device: Union[torch.device, str], non_blocking=False, copy: bool = False) -> 'Sparsifier':
        obj = super().to(device=device, non_blocking=non_blocking, copy=copy)
        if obj._indices is not None:
            obj._indices = tuple(idx.to(device,
                                         non_blocking=non_blocking,
                                         copy=copy)
                                  for idx in obj._indices)
        return obj


class FixedCountSparsifier(Sparsifier):
    """Sparsifier with fixed element count (l).

    Base class for sparsifiers that use a fixed number of elements.
    """

    def __init__(self, l: int, reference: Optional[torch.Tensor] = None, *,
                 shuffle_compressed: bool = False, storage_mode: StorageMode = 'auto') -> None:
        super().__init__(reference, shuffle_compressed=shuffle_compressed, storage_mode=storage_mode)
        self.l = l

    @property
    def l(self) -> int:
        return self._l

    @l.setter
    def l(self, new_l: int) -> None:
        if new_l < 0:
            raise ValueError(f"l must be positive. Given l={new_l}.")
        self._l = new_l

    @l.deleter
    def l(self) -> None:
        del self._l

    def export_config(self) -> dict:
        d = super().export_config()
        d["l"] = self.l
        return d


class UniformSparsifier(FixedCountSparsifier):
    def __init__(self, l: int, reference: Optional[torch.Tensor] = None, *, 
                 shuffle_compressed: bool = False, storage_mode: StorageMode = 'auto') -> None:
        super().__init__(l, reference, shuffle_compressed=shuffle_compressed, storage_mode=storage_mode)

    def _sample_sparsity_pattern(self, data: torch.Tensor) -> None:
        super()._sample_sparsity_pattern(data)
        
        if self._active_storage_mode == 'indices':
            # Sample l random positions uniformly
            flat_indices = torch.randperm(data.numel(), device=data.device)[:self.l]
            # Convert flat indices to multi-dimensional indices
            self._indices = torch.unravel_index(flat_indices, data.shape)
        else:  # mask mode
            self._mask = torch.zeros_like(data, dtype=torch.bool)
            flat_indices = torch.randperm(data.numel(), device=data.device)[:self.l]
            flat_mask = self._mask.reshape(-1)
            flat_mask[flat_indices] = True

    def export_config(self) -> dict:
        d = super().export_config()
        d["method"] = "uniform sparsifier"
        return d


class TopKSparsifier(FixedCountSparsifier):
    def __init__(self, l: int, reference: Optional[torch.Tensor] = None, *, 
                 shuffle_compressed: bool = False, storage_mode: StorageMode = 'auto') -> None:
        super().__init__(l, reference, shuffle_compressed=shuffle_compressed, storage_mode=storage_mode)

    def _sample_sparsity_pattern(self, data: torch.Tensor) -> None:
        super()._sample_sparsity_pattern(data)
        
        # Get flat indices of top-k absolute values
        _, flat_indices = torch.topk(torch.abs(data.reshape(-1)), min(self.l,data.numel()), sorted=False)
        
        if self._active_storage_mode == 'indices':
            # Convert flat indices to multi-dimensional indices
            # # Manually compute multi-dimensional indices (emulate torch.unravel_index)
            shape = data.shape
            nd_indices = []
            for dim in reversed(shape):
                nd_indices.append(flat_indices % dim)
                flat_indices = flat_indices // dim
            self._indices = tuple(reversed(nd_indices))  # Return as tuple like unravel_index
        else:  # mask mode
            self._mask = torch.zeros_like(data, dtype=torch.bool)
            flat_mask = self._mask.reshape(-1)
            flat_mask[flat_indices] = True
    
    def export_config(self) -> dict:
        d = super().export_config()
        d["method"] = "topk sparsifier"
        return d


class StochasticSparsifier(FixedCountSparsifier):
    def __init__(self, l: int, reference: Optional[torch.Tensor] = None, *, 
                 shuffle_compressed: bool = False, storage_mode: StorageMode = 'auto') -> None:
        super().__init__(l, reference, shuffle_compressed=shuffle_compressed, storage_mode=storage_mode)
    
    def _sample_sparsity_pattern(self, data: torch.Tensor) -> None:
        super()._sample_sparsity_pattern(data)
        flat_data = data.reshape(-1)
        probs = self.l * torch.abs(flat_data) / torch.sum(torch.abs(flat_data))
        selected = torch.rand(flat_data.shape, device=data.device) <= probs

        if self._active_storage_mode == 'indices':
            flat_indices = torch.nonzero(selected, as_tuple=True)[0]
            self._indices = torch.unravel_index(flat_indices, data.shape)
        else:  # mask mode
            self._mask = torch.zeros_like(data, dtype=torch.bool)
            self._mask.reshape(-1)[selected] = True

    def export_config(self) -> dict:
        d = super().export_config()
        d["method"] = "stochastic sparsifier"
        return d


class PercentageSparsifier(Sparsifier):
    """Base class for percentage-based sparsifiers.

    Computes l dynamically from reference tensor shape and percentage.
    Inherits all storage mode functionality from Sparsifier.
    """

    def __init__(
        self,
        percentage: float,
        reference: Optional[torch.Tensor] = None,
        *,
        min_elements: int = 1,
        rounding_strategy: Literal['ceil', 'floor'] = 'ceil',
        shuffle_compressed: bool = False,
        storage_mode: StorageMode = 'auto'
    ) -> None:
        # Validate percentage
        if not 0 < percentage <= 1:
            raise ValueError(f"Percentage must be between 0 and 1. Given: {percentage}")

        # Validate rounding strategy
        if rounding_strategy not in ['ceil', 'floor']:
            raise ValueError(f"Rounding strategy must be 'ceil' or 'floor'. Given: {rounding_strategy}")

        if not isinstance(min_elements, int) or min_elements <= 0:
            raise ValueError(f"min_elements must be an integer greater than 0. Given: {min_elements}")

        self._percentage = percentage
        self._rounding_strategy = rounding_strategy
        self._min_elements = min_elements

        # Call parent init (which handles reference)
        super().__init__(reference=reference, shuffle_compressed=shuffle_compressed, storage_mode=storage_mode)

    @property
    def l(self) -> int:
        """Compute l from reference and percentage."""
        if self._reference is None:
            raise ValueError("PercentageSparsifier requires a reference to compute l")

        l_float = self._reference.numel * self._percentage
        if self._rounding_strategy == 'ceil':
            return max(self._min_elements, math.ceil(l_float))
        else:  # floor
            return max(self._min_elements, math.floor(l_float))

    @property
    def percentage(self) -> float:
        return self._percentage

    @percentage.setter
    def percentage(self, new_percentage: float) -> None:
        if not 0 < new_percentage <= 1:
            raise ValueError(f"Percentage must be between 0 and 1. Given: {new_percentage}")
        self._percentage = new_percentage

    def export_config(self) -> dict:
        d = super().export_config()
        d["percentage"] = self._percentage
        d["rounding strategy"] = self._rounding_strategy
        d["min elements"] = self._min_elements
        return d


class PercentageTopKSparsifier(PercentageSparsifier):
    """TopK sparsifier using percentage of total parameters."""

    def _sample_sparsity_pattern(self, data: torch.Tensor) -> None:
        # Call parent which handles reference assignment/validation
        Sparsifier._sample_sparsity_pattern(self, data)

        # Copy TopKSparsifier logic
        _, flat_indices = torch.topk(
            torch.abs(data.reshape(-1)),
            min(self.l, data.numel()),
            sorted=False
        )

        if self._active_storage_mode == 'indices':
            # Unravel flat indices to multi-dimensional
            shape = data.shape
            nd_indices = []
            for dim in reversed(shape):
                nd_indices.append(flat_indices % dim)
                flat_indices = flat_indices // dim
            self._indices = tuple(reversed(nd_indices))
        else:  # mask mode
            self._mask = torch.zeros_like(data, dtype=torch.bool)
            flat_mask = self._mask.reshape(-1)
            flat_mask[flat_indices] = True

    def export_config(self) -> dict:
        d = super().export_config()
        d["method"] = "percentage topk sparsifier"
        return d


class PercentageUniformSparsifier(PercentageSparsifier):
    """Uniform sparsifier using percentage of total parameters."""

    def _sample_sparsity_pattern(self, data: torch.Tensor) -> None:
        # Call parent which handles reference assignment/validation
        Sparsifier._sample_sparsity_pattern(self, data)

        # Copy UniformSparsifier logic
        if self._active_storage_mode == 'indices':
            # Sample l random positions uniformly
            flat_indices = torch.randperm(data.numel(), device=data.device)[:self.l]
            # Convert flat indices to multi-dimensional indices
            self._indices = torch.unravel_index(flat_indices, data.shape)
        else:  # mask mode
            self._mask = torch.zeros_like(data, dtype=torch.bool)
            flat_indices = torch.randperm(data.numel(), device=data.device)[:self.l]
            flat_mask = self._mask.reshape(-1)
            flat_mask[flat_indices] = True

    def export_config(self) -> dict:
        d = super().export_config()
        d["method"] = "percentage uniform sparsifier"
        return d


class PercentageStochasticSparsifier(PercentageSparsifier):
    """Stochastic sparsifier using percentage of total parameters."""

    def _sample_sparsity_pattern(self, data: torch.Tensor) -> None:
        # Call parent which handles reference assignment/validation
        Sparsifier._sample_sparsity_pattern(self, data)

        flat_data = data.reshape(-1)
        probs = self.l * torch.abs(flat_data) / torch.sum(torch.abs(flat_data))
        selected = torch.rand(flat_data.shape, device=data.device) <= probs

        if self._active_storage_mode == 'indices':
            flat_indices = torch.nonzero(selected, as_tuple=True)[0]
            self._indices = torch.unravel_index(flat_indices, data.shape)
        else:  # mask mode
            self._mask = torch.zeros_like(data, dtype=torch.bool)
            self._mask.reshape(-1)[selected] = True

    def export_config(self) -> dict:
        d = super().export_config()
        d["method"] = "percentage stochastic sparsifier"
        return d