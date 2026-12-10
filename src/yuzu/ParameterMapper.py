from abc import ABC, abstractmethod
import logging
from .advanced_reshapers import reshape_map_torch, reshape_inverse_map_torch, spec_check
from typing import Any, Optional, OrderedDict, List, Tuple, Callable, Union
import torch


_logger = logging.getLogger(__name__)


class TensorProxy:
    """Lightweight proxy object that stores only essential tensor attributes."""
    def __init__(self, tensor: torch.Tensor):
        self.shape = tensor.shape
        self.dtype = tensor.dtype
        self.device = tensor.device
        self.size = tensor.numel()


class ParameterMapper(ABC):
    """Base class for mapping a dictionary of parameters to a vector and vice versa."""

    @property
    def _min_output_dims(self):
        return 0

    def __init__(self, reference_dict: OrderedDict[str, torch.Tensor]):
        """
        Initialize mapper with reference parameter dictionary.

        Args:
            reference_dict: OrderedDict of tensors (e.g., from model.state_dict())
        """
        # Convert reference dict to use lightweight proxy objects to save memory
        self._reference_dict = OrderedDict()
        for layer_key, tensor in reference_dict.items():
            self._reference_dict[layer_key] = TensorProxy(tensor)

    def _resolve_dtype_device(
        self,
        layer_key: str,
        dtype: Optional[Union[torch.dtype, str]],
        device: Optional[Union[torch.device, str]],
        input_tensor: Optional[torch.Tensor] = None
    ) -> Tuple[torch.dtype, torch.device]:
        """
        Resolves dtype and device for a specific layer.

        Priority order:
        1. If "ref" -> use reference_dict[layer_key]
        2. If explicitly specified -> use that value
        3. If None and input_tensor provided -> use input_tensor's dtype/device
        4. Otherwise -> use torch defaults

        Args:
            layer_key: Key in reference_dict
            dtype: Desired dtype ("ref", torch.dtype, or None)
            device: Desired device ("ref", torch.device, str, or None)
            input_tensor: Optional input tensor to preserve dtype/device from

        Returns:
            (resolved_dtype, resolved_device)
        """
        ref_proxy = self._reference_dict[layer_key]

        # Resolve dtype
        if dtype == "ref":
            resolved_dtype = ref_proxy.dtype
        elif dtype is not None:
            resolved_dtype = dtype
        elif input_tensor is not None:
            resolved_dtype = input_tensor.dtype
        else:
            resolved_dtype = torch.get_default_dtype()

        # Resolve device
        if device == "ref":
            resolved_device = ref_proxy.device
        elif device is not None:
            resolved_device = torch.device(device) if isinstance(device, str) else device
        elif input_tensor is not None:
            resolved_device = input_tensor.device
        else:
            resolved_device = torch.device('cpu')

        return resolved_dtype, resolved_device

    def create_func(self, shape: tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Creates a zero tensor with specified dtype and device."""
        return torch.zeros(shape, dtype=dtype, device=device)

    def _map_func(
        self,
        data: torch.Tensor,
        axis_spec: tuple,
        target_dtype: torch.dtype,
        target_device: torch.device
    ) -> torch.Tensor:
        """
        Converts data to target dtype/device and reshapes it.

        Args:
            data: Input tensor
            axis_spec: Reshape specification
            target_dtype: Desired output dtype
            target_device: Desired output device

        Returns:
            Reshaped tensor with target dtype/device
        """
        converted = data.to(dtype=target_dtype, device=target_device)
        return reshape_map_torch(converted, axis_spec, min_output_dim=self._min_output_dims)

    def demap_func(
        self,
        mapped_data: torch.Tensor,
        axis_spec: tuple,
        layer_key: str,
        target_dtype: torch.dtype,
        target_device: torch.device
    ) -> torch.Tensor:
        """
        Inverse reshape and convert to target dtype/device.

        Args:
            mapped_data: Mapped tensor
            axis_spec: Reshape specification
            layer_key: Layer name for getting reference shape
            target_dtype: Desired output dtype
            target_device: Desired output device

        Returns:
            Reshaped tensor with original shape, target dtype/device
        """
        reference = self._reference_dict[layer_key]
        reshaped = reshape_inverse_map_torch(
            mapped_data.to(dtype=target_dtype),
            spec=axis_spec,
            reference=reference,
            min_output_dim=self._min_output_dims
        )
        return reshaped.to(device=target_device)

    @abstractmethod
    def map(
        self,
        w_dict: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = None,
        device: Optional[Union[torch.device, str]] = None
    ) -> Union[torch.Tensor, OrderedDict[str, torch.Tensor]]:
        """
        Maps the parameters dictionary to output format.

        Args:
            w_dict: Dictionary of tensors to map
            dtype: Target dtype (None=preserve input, "ref"=use reference_dict, or torch.dtype)
            device: Target device (None=preserve input, "ref"=use reference_dict, or torch.device/str)

        Returns:
            Mapped tensor or dict of tensors
        """
        pass

    @abstractmethod
    def demap(
        self,
        vector: Union[torch.Tensor, OrderedDict[str, torch.Tensor]],
        dtype: Optional[Union[torch.dtype, str]] = "ref",
        device: Optional[Union[torch.device, str]] = "ref"
    ) -> OrderedDict[str, torch.Tensor]:
        """
        Maps the vector back to the parameters dictionary.

        Args:
            vector: Mapped data to convert back
            dtype: Target dtype (default "ref" to match reference_dict)
            device: Target device (default "ref" to match reference_dict)

        Returns:
            OrderedDict of reconstructed tensors
        """
        pass

    @abstractmethod
    def get_mapping(self) -> List[Tuple[str, Tuple[int, int]]]:
        """Returns sets of indices corresponding to each tensor in the parameter dictionary."""
        pass

    @abstractmethod
    def export_config(self, d:Optional[dict] = None) -> dict:
        if d is None:
            d = {}
        return d

class NoReshapeMap(ParameterMapper):
    def __init__(self, reference_dict: OrderedDict[str, torch.Tensor]):
        super().__init__(reference_dict)

        # Generate the mapping based on the reference dict.
        self._mapping = OrderedDict()

        # The mapping contains what is needed for the demapping:
        for layer_key in self._reference_dict:
            self._mapping[layer_key] = tuple(range(len(self._reference_dict[layer_key].shape)))

    def map(
        self,
        w_dict: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = None,
        device: Optional[Union[torch.device, str]] = None
    ) -> OrderedDict[str, torch.Tensor]:
        d = OrderedDict()

        for layer_key in self._reference_dict:
            input_tensor = w_dict[layer_key]
            target_dtype, target_device = self._resolve_dtype_device(
                layer_key, dtype, device, input_tensor
            )
            d[layer_key] = self._map_func(input_tensor, self._mapping[layer_key], target_dtype, target_device)

        return d

    def map_diff(
        self,
        w_dict: OrderedDict[str, torch.Tensor],
        w_prev: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = None,
        device: Optional[Union[torch.device, str]] = None
    ) -> OrderedDict[str, torch.Tensor]:
        d = OrderedDict()

        for layer_key in self._reference_dict:
            diff_tensor = w_dict[layer_key] - w_prev[layer_key]
            target_dtype, target_device = self._resolve_dtype_device(
                layer_key, dtype, device, diff_tensor
            )
            d[layer_key] = self._map_func(diff_tensor, self._mapping[layer_key], target_dtype, target_device)

        return d

    def get_mapping(self):
        return self._mapping

    def demap(
        self,
        vector: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = "ref",
        device: Optional[Union[torch.device, str]] = "ref"
    ) -> OrderedDict[str, torch.Tensor]:
        reshaped_dict = OrderedDict()

        for layer_key in self._reference_dict:
            target_dtype, target_device = self._resolve_dtype_device(
                layer_key, dtype, device, input_tensor=None
            )
            reshaped_dict[layer_key] = self.demap_func(
                vector[layer_key], self._mapping[layer_key], layer_key, target_dtype, target_device
            )

        return reshaped_dict

    def demap_single_layer(
        self,
        layer_key: str,
        vector: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = "ref",
        device: Optional[Union[torch.device, str]] = "ref"
    ) -> torch.Tensor:
        if layer_key not in self._reference_dict:
            raise RuntimeError(
                f"Layer {layer_key}, is not a layer in the reference dict.")

        target_dtype, target_device = self._resolve_dtype_device(
            layer_key, dtype, device, input_tensor=None
        )
        return self.demap_func(vector[layer_key], self._mapping[layer_key], layer_key, target_dtype, target_device)

    def demap_diff(
        self,
        vector: OrderedDict[str, torch.Tensor],
        w_to_add: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = "ref",
        device: Optional[Union[torch.device, str]] = "ref"
    ) -> OrderedDict[str, torch.Tensor]:
        reshaped_dict = self.demap(vector, dtype, device)
        for layer_key in self._reference_dict:
            reshaped_dict[layer_key] += w_to_add[layer_key]

        return reshaped_dict

    def export_config(self, d: Optional[dict] = None) -> dict:
        d = super().export_config(d)
        d["method"] = "NoReshapeMap"
        return d

class MapToRealVector(ParameterMapper):
    """Maps the parameter dictionary to a real-valued vector."""

    @ParameterMapper._min_output_dims.getter
    def _min_output_dims(self):
        return 1

    def __init__(self, reference_dict: OrderedDict[str, torch.Tensor]):
        super().__init__(reference_dict)

        # Generate the mapping based on the reference dict.
        self._mapping = OrderedDict()

        # Assign a range to have full knowledge of the mapping.
        current_start = 0
        for layer_key in self._reference_dict:
            t = self._reference_dict[layer_key]
            current_length = t.size

            # Enter the values into the mapping.
            self._mapping[layer_key] = (
                current_start,
                current_start + current_length,
                tuple([0]*len(t.shape)))

            current_start += current_length

    def map(
        self,
        w_dict: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = None,
        device: Optional[Union[torch.device, str]] = None
    ) -> torch.Tensor:
        # Handle empty dictionary case
        if len(self._reference_dict) == 0:
            # Return empty tensor with default dtype/device
            target_dtype = dtype if dtype and dtype != "ref" else torch.get_default_dtype()
            target_device = torch.device(device) if device and device != "ref" else torch.device('cpu')
            if isinstance(target_device, str):
                target_device = torch.device(target_device)
            return self.create_func((0,), target_dtype, target_device)

        # For single-vector output, resolve dtype/device using first layer
        first_layer_key = next(iter(self._reference_dict))
        first_tensor = w_dict[first_layer_key]
        target_dtype, target_device = self._resolve_dtype_device(
            first_layer_key, dtype, device, first_tensor
        )

        # Calculate total size
        total_elements = sum(t.size for t in self._reference_dict.values())
        vector = self.create_func((total_elements,), target_dtype, target_device)

        for layer_key in self._reference_dict:
            start, end, axis_spec = self._mapping[layer_key]
            vector[start:end] = self._map_func(w_dict[layer_key], axis_spec, target_dtype, target_device)

        return vector

    def map_diff(
        self,
        w_dict: OrderedDict[str, torch.Tensor],
        w_prev: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = None,
        device: Optional[Union[torch.device, str]] = None
    ) -> torch.Tensor:
        # Handle empty dictionary case
        if len(self._reference_dict) == 0:
            target_dtype = dtype if dtype and dtype != "ref" else torch.get_default_dtype()
            target_device = torch.device(device) if device and device != "ref" else torch.device('cpu')
            if isinstance(target_device, str):
                target_device = torch.device(target_device)
            return self.create_func((0,), target_dtype, target_device)

        first_layer_key = next(iter(self._reference_dict))
        diff_tensor = w_dict[first_layer_key] - w_prev[first_layer_key]
        target_dtype, target_device = self._resolve_dtype_device(
            first_layer_key, dtype, device, diff_tensor
        )

        total_elements = sum(t.size for t in self._reference_dict.values())
        vector = self.create_func((total_elements,), target_dtype, target_device)

        for layer_key in self._reference_dict:
            start, end, axis_spec = self._mapping[layer_key]
            vector[start:end] = self._map_func(
                w_dict[layer_key] - w_prev[layer_key], axis_spec, target_dtype, target_device
            )

        return vector

    def get_mapping(self):
        return self._mapping

    def demap(
        self,
        vector: torch.Tensor,
        dtype: Optional[Union[torch.dtype, str]] = "ref",
        device: Optional[Union[torch.device, str]] = "ref"
    ) -> OrderedDict[str, torch.Tensor]:
        """Reshapes the vector back to the parameter dictionary format."""
        reshaped_dict = OrderedDict()

        for layer_key in self._reference_dict:
            start, end, axis_spec = self._mapping[layer_key]
            target_dtype, target_device = self._resolve_dtype_device(
                layer_key, dtype, device, input_tensor=None
            )
            reshaped_dict[layer_key] = self.demap_func(
                vector[start:end], axis_spec, layer_key, target_dtype, target_device
            )

        return reshaped_dict

    def demap_single_layer(
        self,
        layer_key: str,
        vector: torch.Tensor,
        dtype: Optional[Union[torch.dtype, str]] = "ref",
        device: Optional[Union[torch.device, str]] = "ref"
    ) -> torch.Tensor:
        if layer_key not in self._reference_dict:
            raise RuntimeError(
                f"Layer {layer_key}, is not a layer in the reference dict.")

        start, end, axis_spec = self._mapping[layer_key]
        target_dtype, target_device = self._resolve_dtype_device(
            layer_key, dtype, device, input_tensor=None
        )
        return self.demap_func(vector[start:end], axis_spec, layer_key, target_dtype, target_device)

    def demap_diff(
        self,
        vector: torch.Tensor,
        w_to_add: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = "ref",
        device: Optional[Union[torch.device, str]] = "ref"
    ) -> OrderedDict[str, torch.Tensor]:
        """Reshapes the vector back to the parameter dictionary format."""
        reshaped_dict = OrderedDict()

        for layer_key in self._reference_dict:
            start, end, axis_spec = self._mapping[layer_key]
            target_dtype, target_device = self._resolve_dtype_device(
                layer_key, dtype, device, input_tensor=None
            )
            reshaped_dict[layer_key] = self.demap_func(
                vector[start:end], axis_spec, layer_key, target_dtype, target_device
            )
            reshaped_dict[layer_key] += w_to_add[layer_key]

        return reshaped_dict

    def export_config(self, d: Optional[dict] = None) -> dict:
        d = super().export_config(d)
        d["method"] = "MapToRealVector"
        return d

class MapEachLayerToShape(ParameterMapper):
    @property
    @abstractmethod
    def _min_output_dims(self):
        return 0

    @abstractmethod
    def _create_generic_mapping(self, shape):
        pass

    def _create_mapping(self):
        # Generate the mapping based on the reference dict.
        self._mapping = OrderedDict()

        # The mapping contains what is needed for the demapping:
        for layer_key in self._reference_dict:
            shape = self._reference_dict[layer_key].shape
            axis_spec = None
            for special_mapping in self._special_mapping_rules:
                # Check if it is of correct length to use special rule.
                if special_mapping[0] == len(shape):
                    axis_spec = special_mapping[1]
            if axis_spec is None:
                axis_spec = self._create_generic_mapping(shape)

            self._mapping[layer_key] = axis_spec

    def check_mapping(self):
        for layer_key in self._mapping:
            if not spec_check(self._mapping[layer_key]):
                raise ValueError(f"Invalid reshape spec: {self._mapping[layer_key]}")
        return None

    def __init__(self, reference_dict: OrderedDict[str, torch.Tensor]):
        super().__init__(reference_dict)
        self._special_mapping_rules: list = []
        # This will both create the special case with a length 0 shape, but also generate the mapping.
        self.add_special_mapping_rule(tuple())

    def add_special_mapping_rule(self, new_rule):
        new_rule_len = len(new_rule)

        # Filter out rules with the same length and log warnings
        rules_to_keep = []
        for rule_len, rule in self._special_mapping_rules:
            if rule_len == new_rule_len:
                _logger.warning(
                    f"Replacing special case rule {rule} with {new_rule}"
                )
            else:
                rules_to_keep.append((rule_len, rule))

        # Add the new rule
        rules_to_keep.append((new_rule_len, new_rule))
        self._special_mapping_rules = rules_to_keep

        # Generate the mapping based on the reference dict.
        self._create_mapping()

    def map(
        self,
        w_dict: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = None,
        device: Optional[Union[torch.device, str]] = None
    ) -> OrderedDict[str, torch.Tensor]:
        d = OrderedDict()

        for layer_key in self._reference_dict:
            input_tensor = w_dict[layer_key]
            target_dtype, target_device = self._resolve_dtype_device(
                layer_key, dtype, device, input_tensor
            )

            # Check if tensor is 0-dimensional (scalar) or has empty shape
            c_shape = self._reference_dict[layer_key].shape
            if len(c_shape) == 0:
                # Handle scalar case
                t = self._reference_dict[layer_key]
                if t.size == 1:
                    d[layer_key] = self._map_func(input_tensor, self._mapping[layer_key], target_dtype, target_device)
                # If size is not 1, skip it (as in original code)
            else:
                # Normal case - just map the tensor directly
                d[layer_key] = self._map_func(input_tensor, self._mapping[layer_key], target_dtype, target_device)

        return d

    def map_diff(
        self,
        w_dict: OrderedDict[str, torch.Tensor],
        w_prev: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = None,
        device: Optional[Union[torch.device, str]] = None
    ) -> OrderedDict[str, torch.Tensor]:
        d = OrderedDict()

        for layer_key in self._reference_dict:
            diff_tensor = w_dict[layer_key] - w_prev[layer_key]
            target_dtype, target_device = self._resolve_dtype_device(
                layer_key, dtype, device, diff_tensor
            )

            # Check if tensor is 0-dimensional (scalar) or has empty shape
            c_shape = self._reference_dict[layer_key].shape
            if len(c_shape) == 0:
                # Handle scalar case
                t = self._reference_dict[layer_key]
                if t.size == 1:
                    d[layer_key] = self._map_func(diff_tensor, self._mapping[layer_key], target_dtype, target_device)
                # If size is not 1, skip it (as in original code)
            else:
                # Normal case - just map the tensor directly
                d[layer_key] = self._map_func(diff_tensor, self._mapping[layer_key], target_dtype, target_device)

        return d

    def get_mapping(self):
        return self._mapping

    def demap(
        self,
        vector: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = "ref",
        device: Optional[Union[torch.device, str]] = "ref"
    ) -> OrderedDict[str, torch.Tensor]:
        reshaped_dict = OrderedDict()

        for layer_key in self._reference_dict:
            target_dtype, target_device = self._resolve_dtype_device(
                layer_key, dtype, device, input_tensor=None
            )
            reshaped_dict[layer_key] = self.demap_func(
                vector[layer_key],
                self._mapping[layer_key],
                layer_key,
                target_dtype,
                target_device
            )

        return reshaped_dict

    def demap_single_layer(
        self,
        layer_key: str,
        vector: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = "ref",
        device: Optional[Union[torch.device, str]] = "ref"
    ) -> torch.Tensor:
        if layer_key not in self._reference_dict:
            raise RuntimeError(
                f"Layer {layer_key}, is not a layer in the reference dict.")

        target_dtype, target_device = self._resolve_dtype_device(
            layer_key, dtype, device, input_tensor=None
        )
        return self.demap_func(
            vector[layer_key],
            self._mapping[layer_key],
            layer_key,
            target_dtype,
            target_device
        )

    def demap_diff(
        self,
        vector: OrderedDict[str, torch.Tensor],
        w_to_add: OrderedDict[str, torch.Tensor],
        dtype: Optional[Union[torch.dtype, str]] = "ref",
        device: Optional[Union[torch.device, str]] = "ref"
    ) -> OrderedDict[str, torch.Tensor]:
        reshaped_dict = self.demap(vector, dtype, device)
        for layer_key in self._reference_dict:
            reshaped_dict[layer_key] += w_to_add[layer_key]

        return reshaped_dict

    def export_config(self, d: Optional[dict] = None) -> dict:
        d = super().export_config(d)
        a = []
        for b in self._special_mapping_rules:
            a.append(f"{b[0]}:{b[1]}")
        d["special rules"] = ",".join(a)
        return d

class MapEachLayerToVector(MapEachLayerToShape):

    @property
    def _min_output_dims(self):
        return 1

    def _create_generic_mapping(self, shape):
        return tuple([0 for i in range(len(shape))])

    def export_config(self, d: Optional[dict] = None) -> dict:
        d = super().export_config(d)
        d["method"] = "MapEachLayerToVector"
        return d


class MapEachLayerToMatrix(MapEachLayerToShape):

    @property
    def _min_output_dims(self):
        return 2

    def __init__(self, reference_dict: OrderedDict[str, torch.Tensor]):
        super().__init__(reference_dict)

        # self._convname = "IOHW"
        # self.conv_shape = (0,0,1,1)
        self.add_special_mapping_rule((0,0,1,1))

    def _create_generic_mapping(self, shape):
        axis_spec = [0] + [1 for i in range(len(shape)-1)]
        axis_spec = tuple(axis_spec)
        return axis_spec

    def export_config(self, d: Optional[dict] = None) -> dict:
        d = super().export_config(d)
        d["method"] = "MapEachLayerToMatrix"
        return d