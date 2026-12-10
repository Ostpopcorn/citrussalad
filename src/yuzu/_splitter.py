from __future__ import annotations
import torch
import warnings

from typing import Any, Callable, Iterator, OrderedDict

_torch_dict_type = OrderedDict[str, Any]


class TensorProxy:
    """Lightweight proxy object that stores only essential tensor attributes."""
    def __init__(self, tensor, name: str | None = None, trainable: bool | None = None):
        self.name = name
        self.shape = tensor.shape
        self.dtype = tensor.dtype
        self.device = tensor.device
        self.ndim = len(tensor.shape)
        self.size = tensor.numel()
        # If trainable is not explicitly provided, check if tensor has requires_grad
        if trainable is None:
            self.trainable = getattr(tensor, 'requires_grad', None)
        else:
            self.trainable = trainable


_proxy_dict_type = OrderedDict[str, TensorProxy]
_separator_func_type = Callable[[str, TensorProxy], bool]

class Splitter:
    REMAINDER = "remainder"
    TensorProxy = TensorProxy
    
    def __init__(self, reference_dict: _torch_dict_type | Iterator[tuple[str, Any]]):
        """
        Initializes the Splitter with a reference dictionary or named_parameters iterator.
        Allows registering conditions for groups.

        Args:
            reference_dict: Either an OrderedDict[str, Tensor] (state_dict) or
                          an iterator from model.named_parameters()
        """
        # Convert reference dict to use lightweight proxy objects to save memory
        self._reference_dict: _proxy_dict_type = OrderedDict()

        # Check if it's a dict-like object (has .items() method) or an iterator
        if hasattr(reference_dict, 'items'):
            # It's a dict-like object (state_dict)
            warnings.warn(
                "Splitter initialized with state_dict. Consider using model.named_parameters() "
                "instead to preserve trainable/requires_grad information.",
                UserWarning,
                stacklevel=2
            )
            for key, tensor in reference_dict.items():
                self._reference_dict[key] = TensorProxy(tensor, name=key)
        else:
            # It's an iterator - convert to list to inspect and validate
            items = list(reference_dict)

            if not items:
                raise ValueError("Empty iterator provided to Splitter")

            # Check if user passed parameters() instead of named_parameters()
            first_item = items[0]
            if not isinstance(first_item, tuple):
                raise TypeError(
                    "Expected named_parameters() iterator yielding (name, param) tuples, "
                    "but got parameters() iterator yielding only parameters. "
                    "Use model.named_parameters() instead of model.parameters()"
                )

            # Validate tuple structure
            if len(first_item) != 2 or not isinstance(first_item[0], str):
                raise TypeError(
                    "Expected iterator yielding (name, param) tuples where name is a string. "
                    "Use model.named_parameters()"
                )

            # Process the named parameters
            for key, param in items:
                self._reference_dict[key] = TensorProxy(param, name=key)

        self.groups: OrderedDict[str, _separator_func_type] = OrderedDict()
        self._i = 0

    def register_group(self, pattern_func: _separator_func_type, name=None):
        """
        Registers a function that determines group membership based on a key.
        """
        if name == None:
            name = str(self._i)
            self._i += 1

        self.groups[name] = pattern_func

    def split(self, parameter_dict: _torch_dict_type) -> OrderedDict[str,_torch_dict_type]:
        """
        Splits the parameter dictionary into groups based on registered conditions.
        """
        param_keys = list(parameter_dict)
        outputs: OrderedDict[str,_torch_dict_type] = OrderedDict()
        for key in self.groups:
            outputs[key] = OrderedDict()
        outputs[self.REMAINDER] = OrderedDict()

        for key in self._reference_dict:
            if key not in param_keys:
                raise KeyError(
                    f"Given parameter dict does not have key '{key}'")
            param_keys.remove(key)
            found_match = False

            for group_name in self.groups:
                f = self.groups[group_name]
                if f(key, self._reference_dict[key]):
                    outputs[group_name][key] = parameter_dict[key]
                    found_match = True
                    break

            if not found_match:
                outputs[self.REMAINDER][key] = parameter_dict[key]

        return outputs

    def combine(self, groups: OrderedDict[str,_torch_dict_type]) -> _torch_dict_type:
        """
        Combines grouped dictionaries back into a single dictionary.
        Ensures all required keys are present.
        """
        if len(groups) != len(self.groups) + 1:
            raise ValueError(
                "Number of provided groups does not match the registered groups.")

        combined = OrderedDict()
        for key in self._reference_dict:
            found = False
            for group_key in groups:
                if key in groups[group_key]:
                    found = True
                    combined[key] = groups[group_key][key]
            if not found:
                raise ValueError(f"Did not find key in any group: {key}")

        return combined
    
    def export_config(self) -> dict[str, list[tuple[str, list[int]]]]:
        """
        Exports the configuration by splitting the reference dictionary
        and returning shape information for each layer in each group.

        Returns:
            OrderedDict mapping group names to lists of (layer_key, shape) tuples.
        """
        split_groups = self.split(self._reference_dict)

        config: dict[str, list[tuple[str, list[int]]]] = {}
        for group_name, layers in split_groups.items():
            config[group_name] = [
                (layer_key, list(layers[layer_key].shape))
                for layer_key in layers
            ]

        return config