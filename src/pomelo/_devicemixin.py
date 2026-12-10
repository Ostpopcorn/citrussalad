from __future__ import annotations
from typing import Union
import torch


import copy as copy_module


class DeviceMixin:
    """Mixin class providing device management functionality."""

    def __init__(self) -> None:
        super().__init__()
        self._device: torch.device = torch.device('cpu')

    @property
    def device(self) -> torch.device:
        """Get the current device of the object."""
        return self._device

    @property
    def is_cuda(self) -> bool:
        """Check if the object is on a CUDA device."""
        return self._device.type == 'cuda'

    def to(self, device: Union[torch.device, str], non_blocking: bool = True, copy: bool = False) -> DeviceMixin:
        """Move the object to the specified device.

        Args:
            device: Target device (torch.device or str)
            non_blocking: If True, asynchronous copy to GPU if possible
            copy: If True, force a copy even if already on target device

        Returns:
            Self for method chaining (or a deep copy if copy=True)
        """
        if isinstance(device, str):
            device = torch.device(device)

        # If copy is True, create a deep copy and work with that
        obj = copy_module.deepcopy(self) if copy else self

        obj._device = device

        # Collect all property names to exclude from setattr
        properties = {
            name for cls in type(obj).__mro__
            for name, attr in cls.__dict__.items()
            if isinstance(attr, property)
        }

        # Move all tensor attributes to the new device
        for attr_name in dir(obj):
            if attr_name.startswith('__') or attr_name in properties:
                continue
            attr = getattr(obj, attr_name, None)
            if isinstance(attr, DeviceMixin):
                getattr(obj, attr_name).to(device, non_blocking=non_blocking, copy=False)
            if isinstance(attr, torch.Tensor):
                setattr(obj, attr_name, attr.to(device, non_blocking=non_blocking, copy=False))

        return obj

    def cpu(self) -> DeviceMixin:
        """Move the object to CPU memory.

        Returns:
            Self for method chaining
        """
        return self.to('cpu')

    def cuda(self, device: Union[int, torch.device, None] = None, non_blocking: bool = False) -> DeviceMixin:
        """Move the object to CUDA memory.

        Args:
            device: CUDA device index (int) or torch.device.
                   If None, uses the current CUDA device.
            non_blocking: If True, asynchronous copy to GPU if possible

        Returns:
            Self for method chaining
        """
        if device is None:
            return self.to('cuda', non_blocking=non_blocking)
        elif isinstance(device, int):
            return self.to(f'cuda:{device}', non_blocking=non_blocking)
        else:
            return self.to(device, non_blocking=non_blocking)