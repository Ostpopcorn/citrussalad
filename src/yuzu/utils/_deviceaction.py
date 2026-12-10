"""argparse helpers for selecting a ``torch.device`` from the command line."""

import argparse

import torch


def _cuda_device_with_most_free_memory() -> torch.device:
    """Return the CUDA device that currently has the most free memory."""
    if not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available on this machine")

    best_index = None
    best_free = -1
    for index in range(torch.cuda.device_count()):
        # mem_get_info reports (free, total) bytes for the given device.
        free, _total = torch.cuda.mem_get_info(index)
        if free > best_free:
            best_free = free
            best_index = index

    if best_index is None:
        raise ValueError("CUDA was requested but no CUDA devices were found")
    return torch.device(f"cuda:{best_index}")


def resolve_device(spec: str) -> torch.device:
    """Turn a device string into a validated ``torch.device``.

    ``"auto"`` (the recommended default) picks cuda when available, then mps,
    then cpu, and when it lands on cuda it selects the device with the most free
    memory. ``"cuda:best"`` is the explicit form that always picks the CUDA
    device with the most free memory. Any other value is passed straight to
    ``torch.device`` and then checked for availability so failures happen at
    parse time rather than on the first ``.to(device)`` call.
    """
    spec = spec.strip().lower()

    if spec == "auto":
        if torch.cuda.is_available():
            return _cuda_device_with_most_free_memory()
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if spec == "cuda:best":
        return _cuda_device_with_most_free_memory()

    try:
        device = torch.device(spec)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"'{spec}' is not a valid torch device: {exc}") from exc

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available on this machine")
        index = device.index if device.index is not None else 0
        count = torch.cuda.device_count()
        if index >= count:
            raise ValueError(f"CUDA device index {index} is out of range (found {count} device(s))")
    elif device.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise ValueError("MPS was requested but is not available on this machine")

    return device


class TorchDeviceAction(argparse.Action):
    """argparse action that stores the parsed value as a ``torch.device``.

    Usage::

        parser.add_argument(
            "--device",
            action=TorchDeviceAction,
            default="auto",
            help="Torch device to run on (auto, cpu, cuda, cuda:1, cuda:best, mps)",
        )

    The namespace attribute is always a resolved ``torch.device``, including
    when the argument falls back to its ``default``. Invalid or unavailable
    devices raise a normal ``argparse`` error at parse time.
    """

    def __init__(self, option_strings, dest, default="auto", metavar="DEVICE", **kwargs):
        # Resolve the default eagerly so the namespace holds a torch.device even
        # when the flag is not supplied on the command line.
        if isinstance(default, str):
            default = resolve_device(default)
        super().__init__(
            option_strings,
            dest,
            default=default,
            metavar=metavar,
            **kwargs,
        )

    def __call__(self, parser, namespace, values, option_string=None):
        try:
            device = resolve_device(values)
        except ValueError as exc:
            raise argparse.ArgumentError(self, str(exc)) from exc
        setattr(namespace, self.dest, device)


def add_torch_device_to_argparse(
    parser: argparse.ArgumentParser,
    flag: str = "--device",
    default: str = "auto",
    help: str = "Torch device to run on (auto, cpu, cuda, cuda:1, cuda:best, mps)",
) -> argparse.ArgumentParser:
    """Add a ``TorchDeviceAction`` device option to ``parser`` and return it.

    Returns the same parser so the call can be chained, e.g.::

        parser = add_torch_device_to_argparse(argparse.ArgumentParser())
        device = parser.parse_args().device  # a torch.device
    """
    parser.add_argument(
        flag,
        action=TorchDeviceAction,
        default=default,
        help=help,
    )
    return parser
