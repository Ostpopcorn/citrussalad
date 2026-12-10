"""Decoded images stored as uint8 arrays on disk, so a sampler decodes every file once."""
import functools
import os
import uuid
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

_BATCH_SIZE = 64
# Every worker imports torch, which costs a few hundred MB of memory.
_MAX_WORKERS = 8


def _num_workers() -> int:
    # The cores this process may run on; under Slurm, the ones given to the job.
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _collate(num_fields: int, batch: list) -> list[torch.Tensor]:
    return [torch.stack([item[k] for item in batch]) for k in range(num_fields)]


def _load(file: Path, shape: tuple) -> np.ndarray | None:
    """The array in file, memory-mapped, if it is uint8 of this shape; else None."""
    try:
        array = np.load(file, mmap_mode="r")
    except (OSError, ValueError):
        return None
    if array.dtype != np.uint8 or array.shape != shape:
        return None
    return array


def _write(files: list[Path], shapes: list[tuple], loader: DataLoader) -> None:
    # Only the list refers to the maps, so clearing it closes them, also when a traceback
    # keeps this frame alive: Windows can neither move nor delete a mapped file.
    arrays = []
    try:
        for file, shape in zip(files, shapes):
            arrays.append(np.lib.format.open_memmap(file, mode="w+", dtype=np.uint8,
                                                    shape=shape))
        start = 0
        for fields in loader:
            for k, field in enumerate(fields):
                # Assigning would broadcast e.g. a single-channel image over three channels.
                if tuple(field.shape[1:]) != arrays[k].shape[1:]:
                    raise ValueError(f"Decoded items have shape {tuple(field.shape[1:])}, "
                                     f"the cache expects {arrays[k].shape[1:]}")
                arrays[k][start:start + len(field)] = field.numpy()
            start += len(fields[0])
        for k in range(len(arrays)):
            arrays[k].flush()
    finally:
        arrays.clear()


def _build(files: list[Path], shapes: list[tuple], decoder: Callable[[], Dataset]) -> None:
    from tqdm import tqdm

    dataset = decoder()
    if len(dataset) != shapes[0][0]:
        raise ValueError(f"The decoder has {len(dataset)} items, the cache expects {shapes[0][0]}")
    num_workers = min(_num_workers(), _MAX_WORKERS)
    # A generator of its own: the loader draws a seed even without shuffling, and a run
    # that builds the cache must continue from the same global RNG state as one that reads it.
    loader = DataLoader(dataset, batch_size=_BATCH_SIZE, shuffle=False,
                        num_workers=num_workers if num_workers > 1 else 0,
                        collate_fn=functools.partial(_collate, len(files)),
                        generator=torch.Generator())

    # Several jobs may build the same cache at once, also on different machines sharing
    # the folder: each writes its own files and moves them into place when complete.
    tmp_files = [file.with_name(f"{file.name}.{uuid.uuid4().hex[:8]}.tmp") for file in files]
    files[0].parent.mkdir(parents=True, exist_ok=True)
    try:
        _write(tmp_files, shapes, tqdm(loader, desc=f"Caching {files[0].name}"))
        for tmp_file, file in zip(tmp_files, files):
            os.replace(tmp_file, file)
    finally:
        for tmp_file in tmp_files:
            tmp_file.unlink(missing_ok=True)


def uint8_cache(files: list[Path], shapes: list[tuple],
                decoder: Callable[[], Dataset]) -> list[np.ndarray]:
    """Read-only memory-mapped arrays of the given shapes, one per file.

    Field k of item i of the dataset decoder() returns is a uint8 tensor that ends up
    as row i of array k. The arrays are read from files when every file holds one of
    the expected shape; otherwise decoder() is decoded once, in parallel, and all files
    are written anew. The pixels are not compared, so delete the files when the
    images change.
    """
    arrays = [_load(file, shape) for file, shape in zip(files, shapes)]
    if any(array is None for array in arrays):
        # Drop the maps of the files that are about to be replaced.
        del arrays
        _build(files, shapes, decoder)
        arrays = [_load(file, shape) for file, shape in zip(files, shapes)]
        if any(array is None for array in arrays):
            raise RuntimeError(f"{files[0].parent} does not hold the cache just written to it")
    return arrays
