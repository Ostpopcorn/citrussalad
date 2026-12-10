"""Datasets of many small files kept in one zip, for systems that limit the number of files."""
import io
import os
import posixpath
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Iterable

import PIL.Image
from torchvision import datasets
from torchvision.datasets.utils import check_integrity, download_file_from_google_drive, download_url

_CELEBA_ARCHIVE = "img_align_celeba.zip"
_CELEBA_IMAGE_FOLDER = "img_align_celeba"

_OXFORD_ARCHIVE = "oxford-iiit-pet.zip"
_OXFORD_SPLITS = ("trainval", "test")
# The trees also hold ._* metadata files, and XML annotations no target type reads.
_OXFORD_ENTRY = re.compile(r"images/(?!\._)[^/]+\.jpg|annotations/trimaps/(?!\._)[^/]+\.png")


class _ZipReader:
    """Reads the entries of a zip through one handle per process."""

    def __init__(self, path: str | Path):
        self._path = path
        self._zip = None
        self._pid = None

    def read(self, name: str) -> bytes:
        # Forked processes share a handle's file position, which corrupts their reads.
        if self._pid != os.getpid():
            self._zip = zipfile.ZipFile(self._path)
            self._pid = os.getpid()
        return self._zip.read(name)

    def open_image(self, name: str) -> PIL.Image.Image:
        return PIL.Image.open(io.BytesIO(self.read(name)))

    def __getstate__(self):
        # Spawned workers pickle the dataset, and an open ZipFile cannot be pickled.
        return {"_path": self._path, "_zip": None, "_pid": None}


def write_stored_zip(entries: Iterable[tuple[str, bytes]], target: Path, required: set[str]) -> None:
    """Writes (name, content) pairs to an uncompressed zip, replacing target when complete.

    Raises ValueError, leaving target as it is, when a name in required is not among the
    entries or an entry does not read back intact.
    """
    from tqdm import tqdm

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as out:
            for name, content in tqdm(entries, desc=f"Packing {target.name}"):
                out.writestr(name, content)
        with zipfile.ZipFile(tmp) as packed:
            missing = required.difference(packed.namelist())
            if missing:
                raise ValueError(f"{len(missing)} entries are missing, such as {min(missing)}")
            corrupt = packed.testzip()
            if corrupt is not None:
                raise ValueError(f"{corrupt} is corrupt in the packed zip")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _oxford_entries_in_folders(base: Path):
    for folder, pattern in (("images", "*.jpg"), ("annotations/trimaps", "*.png")):
        for file in sorted((base / folder).glob(pattern)):
            name = f"{folder}/{file.name}"
            if _OXFORD_ENTRY.fullmatch(name):
                yield name, file.read_bytes()


def _oxford_entries_in_tars(base: Path):
    for archive in ("images.tar.gz", "annotations.tar.gz"):
        with tarfile.open(base / archive, "r|gz") as tar:
            for member in tar:
                name = posixpath.normpath(member.name)
                if member.isfile() and _OXFORD_ENTRY.fullmatch(name):
                    yield name, tar.extractfile(member).read()


def _extract_oxford_split_lists(base: Path) -> None:
    wanted = {f"annotations/{split}.txt" for split in _OXFORD_SPLITS}
    with tarfile.open(base / "annotations.tar.gz", "r|gz") as tar:
        for member in tar:
            name = posixpath.normpath(member.name)
            if member.isfile() and name in wanted:
                (base / name).parent.mkdir(exist_ok=True)
                (base / name).write_bytes(tar.extractfile(member).read())


def pack_oxford_pets(base: str | Path) -> Path:
    """Packs the images and trimaps of an Oxford Pets folder into one uncompressed zip.

    They are read from base/images and base/annotations/trimaps if base/images exists,
    otherwise from the archives images.tar.gz and annotations.tar.gz without extracting
    them. The split lists stay in base/annotations. The sources are left as they are.
    """
    base = Path(base)
    lists = [base / "annotations" / f"{split}.txt" for split in _OXFORD_SPLITS]
    if not all(file.is_file() for file in lists):
        _extract_oxford_split_lists(base)

    required = set()
    for file in lists:
        for line in file.read_text().splitlines():
            image_id = line.split()[0]
            required.update({f"images/{image_id}.jpg", f"annotations/trimaps/{image_id}.png"})

    from_folders = (base / "images").is_dir()
    entries = _oxford_entries_in_folders(base) if from_folders else _oxford_entries_in_tars(base)
    target = base / _OXFORD_ARCHIVE
    write_stored_zip(entries, target, required)
    return target


class ZippedCelebA(datasets.CelebA):
    """torchvision's CelebA, reading the images from ``<root>/celeba/img_align_celeba.zip``.

    Entries are named ``img_align_celeba/<image>``, as in the official archive. Compressed
    and uncompressed zips both work; uncompressed ones read faster. Without the zip, the
    images are read from the folder ``<root>/celeba/img_align_celeba``. A download is kept
    as the zip and is not extracted.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        archive = self._path(_CELEBA_ARCHIVE)
        self._images_zip = _ZipReader(archive) if os.path.isfile(archive) else None

    def _path(self, name: str) -> str:
        return os.path.join(self.root, self.base_folder, name)

    def _has_images(self) -> bool:
        return (os.path.isfile(self._path(_CELEBA_ARCHIVE))
                or os.path.isdir(self._path(_CELEBA_IMAGE_FOLDER)))

    def _check_integrity(self) -> bool:
        for _, md5, filename in self.file_list:
            if filename != _CELEBA_ARCHIVE and not check_integrity(self._path(filename), md5):
                return False
        return self._has_images()

    def download(self) -> None:
        if self._check_integrity():
            return
        has_images = self._has_images()
        for file_id, md5, filename in self.file_list:
            if filename != _CELEBA_ARCHIVE or not has_images:
                download_file_from_google_drive(file_id, self._path(""), filename, md5)

    def _target(self, kind: str, index: int):
        match kind:
            case "attr":
                return self.attr[index, :]
            case "identity":
                return self.identity[index, 0]
            case "bbox":
                return self.bbox[index, :]
            case "landmarks":
                return self.landmarks_align[index, :]
        raise ValueError(f'Target type "{kind}" is not recognized.')

    def __getitem__(self, index: int):
        if self._images_zip is None:
            return super().__getitem__(index)

        X = self._images_zip.open_image(f"{_CELEBA_IMAGE_FOLDER}/{self.filename[index]}")
        if self.transform is not None:
            X = self.transform(X)

        target = [self._target(kind, index) for kind in self.target_type]
        if not target:
            return X, None
        target = tuple(target) if len(target) > 1 else target[0]
        if self.target_transform is not None:
            target = self.target_transform(target)
        return X, target


class ZippedOxfordPets(datasets.OxfordIIITPet):
    """torchvision's Oxford-IIIT Pet, reading from ``<root>/oxford-iiit-pet/oxford-iiit-pet.zip``.

    Entries are named ``images/<id>.jpg`` and ``annotations/trimaps/<id>.png``. Compressed
    and uncompressed zips both work; uncompressed ones read faster. The lists
    ``annotations/trainval.txt`` and ``annotations/test.txt`` stay outside the zip. Without
    the zip, the images and trimaps are read from their folders. A download is packed into
    the zip with :func:`pack_oxford_pets` and is not extracted.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        archive = self._base_folder / _OXFORD_ARCHIVE
        self._zip = _ZipReader(archive) if archive.is_file() else None

    def _check_exists(self) -> bool:
        lists = [self._anns_folder / f"{split}.txt" for split in _OXFORD_SPLITS]
        zipped = (self._base_folder / _OXFORD_ARCHIVE).is_file() and all(f.is_file() for f in lists)
        return zipped or super()._check_exists()

    def _download(self) -> None:
        if self._check_exists():
            return
        for url, md5 in self._RESOURCES:
            download_url(url, str(self._base_folder), md5=md5)
        pack_oxford_pets(self._base_folder)

    def _target(self, kind: str, idx: int):
        match kind:
            case "category":
                return self._labels[idx]
            case "binary-category":
                return self._bin_labels[idx]
            case "segmentation":
                return self._zip.open_image(f"annotations/trimaps/{self._segs[idx].name}")

    def __getitem__(self, idx: int):
        if self._zip is None:
            return super().__getitem__(idx)

        image = self._zip.open_image(f"images/{self._images[idx].name}").convert("RGB")
        target = [self._target(kind, idx) for kind in self._target_types]
        if not target:
            target = None
        elif len(target) == 1:
            target = target[0]
        else:
            target = tuple(target)
        if self.transforms:
            image, target = self.transforms(image, target)
        return image, target
