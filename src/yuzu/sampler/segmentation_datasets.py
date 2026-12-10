import math
import random
from abc import abstractmethod
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

from ._image_cache import uint8_cache
from ._zipped_datasets import ZippedOxfordPets
from .base_sampler import (
    ImageSampler,
    SegmentationSampler,
    _iid_data_division,
    _shard_based_data_division,
)


class TorchVisionSegmentationSampler(SegmentationSampler, ImageSampler):
    """Base class for torchvision segmentation dataset samplers.

    Handles IID / non-IID data division, fraction subsampling, and agent shuffling.
    Subclasses implement dataset creation and supply per-image partition labels for
    non-IID sharding (e.g., breed index for Oxford Pets).
    """

    def __init__(
        self,
        number_of_agents: int,
        non_iid=False,
        image_size: int = 256,
        fraction_of_dataset: float = 1.0,
        *,
        data_path: str,
        download: bool = True,
        load: bool = True,
    ) -> None:
        self._image_size = image_size
        self._fraction_of_dataset = fraction_of_dataset
        self._data_path = data_path
        self._download = download
        super().__init__(number_of_agents, non_iid)
        if load:
            self.load()

    def _load(self):
        self._train = self._create_train_dataset()
        self._test = self._create_test_dataset()

    @abstractmethod
    def _create_train_dataset(self) -> Dataset:
        """Create and return the training dataset with transforms applied."""
        pass

    @abstractmethod
    def _create_test_dataset(self) -> Dataset:
        """Create and return the test dataset with transforms applied."""
        pass

    @abstractmethod
    def _get_train_partition_labels(self) -> np.ndarray:
        """Return a per-image integer array used for non-IID sharding.

        For example, breed index for Oxford Pets. Length must match len(_train).
        """
        pass

    @property
    def feature_space(self):
        return (self.num_channels, self._image_size, self._image_size)

    @property
    def image_size(self):
        return (self._image_size, self._image_size)

    @property
    def num_channels(self):
        return 3  # all currently supported datasets are RGB

    def get_train_datasets(self):
        self.load()
        if self._fraction_of_dataset < 1.0:
            n = math.ceil(len(self._train) * self._fraction_of_dataset)
            indices = torch.randperm(len(self._train))[:n]
            train_data = Subset(self._train, indices)
        else:
            train_data = self._train
            indices = None

        if self.iid:
            dict_users = _iid_data_division(len(train_data), self.number_of_agents)
        else:
            labels = self._get_train_partition_labels()
            if indices is not None:
                labels = labels[indices.numpy()]
            dict_users = _shard_based_data_division(
                len(train_data),
                self.number_of_agents,
                self.number_of_partition_labels_per_agent,
                labels,
            )

        datasets_list = [Subset(train_data, dict_users[i]) for i in range(self.number_of_agents)]
        ll = list(range(self.number_of_agents))
        random.shuffle(ll)
        return [datasets_list[i] for i in ll]

    def get_test_dataset(self):
        self.load()
        return Subset(self._test, np.arange(len(self._test)))


class _CachedSegmentation(Dataset):
    """Images and trimaps from uint8 arrays of shape (N, 3, H, W) and (N, 1, H, W)."""

    def __init__(self, images: np.ndarray, masks: np.ndarray, mean: tuple, std: tuple):
        self._images = images
        self._masks = masks
        self._mean = mean
        self._std = std

    def __len__(self):
        return len(self._images)

    def __getitem__(self, idx):
        # The conversions ToTensor, Normalize and the mask transform make, so the items
        # equal the decoded ones exactly.
        image = torch.from_numpy(np.array(self._images[idx])).to(torch.get_default_dtype())
        image = transforms.functional.normalize(image.div(255), self._mean, self._std)
        mask = torch.from_numpy(np.array(self._masks[idx, 0])).long() - 1
        return image, mask


class OxfordPets(TorchVisionSegmentationSampler):
    """Oxford-IIIT Pet Dataset for image segmentation.

    Each image is paired with a trimap segmentation mask:
        0 = foreground (pet)
        1 = background
        2 = boundary

    Non-IID partitioning is by breed. The dataset contains 37 breeds, so
    ``non_iid=N`` means each agent receives data from at most N breeds.

    Args:
        number_of_agents: Number of federated agents.
        non_iid: False = IID, True = ~12 breeds/agent, int N = exactly N breeds/agent.
        image_size: Both images and masks are resized to image_size × image_size.
        fraction_of_dataset: Use this fraction of the training split.
        data_path: Directory where data is stored / downloaded. Images and masks are
            read from ``oxford-iiit-pet/oxford-iiit-pet.zip`` if it exists (see
            pack_oxford_pets.py), otherwise from their folders.
        download: Auto-download if data is not present. The download is packed into
            the zip and is not extracted.
        cache: Decode the images and masks once into ``<data_path>/cache`` (1.9 GB
            at 256x256) and read them from there. The items are identical either way.
        load: Read the data now. With False only the settings are kept, and the
            data is read by load() or when first used.
    """

    _image_mean = (0.485, 0.456, 0.406)  # ImageNet statistics
    _image_std = (0.229, 0.224, 0.225)

    def __init__(
        self,
        number_of_agents: int,
        non_iid=False,
        image_size: int = 256,
        fraction_of_dataset: float = 1.0,
        *,
        data_path: str = "./data/oxford_pets/",
        download: bool = True,
        cache: bool = True,
        load: bool = True,
    ) -> None:
        # Read by _create_train/test_dataset, which super().__init__() calls unless
        # load=False.
        self._cache = cache
        super().__init__(
            number_of_agents,
            non_iid,
            image_size,
            fraction_of_dataset,
            data_path=data_path,
            download=download,
            load=load,
        )

    def _create_train_dataset(self) -> Dataset:
        image_transform = transforms.Compose([
            transforms.Resize((self._image_size, self._image_size)),
            transforms.ToTensor(),
            transforms.Normalize(self._image_mean, self._image_std),
        ])
        mask_transform = transforms.Compose([
            transforms.Resize(
                (self._image_size, self._image_size),
                interpolation=transforms.InterpolationMode.NEAREST,
            ),
            transforms.Lambda(
                lambda m: torch.as_tensor(np.array(m), dtype=torch.long) - 1
            ),
        ])
        dataset = ZippedOxfordPets(
            self._data_path,
            split="trainval",
            target_types="segmentation",
            download=self._download,
            transform=image_transform,
            target_transform=mask_transform,
        )
        self._train_labels = np.array(dataset._labels)
        return self._cached(dataset, "trainval") if self._cache else dataset

    def _create_test_dataset(self) -> Dataset:
        image_transform = transforms.Compose([
            transforms.Resize((self._image_size, self._image_size)),
            transforms.ToTensor(),
            transforms.Normalize(self._image_mean, self._image_std),
        ])
        mask_transform = transforms.Compose([
            transforms.Resize(
                (self._image_size, self._image_size),
                interpolation=transforms.InterpolationMode.NEAREST,
            ),
            transforms.Lambda(
                lambda m: torch.as_tensor(np.array(m), dtype=torch.long) - 1
            ),
        ])
        dataset = ZippedOxfordPets(
            self._data_path,
            split="test",
            target_types="segmentation",
            download=self._download,
            transform=image_transform,
            target_transform=mask_transform,
        )
        return self._cached(dataset, "test") if self._cache else dataset

    def _cached(self, dataset: Dataset, split: str) -> Dataset:
        """The items of dataset, a split of Oxford Pets, with the images and masks
        decoded once."""
        size = self._image_size

        def decoder():
            return ZippedOxfordPets(
                self._data_path,
                split=split,
                target_types="segmentation",
                transform=transforms.Compose([
                    transforms.Resize((size, size)),
                    transforms.PILToTensor(),
                ]),
                target_transform=transforms.Compose([
                    transforms.Resize((size, size),
                                      interpolation=transforms.InterpolationMode.NEAREST),
                    transforms.PILToTensor(),
                ]),
            )

        folder = Path(self._data_path) / "cache"
        n = len(dataset)
        images, masks = uint8_cache(
            [folder / f"{split}_{size}_images.npy", folder / f"{split}_{size}_masks.npy"],
            [(n, 3, size, size), (n, 1, size, size)], decoder)
        return _CachedSegmentation(images, masks, self._image_mean, self._image_std)

    def _get_train_partition_labels(self) -> np.ndarray:
        return self._train_labels

    @property
    def num_mask_classes(self) -> int:
        return 3  # foreground, background, boundary

    @property
    def number_of_partition_classes(self) -> int:
        return 37  # number of pet breeds

    def export_config(self) -> dict:
        d = super().export_config()
        d["dataset"] = "oxford_pets"
        d["image_size"] = self._image_size
        d["fraction_of_dataset"] = self._fraction_of_dataset
        return d


class VOC2012(TorchVisionSegmentationSampler):
    """PASCAL VOC 2012 segmentation dataset.

    Masks contain 21 classes (0 = background, 1–20 = object classes).
    Pixels with value 255 are void/boundary — pass ``ignore_index=255``
    to your loss criterion.

    Non-IID partitioning uses the dominant foreground class per image (20 classes).
    ``non_iid=N`` means each agent receives images dominated by at most N object classes.

    Args:
        number_of_agents: Number of federated agents.
        non_iid: False = IID, True = ~6 classes/agent, int N = exactly N classes/agent.
        image_size: Images and masks are resized to image_size × image_size.
        fraction_of_dataset: Use this fraction of the training split.
        data_path: Directory where data is stored / downloaded.
        download: Auto-download if data is not present.
        load: Read the data now. With False only the settings are kept, and the
            data is read by load() or when first used.
    """

    _image_mean = (0.485, 0.456, 0.406)  # ImageNet statistics
    _image_std = (0.229, 0.224, 0.225)

    def __init__(
        self,
        number_of_agents: int,
        non_iid=False,
        image_size: int = 256,
        fraction_of_dataset: float = 1.0,
        *,
        data_path: str = "./data/voc2012/",
        download: bool = True,
        load: bool = True,
    ) -> None:
        super().__init__(
            number_of_agents,
            non_iid,
            image_size,
            fraction_of_dataset,
            data_path=data_path,
            download=download,
            load=load,
        )

    def _image_transform(self):
        return transforms.Compose([
            transforms.Resize((self._image_size, self._image_size)),
            transforms.ToTensor(),
            transforms.Normalize(self._image_mean, self._image_std),
        ])

    def _mask_transform(self):
        return transforms.Compose([
            transforms.Resize(
                (self._image_size, self._image_size),
                interpolation=transforms.InterpolationMode.NEAREST,
            ),
            transforms.Lambda(
                lambda m: torch.as_tensor(np.array(m), dtype=torch.long)
            ),
        ])

    def _create_train_dataset(self) -> Dataset:
        return datasets.VOCSegmentation(
            self._data_path,
            year="2012",
            image_set="train",
            download=self._download,
            transform=self._image_transform(),
            target_transform=self._mask_transform(),
        )

    def _create_test_dataset(self) -> Dataset:
        return datasets.VOCSegmentation(
            self._data_path,
            year="2012",
            image_set="val",
            download=self._download,
            transform=self._image_transform(),
            target_transform=self._mask_transform(),
        )

    def _get_train_partition_labels(self) -> np.ndarray:
        from PIL import Image as PILImage
        labels = []
        for mask_path in self._train.masks:
            mask = np.array(PILImage.open(mask_path))
            valid = mask[(mask != 0) & (mask != 255)]
            labels.append(int(np.bincount(valid).argmax()) if len(valid) > 0 else 0)
        return np.array(labels)

    @property
    def num_mask_classes(self) -> int:
        return 21

    @property
    def number_of_partition_classes(self) -> int:
        return 20  # 20 foreground object classes

    def export_config(self) -> dict:
        d = super().export_config()
        d["dataset"] = "voc2012"
        d["image_size"] = self._image_size
        d["fraction_of_dataset"] = self._fraction_of_dataset
        return d
