import math
import random
from pathlib import Path
from typing import Union
from ._zipped_datasets import ZippedCelebA
from ._image_cache import uint8_cache
from .base_sampler import ClassificationSampler, ImageSampler, _iid_data_division, \
    _label_sorted_data_division, _shard_based_data_division
from torchvision import datasets, transforms
from torch.utils.data import Subset, Dataset
import torch
import numpy as np

from abc import abstractmethod


class AutoencoderDataset(Dataset):
    """Wraps a dataset to return (data, data) instead of (data, label)"""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data, _ = self.dataset[idx]
        return data, data


class TorchVisionSampler(ClassificationSampler, ImageSampler):
    """Base class for torchvision dataset samplers"""

    def __init__(self,
                 number_of_agents: int,
                 non_iid: Union[bool, int] = False,
                 fraction_of_dataset: float = 1.0,
                 *,
                 data_path: str,
                 download: bool = True,
                 for_autoencoder: bool = False,
                 load: bool = True) -> None:
        super().__init__(number_of_agents=number_of_agents, non_iid=non_iid)

        self._fraction_of_dataset = fraction_of_dataset
        self._data_path = data_path
        self._download = download
        self._for_autoencoder = for_autoencoder
        if load:
            self.load()

    def _load(self):
        # Subclass creates the datasets
        self._train = self._create_train_dataset()
        self._test = self._create_test_dataset()

    @abstractmethod
    def _create_train_dataset(self):
        """Create and return training dataset with transforms"""
        pass

    @abstractmethod
    def _create_test_dataset(self):
        """Create and return test dataset with transforms"""
        pass

    @abstractmethod
    def _get_train_targets(self):
        """Return training targets for non-IID division"""
        pass

    @property
    def fraction_of_dataset(self):
        return self._fraction_of_dataset

    @fraction_of_dataset.setter
    def fraction_of_dataset(self, new_value):
        if not (0 <= new_value <= 1):
            raise Exception(f"Fraction must be between 0 and 1, given {new_value}")
        self._fraction_of_dataset = new_value

    def get_train_datasets(self):
        """Common implementation for all torchvision datasets"""
        self.load()
        # Apply fraction subsetting if needed
        if self.fraction_of_dataset < 1.0:
            num_samples = math.ceil(len(self._train) * self.fraction_of_dataset)
            indices = torch.randperm(len(self._train))[:num_samples]
            train_data = Subset(self._train, indices)
        else:
            train_data = self._train
            indices = None

        # Divide data IID or non-IID
        if self.iid:
            self.dict_users = _iid_data_division(len(train_data), self.number_of_agents)
        else:
            targets = self._get_train_targets()
            if indices is not None:
                targets = targets[indices.numpy()]
            self.dict_users = _shard_based_data_division(
                len(train_data),
                self.number_of_agents,
                self.number_of_labels_per_dataset,
                targets
            )

        super().get_train_datasets()

        # Create dataset list
        datasets = [Subset(train_data, indices=self.dict_users[i])
                   for i in range(self.number_of_agents)]

        # Apply autoencoder wrapper if needed
        if self._for_autoencoder:
            datasets = [AutoencoderDataset(ds) for ds in datasets]

        # Shuffle order (matching current Mnist behavior)
        ll = list(range(self.number_of_agents))
        random.shuffle(ll)
        return [datasets[i] for i in ll]

    def get_test_dataset(self):
        """Common implementation for all torchvision datasets"""
        self.load()
        super().get_test_dataset()
        test_ds = Subset(self._test, indices=np.arange(len(self._test)))

        if self._for_autoencoder:
            test_ds = AutoencoderDataset(test_ds)

        return test_ds


class Mnist(TorchVisionSampler):
    def __init__(self,
                 number_of_agents: int,
                 non_iid: Union[bool, int] = False,
                 fraction_of_dataset: float = 1.0,
                 *,
                 data_path: str = './data/mnist/',
                 download: bool = True,
                 for_autoencoder: bool = False,
                 load: bool = True) -> None:
        super().__init__(
            number_of_agents=number_of_agents,
            non_iid=non_iid,
            fraction_of_dataset=fraction_of_dataset,
            data_path=data_path,
            download=download,
            for_autoencoder=for_autoencoder,
            load=load
        )

    def _create_train_dataset(self):
        trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        return datasets.MNIST(
            self._data_path,
            train=True,
            download=self._download,
            transform=trans
        )

    def _create_test_dataset(self):
        trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        return datasets.MNIST(
            self._data_path,
            train=False,
            download=self._download,
            transform=trans
        )

    def _get_train_targets(self):
        return self._train.targets.numpy()

    def _load(self):
        super()._load()
        self._check("feature space", self.feature_space, list(self._test.data.shape[1:]))

    @property
    def feature_space(self):
        return [28, 28]

    @property
    def number_of_classes(self):
        return 10

    def export_config(self):
        d = super().export_config()
        d["dataset"] = "mnist"
        d["fraction_of_dataset"] = self.fraction_of_dataset
        return d


class FashionMnist(TorchVisionSampler):
    def __init__(self,
                 number_of_agents: int,
                 non_iid: Union[bool, int] = False,
                 fraction_of_dataset: float = 1.0,
                 *,
                 data_path: str = './data/fmnist/',
                 download: bool = True,
                 for_autoencoder: bool = False,
                 load: bool = True) -> None:
        super().__init__(
            number_of_agents=number_of_agents,
            non_iid=non_iid,
            fraction_of_dataset=fraction_of_dataset,
            data_path=data_path,
            download=download,
            for_autoencoder=for_autoencoder,
            load=load
        )

    def _create_train_dataset(self):
        trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        return datasets.FashionMNIST(
            self._data_path,
            train=True,
            download=self._download,
            transform=trans
        )

    def _create_test_dataset(self):
        trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        return datasets.FashionMNIST(
            self._data_path,
            train=False,
            download=self._download,
            transform=trans
        )

    def _get_train_targets(self):
        return self._train.targets.numpy()

    def _load(self):
        super()._load()
        self._check("feature space", self.feature_space, list(self._test.data.shape[1:]))

    @property
    def feature_space(self):
        return [28, 28]

    @property
    def number_of_classes(self):
        return 10

    def export_config(self):
        d = super().export_config()
        d["dataset"] = "fmnist"
        d["fraction_of_dataset"] = self.fraction_of_dataset
        return d

class CIFAR10(TorchVisionSampler):
    def __init__(self,
                 number_of_agents: int,
                 non_iid: Union[bool, int] = False,
                 fraction_of_dataset: float = 1.0,
                 *,
                 data_path: str = './data/cifar10/',
                 download: bool = True,
                 for_autoencoder: bool = False,
                 load: bool = True) -> None:
        super().__init__(
            number_of_agents=number_of_agents,
            non_iid=non_iid,
            fraction_of_dataset=fraction_of_dataset,
            data_path=data_path,
            download=download,
            for_autoencoder=for_autoencoder,
            load=load
        )

    def _create_train_dataset(self):
        data_mean = (0.4914, 0.4822, 0.4465)
        data_stddev = (0.2023, 0.1994, 0.2010)

        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_stddev),
        ])

        return datasets.CIFAR10(
            root=self._data_path,
            train=True,
            download=self._download,
            transform=transform_train
        )

    def _create_test_dataset(self):
        data_mean = (0.4914, 0.4822, 0.4465)
        data_stddev = (0.2023, 0.1994, 0.2010)

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_stddev),
        ])

        return datasets.CIFAR10(
            root=self._data_path,
            train=False,
            download=self._download,
            transform=transform_test
        )

    def _get_train_targets(self):
        return np.array(self._train.targets)

    def _load(self):
        super()._load()
        self._check("feature space", self.feature_space, list(self._test[0][0].shape))

    @property
    def feature_space(self):
        return [3, 32, 32]

    @property
    def number_of_classes(self):
        return 10

    def export_config(self):
        d = super().export_config()
        d["dataset"] = "cifar10"
        d["fraction_of_dataset"] = self.fraction_of_dataset
        return d


class CIFAR100(TorchVisionSampler):
    def __init__(self,
                 number_of_agents: int,
                 non_iid: Union[bool, int] = False,
                 fraction_of_dataset: float = 1.0,
                 *,
                 data_path: str = './data/cifar100/',
                 download: bool = True,
                 for_autoencoder: bool = False,
                 load: bool = True) -> None:
        super().__init__(
            number_of_agents=number_of_agents,
            non_iid=non_iid,
            fraction_of_dataset=fraction_of_dataset,
            data_path=data_path,
            download=download,
            for_autoencoder=for_autoencoder,
            load=load
        )

    def _create_train_dataset(self):
        data_mean = (0.5071, 0.4867, 0.4408)
        data_stddev = (0.2675, 0.2565, 0.2761)

        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_stddev),
        ])

        return datasets.CIFAR100(
            root=self._data_path,
            train=True,
            download=self._download,
            transform=transform_train
        )

    def _create_test_dataset(self):
        data_mean = (0.5071, 0.4867, 0.4408)
        data_stddev = (0.2675, 0.2565, 0.2761)

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_stddev),
        ])

        return datasets.CIFAR100(
            root=self._data_path,
            train=False,
            download=self._download,
            transform=transform_test
        )

    def _get_train_targets(self):
        return np.array(self._train.targets)

    def _load(self):
        super()._load()
        self._check("feature space", self.feature_space, list(self._test[0][0].shape))

    @property
    def feature_space(self):
        return [3, 32, 32]

    @property
    def number_of_classes(self):
        return 100

    def export_config(self):
        d = super().export_config()
        d["dataset"] = "cifar100"
        d["fraction_of_dataset"] = self.fraction_of_dataset
        return d


class CelebA(TorchVisionSampler):
    """CelebA large-scale face attributes dataset.

    Each image is paired with a float tensor of binary attribute labels.
    The ``attributes`` parameter selects which of the 40 attributes to predict;
    defaults to all 40.  Non-IID partitioning uses a single binary attribute
    (``partition_attribute``, default 31 = "Smiling") to shard agents.

    Args:
        number_of_agents: Number of federated agents.
        non_iid: False / 0 = IID.  True / 1 = pure non-IID (agents receive
            data from one binary value of the partition attribute).
            2 = soft non-IID (both values per agent).
        fraction_of_dataset: Use this fraction of the training split.
        attributes: Indices (0–39) of the attributes to predict.
            Defaults to all 40.
        partition_attribute: Index of the attribute used for non-IID sharding.
            Default 31 ("Smiling") has an approximately 50/50 split.
        data_path: Directory where data is stored / downloaded. Images are read
            from ``celeba/img_align_celeba.zip`` if it exists (see pack_celeba.py),
            otherwise from the folder ``celeba/img_align_celeba``.
        download: Auto-download if data is not present.  Note that
            torchvision's CelebA downloader relies on Google Drive and often
            hits rate limits — manual download may be required.
        load: Read the data now. With False only the settings are kept, and the
            data is read by load() or when first used.
    """

    def __init__(self,
                 number_of_agents: int,
                 non_iid: Union[bool, int] = False,
                 fraction_of_dataset: float = 1.0,
                 *,
                 attributes: list[int] = None,
                 partition_attribute: int = 31,
                 data_path: str = './data/celeba/',
                 download: bool = True,
                 load: bool = True) -> None:
        # Must be set before super().__init__() — ClassificationSampler reads
        # number_of_classes (uses _attributes) and TorchVisionSampler loads the data
        # unless load=False (_create_train/test_dataset uses _partition_attribute).
        self._attributes = list(range(40)) if attributes is None else list(attributes)
        self._partition_attribute = partition_attribute

        # Binary partition labels are 0 or 1 — at most 2 meaningful shards
        # per agent.  Convert non_iid=True to 1 so ClassificationSampler does
        # not compute 40 // 3 = 13 labels/agent from a binary label set.
        if non_iid is True:
            non_iid = 1

        super().__init__(
            number_of_agents=number_of_agents,
            non_iid=non_iid,
            fraction_of_dataset=fraction_of_dataset,
            data_path=data_path,
            download=download,
            for_autoencoder=False,
            load=load,
        )

    def _create_train_dataset(self):
        trans = transforms.Compose([
            transforms.CenterCrop(178),
            transforms.Resize(64),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        target_trans = transforms.Lambda(lambda t: t[self._attributes].float())
        return ZippedCelebA(
            root=self._data_path,
            split='train',
            target_type='attr',
            download=self._download,
            transform=trans,
            target_transform=target_trans,
        )

    def _create_test_dataset(self):
        trans = transforms.Compose([
            transforms.CenterCrop(178),
            transforms.Resize(64),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        target_trans = transforms.Lambda(lambda t: t[self._attributes].float())
        return ZippedCelebA(
            root=self._data_path,
            split='valid',
            target_type='attr',
            download=self._download,
            transform=trans,
            target_transform=target_trans,
        )

    def _get_train_targets(self):
        # .attr is the raw (N, 40) tensor — unaffected by target_transform.
        return self._train.attr[:, self._partition_attribute].numpy()

    @property
    def number_of_classes(self):
        return len(self._attributes)

    @property
    def feature_space(self):
        return [3, 64, 64]

    def export_config(self):
        d = super().export_config()
        d["dataset"] = "celeba"
        d["fraction_of_dataset"] = self.fraction_of_dataset
        d["attributes"] = self._attributes
        d["partition_attribute"] = self._partition_attribute
        return d


class _CachedCelebA(Dataset):
    """CelebA images from a uint8 array of shape (N, 3, H, W), with their labels."""

    def __init__(self, images: np.ndarray, labels: torch.Tensor):
        self._images = images
        self._labels = labels

    def __len__(self):
        return len(self._images)

    def __getitem__(self, idx):
        # The conversion ToTensor makes, so the items equal the decoded ones exactly.
        image = torch.from_numpy(np.array(self._images[idx])).to(torch.get_default_dtype())
        return image.div(255), self._labels[idx]


class CelebALeaf(CelebA):
    """CelebA smile classification, set up as in the LEAF benchmark.

    Matches LEAF's CelebA task: binary classification of the "Smiling"
    attribute on 84x84 images, keeping only celebrities with at least
    ``min_images_per_celebrity`` images and holding out ``test_fraction`` of
    each celebrity's images for the global test set. Unlike :class:`CelebA`,
    targets are class indices (0/1) for ``nn.CrossEntropyLoss``.

    LEAF treats each celebrity as one client and samples a few clients per
    round. Here every agent trains each round, so in the non-IID setting the
    celebrities are instead grouped into ``number_of_agents`` disjoint groups
    of whole celebrities. In the IID setting all training images are pooled and
    split evenly. The test set is identical in both settings.

    Args:
        number_of_agents: Number of federated agents.
        non_iid: False = IID, True = agents hold disjoint groups of celebrities.
        fraction_of_dataset: Use this fraction of the eligible celebrities.
        image_size: Images are resized to image_size x image_size (LEAF: 84).
        min_images_per_celebrity: Celebrities with fewer images are dropped (LEAF: 5).
        test_fraction: Fraction of each celebrity's images held out for testing
            (LEAF: 0.1). Every celebrity contributes at least one test image.
        seed: Seed for the per-celebrity train/test split, so the test set is
            the same across runs.
        data_path: Directory where data is stored / downloaded.
        download: Auto-download if data is not present.
        cache: Decode the images once into ``<data_path>/cache`` (4.3 GB at 84x84)
            and read them from there. The items are identical either way.
        load: Read the data now. With False only the settings are kept, and the
            data is read by load() or when first used.
    """

    _smiling_attribute = 31

    def __init__(self,
                 number_of_agents: int,
                 non_iid: Union[bool, int] = False,
                 fraction_of_dataset: float = 1.0,
                 *,
                 image_size: int = 84,
                 min_images_per_celebrity: int = 5,
                 test_fraction: float = 0.1,
                 seed: int = 42,
                 data_path: str = './data/celeba/',
                 download: bool = True,
                 cache: bool = True,
                 load: bool = True) -> None:
        # Must be set before super().__init__() — _create_train/test_dataset
        # read these, and super().__init__() loads the data unless load=False.
        self._image_size = image_size
        self._min_images = min_images_per_celebrity
        self._test_fraction = test_fraction
        self._seed = seed
        self._cache = cache

        super().__init__(
            number_of_agents=number_of_agents,
            non_iid=bool(non_iid),
            fraction_of_dataset=fraction_of_dataset,
            attributes=[self._smiling_attribute],
            partition_attribute=self._smiling_attribute,
            data_path=data_path,
            download=download,
            load=load,
        )

    def _split_by_celebrity(self):
        """Load all of CelebA and split each celebrity's images into train/test."""
        trans = transforms.Compose([
            transforms.Resize((self._image_size, self._image_size)),
            transforms.ToTensor(),
        ])
        attr = self._smiling_attribute
        self._full = ZippedCelebA(
            root=self._data_path,
            split='all',
            target_type='attr',
            download=self._download,
            transform=trans,
            target_transform=transforms.Lambda(lambda t: t[attr].long()),
        )
        # What the subsets index: _full itself, or its images read from the cache.
        self._images = self._cached_images() if self._cache else self._full

        # Group image indices by celebrity via one sort instead of a scan per celebrity.
        identities = self._full.identity.squeeze(1).numpy()
        order = np.argsort(identities, kind='stable')
        celebs, starts, counts = np.unique(identities[order],
                                           return_index=True, return_counts=True)

        rng = np.random.default_rng(self._seed)
        self._train_by_celebrity = {}
        test_indices = []
        for celeb, start, count in zip(celebs, starts, counts):
            if count < self._min_images:
                continue
            idx = rng.permutation(order[start:start + count])
            n_test = max(1, int(count * self._test_fraction))
            test_indices.append(idx[:n_test])
            self._train_by_celebrity[int(celeb)] = idx[n_test:]
        self._test_indices = np.concatenate(test_indices)

    def _cached_images(self) -> Dataset:
        """The images of _full decoded once, as _full's transform makes them, with the
        smiling labels."""
        size = self._image_size

        def decoder():
            return ZippedCelebA(
                root=self._data_path,
                split='all',
                target_type=[],
                transform=transforms.Compose([
                    transforms.Resize((size, size)),
                    transforms.PILToTensor(),
                ]),
            )

        images, = uint8_cache([Path(self._data_path) / "cache" / f"celeba_all_{size}.npy"],
                              [(len(self._full), 3, size, size)], decoder)
        return _CachedCelebA(images, self._full.attr[:, self._smiling_attribute].long())

    def _create_train_dataset(self):
        if not hasattr(self, '_train_by_celebrity'):
            self._split_by_celebrity()
        return Subset(self._images, np.concatenate(list(self._train_by_celebrity.values())))

    def _create_test_dataset(self):
        if not hasattr(self, '_test_indices'):
            self._split_by_celebrity()
        return Subset(self._images, self._test_indices)

    def _get_train_targets(self):
        return self._full.attr[self._train.indices, self._smiling_attribute].numpy()

    def get_train_datasets(self):
        self.load()
        celebs = list(self._train_by_celebrity)
        random.shuffle(celebs)
        if self.fraction_of_dataset < 1.0:
            celebs = celebs[:math.ceil(len(celebs) * self.fraction_of_dataset)]
        if len(celebs) < self.number_of_agents:
            raise ValueError(f"Only {len(celebs)} celebrities available, "
                             f"but number_of_agents={self.number_of_agents}.")

        if self.iid:
            pooled = np.concatenate([self._train_by_celebrity[c] for c in celebs])
            np.random.shuffle(pooled)
            groups = np.array_split(pooled, self.number_of_agents)
        else:
            # Whole celebrities per agent. Celebrities have similar image counts,
            # so equal-sized celebrity groups give roughly equal-sized agents.
            groups = [np.concatenate([self._train_by_celebrity[c] for c in part])
                      for part in np.array_split(np.array(celebs), self.number_of_agents)]

        return [Subset(self._images, g) for g in groups]

    @property
    def number_of_classes(self):
        return 2

    @property
    def feature_space(self):
        return [3, self._image_size, self._image_size]

    def export_config(self):
        d = super().export_config()
        # Partitioning is by celebrity, not by label shards or an attribute.
        d.pop("labels per dataset", None)
        d.pop("partition_attribute", None)
        d["dataset"] = "celeba_leaf"
        d["task"] = "smiling"
        if not self.iid:
            d["partition"] = "celebrity groups"
        d["image_size"] = self._image_size
        d["min_images_per_celebrity"] = self._min_images
        d["test_fraction"] = self._test_fraction
        return d


class CelebASmiling(ClassificationSampler, ImageSampler):
    """CelebA "Smiling" classification on the official partition, divided among the agents
    by label like the libSVM datasets.

    The training set holds the images of the ``number_of_celebrities`` celebrities of the
    official train partition with the most images, ties broken by a draw with ``seed``, so
    it is the same in every run. The test set is the official test partition, whose
    celebrities are not in the train partition. Targets are class indices (0/1) for
    ``nn.CrossEntropyLoss``.

    The training images are divided by ``_label_sorted_data_division``: ``non_iid=0`` is
    IID, and ``non_iid=1`` gives every agent images of one label, apart from the agent
    where the labels change.

    Args:
        number_of_agents: Number of federated agents.
        non_iid: The fraction of the label-sorted order that is kept, in [0, 1].
        number_of_celebrities: The number of celebrities in the training set.
        image_size: The 178x178 center of each image is resized to image_size x image_size.
        seed: Seed for the choice among celebrities with equally many images.
        data_path: Directory where data is stored / downloaded.
        download: Auto-download if data is not present.
        cache: Decode the images of the training and test sets once into
            ``<data_path>/cache`` (614 MB with the defaults) and read them from there.
            The items are identical either way.
        load: Read the data now. With False only the settings are kept, and the
            data is read by load() or when first used.
    """

    _smiling_attribute = 31

    def __init__(self,
                 number_of_agents: int,
                 non_iid: float = 0.0,
                 *,
                 number_of_celebrities: int = 1000,
                 image_size: int = 64,
                 seed: int = 42,
                 data_path: str = './data/celeba/',
                 download: bool = True,
                 cache: bool = True,
                 load: bool = True) -> None:
        if not 0 <= non_iid <= 1:
            raise ValueError(f"non_iid must be between 0 and 1, given {non_iid}")
        self.non_iid_factor = float(non_iid)
        # ClassificationSampler reads non_iid as labels per agent; here it only says
        # whether the division is IID.
        super().__init__(number_of_agents,
                         non_iid=int(not math.isclose(self.non_iid_factor, 0)))
        self._number_of_celebrities = number_of_celebrities
        self._image_size = image_size
        self._seed = seed
        self._data_path = data_path
        self._download = download
        self._cache = cache
        if load:
            self.load()

    def _partition(self, split: str, transform, target_type="attr") -> ZippedCelebA:
        attr = self._smiling_attribute
        return ZippedCelebA(
            root=self._data_path,
            split=split,
            target_type=target_type,
            download=self._download,
            transform=transform,
            target_transform=transforms.Lambda(lambda t: t[attr].long()) if target_type else None,
        )

    def _transform(self, to_tensor):
        return transforms.Compose([
            transforms.CenterCrop(178),
            transforms.Resize(self._image_size),
            to_tensor,
        ])

    def _select_celebrities(self, identities: np.ndarray) -> np.ndarray:
        """The number_of_celebrities celebrities with the most images, ties broken by a
        draw with seed."""
        celebs, counts = np.unique(identities, return_counts=True)
        if self._number_of_celebrities > len(celebs):
            raise ValueError(f"Only {len(celebs)} celebrities in the train partition, but "
                             f"number_of_celebrities={self._number_of_celebrities}.")
        tie_break = np.random.default_rng(self._seed).permutation(len(celebs))
        order = np.lexsort((tie_break, -counts))
        return celebs[order[:self._number_of_celebrities]]

    def _load(self):
        train = self._partition("train", self._transform(transforms.ToTensor()))
        test = self._partition("test", self._transform(transforms.ToTensor()))
        identities = train.identity.squeeze(1).numpy()
        self._celebrities = self._select_celebrities(identities)
        train_indices = np.flatnonzero(np.isin(identities, self._celebrities))
        smiling = train.attr[:, self._smiling_attribute]
        self._train_labels = smiling[train_indices].numpy()

        if not self._cache:
            self._train = Subset(train, train_indices)
            self._test = test
            return

        def decoder(split, indices=None):
            dataset = self._partition(split, self._transform(transforms.PILToTensor()),
                                      target_type=[])
            return dataset if indices is None else Subset(dataset, indices)

        size = self._image_size
        folder = Path(self._data_path) / "cache"
        name = f"celeba_smiling_{size}"
        train_images, = uint8_cache(
            [folder / f"{name}_train_{self._number_of_celebrities}_{self._seed}.npy"],
            [(len(train_indices), 3, size, size)], lambda: decoder("train", train_indices))
        test_images, = uint8_cache([folder / f"{name}_test.npy"],
                                   [(len(test), 3, size, size)], lambda: decoder("test"))
        self._train = _CachedCelebA(train_images, smiling[train_indices].long())
        self._test = _CachedCelebA(test_images, test.attr[:, self._smiling_attribute].long())

    def get_train_datasets(self):
        self.load()
        # A random order first, so that the images of one label an agent holds come from
        # random celebrities rather than a run of them.
        order = np.random.permutation(len(self._train_labels))
        division = _label_sorted_data_division(self._train_labels[order],
                                               self.number_of_agents, self.non_iid_factor)
        return [Subset(self._train, order[d]) for d in division]

    def get_test_dataset(self):
        self.load()
        return self._test

    @property
    def feature_space(self):
        return [3, self._image_size, self._image_size]

    @property
    def number_of_classes(self):
        return 2

    def export_config(self):
        d = super().export_config()
        # The division is by sorted label, not by label shards.
        d.pop("labels per dataset", None)
        d["dataset"] = "celeba_smiling"
        d["task"] = "smiling"
        d["reshuffled fraction"] = 1 - self.non_iid_factor
        d["celebrities"] = self._number_of_celebrities
        d["seed"] = self._seed
        d["image_size"] = self._image_size
        return d


class EuroSAT(TorchVisionSampler):
    """EuroSAT land-cover classification (Sentinel-2 satellite imagery).

    10 classes, ~27k RGB images at 64x64.  torchvision ships no official
    train/test split, so we deterministically split by index (default
    80/20) seeded with ``seed``.

    Images are resized to ``image_size`` (default 224) and normalized with
    ImageNet statistics so ImageNet-pretrained backbones work out of the box.
    """

    def __init__(self,
                 number_of_agents: int,
                 non_iid: Union[bool, int] = False,
                 fraction_of_dataset: float = 1.0,
                 *,
                 image_size: int = 224,
                 test_fraction: float = 0.2,
                 seed: int = 42,
                 data_path: str = './data/eurosat/',
                 download: bool = True,
                 for_autoencoder: bool = False,
                 load: bool = True) -> None:
        # Must be set before super().__init__() — _create_train/test_dataset
        # read these, and super().__init__() loads the data unless load=False.
        self._image_size = image_size
        self._test_fraction = test_fraction
        self._seed = seed

        super().__init__(
            number_of_agents=number_of_agents,
            non_iid=non_iid,
            fraction_of_dataset=fraction_of_dataset,
            data_path=data_path,
            download=download,
            for_autoencoder=for_autoencoder,
            load=load,
        )

    def _split_indices(self):
        """Compute deterministic train/test split over the full dataset."""
        full = datasets.EuroSAT(root=self._data_path, download=self._download)
        n = len(full)
        rng = np.random.default_rng(self._seed)
        perm = rng.permutation(n)
        n_test = int(n * self._test_fraction)
        self._test_indices = perm[:n_test]
        self._train_indices = perm[n_test:]
        self._full_targets = np.array(full.targets)

    def _build_transform(self, train: bool):
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        if train:
            return transforms.Compose([
                transforms.Resize((self._image_size, self._image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        return transforms.Compose([
            transforms.Resize((self._image_size, self._image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def _create_train_dataset(self):
        if not hasattr(self, '_train_indices'):
            self._split_indices()
        full = datasets.EuroSAT(
            root=self._data_path,
            transform=self._build_transform(train=True),
            download=self._download,
        )
        return Subset(full, self._train_indices)

    def _create_test_dataset(self):
        if not hasattr(self, '_test_indices'):
            self._split_indices()
        full = datasets.EuroSAT(
            root=self._data_path,
            transform=self._build_transform(train=False),
            download=self._download,
        )
        return Subset(full, self._test_indices)

    def _get_train_targets(self):
        return self._full_targets[self._train_indices]

    @property
    def feature_space(self):
        return [3, self._image_size, self._image_size]

    @property
    def number_of_classes(self):
        return 10

    def export_config(self):
        d = super().export_config()
        d["dataset"] = "eurosat"
        d["image_size"] = self._image_size
        d["test_fraction"] = self._test_fraction
        d["fraction_of_dataset"] = self.fraction_of_dataset
        return d