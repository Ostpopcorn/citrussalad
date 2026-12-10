
from abc import ABC, abstractmethod
import warnings
import random
from typing import Union
from torch.utils.data import Dataset
import numpy as np

import torch


def _shard_based_data_division(num_samples,
                               num_agents,
                               num_classes_per_agent,
                               labels,
                               allow_unequal_size = True,
                               use_true_class_boundaries = False):
    
    """
    Sample non-I.I.D client data from MNIST dataset
    """
    # Check to see that the dataset divides evenly,
    # this should be generalized to more types of non-iid distributions.
    # This implementation can handle different number of users under the
    # assumption that all labels have equal amount of data.
    if not allow_unequal_size:

        hf = False
        if num_samples % num_agents:
            hf = True
        samples_per_dataset = num_samples//num_agents

        if samples_per_dataset % num_classes_per_agent:
            hf = True
        samples_per_shard = samples_per_dataset // num_classes_per_agent

        if samples_per_dataset % samples_per_shard:
            hf = True
        num_shards_per_user = samples_per_dataset//samples_per_shard

        if hf:
            raise Exception("Data did not divide smoothly.")



    # if not num_users == 100:
    #    logging.fatal("This function is not written for other than 100 users, rewrite this or you might be on dangerous water. ;)")
    num_shards = int(num_classes_per_agent*num_agents)
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([], dtype='int64')
                    for i in range(num_agents)}

    # sort labels, but keep a reference to the original order
    idxs = np.arange(len(labels))
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort(kind="stable")]
    idxs = idxs_labels[0, :]


    if use_true_class_boundaries:
        # Find actual class boundaries in the sorted labels
        sorted_labels = idxs_labels[1, :]
        unique_classes = np.unique(sorted_labels)
        num_classes = len(unique_classes)

        # Find where each class starts and ends
        class_boundaries = [0]
        current_class = sorted_labels[0]
        for i in range(1, len(sorted_labels)):
            if sorted_labels[i] != current_class:
                class_boundaries.append(i)
                current_class = sorted_labels[i]
        class_boundaries.append(len(sorted_labels))

        # Distribute shards across classes

        shards_per_class = np.full(num_classes,num_shards // num_classes)
        shards_per_class[:num_shards % num_classes] += 1
        
        np.random.shuffle(shards_per_class)
        assert np.sum(shards_per_class) == num_shards

        # Build starts array by dividing each class into its assigned shards
        starts = []
        for i in range(num_classes):
            class_start = class_boundaries[i]
            class_end = class_boundaries[i + 1]
            class_size = class_end - class_start
            num_shards_for_class = shards_per_class[i]

            for j in range(num_shards_for_class):
                shard_start = class_start + (j * class_size) // num_shards_for_class
                starts.append(shard_start)
        starts.append(len(sorted_labels))
        starts = np.array(starts, dtype=int)


    else:
        starts = np.linspace(0, len(labels), num_shards+1, dtype=int)

    # divide and assign
    for i in range(num_agents):
        rand_set = set(np.random.choice(idx_shard, num_classes_per_agent, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        dict_users[i] = np.concatenate([idxs[starts[rand]:starts[rand+1]] for rand in rand_set])

    return dict_users

    
def _iid_data_division(num_samples, 
                        num_agents
                        ):
    """
    Sample I.I.D. client data from CIFAR10 dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = num_samples//num_agents
    seq = np.random.permutation(np.arange(num_samples))
    dict_users = {}
    for i in range(num_agents):
        dict_users[i] = seq[i*num_items:(i+1)*num_items]
    # dict_users, all_idxs = {}, [i for i in range(len(self._train))]
    # for i in range(self.number_of_agents):
    #     dict_users[i] = set(np.random.choice(
    #         all_idxs, num_items, replace=False))
    #     all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def _label_sorted_data_division(labels, num_agents, non_iid_factor):
    """Split the samples among the agents by label: the samples are sorted by label and a
    fraction 1 - non_iid_factor of the positions is reshuffled, so 0 is IID and 1 gives
    every agent a contiguous block of labels.

    Every agent gets len(labels) // num_agents samples; the last len(labels) % num_agents
    positions are unused. Returns one index array per agent, the agents in random order.
    """
    labels = torch.tensor(labels)
    num_samples_per_dataset = len(labels)//num_agents
    indicies = torch.argsort(labels)
    mask = torch.rand(len(labels)) < 1 - non_iid_factor

    selected = indicies[mask]
    permuted = selected[torch.randperm(len(selected))]
    indicies[mask] = permuted

    indicies = indicies.numpy()
    division = [indicies[num_samples_per_dataset*i:num_samples_per_dataset*(i+1)]
                for i in range(num_agents)]
    random.shuffle(division)
    return division


class Sampler(ABC):

    def __init__(self, number_of_agents) -> None:
        self.number_of_agents = number_of_agents
        self._loaded = False
        super().__init__()

    def load(self) -> None:
        """Read the data, unless it has been read already.

        A sampler built with load=False keeps only its settings and reads its data here
        or when first used. Some samplers draw their splits from the global RNGs while
        reading, so calling load() right after building gives the draws of load=True.
        """
        if not self._loaded:
            self._load()
            self._loaded = True

    def _load(self) -> None:
        """Read the data; called once, by load(). Samplers that make their data in the
        constructor have nothing to read."""
        pass

    def _load_for(self, value: str) -> None:
        """Read the data to give value (e.g. "feature space"), with a warning if this
        sampler was built without it: whoever did so expected not to need the data."""
        if not self._loaded:
            # stacklevel 3: this method <- the property giving value <- the caller
            warnings.warn(f"{type(self).__name__} was built without its data, but "
                          f"reads it to give its {value}; a fixed {value} in the "
                          f"class would avoid this", stacklevel=3)
            self.load()

    def _check(self, value: str, fixed, data) -> None:
        """Raise if a value the class fixes, so that it needs no data, is not what the
        data gives."""
        if fixed != data:
            raise ValueError(f"{type(self).__name__} has a fixed {value} of {fixed!r}, "
                             f"but its data gives {data!r}")

    @abstractmethod
    def get_train_datasets(self):
        pass

    @abstractmethod
    def get_test_dataset(self):
        pass

    """This is a method which is used by
    all objects to export a config dict."""
    @abstractmethod
    def export_config(self) -> dict:
        d = {}
        d["num_users"] = self.number_of_agents
        d["feature space"] = self.feature_space
        return d
    
    @property
    @abstractmethod
    def feature_space(self):
        return None

    class DatasetSplit(Dataset):
        def __init__(self, dataset, idxs):
            self.dataset = dataset
            self.idxs = list(idxs)

        def __len__(self):
            return len(self.idxs)

        def __getitem__(self, item):
            return self.dataset[self.idxs[item]]



class ClassificationSampler(Sampler):

    def __init__(self,number_of_agents,non_iid):
        super().__init__(number_of_agents)

        self.iid = True if (not non_iid) else False

        if not self.iid:
            if not isinstance(non_iid,int):
                self.number_of_labels_per_dataset = self.number_of_classes // 3
            elif 1 <= non_iid <= self.number_of_classes:
                self.number_of_labels_per_dataset = non_iid
            else:
                raise Exception(f"The value given must non_iid must be an boolean or integer, got (of type({type(non_iid)})) {non_iid}")


    @property
    @abstractmethod
    def number_of_classes(self):
        return None

    @abstractmethod
    def export_config(self) -> dict:
        d = super().export_config()
        d["num classes"] = self.number_of_classes
        d["iid"] = self.iid
        if not self.iid:
            d["labels per dataset"] = self.number_of_labels_per_dataset
        return d


class ImageSampler(object):
    """Mixin class that adds image-specific properties to samplers"""

    @property
    @abstractmethod
    def feature_space(self):
        return

    @property
    def image_size(self):
        return self.feature_space[1:]

    @property
    def num_channels(self):
        return self.feature_space[0]


class LanguageModelSampler(Sampler):
    """Base class for character/token-level language model datasets."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Number of distinct tokens in the vocabulary."""
        pass

    @property
    @abstractmethod
    def sequence_length(self) -> int:
        """Length of each input sequence."""
        pass

    @property
    def feature_space(self):
        return (self.sequence_length,)

    @abstractmethod
    def export_config(self) -> dict:
        d = super().export_config()
        d["vocab_size"] = self.vocab_size
        d["sequence_length"] = self.sequence_length
        return d


class SegmentationSampler(Sampler):
    """Base class for pixel-wise segmentation datasets.

    Non-IID partitioning uses per-image category labels (e.g., object breed/type),
    not mask pixel classes. Subclasses define what those partition labels mean.
    """

    def __init__(self, number_of_agents: int, non_iid: Union[bool, int] = False):
        super().__init__(number_of_agents)
        self.iid = not bool(non_iid)
        if not self.iid:
            if isinstance(non_iid, int) and non_iid >= 1:
                self.number_of_partition_labels_per_agent = non_iid
            else:
                self.number_of_partition_labels_per_agent = self.number_of_partition_classes // 3

    @property
    @abstractmethod
    def num_mask_classes(self) -> int:
        """Number of classes in the segmentation masks (model output size)."""
        pass

    @property
    @abstractmethod
    def number_of_partition_classes(self) -> int:
        """Number of distinct categories used for non-IID partitioning."""
        pass

    @abstractmethod
    def export_config(self) -> dict:
        d = super().export_config()
        d["num_mask_classes"] = self.num_mask_classes
        d["iid"] = self.iid
        return d


