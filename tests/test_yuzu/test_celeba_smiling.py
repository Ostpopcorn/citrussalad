import random

import numpy as np
import pytest
import torch

from yuzu.sampler import CelebASmiling, ClassificationSampler
from yuzu.sampler._zipped_datasets import ZippedCelebA

DATA_PATH = './data/celeba/'


def build(**kwargs):
    try:
        return CelebASmiling(20, download=False, cache=False, **kwargs)
    except RuntimeError:
        pytest.skip("CelebA data not present; pass --download-data to fetch it")


def identities(split):
    dataset = ZippedCelebA(root=DATA_PATH, split=split, target_type="identity", download=False)
    return dataset.identity.squeeze(1).numpy()


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


@pytest.fixture(scope="module")
def non_iid():
    return build(non_iid=1.0)


def test_training_set_is_the_celebrities_with_the_most_images(non_iid):
    celebs, counts = np.unique(identities("train"), return_counts=True)
    chosen = np.isin(celebs, non_iid._celebrities)
    assert chosen.sum() == 1000
    assert counts[chosen].min() >= counts[~chosen].max()
    assert len(non_iid._train_labels) == counts[chosen].sum()


def test_training_set_does_not_depend_on_the_global_rngs(non_iid):
    seed(1)
    other = build(non_iid=1.0)
    assert np.array_equal(other._celebrities, non_iid._celebrities)


def test_test_set_is_the_official_test_partition(non_iid):
    test = identities("test")
    assert len(non_iid.get_test_dataset()) == len(test)
    assert not np.isin(test, non_iid._celebrities).any()


def test_max_non_iid_gives_every_agent_one_label_but_one(non_iid):
    seed(0)
    datasets = non_iid.get_train_datasets()
    labels = non_iid._train_labels
    assert [len(d) for d in datasets] == [len(labels) // 20] * 20
    assert sum(0 < labels[d.indices].mean() < 1 for d in datasets) == 1


def test_iid_gives_every_agent_the_global_label_mix():
    iid = build(non_iid=0.0)
    seed(0)
    labels = iid._train_labels
    shares = np.array([labels[d.indices].mean() for d in iid.get_train_datasets()])
    # About 1500 images per agent: the standard deviation of a share is about 0.013.
    assert np.all(np.abs(shares - labels.mean()) < 0.06), shares


def test_items_are_images_and_class_indices(non_iid):
    seed(0)
    image, label = non_iid.get_train_datasets()[0][0]
    assert image.shape == (3, 64, 64)
    assert 0 <= image.min() and image.max() <= 1
    assert label.dtype == torch.long and label.item() in (0, 1)


def test_non_iid_outside_zero_to_one_raises():
    with pytest.raises(ValueError, match="non_iid"):
        CelebASmiling(20, non_iid=4, load=False)


def test_lazy_config_equals_eager(non_iid):
    lazy = CelebASmiling(20, non_iid=1.0, download=False, cache=False, load=False)
    assert lazy.export_config() == non_iid.export_config()
    assert not lazy._loaded


def test_is_a_classification_sampler():
    # The runners measure the accuracy of a ClassificationSampler, of others only the loss.
    assert isinstance(CelebASmiling(20, non_iid=1.0, load=False), ClassificationSampler)
