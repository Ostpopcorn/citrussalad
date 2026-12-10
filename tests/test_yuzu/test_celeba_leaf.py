import numpy as np
import pytest
import torch


def test_celeba_leaf_iid_agent_count(celeba_data):
    from yuzu.sampler import CelebALeaf
    sampler = CelebALeaf(number_of_agents=5, download=False)
    assert len(sampler.get_train_datasets()) == 5


def test_celeba_leaf_item_shapes(celeba_data):
    from yuzu.sampler import CelebALeaf
    sampler = CelebALeaf(number_of_agents=5, download=False)
    image, label = sampler.get_train_datasets()[0][0]
    assert image.shape == (3, 84, 84)
    assert label.dtype == torch.long
    assert label.item() in (0, 1)
    assert sampler.number_of_classes == 2


def test_celeba_leaf_non_iid_agents_hold_disjoint_celebrities(celeba_data):
    from yuzu.sampler import CelebALeaf
    sampler = CelebALeaf(number_of_agents=10, non_iid=True, download=False)
    train_sets = sampler.get_train_datasets()
    assert len(train_sets) == 10
    identities = sampler._full.identity.squeeze(1).numpy()
    celebs_per_agent = [set(identities[ds.indices]) for ds in train_sets]
    for i in range(len(celebs_per_agent)):
        for j in range(i + 1, len(celebs_per_agent)):
            assert not celebs_per_agent[i] & celebs_per_agent[j]


def test_celeba_leaf_train_and_test_are_disjoint(celeba_data):
    from yuzu.sampler import CelebALeaf
    sampler = CelebALeaf(number_of_agents=5, download=False)
    train = np.concatenate([ds.indices for ds in sampler.get_train_datasets()])
    test = sampler.get_test_dataset().dataset.indices
    assert len(test) > 0
    assert not set(train) & set(test)


def test_celeba_leaf_drops_small_celebrities(celeba_data):
    from yuzu.sampler import CelebALeaf
    sampler = CelebALeaf(number_of_agents=5, download=False)
    identities = sampler._full.identity.squeeze(1).numpy()
    _, counts = np.unique(identities, return_counts=True)
    assert len(sampler._train_by_celebrity) == np.sum(counts >= 5)


def test_celeba_leaf_export_config(celeba_data):
    from yuzu.sampler import CelebALeaf
    sampler = CelebALeaf(number_of_agents=5, non_iid=True, download=False)
    cfg = sampler.export_config()
    assert cfg["dataset"] == "celeba_leaf"
    assert cfg["task"] == "smiling"
    assert cfg["partition"] == "celebrity groups"
    assert "labels per dataset" not in cfg
    assert "partition_attribute" not in cfg
