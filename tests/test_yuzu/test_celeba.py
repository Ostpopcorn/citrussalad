import pytest
import torch


def test_celeba_iid_agent_count(celeba_data):
    from yuzu.sampler import CelebA
    sampler = CelebA(number_of_agents=5, download=False)
    train_sets = sampler.get_train_datasets()
    assert len(train_sets) == 5


def test_celeba_iid_item_shapes(celeba_data):
    from yuzu.sampler import CelebA
    sampler = CelebA(number_of_agents=5, download=False)
    image, attrs = sampler.get_train_datasets()[0][0]
    assert image.shape == (3, 64, 64)
    assert attrs.shape == (40,)
    assert attrs.dtype == torch.float32


def test_celeba_non_iid_agent_count(celeba_data):
    from yuzu.sampler import CelebA
    sampler = CelebA(number_of_agents=10, non_iid=1, download=False)
    assert len(sampler.get_train_datasets()) == 10
    assert sampler.number_of_labels_per_dataset == 1


def test_celeba_non_iid_true_converts_to_1(celeba_data):
    from yuzu.sampler import CelebA
    sampler = CelebA(number_of_agents=5, non_iid=True, download=False)
    assert sampler.number_of_labels_per_dataset == 1  # not 40 // 3 = 13


def test_celeba_attribute_subset_shape(celeba_data):
    from yuzu.sampler import CelebA
    sampler = CelebA(number_of_agents=5, attributes=[20, 31], download=False)
    assert sampler.number_of_classes == 2
    _, attrs = sampler.get_train_datasets()[0][0]
    assert attrs.shape == (2,)


def test_celeba_test_dataset_shapes(celeba_data):
    from yuzu.sampler import CelebA
    sampler = CelebA(number_of_agents=5, download=False)
    test_ds = sampler.get_test_dataset()
    assert len(test_ds) > 0
    image, attrs = test_ds[0]
    assert image.shape == (3, 64, 64)
    assert attrs.shape == (40,)
    assert attrs.dtype == torch.float32


def test_celeba_export_config(celeba_data):
    from yuzu.sampler import CelebA
    sampler = CelebA(number_of_agents=5, attributes=[31], partition_attribute=20, download=False)
    cfg = sampler.export_config()
    assert cfg["dataset"] == "celeba"
    assert cfg["attributes"] == [31]
    assert cfg["partition_attribute"] == 20
