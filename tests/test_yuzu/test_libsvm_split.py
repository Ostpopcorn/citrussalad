import numpy as np
import pytest
import torch

from yuzu.sampler import SvmDataSampler

NUM_AGENTS = 10
NUM_SAMPLES = 20_000
POSITIVE_FRACTION = 0.1


class Toy(SvmDataSampler):
    """A libsvm dataset with labels -1/+1, POSITIVE_FRACTION of them positive."""

    def __init__(self, path, non_iid_factor):
        SvmDataSampler.__init__(self, number_of_agents=NUM_AGENTS, filename="toy",
                                non_iid_factor=non_iid_factor, path=str(path))

    def label_adjustment(self, labels):
        labels = SvmDataSampler.label_adjustment(self, labels)
        return (labels + 1) // 2

    def data_adjustment(self, data):
        return SvmDataSampler.data_adjustment(self, data)


@pytest.fixture
def toy_path(tmp_path):
    rng = np.random.default_rng(0)
    positive = rng.random(NUM_SAMPLES) < POSITIVE_FRACTION
    lines = [f"{'+1' if p else '-1'} {rng.integers(1, 4)}:1" for p in positive]
    (tmp_path / "toy").write_text("\n".join(lines) + "\n")
    # A test file, so all samples are training samples.
    (tmp_path / "toy.t").write_text("\n".join(lines[:10]) + "\n")
    return tmp_path


def positive_fractions(sampler):
    torch.manual_seed(0)
    return np.array([d.labels.double().mean().item() for d in sampler.get_train_datasets()])


def test_iid_gives_every_agent_the_global_label_mix(toy_path):
    fractions = positive_fractions(Toy(toy_path, 0.0))
    # About 2000 samples per agent: the standard deviation of a fraction is about 0.007.
    assert np.all(np.abs(fractions - POSITIVE_FRACTION) < 0.04), fractions


def test_max_non_iid_gives_contiguous_label_blocks(toy_path):
    fractions = positive_fractions(Toy(toy_path, 1.0))
    # Sorted by label: only the agent on the boundary between the labels holds both.
    mixed = (fractions > 0) & (fractions < 1)
    assert mixed.sum() <= 1, fractions


def test_split_is_exported(toy_path):
    assert Toy(toy_path, 0.0).export_config()["reshuffled fraction"] == 1.0
    assert Toy(toy_path, 1.0).export_config()["reshuffled fraction"] == 0.0


@pytest.mark.parametrize("narrow", ["toy", "toy.t"])
def test_train_and_test_get_the_width_of_the_wider_file(tmp_path, narrow):
    # Feature 3 occurs in one of the files only, which is therefore wider.
    wide, narrow_lines = "+1 1:1 3:1\n-1 2:1\n", "+1 1:1\n-1 2:1\n"
    for name in ("toy", "toy.t"):
        (tmp_path / name).write_text((narrow_lines if name == narrow else wide) * 10)
    sampler = Toy(tmp_path, 0.0)
    assert sampler.feature_space == (3,)
    assert sampler.get_test_dataset().data.shape[1] == 3
    batch, _ = sampler.get_train_datasets()[0].get_sparse_batch([0])
    assert batch.shape[1] == 3
