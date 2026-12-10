import pytest
import torch


# ── OxfordPets integration (requires internet + ~800 MB) ─────────────────────
# Pass --download-data to download. Skipped automatically if data is absent.

def test_oxford_pets_iid(oxford_pets_data):
    from yuzu.sampler import OxfordPets
    sampler = OxfordPets(number_of_agents=5, download=False)
    train_sets = sampler.get_train_datasets()
    assert len(train_sets) == 5
    image, mask = train_sets[0][0]
    assert image.shape == (3, 256, 256)
    assert mask.shape == (256, 256)
    assert mask.dtype == torch.long
    assert mask.min() >= 0 and mask.max() <= 2


def test_oxford_pets_non_iid_agent_count(oxford_pets_data):
    from yuzu.sampler import OxfordPets
    sampler = OxfordPets(number_of_agents=10, non_iid=3, download=False)
    assert len(sampler.get_train_datasets()) == 10
