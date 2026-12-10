import gc
import multiprocessing
import random
import shutil
import tarfile
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from yuzu.sampler import CelebALeaf, OxfordPets, _zipped_datasets, _image_cache

SIZE = 16


@pytest.fixture(autouse=True)
def no_workers(monkeypatch):
    # Workers are slow to start on Windows; test_parallel_build_is_identical uses them.
    monkeypatch.setattr(_image_cache, "_num_workers", lambda: 1)


@pytest.fixture
def celeba_path(tmp_path, monkeypatch):
    """A CelebA folder with 8 celebrities of 6 images each."""
    base = tmp_path / "celeba" / "celeba"
    (base / "img_align_celeba").mkdir(parents=True)
    rng = np.random.default_rng(0)
    names = [f"{i:06d}.jpg" for i in range(1, 49)]
    for name in names:
        pixels = rng.integers(0, 256, (27, 22, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(base / "img_align_celeba" / name)

    def write(file, header, rows):
        (base / file).write_text("\n".join(header + [" ".join(map(str, r)) for r in rows]) + "\n")

    write("list_eval_partition.txt", [], [(n, 0) for n in names])
    write("identity_CelebA.txt", [], [(n, i // 6) for i, n in enumerate(names)])
    write("list_bbox_celeba.txt", [str(len(names)), "image_id x_1 y_1 width height"],
          [(n, 0, 0, 22, 27) for n in names])
    write("list_landmarks_align_celeba.txt", [str(len(names)), " ".join(f"p{k}" for k in range(10))],
          [(n, *[1] * 10) for n in names])
    write("list_attr_celeba.txt", [str(len(names)), " ".join(f"a{k}" for k in range(40))],
          [(n, *rng.choice([-1, 1], 40)) for n in names])
    # The fake annotation files cannot match the MD5 sums of the real ones.
    monkeypatch.setattr(datasets.CelebA, "_check_integrity", lambda self: True)
    monkeypatch.setattr(_zipped_datasets, "check_integrity", lambda path, md5: True)
    return tmp_path / "celeba"


def zipped_copy(celeba_path, compression=zipfile.ZIP_STORED):
    """A copy of the CelebA folder with the images in a zip and without the image folder."""
    copy = celeba_path.parent / "zipped"
    shutil.copytree(celeba_path, copy)
    base = copy / "celeba"
    with zipfile.ZipFile(base / "img_align_celeba.zip", "w", compression) as archive:
        for image in sorted((base / "img_align_celeba").iterdir()):
            archive.write(image, f"img_align_celeba/{image.name}")
    shutil.rmtree(base / "img_align_celeba")
    return copy


@pytest.fixture
def pets_path(tmp_path):
    """An Oxford Pets folder with 2 breeds of 6 images each, 8 for training and 4 for testing."""
    base = tmp_path / "oxford_pets" / "oxford-iiit-pet"
    (base / "images").mkdir(parents=True)
    (base / "annotations" / "trimaps").mkdir(parents=True)
    rng = np.random.default_rng(0)
    ids = [(f"{breed}_{i}", label) for label, breed in enumerate(["Abyssinian", "beagle"], 1)
           for i in range(1, 7)]
    for image_id, _ in ids:
        Image.fromarray(rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)).save(
            base / "images" / f"{image_id}.jpg")
        Image.fromarray(rng.integers(1, 4, (30, 40), dtype=np.uint8)).save(
            base / "annotations" / "trimaps" / f"{image_id}.png")
    trainval = [line for k, line in enumerate(ids) if k % 3 != 2]
    test = [line for k, line in enumerate(ids) if k % 3 == 2]
    for split, lines in (("trainval", trainval), ("test", test)):
        (base / "annotations" / f"{split}.txt").write_text(
            "".join(f"{image_id} {label} 1 {label}\n" for image_id, label in lines))
    return tmp_path / "oxford_pets"


def seed():
    random.seed(0), np.random.seed(0), torch.manual_seed(0)


def celeba(path, cache, non_iid=False):
    seed()
    return CelebALeaf(number_of_agents=4, non_iid=non_iid, image_size=SIZE,
                      data_path=str(path), download=False, cache=cache)


def pets(path, cache, non_iid=False):
    seed()
    return OxfordPets(number_of_agents=2, non_iid=non_iid, image_size=SIZE,
                      data_path=str(path), download=False, cache=cache)


def rng_draws():
    return torch.rand(1).item(), np.random.rand(), random.random()


def assert_same_items(a, b):
    assert len(a) == len(b)
    for (x_a, y_a), (x_b, y_b) in zip(a, b):
        assert x_a.dtype == x_b.dtype and torch.equal(x_a, x_b)
        assert y_a.dtype == y_b.dtype and torch.equal(y_a, y_b)


def assert_same_sampler(cached, decoded):
    seed()
    train_cached = cached.get_train_datasets()
    seed()
    train_decoded = decoded.get_train_datasets()
    assert [list(ds.indices) for ds in train_cached] == [list(ds.indices) for ds in train_decoded]
    for a, b in zip(train_cached, train_decoded):
        assert_same_items(a, b)
    assert_same_items(cached.get_test_dataset(), decoded.get_test_dataset())
    assert cached.export_config() == decoded.export_config()


@pytest.mark.parametrize("non_iid", [False, True])
def test_celeba_leaf_cached_items_equal_decoded_ones(celeba_path, non_iid):
    assert_same_sampler(celeba(celeba_path, True, non_iid), celeba(celeba_path, False, non_iid))
    assert (celeba_path / "cache" / f"celeba_all_{SIZE}.npy").exists()


@pytest.mark.parametrize("non_iid", [False, 1])
def test_oxford_pets_cached_items_equal_decoded_ones(pets_path, non_iid):
    assert_same_sampler(pets(pets_path, True, non_iid), pets(pets_path, False, non_iid))
    for split in ("trainval", "test"):
        for kind in ("images", "masks"):
            assert (pets_path / "cache" / f"{split}_{SIZE}_{kind}.npy").exists()


@pytest.mark.parametrize("sampler", [celeba, pets])
def test_building_and_reading_leave_the_global_rngs_alone(celeba_path, pets_path, sampler):
    path = celeba_path if sampler is celeba else pets_path
    sampler(path, False)
    decoded = rng_draws()
    sampler(path, True)
    assert rng_draws() == decoded
    sampler(path, True)
    assert rng_draws() == decoded


def test_cache_is_read_and_not_rebuilt(celeba_path, pets_path, monkeypatch):
    celeba(celeba_path, True)
    pets(pets_path, True)

    def fail(*args):
        raise AssertionError("rebuilt")

    monkeypatch.setattr(_image_cache, "_build", fail)
    assert_same_sampler(celeba(celeba_path, True), celeba(celeba_path, False))
    assert_same_sampler(pets(pets_path, True), pets(pets_path, False))


def test_cache_of_the_wrong_shape_is_rebuilt(celeba_path):
    file = celeba_path / "cache" / f"celeba_all_{SIZE}.npy"
    file.parent.mkdir()
    np.save(file, np.zeros((3, 3, SIZE, SIZE), dtype=np.uint8))
    assert_same_sampler(celeba(celeba_path, True), celeba(celeba_path, False))
    assert np.load(file, mmap_mode="r").shape == (48, 3, SIZE, SIZE)


def test_one_missing_file_rebuilds_all(pets_path):
    pets(pets_path, True)
    # Windows cannot delete or replace a file that a dropped sampler still maps.
    gc.collect()
    (pets_path / "cache" / f"test_{SIZE}_masks.npy").unlink()
    assert_same_sampler(pets(pets_path, True), pets(pets_path, False))


def test_unfinished_build_is_ignored_and_cleaned_up(celeba_path, monkeypatch):
    stray = celeba_path / "cache" / f"celeba_all_{SIZE}.npy.0123abcd.tmp"
    stray.parent.mkdir()
    stray.write_bytes(b"left by a build that crashed")
    write = _image_cache._write

    def crash_after_one_batch(files, shapes, loader):
        def batches():
            yield next(iter(loader))
            raise RuntimeError("crash")
        write(files, shapes, batches())

    monkeypatch.setattr(_image_cache, "_write", crash_after_one_batch)
    with pytest.raises(RuntimeError, match="crash"):
        celeba(celeba_path, True)
    # The crashed build removed its own files, and the stray one is not read.
    assert list((celeba_path / "cache").iterdir()) == [stray]

    monkeypatch.setattr(_image_cache, "_write", write)
    assert_same_sampler(celeba(celeba_path, True), celeba(celeba_path, False))


def test_parallel_build_is_identical(pets_path, monkeypatch):
    monkeypatch.setattr(_image_cache, "_num_workers", lambda: 2)
    assert_same_sampler(pets(pets_path, True), pets(pets_path, False))


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
@pytest.mark.parametrize("non_iid", [False, True])
def test_zipped_celeba_equals_the_folder(celeba_path, compression, non_iid):
    zipped = zipped_copy(celeba_path, compression)
    assert_same_sampler(celeba(zipped, False, non_iid), celeba(celeba_path, False, non_iid))
    assert_same_sampler(celeba(zipped, True, non_iid), celeba(celeba_path, False, non_iid))


@pytest.mark.parametrize("target_type", ["attr", "identity", "bbox", "landmarks",
                                         ["attr", "identity"], []])
def test_zipped_celeba_targets_equal_torchvision(celeba_path, target_type):
    zipped = _zipped_datasets.ZippedCelebA(root=str(zipped_copy(celeba_path)), split="all",
                                      target_type=target_type)
    folder = datasets.CelebA(root=str(celeba_path), split="all", target_type=target_type)
    assert len(zipped) == len(folder)
    for index in range(len(zipped)):
        (x_a, y_a), (x_b, y_b) = zipped[index], folder[index]
        assert np.array_equal(np.array(x_a), np.array(x_b))
        if isinstance(y_b, tuple):
            assert all(torch.equal(a, b) for a, b in zip(y_a, y_b))
        elif y_b is None:
            assert y_a is None
        else:
            assert torch.equal(y_a, y_b)


def collate_images(batch):
    return torch.stack([x for x, _ in batch])


@pytest.mark.parametrize("start_method", multiprocessing.get_all_start_methods())
def test_zipped_celeba_reads_in_workers_after_reading_in_the_parent(celeba_path, start_method):
    if start_method == "forkserver":
        pytest.skip("Same pickling as spawn")
    trans = transforms.PILToTensor()
    zipped = _zipped_datasets.ZippedCelebA(root=str(zipped_copy(celeba_path)), split="all",
                                      target_type=[], transform=trans)
    folder = datasets.CelebA(root=str(celeba_path), split="all", target_type=[], transform=trans)
    zipped[0]
    loader = DataLoader(zipped, batch_size=4, num_workers=2, collate_fn=collate_images,
                        multiprocessing_context=start_method)
    assert torch.equal(torch.cat(list(loader)), torch.stack([x for x, _ in folder]))


def test_celeba_without_zip_or_folder_is_reported_missing(celeba_path):
    shutil.rmtree(celeba_path / "celeba" / "img_align_celeba")
    with pytest.raises(RuntimeError, match="not found"):
        celeba(celeba_path, False)


def test_celeba_download_keeps_the_zip_unextracted(celeba_path, monkeypatch):
    zipped = zipped_copy(celeba_path)
    base = zipped / "celeba"
    archive = (base / "img_align_celeba.zip").read_bytes()
    (base / "img_align_celeba.zip").unlink()
    annotations = base / "list_attr_celeba.txt"
    kept = annotations.read_text()
    annotations.unlink()

    def fake_download(file_id, folder, filename, md5):
        if filename == "img_align_celeba.zip":
            (base / filename).write_bytes(archive)
        elif filename == annotations.name:
            annotations.write_text(kept)

    monkeypatch.setattr(_zipped_datasets, "download_file_from_google_drive", fake_download)
    monkeypatch.setattr(_zipped_datasets, "check_integrity",
                        lambda path, md5: annotations.exists())
    seed()
    downloaded = CelebALeaf(number_of_agents=4, image_size=SIZE, data_path=str(zipped),
                            download=True, cache=False)
    assert not (base / "img_align_celeba").exists()
    assert_same_sampler(downloaded, celeba(celeba_path, False))


def test_celeba_download_of_annotations_keeps_a_packed_zip(celeba_path, monkeypatch):
    zipped = zipped_copy(celeba_path)
    base = zipped / "celeba"
    annotations = base / "list_attr_celeba.txt"
    kept = annotations.read_text()
    annotations.unlink()
    fetched = []

    def fake_download(file_id, folder, filename, md5):
        fetched.append(filename)
        if filename == annotations.name:
            annotations.write_text(kept)

    monkeypatch.setattr(_zipped_datasets, "download_file_from_google_drive", fake_download)
    monkeypatch.setattr(_zipped_datasets, "check_integrity",
                        lambda path, md5: annotations.exists())
    CelebALeaf(number_of_agents=4, image_size=SIZE, data_path=str(zipped),
               download=True, cache=False)
    assert "img_align_celeba.zip" not in fetched and annotations.name in fetched


def zipped_pets_copy(pets_path, compression=zipfile.ZIP_STORED):
    """A copy of the Oxford Pets folder with images and trimaps in a zip and not in folders."""
    copy = pets_path.parent / "zipped_pets"
    shutil.copytree(pets_path, copy)
    base = copy / "oxford-iiit-pet"
    with zipfile.ZipFile(base / "oxford-iiit-pet.zip", "w", compression) as archive:
        for folder in ("images", "annotations/trimaps"):
            for file in sorted((base / folder).iterdir()):
                archive.write(file, f"{folder}/{file.name}")
    shutil.rmtree(base / "images")
    shutil.rmtree(base / "annotations" / "trimaps")
    return copy


def add_pets_clutter(base):
    (base / "annotations" / "xmls").mkdir(exist_ok=True)
    (base / "annotations" / "xmls" / "Abyssinian_1.xml").write_text("<annotation/>")
    (base / "images" / "._Abyssinian_1.jpg").write_bytes(b"metadata")
    (base / "annotations" / "trimaps" / "._Abyssinian_1.png").write_bytes(b"metadata")


def tar_pets(base):
    """The official archives of the folder, without the folders they were made from."""
    add_pets_clutter(base)
    for archive, folder in (("images.tar.gz", "images"), ("annotations.tar.gz", "annotations")):
        with tarfile.open(base / archive, "w:gz") as tar:
            tar.add(base / folder, arcname=folder)
        shutil.rmtree(base / folder)


def zip_contents(file):
    with zipfile.ZipFile(file) as archive:
        return {info.filename: archive.read(info) for info in archive.infolist()}


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
@pytest.mark.parametrize("non_iid", [False, 1])
def test_zipped_oxford_pets_equals_the_folders(pets_path, compression, non_iid):
    zipped = zipped_pets_copy(pets_path, compression)
    assert_same_sampler(pets(zipped, False, non_iid), pets(pets_path, False, non_iid))
    assert_same_sampler(pets(zipped, True, non_iid), pets(pets_path, False, non_iid))


@pytest.mark.parametrize("target_types", ["category", "binary-category", "segmentation",
                                          ["category", "segmentation"], []])
def test_zipped_oxford_pets_targets_equal_torchvision(pets_path, target_types):
    zipped = _zipped_datasets.ZippedOxfordPets(str(zipped_pets_copy(pets_path)),
                                               target_types=target_types)
    folders = datasets.OxfordIIITPet(str(pets_path), target_types=target_types)
    assert len(zipped) == len(folders)

    def comparable(y):
        if isinstance(y, tuple):
            return tuple(comparable(part) for part in y)
        return np.array(y).tolist() if isinstance(y, Image.Image) else y

    for idx in range(len(zipped)):
        (x_a, y_a), (x_b, y_b) = zipped[idx], folders[idx]
        assert np.array_equal(np.array(x_a), np.array(x_b))
        assert comparable(y_a) == comparable(y_b)


@pytest.mark.parametrize("start_method", multiprocessing.get_all_start_methods())
def test_zipped_oxford_pets_reads_in_workers_after_reading_in_the_parent(pets_path, start_method):
    if start_method == "forkserver":
        pytest.skip("Same pickling as spawn")
    trans = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.PILToTensor()])
    zipped = _zipped_datasets.ZippedOxfordPets(str(zipped_pets_copy(pets_path)), target_types=[],
                                               transform=trans)
    folders = datasets.OxfordIIITPet(str(pets_path), target_types=[], transform=trans)
    zipped[0]
    loader = DataLoader(zipped, batch_size=4, num_workers=2, collate_fn=collate_images,
                        multiprocessing_context=start_method)
    assert torch.equal(torch.cat(list(loader)), torch.stack([x for x, _ in folders]))


def test_oxford_pets_without_zip_or_folders_is_reported_missing(pets_path):
    shutil.rmtree(pets_path / "oxford-iiit-pet" / "images")
    with pytest.raises(RuntimeError, match="not found"):
        pets(pets_path, False)


def test_oxford_pets_zip_without_split_lists_is_reported_missing(pets_path):
    zipped = zipped_pets_copy(pets_path)
    (zipped / "oxford-iiit-pet" / "annotations" / "test.txt").unlink()
    with pytest.raises(RuntimeError, match="not found"):
        pets(zipped, False)


def test_pack_oxford_pets_from_folders_and_from_archives_agree(pets_path):
    expected = zip_contents(zipped_pets_copy(pets_path) / "oxford-iiit-pet" / "oxford-iiit-pet.zip")
    base = pets_path / "oxford-iiit-pet"
    add_pets_clutter(base)

    assert zip_contents(_zipped_datasets.pack_oxford_pets(base)) == expected
    with zipfile.ZipFile(base / "oxford-iiit-pet.zip") as archive:
        assert {info.compress_type for info in archive.infolist()} == {zipfile.ZIP_STORED}
    assert (base / "images" / "._Abyssinian_1.jpg").exists()

    (base / "oxford-iiit-pet.zip").unlink()
    tar_pets(base)
    assert zip_contents(_zipped_datasets.pack_oxford_pets(base)) == expected
    assert sorted(p.name for p in (base / "annotations").iterdir()) == ["test.txt", "trainval.txt"]
    assert not (base / "images").exists()


def test_pack_with_a_missing_image_leaves_no_zip(pets_path):
    base = pets_path / "oxford-iiit-pet"
    (base / "images" / "beagle_1.jpg").unlink()
    with pytest.raises(ValueError, match="images/beagle_1.jpg"):
        _zipped_datasets.pack_oxford_pets(base)
    assert sorted(p.name for p in base.iterdir()) == ["annotations", "images"]


def test_oxford_pets_download_is_packed_and_not_extracted(pets_path, monkeypatch):
    fresh = pets_path.parent / "fresh"
    shutil.copytree(pets_path, fresh)
    base = fresh / "oxford-iiit-pet"
    tar_pets(base)
    served = pets_path.parent / "served"
    served.mkdir()
    for archive in ("images.tar.gz", "annotations.tar.gz"):
        shutil.move(base / archive, served / archive)

    def fake_download(url, root, md5):
        name = url.rsplit("/", 1)[1]
        shutil.copy(served / name, root)

    monkeypatch.setattr(_zipped_datasets, "download_url", fake_download)
    seed()
    downloaded = OxfordPets(number_of_agents=2, image_size=SIZE, data_path=str(fresh),
                            download=True, cache=False)
    assert not (base / "images").exists()
    assert sorted(p.name for p in (base / "annotations").iterdir()) == ["test.txt", "trainval.txt"]
    assert_same_sampler(downloaded, pets(pets_path, False))


def test_zip_and_folder_leave_the_global_rngs_in_the_same_state(celeba_path, pets_path):
    for sampler, folder, zipped in ((celeba, celeba_path, zipped_copy(celeba_path)),
                                    (pets, pets_path, zipped_pets_copy(pets_path))):
        sampler(folder, False)
        decoded = rng_draws()
        sampler(zipped, False)
        assert rng_draws() == decoded
        sampler(zipped, True)
        assert rng_draws() == decoded
        sampler(zipped, True)
        assert rng_draws() == decoded
