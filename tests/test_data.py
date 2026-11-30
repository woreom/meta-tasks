import numpy as np
import pytest
import torch

from interface_test import data as D


def test_episode_shapes_and_no_support_query_overlap():
    s = D.EpisodeSampler(64, 600, way=5, shot=5, query=15, seed=0)
    for _ in range(50):
        c, i = s.sample()
        assert c.shape == (5,) and i.shape == (5, 20)
        assert len(set(c.tolist())) == 5
        for row in i:
            assert len(set(row.tolist())) == 20
        assert int(i.max()) < 600 and int(c.max()) < 64


def test_same_seed_same_stream_other_seed_other_stream():
    a, b, c = (D.EpisodeSampler(64, 600, 5, 5, 15, seed=s) for s in (3, 3, 4))
    ea, eb, ec = a.sample(), b.sample(), c.sample()
    assert torch.equal(ea[0], eb[0]) and torch.equal(ea[1], eb[1])
    assert not (torch.equal(ea[0], ec[0]) and torch.equal(ea[1], ec[1]))


def test_fixed_test_episodes_are_distinct_and_reproducible():
    e1 = D.fixed_episodes(20, 600, 5, 5, 15, n=10000, seed=77)
    e2 = D.fixed_episodes(20, 600, 5, 5, 15, n=10000, seed=77)
    assert np.array_equal(e1[0], e2[0]) and np.array_equal(e1[1], e2[1])
    assert e1[0].shape == (10000, 5) and e1[1].shape == (10000, 5, 20)
    keys = {D.episode_key(e1[0][k], e1[1][k]) for k in range(10000)}
    assert len(keys) == 10000
    # all classes are used, so the count is not tied to the number of classes
    assert set(np.unique(e1[0])) == set(range(20))


def test_episode_key_ignores_order_but_not_content():
    c = np.array([1, 2, 3, 4, 5])
    i = np.arange(100).reshape(5, 20)
    p = np.array([2, 0, 1, 4, 3])
    assert D.episode_key(c, i) == D.episode_key(c[p], i[p])
    j = i.copy()
    j[0, 0] = 599
    assert D.episode_key(c, i) != D.episode_key(c, j)


def test_split_classes_are_disjoint_if_data_present():
    import os
    root = "/home/woreom/datasets/mini_imagenet"
    if not os.path.exists(root):
        pytest.skip("mini-ImageNet not on this machine")
    sizes, seen = {}, set()
    for split in ("train", "val", "test"):
        x, lab = D.load_split(root, split, return_labels=True)
        sizes[split] = tuple(x.shape)
        assert not (seen & set(lab))
        seen |= set(lab)
    assert sizes == {"train": (64, 600, 3, 84, 84), "val": (16, 600, 3, 84, 84), "test": (20, 600, 3, 84, 84)}


def test_load_split_groups_images_by_their_own_label(tmp_path):
    import pickle
    rng = np.random.RandomState(0)
    lab = np.repeat([7, 3, 5], 4)
    rng.shuffle(lab)
    img = np.zeros((12, 84, 84, 3), np.uint8)
    for k, l in enumerate(lab):
        img[k] = l
    pickle.dump({"data": img, "labels": lab.tolist()},
                open(tmp_path / "miniImageNet_category_split_val.pickle", "wb"))
    x, labels = D.load_split(str(tmp_path), "val", return_labels=True, per_class=4)
    assert labels == [3, 5, 7]
    for c, l in enumerate(labels):
        assert bool((x[c] == l).all())


def test_batch_layout_matches_labels(tiny_images):
    c, i = torch.tensor([4, 0, 2]), torch.arange(9).reshape(3, 3)
    x, y_base, y_q = D.make_batch(tiny_images, c, i, shot=1)
    assert x.shape == (9, 3, 84, 84)
    # support first (class order), then query (class order)
    assert torch.equal(x[0], tiny_images[4, 0]) and torch.equal(x[1], tiny_images[0, 3])
    assert torch.equal(x[3], tiny_images[4, 1]) and torch.equal(x[4], tiny_images[4, 2])
    assert y_base.tolist() == [4, 0, 2, 4, 4, 0, 0, 2, 2]
    assert y_q.tolist() == [0, 0, 1, 1, 2, 2]


def test_augmentation_range_shape_and_reproducibility(tiny_images):
    x = tiny_images[0]
    a = D.augment(x, 96, torch.Generator().manual_seed(5))
    b = D.augment(x, 96, torch.Generator().manual_seed(5))
    c = D.augment(x, 96, torch.Generator().manual_seed(6))
    assert a.shape == (24, 3, 96, 96) and a.dtype == torch.float32
    assert float(a.min()) >= 0 and float(a.max()) <= 1
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_augmentation_is_per_image():
    x = torch.randint(0, 256, (1, 3, 84, 84), dtype=torch.uint8).repeat(8, 1, 1, 1)
    a = D.augment(x, 96, torch.Generator().manual_seed(0))
    assert len({round(float(v.sum()), 3) for v in a}) > 1
