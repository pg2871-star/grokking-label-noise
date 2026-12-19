"""Checks for the data-split invariants every result in the report depends on.

    python -m pytest -q
"""
import os, sys
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from grok import make_data, split_val, twin_groups, split_stats, fourier_energy, run_name, Transformer

P = 97


def pairs(x):
    return [(int(a), int(b)) for a, b, _ in x.tolist()]


@pytest.mark.parametrize("split", ["random", "paired"])
@pytest.mark.parametrize("frac", [0.3, 0.5])
def test_split_is_a_partition(split, frac):
    x_tr, _, x_te, _ = make_data(P, frac, 0.0, 0, split)
    tr, te = set(pairs(x_tr)), set(pairs(x_te))
    assert len(tr) == len(x_tr) == int(frac * P * P)
    assert not tr & te
    assert len(tr | te) == P * P


def test_labels_are_correct_without_noise():
    x_tr, y_tr, x_te, y_te = make_data(P, 0.3, 0.0, 1)
    assert torch.equal(y_tr, (x_tr[:, 0] + x_tr[:, 1]) % P)
    assert torch.equal(y_te, (x_te[:, 0] + x_te[:, 1]) % P)


@pytest.mark.parametrize("noise", [0.05, 0.2, 0.3])
def test_noise_corrupts_exactly_n_training_labels_and_never_test(noise):
    x_tr, y_tr, x_te, y_te = make_data(P, 0.3, noise, 2)
    wrong = (y_tr != (x_tr[:, 0] + x_tr[:, 1]) % P).sum().item()
    assert wrong == int(noise * len(y_tr))                     # every corrupted label is truly wrong
    assert torch.equal(y_te, (x_te[:, 0] + x_te[:, 1]) % P)    # test set is always clean


def test_noise_does_not_change_which_pairs_are_trained_on():
    a = make_data(P, 0.3, 0.0, 0)
    b = make_data(P, 0.3, 0.2, 0)
    assert torch.equal(a[0], b[0]) and torch.equal(a[2], b[2])


def test_paired_split_has_no_twin_leak():
    x_tr, _, x_te, _ = make_data(P, 0.4, 0.0, 0, "paired")
    tr = set(pairs(x_tr))
    leaks = sum((b, a) in tr for a, b in pairs(x_te))
    assert leaks <= 1          # at most one {a,b} group can straddle the cut point


def test_random_split_twin_fraction_matches_train_fraction():
    x_tr, _, x_te, _ = make_data(P, 0.3, 0.0, 0)
    _, swap = split_stats(x_tr, x_te, P)
    assert abs(swap.float().mean().item() - 0.3) < 0.02


def test_val_split_leaves_training_set_unchanged():
    x_tr, y_tr, x_te, y_te = make_data(P, 0.3, 0.1, 0)
    x_te2, y_te2, x_va, y_va = split_val(x_te, y_te, P, 0.1)
    assert len(y_va) == int(0.1 * P * P)
    assert not set(pairs(x_va)) & set(pairs(x_te2))
    assert len(y_va) + len(y_te2) == len(y_te)
    assert not set(pairs(x_va)) & set(pairs(x_tr))


def test_twin_groups_match_brute_force():
    x_tr, y_tr, x_te, _ = make_data(P, 0.3, 0.1, 3)
    group, twin_label = twin_groups(x_tr, y_tr, x_te, P)
    lab = {pr: int(y) for pr, y in zip(pairs(x_tr), y_tr.tolist())}
    for i, (a, b) in enumerate(pairs(x_te)):
        if (b, a) not in lab:
            assert group[i] == 0 and twin_label[i] == -1
        else:
            wrong = lab[(b, a)] != (a + b) % P
            assert group[i] == (2 if wrong else 1)
            assert twin_label[i] == lab[(b, a)]


def test_fourier_energy_is_a_distribution_and_detects_a_pure_wave():
    m = Transformer(P, d=16)
    e = fourier_energy(m, P)
    assert e.shape == (P // 2,) and abs(e.sum().item() - 1) < 1e-5
    with torch.no_grad():                                       # embed a with cos/sin at k = 7 only
        a = torch.arange(P).float()
        m.tok.weight[:P] = 0
        m.tok.weight[:P, 0] = torch.cos(2 * torch.pi * 7 * a / P)
        m.tok.weight[:P, 1] = torch.sin(2 * torch.pi * 7 * a / P)
    e = fourier_energy(m, P)
    assert e.argmax().item() == 6 and e[6].item() > 0.999      # index 6 = frequency 7


def test_run_names_are_unique_per_config():
    cfgs = [dict(frac=0.3, wd=1.0, noise=0.0, seed=0),
            dict(frac=0.3, wd=1.0, noise=0.0, seed=0, steps=100000),
            dict(frac=0.3, wd=1.0, noise=0.0, seed=0, split="paired"),
            dict(frac=0.3, wd=1.0, noise=0.0, seed=0, val_frac=0.1)]
    names = [run_name(c) for c in cfgs]
    assert len(set(names)) == len(names)
    assert names[0] == "p97_frac0.3_wd1.0_noise0.0_seed0"      # matches every existing result file
