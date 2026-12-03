# Author: Claude Code, 2026-11-21; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Properties of lobfid.codelength.window_bits, checked against direct numpy arithmetic on a stand-in model whose
logits are known, and (when a trained checkpoint is on disk) against the perplexity the training code wrote."""
import json
import math
import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lobfid.codelength import N_PREFIX_TOKENS, field_mask, window_bits  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RANGES = [(0, 4), (4, 6), (6, 37), (37, 53), (53, 69)]     # type, side, offset (K = 15), size, dt: the dataset's layout
VOCAB = 69


class TableModel(torch.nn.Module):
    """logits at position t depend only on the token at t (a lookup table), so the right answer is easy to write down."""

    def __init__(self, table):
        super().__init__()
        self.table = torch.as_tensor(table, dtype=torch.float32)

    def forward(self, idx):
        return self.table[idx]


def _legal_batch(rng, n_windows, n_msgs):
    """Random windows whose message tokens each lie in their own field, behind a 40-token prefix."""
    msgs = np.stack([rng.integers(lo, hi, size=(n_windows, n_msgs)) for lo, hi in RANGES], axis=2).reshape(n_windows, -1)
    prefix = rng.integers(0, VOCAB, size=(n_windows, N_PREFIX_TOKENS))
    return torch.as_tensor(np.concatenate([prefix, msgs], axis=1), dtype=torch.long)


def _direct_bits(table, x, temperature, restrict):
    """The same quantity written the long way: one softmax per token, sliced to the field as the sampler slices it."""
    x = x.numpy()
    n_msgs = (x.shape[1] - N_PREFIX_TOKENS) // 5
    out = np.zeros((x.shape[0], n_msgs, 5))
    for b in range(x.shape[0]):
        for j in range(n_msgs * 5):
            t = N_PREFIX_TOKENS + j
            logits = table[x[b, t - 1]].astype(np.float64) / temperature
            lo, hi = RANGES[j % 5] if restrict else (0, VOCAB)
            z = logits[lo:hi] - logits[lo:hi].max()
            logp = z - math.log(np.exp(z).sum())
            out[b, j // 5, j % 5] = -logp[x[b, t] - lo] / math.log(2.0)
    return out


@pytest.mark.parametrize("temperature", [1.0, 0.8, 1.3])
@pytest.mark.parametrize("restrict", [True, False])
def test_matches_the_long_way(temperature, restrict):
    rng = np.random.default_rng(7)
    table = rng.normal(0.0, 2.0, size=(VOCAB, VOCAB))
    x = _legal_batch(rng, 6, 9)
    got = window_bits(TableModel(table), x, RANGES, temperature=temperature, restrict=restrict).numpy()
    want = _direct_bits(table, x, temperature, restrict)
    assert got.shape == (6, 9, 5)
    assert np.allclose(got, want, atol=2e-4), f"largest difference {np.abs(got - want).max()} bits"


def test_uniform_model_costs_log2_of_the_field_size():
    rng = np.random.default_rng(1)
    x = _legal_batch(rng, 4, 7)
    model = TableModel(np.zeros((VOCAB, VOCAB)))
    restricted = window_bits(model, x, RANGES, restrict=True).numpy()
    for i, (lo, hi) in enumerate(RANGES):
        assert np.allclose(restricted[:, :, i], math.log2(hi - lo), atol=1e-5), "a uniform model must pay log2(field size) per token"
    whole = window_bits(model, x, RANGES, restrict=False).numpy()
    assert np.allclose(whole, math.log2(VOCAB), atol=1e-5), "with no restriction a uniform model pays log2(vocabulary) per token"


def test_restricting_to_the_field_never_costs_bits():
    rng = np.random.default_rng(3)
    table = rng.normal(0.0, 3.0, size=(VOCAB, VOCAB))
    x = _legal_batch(rng, 8, 11)
    model = TableModel(table)
    a = window_bits(model, x, RANGES, restrict=True).numpy()
    b = window_bits(model, x, RANGES, restrict=False).numpy()
    assert (a <= b + 1e-5).all(), "removing probability from tokens of other fields can only raise the true token's probability"


def test_changing_the_last_message_changes_only_its_own_bits():
    """Guards the alignment of logits and targets: the bits of message j sit in row j and nowhere else."""
    rng = np.random.default_rng(5)
    table = rng.normal(0.0, 1.0, size=(VOCAB, VOCAB))
    x = _legal_batch(rng, 3, 5)
    a = window_bits(TableModel(table), x, RANGES).numpy()
    assert (a > 0).all()
    y = x.clone()
    y[:, -5:] = (x[:, -5:] - torch.tensor([lo for lo, _ in RANGES]) + 1) % torch.tensor([hi - lo for lo, hi in RANGES]) + torch.tensor([lo for lo, _ in RANGES])
    b = window_bits(TableModel(table), y, RANGES).numpy()
    assert np.array_equal(a[:, :-1], b[:, :-1]), "messages before the changed one must be scored identically"
    assert not np.array_equal(a[:, -1], b[:, -1]), "the changed message must be scored differently"


def test_field_mask_shape_and_content():
    m = field_mask(RANGES, VOCAB, "cpu")
    assert m.shape == (5, VOCAB)
    for i, (lo, hi) in enumerate(RANGES):
        assert torch.isfinite(m[i]).sum().item() == hi - lo and (m[i, lo:hi] == 0).all()


@pytest.mark.gpu
@pytest.mark.data
def test_reproduces_the_training_perplexity_on_a_real_checkpoint():
    """With no restriction, temperature 1 and the trained context, the 400-window figure is the one lobfid.train wrote."""
    run_dir = ROOT / "results" / "train" / "run1"
    pj = run_dir / "perplexity.json"
    if not pj.exists():
        pytest.skip("no trained run1 on this machine")
    from lobfid.codelength import codelength_for
    written = json.loads(pj.read_text())
    step = max(int(k) for k in written)
    res = codelength_for("run1", step, 1.0, json.loads((run_dir / "manifest.json").read_text())["config"]["ctx_msgs"], ROOT, n_last=2000)
    chk = res["check_against_training"]
    assert chk is not None and chk["relative_difference"] < 1e-3, chk
    val = next(d for d in res["days"].values() if d["role"] == "val")
    assert val["all_positions"]["as_sampled"]["bits_per_message"] <= val["all_positions"]["unrestricted_T1"]["bits_per_message"] + 1e-6
