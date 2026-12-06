import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models_info.sae import SparseAutoencoder
from wisdom.foundation.adapters import ActivationBatch, pool, tap
from wisdom.foundation.coverage import catalogue_coverage, coverage, quantize
from wisdom.foundation.circuits import (
    Node,
    Trace,
    catalogue,
    circuit_matrix,
    observations,
)
from wisdom.foundation.data import split_check
from wisdom.foundation.evaluation import _rq2
from wisdom.foundation.intervene import _paired_controls
from wisdom.foundation.sae import load_sae, reconstruction, train_sae


def test_pool_mask_and_order():
    x = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [999.0, 0.0]], [[5.0, 6.0], [999.0, 0.0], [7.0, 8.0]]]
    )
    mask = torch.tensor([[1, 1, 0], [1, 0, 1]], dtype=torch.bool)
    batch = ActivationBatch(x, mask, ("a", "b"), ("token",) * 3, "hook", "revision")
    assert batch.dtype == torch.float32
    assert torch.equal(pool(x, mask), torch.tensor([[3.0, 4.0], [7.0, 8.0]]))
    assert torch.equal(pool(x, mask, "mean"), torch.tensor([[2.0, 3.0], [6.0, 7.0]]))
    assert torch.equal(
        pool(x.flip(0), mask.flip(0), "max"), pool(x, mask, "max").flip(0)
    )
    assert torch.equal(pool(x[:1, :2], mask[:1, :2]), pool(x, mask)[:1])
    assert pool(x, mask & False).isnan().all()


def test_tap_cleanup_and_tuple_noop():
    class Layer(nn.Module):
        def forward(self, x):
            return x.square(), "metadata"

    m = Layer()
    x = torch.tensor([2.0])
    with tap(m) as saved:
        assert torch.equal(m(x)[0], torch.tensor([4.0]))
        assert torch.equal(saved[0], torch.tensor([4.0]))
    with pytest.raises(RuntimeError), tap(m, lambda y: y + 1):
        assert m(x)[1] == "metadata"
        raise RuntimeError("body exception")
    assert not m._forward_hooks
    assert torch.equal(m(x)[0], torch.tensor([4.0]))


def test_sae_shapes_k_unit_norm_and_derivative():
    torch.manual_seed(17)
    model = SparseAutoencoder(4, 8, 2)
    values = torch.randn(5, 3, 4)
    latent = model.encode(values)
    assert latent.shape == (5, 3, 8) and (latent.count_nonzero(-1) <= 2).all()
    assert model(values).shape == values.shape
    assert model.encode(torch.zeros(1, 4)).count_nonzero() == 0
    torch.testing.assert_close(model.decoder.weight.norm(dim=0), torch.ones(8))
    torch.testing.assert_close(model.encode(values.flip(0)), latent.flip(0))
    z = latent[0, 0].detach().requires_grad_()
    baseline = z.detach()
    edit = values[0, 0] + model.delta(z - baseline)
    target = torch.tensor([1.0, 2.0, 0.0, -1.0])
    (effect,) = torch.autograd.grad(edit @ target, z)
    step = torch.zeros_like(z)
    step[1] = 1e-3
    estimated = ((values[0, 0] + model.delta(step)) @ target - edit @ target) / 1e-3
    torch.testing.assert_close(estimated, effect[1], atol=3e-4, rtol=3e-4)
    with pytest.raises(ValueError):
        SparseAutoencoder(4, 8, 0)


def test_fit_and_resume_planted_sparse_features(tmp_path):
    torch.manual_seed(75)
    axis = torch.linalg.qr(torch.randn(8, 8)).Q
    labels = torch.arange(960) % 8
    strength = torch.rand(960, 1) + 0.5
    x = axis[labels] * strength
    bank = {
        "train": x[:768],
        "val": x[768:],
        "id": "fixed",
        "revision": "synthetic",
        "hook": "planted",
    }
    config = {
        "training": {
            "steps": 130,
            "batch_activations": 48,
            "lr": 0.01,
            "expansion": 2,
            "topk": 1,
            "relu_l1": 0.0,
        }
    }
    p = tmp_path / "sae.pth"
    metrics = train_sae(bank, config, 4, "cpu", p)
    assert metrics["trained"]["mse"] < metrics["frozen"]["mse"] / 2
    model = load_sae(p, "cpu")
    assert reconstruction(model, x[768:]) == metrics["trained"]
    keys = model.encode(x[768:]).argmax(1)
    purity = sum(
        int(torch.bincount(labels[768:][keys == j], minlength=8).max())
        for j in range(model.width)
    ) / len(keys)
    assert purity >= 0.8
    assert (
        train_sae(bank, config, 4, "cpu", p)["checkpoint_sha256"]
        == metrics["checkpoint_sha256"]
    )
    with pytest.raises(ValueError):
        train_sae({**bank, "id": "different"}, config, 4, "cpu", p)


def test_exact_combinations_union_missing_and_large_integer():
    sizes = {"x": 2, "y": 3}
    ids = np.array([[0, 1], [1, 2], [0, 1], [-1, 2]])
    assert coverage(ids, sizes) == {
        "coverage": 2 / 6,
        "total": 6,
        "covered": 2,
        "valid": 3,
        "max_attainable": 0.5,
    }
    assert coverage(ids[::-1], sizes) == coverage(ids, sizes)
    assert (
        coverage(np.zeros((1, 80), dtype=int), {str(i): 3 for i in range(80)})["total"]
        == 3**80
    )
    assert coverage(np.empty((1, 0), dtype=int), {})["coverage"] is None
    assert catalogue_coverage(np.empty((2, 0)))["coverage"] is None
    q = quantize(
        np.array([[0, 1], [0, 0], [10, 10], [11, 9]]), ("x", "y"), "KMeans", 2, 3
    )
    assert q.sizes == {"x": 2, "y": 2}
    assert q.assign(np.array([[0, np.nan]])).tolist() == [[0, -1]]
    with pytest.raises(ValueError):
        quantize(np.ones((4, 2)), ("x", "y"), "KMeans", 2, 3)


def _graph(edges, *, dropped=(), positions=(0, 1, 2, 2)):
    return Trace(
        [
            Node("feature", 0, positions[0], 11, "context"),
            Node("feature", 1, positions[1], 12, "context"),
            Node("feature", 1, positions[2], 12, "context"),
            Node("target", 2, positions[3], 0, "response"),
        ],
        edges,
        set(dropped),
        {"incoming_mass": [1.0] * 4},
    )


def test_circuits_direction_sign_coherence_stable_catalogue_and_missing():
    paired = _graph([(0, 1, 0.2), (1, 3, -0.9)])
    coherent = [k for k in observations(paired, 0.1) if k.startswith("path|")]
    assert len(coherent) == 1 and "|+|" in coherent[0] and "|-|" in coherent[0]
    assert not any(
        k.startswith("path|")
        for k in observations(_graph([(0, 1, 0.2), (2, 3, -0.9)]), 0.1)
    )
    lhs, rhs = _graph([(0, 1, 0.2)]), _graph([(1, 3, -0.9)])
    assert all(
        e["kind"] != "path"
        for e in catalogue(
            [lhs, rhs], "hash", limit=10, threshold=0.1, min_prevalence=1
        )["items"]
    )
    cat = catalogue(
        [lhs, paired, rhs], "hash", limit=10, threshold=0.1, min_prevalence=1
    )
    assert cat == catalogue(
        [rhs, paired, lhs], "hash", limit=10, threshold=0.1, min_prevalence=1
    )
    copy = Trace.deserialize(paired.serialize())
    assert copy == paired
    scores = circuit_matrix(
        [paired, lhs, None, _graph([], dropped=("feature:1:12:context",))], cat
    )
    idx = next(i for i, e in enumerate(cat["items"]) if e["kind"] == "path")
    assert (
        scores[0, idx] == 0.2
        and scores[1, idx] == 0
        and np.isnan(scores[2:, idx]).all()
    )
    projected = _graph([], dropped=("feature:1:12:context",))
    projected.meta["omission_catalogue"] = cat["sha256"]
    np.testing.assert_equal(circuit_matrix([projected], cat), scores[-1:])
    with pytest.raises(ValueError, match="different frozen catalogue"):
        circuit_matrix([projected], {**cat, "sha256": "changed"})
    with pytest.raises(ValueError):
        _graph([(3, 99, 0.8)])


@pytest.mark.parametrize("encoded", (False, True))
def test_ablation_control_search_passes_incompatible_groups(encoded):
    activation = torch.tensor([[[900.0] * 6, [10.0, 10.0, 5.0, 4.0, 0.02, 0.01]]])
    mask = torch.tensor([[False, True]])
    ae = None
    if encoded:
        ae = SparseAutoencoder(6, 6, None).requires_grad_(False)
        ae.encoder.weight.copy_(torch.eye(6))
        ae.decoder.weight.copy_(torch.eye(6))
        ae.decoder.weight[:, 3].copy_(ae.decoder.weight[:, 2])
    controls, target_norm = _paired_controls(
        np.random.default_rng(41), np.arange(6), [0, 1], 2, ae, activation, mask
    )
    z = activation if ae is None else ae.encode(activation)
    assert controls["bottom"][0] == [3, 2]
    for subset, scale in controls.values():
        component = torch.zeros_like(z)
        component[..., subset] = z[..., subset]
        delta = component if ae is None else ae.delta(component)
        assert 0.2 <= scale <= 5
        assert float(delta[mask].norm() * scale) == pytest.approx(target_norm)


def test_rq2_independently_generated_random_edits_exclude_guided_candidate():
    rows = [
        {"edit": None, "guided": False, "parent_row": 0, "fault": False},
        {"edit": {"patches": [7]}, "guided": True, "parent_row": 0, "fault": False},
        {"edit": {"patches": [4]}, "guided": False, "parent_row": 0, "fault": False},
    ]
    scores = _rq2(
        np.array([[0], [1], [0]]),
        {"a": 2},
        rows,
        np.random.default_rng(1),
        5,
        independent_random=True,
    )
    assert scores["random_rows"] == [2]
    assert scores["delta"] == 0.5


def test_split_disjoint():
    split_check({"build": [{"id": "p"}], "test": [{"id": "q"}]})
    with pytest.raises(ValueError):
        split_check({"build": [{"id": "p"}], "test": [{"id": "p"}]})


def test_bo_invalid_budget_and_resume(tmp_path):
    from wisdom.foundation.evaluation import resumable_search

    out = tmp_path / "bo.json"
    attempts = []

    def objective(knobs):
        attempts.append(knobs)
        k = knobs["g"]
        return {"score": float(k) if k != 4 else -2.0, "feasible": k != 4}

    default = {"g": 1}
    result = resumable_search(
        {"g": [1, 2, 3, 4]}, default, objective, out, "split", 41, 2, 2
    )
    assert result["backend"] == "sklearn"
    assert result["bo_attempts"] == result["random_attempts"] == 4
    assert result["bo"]["config"] == {"g": 3}
    assert len(attempts) == 4
    again = resumable_search(
        {"g": [1, 2, 3, 4]}, default, objective, out, "split", 41, 2, 2
    )
    assert again == result and len(attempts) == 4
    with pytest.raises(ValueError):
        resumable_search(
            {"g": [1, 2, 3, 4]}, default, objective, out, "different", 41, 2, 2
        )


def test_vit_scoped_edge_intervention_finite_difference():
    from torchvision.models.vision_transformer import VisionTransformer
    from wisdom.foundation.adapters import ModelAdapter
    from wisdom.foundation.circuits import trace_vision

    torch.manual_seed(82)
    backbone = (
        VisionTransformer(32, 16, 2, 2, 8, 12, num_classes=3)
        .eval()
        .requires_grad_(False)
    )
    with torch.no_grad():
        backbone.heads.head.weight.copy_(torch.randn_like(backbone.heads.head.weight))
    adapter = ModelAdapter(backbone, "toy", "encoder.layers.encoder_layer_1", "vision")
    image = torch.randn(1, 3, 32, 32)
    mask = torch.ones(1, 5, dtype=torch.bool)
    graph = trace_vision(adapter, image, mask, 0, 1, cap=8)
    target = len(graph.nodes) - 1
    chosen = max((e for e in graph.edges if e[1] == target), key=lambda e: abs(e[2]))
    j = graph.nodes[chosen[0]].index
    block = backbone.encoder.layers[-1]

    def edit(values):
        result = values.clone()
        result[:, 0, j] *= 0.999
        return result

    with torch.no_grad(), tap(block.mlp[1], edit):
        y = adapter.forward(image, mask)
    slope = (graph.meta["margin"] - float(y[0, 0] - y[0, 1])) / 0.001
    assert math.isclose(slope, chosen[2], abs_tol=0.003, rel_tol=0.03)
