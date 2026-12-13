"""The estimators under audit against the exact oracle, and the study's statistics."""

from __future__ import annotations

import dataclasses
import gzip
import struct
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from _reference import brute_force_patterns, seeded_torch_mlp
from mangrove.network import ExactMLP
from mangrove.regions import Domain, enumerate_regions
from mangrove.study.analysis import find_phases, undercount, undercount_change
from mangrove.study.data import read_idx
from mangrove.study.grokking import MnistRun, checkpoint_steps, parameters_of, train_mnist
from mangrove.study.local_complexity import ExactLocal, hyperplane_cuts, orthonormal_frame
from mangrove.study.sampling import sampled_region_counts
from mangrove.study.stats import (
    Interval,
    cluster_bootstrap,
    kendall_tau_b,
    pairwise_order,
    sign_agreement,
)
from mangrove.subspace import Neighbourhood, random_directions

F = Fraction


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("domain", [Domain.box(2), Domain.box(3), Domain.l1_ball(3, F(1, 2))])
def test_range_test_changes_no_region(domain: Domain, seed: int) -> None:
    # Without its support function the domain settles every neuron by LP, as before.
    net = ExactMLP.from_torch(seeded_torch_mlp((domain.dim, 4, 4, 1), seed))
    by_lp = dataclasses.replace(domain, support=None)
    quick = enumerate_regions(net, domain)
    slow = enumerate_regions(net, by_lp)
    assert {(r.pattern, r.full_dimensional, r.affine_map) for r in quick.regions} == {
        (r.pattern, r.full_dimensional, r.affine_map) for r in slow.regions
    }
    assert quick.cutting_neurons == slow.cutting_neurons
    assert quick.lp_count <= slow.lp_count


def test_range_test_keeps_a_side_that_only_touches_zero() -> None:
    box = Domain.box(1)
    assert box.constant_side([F(1)], F(1)) is None  # x + 1 ≥ 0, and it is 0 at x = -1
    assert box.constant_side([F(1)], F(2)) is True
    assert box.constant_side([F(1)], F(-1)) is False  # x - 1 ≤ 0 is inactive, zero included
    assert box.constant_side([F(0)], F(0)) is False


def test_orthonormal_frame_is_the_exact_one() -> None:
    frame = orthonormal_frame(20, 5, 3)
    assert np.allclose(frame.T @ frame, np.eye(5))
    rows = random_directions(20, 5, 3).rows()
    assert [[float(v) for v in row] for row in rows] == frame.tolist()


@pytest.mark.parametrize("seed", range(6))
def test_estimator_undercounts_and_is_exact_on_the_first_layer(seed: int) -> None:
    torch_net = seeded_torch_mlp((6, 8, 8, 2), seed)
    net = ExactMLP.from_torch(torch_net)
    frame = orthonormal_frame(6, 3, seed)
    points = np.random.default_rng(seed).uniform(-1, 1, size=(5, 6))
    estimate = hyperplane_cuts(parameters_of(torch_net), points, frame, 0.5)
    exact = ExactLocal(net, frame, 0.5)
    for x, e in zip(points, estimate, strict=True):
        cuts = exact.count(x.tolist()).cuts
        assert e[0] == cuts[0]
        assert e[1] <= cuts[1]


def test_estimator_misses_a_bend_between_vertices() -> None:
    # z = relu(x) + relu(-x) - 1/4 is |x| - 1/4: positive at both vertices ±1, negative between.
    first = (np.array([[1.0], [-1.0]]), np.zeros(2))
    second = (np.array([[1.0, 1.0]]), np.array([-0.25]))
    last = (np.array([[1.0]]), np.zeros(1))
    params = [first, second, last]
    net = ExactMLP.from_float_parameters(
        [w.tolist() for w, _ in params], [b.tolist() for _, b in params]
    )
    frame = np.array([[1.0]])
    assert hyperplane_cuts(params, np.zeros((1, 1)), frame, 1.0)[0].tolist() == [2, 0, 0]
    count = ExactLocal(net, frame, 1.0).count([0.0])
    assert count.cuts == (2, 1)
    assert count.regions == 4


def test_exact_local_matches_the_restriction_and_brute_force() -> None:
    torch_net = seeded_torch_mlp((5, 4, 3, 1), 1)
    net = ExactMLP.from_torch(torch_net)
    frame = orthonormal_frame(5, 2, 7)
    center = [0.25, -0.5, 0.125, 1.0, 0.0]
    local = ExactLocal(net, frame, 1.5)
    hood = Neighbourhood(tuple(F(v) for v in center), random_directions(5, 2, 7), F(3, 2))
    assert local.network_at(center) == hood.local_network(net)
    _, full = brute_force_patterns(local.network_at(center), local.domain)
    assert local.count(center).regions == len(full)


def test_sampled_counts_rise_to_the_exact_count() -> None:
    torch_net = seeded_torch_mlp((2, 6, 4, 1), 0)
    net = ExactMLP.from_torch(torch_net)
    exact = len(enumerate_regions(net, Domain.box(2), lower_dimensional=False).full_dimensional)
    counts = sampled_region_counts(parameters_of(torch_net), 1.0, [10, 1000, 200_000], seed=0)
    assert all(a <= b for a, b in pairwise(counts))
    assert counts[-1] == exact


def test_kendall_and_order_counts() -> None:
    x, y = np.array([1.0, 2.0, 3.0, 3.0]), np.array([1.0, 3.0, 2.0, 4.0])
    assert pairwise_order(x, y) == (4, 1, 1)
    assert kendall_tau_b(x, y) == pytest.approx(3 / np.sqrt(5 * 6))
    assert np.isnan(kendall_tau_b(x, np.ones(4)))


def test_sign_agreement_ignores_steps_where_both_are_flat() -> None:
    a = np.array([0.0, 1.0, 1.0, 0.0, 0.0])
    b = np.array([0.0, 2.0, 2.0, 3.0, 1.0])
    assert sign_agreement(a, b) == (1, 3)


def test_cluster_bootstrap_is_wider_than_ignoring_clusters() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=(5, 1)) + 0.01 * rng.normal(size=(5, 100))
    clustered = cluster_bootstrap(values, resamples=500)
    pooled = cluster_bootstrap(values.reshape(1, -1), resamples=500)
    assert clustered.low < clustered.value < clustered.high
    assert clustered.high - clustered.low > 5 * (pooled.high - pooled.low)


def test_checkpoints_are_log_spaced_and_training_is_deterministic() -> None:
    steps = checkpoint_steps(100_000, 8)
    assert (steps[0], steps[1], steps[-1]) == (0, 1, 100_000)
    assert steps == sorted(set(steps))
    rng = np.random.default_rng(0)
    x, y = rng.uniform(size=(40, 12)), rng.integers(0, 10, size=40)
    cfg = MnistRun(width=8, batch_size=16, steps=20)
    runs = []
    for _ in range(2):
        seen: list[int] = []

        def record(step: int, _: object, into: list[int] = seen) -> None:
            into.append(step)

        model = train_mnist(x, y, cfg, 3, record)
        assert seen == checkpoint_steps(20, 8)
        runs.append(parameters_of(model))
    for (w1, b1), (w2, b2) in zip(*runs, strict=True):
        assert np.array_equal(w1, w2)
        assert np.array_equal(b1, b2)


def test_read_idx(tmp_path: Path) -> None:
    path = tmp_path / "a.gz"
    path.write_bytes(gzip.compress(struct.pack(">HBBII", 0, 8, 2, 2, 3) + bytes(range(6))))
    assert read_idx(path).tolist() == [[0, 1, 2], [3, 4, 5]]
    path.write_bytes(gzip.compress(struct.pack(">HBBI", 0, 9, 1, 1) + b"\\0"))
    with pytest.raises(ValueError, match="unsigned bytes"):
        read_idx(path)


def phase_data(shape: list[float], seeds: int = 5, points: int = 60) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(0)
    return np.array(shape) + 0.1 * rng.normal(size=(seeds, points, len(shape)))


def test_phases_found_where_they_exist() -> None:
    steps = [0, 1, 10, 100, 1_000, 10_000, 100_000]
    p = find_phases(phase_data([3, 3, 2, 1, 2, 4, 1.5]), steps)
    assert (p.minimum_step, p.maximum_step) == (100, 10_000)
    assert p.verdicts == ("present", "present", "present")
    assert p.ascent.difference.value == pytest.approx(3, abs=0.05)


def test_noise_is_not_reported_as_phases() -> None:
    # The same flat curve 40 times: splitting the points keeps false positives near 2.5% each.
    steps = [0, 1, 10, 100, 1_000, 10_000, 100_000]
    rng = np.random.default_rng(1)
    present = 0
    for _ in range(40):
        p = find_phases(rng.normal(size=(5, 40, 7)), steps)
        present += sum(v == "present" for v in p.verdicts)
    assert present <= 12  # of 120


def test_monotone_decrease_has_no_ascent() -> None:
    steps = [0, 1, 10, 100, 1_000, 10_000, 100_000]
    p = find_phases(phase_data([7, 6, 5, 4, 3, 2, 1]), steps)
    assert p.descent.verdict == "present"
    assert p.ascent.verdict != "present"


def test_undercount_is_a_ratio_of_sums() -> None:
    exact = np.array([[10.0, 0.0], [5.0, 5.0]])
    estimate = np.array([[8.0, 0.0], [5.0, 5.0]])
    u = undercount(estimate, exact)
    assert u.value == pytest.approx(0.1)
    assert undercount(exact, exact) == Interval(0.0, 0.0, 0.0)


def test_undercount_change_finds_the_worst_checkpoint() -> None:
    exact = np.full((5, 40, 4), 10.0)
    estimate = exact - np.array([0.0, 1.0, 3.0, 2.0])
    low, high, change = undercount_change(estimate, exact)
    assert (low, high) == (0, 2)
    assert change.value == pytest.approx(0.3)
    assert change.low > 0


def test_undercount_change_does_not_report_noise() -> None:
    # 42 checkpoints with one true undercount of 10%. Among the 861 pairs of checkpoints some differ
    # by chance, but the pair picked on one half should not differ on the other.
    rng = np.random.default_rng(2)
    found = 0
    for _ in range(20):
        exact = rng.poisson(20, size=(5, 40, 42)).astype(float)
        estimate = rng.binomial(exact.astype(int), 0.9).astype(float)
        _, _, change = undercount_change(estimate, exact)
        found += change.low > 0
    assert found <= 4  # of 20
