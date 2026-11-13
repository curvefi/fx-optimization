"""Runs of one grid on different block tapes or time windows stack along a `run` axis; a selected cell replays from
its own run; runs of one window add a worst slice, windows of different lengths add mean and worst slices."""

from __future__ import annotations

import numpy as np
import pytest

from fxopt.explorer import _dataset, _source
from fxopt.grid import CartesianGrid
from fxopt.results import ResultColumns

AXES = {"pool.a": [1.0, 2.0], "pool.b": [10.0, 20.0, 30.0]}   # 2 x 3 cells, ordinal = 3 * ia + ib


def _run(run_id: str, offset: float, *, tape: str, axes=AXES, start: int = 0, end: int = 0,
         gap: float = 0.0, defaults: dict | None = None) -> ResultColumns:
    grid = CartesianGrid({"policy_params": [0.0], "pool": {}}, axes)
    count = len(grid)
    metadata = {"axes": {name: list(grid.axes[name]) for name in sorted(grid.axes)}, "shape": list(grid.shape),
                "candidate_defaults": defaults or {}, "open_session": {"block_tape_path": tape, "start_time": start, "end_time": end}}
    metrics = {"m": np.arange(count) + offset, "max_7d_rel_price_diff": np.full(count, gap),
               "yb_external_growth_eth": np.full(count, 1.0 + offset / 1000)}
    return ResultColumns(run_id=run_id, metadata=metadata, available_metrics=tuple(metrics), ordinals=np.arange(count),
                         metrics=metrics, status_codes=np.zeros(count, np.uint8), grid=grid)


def test_runs_stack_on_a_last_run_axis_and_route_replay_to_their_own_run() -> None:
    usdt, usd = _run("usdt", 0.0, tape="usdt.npz"), _run("usd", 100.0, tape="usd.npz")
    data = _dataset([usdt, usd])
    assert data.axis_keys == ("pool.a", "pool.b", "run") and data.shape == (2, 3, 3)
    assert data.metrics["m"][1, 2, 1] == 105.0 and data.metrics["m"][1, 2, 0] == 5.0

    run, ordinal = _source([usdt, usd], data.point((1, 2, 1)))
    assert run is usd and ordinal == 5
    assert run.candidate_at(ordinal).pool_overrides == {"a": 2.0, "b": 30.0}
    single = _dataset([usdt])
    assert single.axis_keys == ("pool.a", "pool.b") and _source([usdt], single.point((1, 2))) == (usdt, 5)

    with pytest.raises(ValueError, match="stacked runs"):
        _dataset([usdt, _run("x", 0.0, tape="usd.npz", axes={**AXES, "pool.b": [10.0, 20.0, 40.0]})])
    # Arbitrage costs may differ like the tape; any other default may not.
    hurdle = {"pool": {"costs": {"entry_edge_bps": 1.5}, "ma_time": 865}}
    none = {"pool": {"costs": {"entry_edge_bps": 0.0}, "ma_time": 865}}
    assert _dataset([_run("a", 0.0, tape="a.npz", defaults=hurdle), _run("b", 1.0, tape="b.npz", defaults=none)]).shape == (2, 3, 3)
    with pytest.raises(ValueError, match="stacked runs"):
        _dataset([_run("a", 0.0, tape="a.npz", defaults=hurdle),
                  _run("b", 1.0, tape="b.npz", defaults={"pool": {"costs": {"entry_edge_bps": 0.0}, "ma_time": 600}})])


def test_windows_of_different_lengths_add_partition_weighted_mean_and_worst_slices() -> None:
    day = 86_400
    full = _run("full", 0.0, tape="t.npz", end=5 * day, gap=0.01)
    first = _run("h1", 100.0, tape="t.npz", end=2 * day, gap=0.05)
    second = _run("h2", 200.0, tape="t.npz", start=2 * day, end=5 * day, gap=0.02)
    data = _dataset([full, first, second])
    assert data.axis("run").values == ("full", "h1", "h2", "mean (each partition weighted equally)", "worst window")
    # The full window and the two unequal halves (2 and 3 days) are two partitions: weights 1/2, 1/4, 1/4.
    np.testing.assert_allclose(data.metrics["m"][..., 3], np.arange(6).reshape(2, 3) + 75.0)
    np.testing.assert_allclose(data.metrics["m"][..., 4], np.arange(6).reshape(2, 3))
    assert np.all(data.metrics["max_7d_rel_price_diff"][..., 3:] == 0.05)
    np.testing.assert_allclose(data.metrics["yb_external_apy"][0, 0, :3], [0.0, 1.1 ** (365 / 2) - 1, 1.2 ** (365 / 3) - 1])
    with pytest.raises(ValueError, match="aggregate slice"):
        _source([full, first, second], data.point((0, 0, 3)))
    # Different arbitrage costs: the windows stay separate slices, with no mean or worst across cost regimes.
    hurdle, none = {"pool": {"costs": {"entry_edge_bps": 1.5}}}, {"pool": {"costs": {"entry_edge_bps": 0.0}}}
    mixed = _dataset([_run("full", 0.0, tape="t.npz", end=4 * day, defaults=hurdle),
                      _run("h1", 100.0, tape="t.npz", end=2 * day, defaults=none),
                      _run("h2", 200.0, tape="t.npz", start=2 * day, end=4 * day, defaults=none)])
    assert mixed.axis("run").values == ("full", "h1", "h2")


def test_window_aggregates_keep_flags_exact() -> None:
    day = 86_400
    runs = [_run(f"s{k}", 0.0, tape="t.npz", start=k * day, end=(k + 1) * day) for k in range(6)]
    for run in runs:
        run.metrics["yb_par_valid"], run.metrics["early_stop_ts"] = np.ones(6), np.zeros(6)
    runs[2].metrics["early_stop_ts"][0] = 5 * day  # one window stopped at cell 0
    data = _dataset(runs)  # six weights of 1/6: a mean of the flag would be 0.9999999999999999
    assert np.all(data.metrics["yb_par_valid"][..., 6:] == 1.0)
    stopped = np.zeros((2, 3, 2))
    stopped[0, 0] = 5 * day
    np.testing.assert_array_equal(data.metrics["early_stop_ts"][..., 6:], stopped)


def test_runs_of_one_window_get_a_worst_slice() -> None:
    off, on = _run("off", 0.0, tape="t.npz", gap=0.04), _run("on", 100.0, tape="t.npz", gap=0.09)
    on.metrics["max_7d_rel_price_diff"][0] = -1.0  # a missing gap stays missing in the worst slice
    off.metrics["tw_real_slippage_1pct"], on.metrics["tw_real_slippage_1pct"] = np.full(6, -0.001), np.full(6, 0.03)
    data = _dataset([off, on])
    assert data.axis("run").values == ("off", "on", "worst of all runs")
    np.testing.assert_allclose(data.metrics["m"][..., 2], np.arange(6).reshape(2, 3))
    gap = data.metrics["max_7d_rel_price_diff"][..., 2].ravel()
    assert np.isnan(gap[0]) and np.all(gap[1:] == 0.09)
    # Slippage: larger is worse, and a valid negative slippage is not the -1 missing marker.
    assert np.all(data.metrics["tw_real_slippage_1pct"][..., 2] == 0.03)
    with pytest.raises(ValueError, match="aggregate slice"):
        _source([off, on], data.point((0, 1, 2)))


def test_slices_show_chosen_policy_slices_in_order_and_replay_their_stored_ordinal() -> None:
    usdt, usd = _run("usdt", 0.0, tape="usdt.npz"), _run("usd", 100.0, tape="usd.npz")
    data = _dataset([usdt, usd], (2, 0))  # last grid axis pool.b: keep 30 then 10
    assert data.axis_keys == ("pool.a", "slice/pool.b", "run") and data.shape == (2, 2, 3)
    assert data.axis("slice/pool.b").values == ((2, 30.0), (0, 10.0))
    assert data.metrics["m"][1, 0, 1] == 105.0 and data.metrics["m"][1, 1, 0] == 3.0
    run, ordinal = _source([usdt, usd], data.point((1, 0, 1)), (2, 0))
    assert run is usd and ordinal == 5 and run.candidate_at(ordinal).pool_overrides == {"a": 2.0, "b": 30.0}
    assert _source([usdt], _dataset([usdt], (1,)).point((0, 0)), (1,)) == (usdt, 1)
    with pytest.raises(ValueError, match="--slices"):
        _dataset([usdt], (0, 3))
    with pytest.raises(ValueError, match="--slices"):
        _dataset([usdt], ())
