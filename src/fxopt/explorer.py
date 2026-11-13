"""Interactive mature heatmaps backed directly by fxopt's two result files."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from dataclasses import replace
import tempfile
from pathlib import Path, PurePath
from typing import Sequence

import numpy as np

from curve_fx_sim.plotting.explorer import HeatmapExplorer
from curve_fx_sim.plotting.heatmap import (
    HeatmapAxis,
    HeatmapDataset,
    HeatmapSelection,
    infer_scale,
)
from curve_fx_sim.plotting.masked_metrics import (
    masked_metric_slippage_source,
    masked_metric_source,
    masked_metric_uses_slippage,
    masked_metric_validity_source,
)
from .candidates import candidate_id
from .results import ResultColumns, read_result_columns
from .shiftclick import shiftclick_figure, trace_stored_candidate


def _metric_columns(
    requested: Sequence[str],
    available: Sequence[str],
    *,
    need_final_price_diff: bool = False,
    need_slippage: bool = False,
) -> tuple[str, ...]:
    available_set = set(available)
    needed: set[str] = set()
    for name in requested:
        source = masked_metric_source(name, available_set)
        needed.add(source or name)
        if source is None:
            continue
        if (validity := masked_metric_validity_source(source)) is not None:
            needed.add(validity)  # absent from the run: the heatmap reports the metric unavailable
        price_diff = next(
            (item for item in ("max_7d_rel_price_diff", "max_rel_price_diff")
             if item in available_set),
            None,
        )
        if price_diff is not None:
            needed.add(price_diff)
        if need_final_price_diff and "final_rel_price_diff" in available_set:
            needed.add("final_rel_price_diff")
        slippage_source = masked_metric_slippage_source(name)
        if slippage_source is not None or (
            need_slippage and masked_metric_uses_slippage(name, available_set)
        ):
            slippage_source = slippage_source or "tw_real_slippage_1pct"
            if slippage_source in available_set:
                needed.add(slippage_source)
    return tuple(name for name in available if name in needed)


def _heatmap_axis(name: str, raw_values: object) -> HeatmapAxis:
    if not isinstance(raw_values, list) or not raw_values:
        raise ValueError(f"run axis {name!r} has invalid values")
    values = tuple(raw_values)
    grouped = isinstance(values[0], dict)
    if any(isinstance(value, dict) != grouped for value in values):
        raise ValueError(f"run axis {name!r} mixes scalar and grouped values")
    if not grouped:
        return HeatmapAxis(names=(name,), values=values, scale=infer_scale(values))

    member_names = tuple(sorted(values[0]))
    if not member_names or any(tuple(sorted(value)) != member_names for value in values):
        raise ValueError(f"run axis {name!r} grouped values have inconsistent members")
    rows = tuple(tuple(value[member] for member in member_names) for value in values)
    if len(member_names) == 1:
        scalar_values = tuple(row[0] for row in rows)
        return HeatmapAxis(
            names=member_names,
            values=scalar_values,
            scale=infer_scale(scalar_values),
        )
    return HeatmapAxis(names=member_names, values=rows, scale="categorical")


EXTERNAL_APY = "yb_external_apy"  # derived: yb_external_growth_eth annualised over the run's time window
_WINDOW_KEYS = ("start_time", "end_time")
WORST_WINDOW, WORST_RUNS = "worst window", "worst of all runs"  # run-slider labels of the worst slices
_FLAGS = ("yb_par_valid", "early_stop_ts")  # per-run flags: aggregates take the worst run, never a mean


def _window(columns: ResultColumns) -> tuple[int, int]:
    session = columns.metadata.get("open_session", {})
    return int(session.get("start_time", 0)), int(session.get("end_time", 0))


def _same_grid(first: ResultColumns, other: ResultColumns) -> bool:
    """Same axes, candidate defaults, policy, metrics and session, apart from the block tape, time window, the
    default arbitrage costs (pool.costs), the report access (pool.run.arb_report_offset) and the LevAMM actor's
    self-touch switch (yb_self_touch), which compare runs like a different tape does."""
    def session(columns: ResultColumns) -> dict:  # input paths compare by file name: runs come from different machines
        return {k: PurePath(v).name if k.endswith("_path") and isinstance(v, str) else v
                for k, v in columns.metadata.get("open_session", {}).items()
                if k not in ("block_tape_path", "yb_self_touch") and k not in _WINDOW_KEYS}

    def policy(columns: ResultColumns) -> dict:
        out = dict(columns.metadata.get("compiled_policy") or {})
        if isinstance(out.get("header"), str):
            out["header"] = PurePath(out["header"]).name
        return out

    def defaults(columns: ResultColumns) -> dict:
        out = dict(columns.metadata.get("candidate_defaults") or {})
        if isinstance(out.get("pool"), dict):
            out["pool"] = {k: v for k, v in out["pool"].items() if k != "costs"}
            if isinstance(out["pool"].get("run"), dict):  # the arbitrageur's report access compares like a tape too
                out["pool"]["run"] = {k: v for k, v in out["pool"]["run"].items() if k != "arb_report_offset"}
        return out
    keys = ("axes", "shape")
    return (all(first.metadata.get(key) == other.metadata.get(key) for key in keys)
            and policy(first) == policy(other) and defaults(first) == defaults(other)
            and session(first) == session(other) and tuple(first.metrics) == tuple(other.metrics))


def _subset_last_axis(axes: tuple[HeatmapAxis, ...], per_run: list[dict[str, np.ndarray]], valid: list[np.ndarray],
                      slices: Sequence[int]) -> tuple[tuple[HeatmapAxis, ...], list[dict[str, np.ndarray]], list[np.ndarray]]:
    """Keep only these indices of the last grid axis, in this order. Its values gain a leading `slice` member holding the
    stored index, so the slider and the replay line name the stored slice."""
    last = axes[-1]
    if not slices or len(set(slices)) != len(slices) or any(not 0 <= index < len(last.values) for index in slices):
        raise ValueError(f"--slices needs distinct indices of the last grid axis, 0 to {len(last.values) - 1}")
    rows = tuple((index, *(last.values[index] if last.is_coupled else (last.values[index],))) for index in slices)
    axis = HeatmapAxis(names=("slice", *last.names), values=rows, scale="categorical")
    def take(values: np.ndarray) -> np.ndarray:
        return np.take(values, list(slices), axis=-1)
    return axes[:-1] + (axis,), [{name: take(v) for name, v in run.items()} for run in per_run], [take(v) for v in valid]


def _dataset(runs: Sequence[ResultColumns], slices: Sequence[int] | None = None) -> HeatmapDataset:
    """One run's grid; several runs of the same grid stack along a last, categorical `run` axis. Runs of one window
    (actor, menu or tape variants) get a last slice holding the worst of all of them. `slices` keeps
    only those indices of the last grid axis, in that order."""
    columns = runs[0]
    raw_axes = columns.metadata.get("axes")
    raw_shape = columns.metadata.get("shape")
    if not isinstance(raw_axes, dict) or not isinstance(raw_shape, list):
        raise ValueError("run has no Cartesian axis metadata")
    names = tuple(sorted(raw_axes))
    parameter_names = columns.metadata.get("compiled_policy", {}).get("parameter_names", [])
    aliases = {f"policy_params.{index}": name for index, name in enumerate(parameter_names)}
    axes = tuple(
        replace(_heatmap_axis(name, raw_axes[name]), display_name=aliases.get(name))
        for name in names
    )
    shape = tuple(int(value) for value in raw_shape)
    if shape != tuple(len(axis.values) for axis in axes):
        raise ValueError("run axis metadata and shape disagree")
    if int(np.prod(shape)) != columns.row_count:
        raise ValueError("interactive heatmaps require a complete Cartesian grid")
    if any(not _same_grid(columns, other) for other in runs[1:]):
        raise ValueError("stacked runs need the same axes, defaults, policy, metrics and session apart from the tape, "
                         "time window and arbitrage costs")

    def stack(arrays: list[np.ndarray]) -> np.ndarray:
        return arrays[0] if len(arrays) == 1 else np.stack(arrays, axis=-1)
    per_run = [{name: np.asarray(run.metrics[name], dtype=float).reshape(shape) for name in columns.metrics}
               for run in runs]
    if "yb_external_growth_eth" in columns.metrics:
        for run, values in zip(runs, per_run, strict=True):
            start, end = _window(run)
            days = (end - start) / 86_400
            growth = values["yb_external_growth_eth"]
            values[EXTERNAL_APY] = growth ** (365 / days) - 1 if days > 0 else np.full_like(growth, np.nan)
    valid = [run.ok_mask.reshape(shape) for run in runs]
    if slices is not None:
        axes, per_run, valid = _subset_last_axis(axes, per_run, valid, slices)
    labels = [run.run_id for run in runs]
    # Window aggregates only within one cost regime: runs with different arbitrage costs stay separate slices.
    costs = {json.dumps(((run.metadata.get("candidate_defaults") or {}).get("pool") or {}).get("costs"), sort_keys=True)
             for run in runs}
    windows = {_window(run) for run in runs}
    if len(windows) > 1 and len(costs) == 1:
        aggregates = _window_aggregates(runs, per_run, valid)
        per_run += [values for _, values, _ in aggregates]
        valid += [ok for _, _, ok in aggregates]
        labels += [label for label, _, _ in aggregates]
    elif len(windows) == 1 and len(runs) > 1:
        values, ok = _worst(per_run, valid)
        per_run.append(values)
        valid.append(ok)
        labels.append(WORST_RUNS)
    metrics ={name: stack([values[name] for values in per_run]) for name in per_run[0]}
    if len(labels) > 1:
        axes += (HeatmapAxis(names=("run",), values=tuple(labels), scale="categorical"),)
    return HeatmapDataset(axes=axes, metrics=metrics, valid=stack(valid), metadata=dict(columns.metadata))


def _window_aggregates(
    runs: Sequence[ResultColumns], per_run: list[dict[str, np.ndarray]], valid: list[np.ndarray],
) -> list[tuple[str, dict[str, np.ndarray], np.ndarray]]:
    """Mean and worst slices over runs of different time windows. Runs that cut the covered span into the same number
    of pieces form one partition, and each partition carries equal weight. Price-gap metrics and the flags (par validity,
    early stop) take the worst value in both slices (see `_worst`), so a masked aggregate hides a cell where any window
    lost track, and a flag is never averaged."""
    windows = [_window(run) for run in runs]
    span = max(end for _, end in windows) - min(start for start, _ in windows)
    pieces = [round(span / (end - start)) for start, end in windows]
    weights = np.array([1.0 / (len(set(pieces)) * pieces.count(count)) for count in pieces])
    worst, ok = _worst(per_run, valid)
    mean = {name: worst[name] if "price_diff" in name or name in _FLAGS
            else np.tensordot(weights, np.stack([run[name] for run in per_run]), axes=1) for name in per_run[0]}
    return [("mean (each partition weighted equally)", mean, ok), (WORST_WINDOW, worst, ok)]


def _worst(per_run: list[dict[str, np.ndarray]], valid: list[np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Worst over runs per cell: metrics where larger is worse take the largest value and keep a missing value
    missing (price gaps and floor shares: negative; slippage: the -1 marker, as signed slippage can be negative), and an
    early stop in any run stands; every other metric, the par validity flag among them, takes the smallest; a cell is
    valid only where every run is."""
    worst = {}
    for name in per_run[0]:
        values = np.stack([run[name] for run in per_run])
        if name.startswith("tw_real_slippage"):
            worst[name] = np.where(values == -1.0, np.nan, values).max(axis=0)
        elif "price_diff" in name or "floor_share" in name:
            worst[name] = np.where(values < 0, np.nan, values).max(axis=0)
        elif name == "early_stop_ts":  # 0: no stop
            worst[name] = values.max(axis=0)
        else:
            worst[name] = values.min(axis=0)
    return worst, np.all(valid, axis=0)


def _source(runs: Sequence[ResultColumns], selection: HeatmapSelection,
            slices: Sequence[int] | None = None) -> tuple[ResultColumns, int]:
    """The run and run-local ordinal of a selected cell; a `slices` position maps back to its stored slice."""
    run = selection.grid_indices[-1] if len(runs) > 1 else 0
    if run >= len(runs):
        raise ValueError("an aggregate slice has no single run to replay; choose a window on the run slider")
    shape = tuple(int(value) for value in runs[0].metadata["shape"])
    indices = list(selection.grid_indices[:len(shape)])
    if slices is not None:
        indices[-1] = slices[indices[-1]]
    return runs[run], int(np.ravel_multi_index(indices, shape))


def open_fxopt_explorer(
    run_dir: str | Path | Sequence[str | Path],
    *,
    metrics: Sequence[str],
    columns: int = 3,
    x_axis: str | None = None,
    y_axis: str | None = None,
    log_axes: Sequence[str] = (),
    max_price_diff_bps: float | None = 100.0,
    slippage_bps: float | None = None,
    final_price_diff_bps: float | None = None,
    shiftclick_yb_mode: str = "active_2l",
    shiftclick_yb_cash_multiplier: float = 3.0,
    shiftclick_evaluator: str | Path | None = None,
    shiftclick_excluded_time_ranges: list[list[int]] | None = None,
    freeze_colorbar: bool | None = None,
    slices: Sequence[int] | None = None,
) -> HeatmapExplorer:
    """Open the interactive UI from columnar run results; several runs of one grid get a `run` slider. `slices` shows
    only those indices of the last grid axis, in that order."""
    roots = [Path(item).expanduser().resolve()
             for item in ((run_dir,) if isinstance(run_dir, (str, Path)) else run_dir)]
    try:
        available_metrics = tuple(
            json.loads((roots[0] / "run.json").read_bytes())["metric_names"]
        )
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("run has no readable metric manifest") from exc
    requested = tuple(metrics) + (("yb_external_growth_eth", "max_7d_rel_price_diff")
                                  if any(name.startswith(EXTERNAL_APY) for name in metrics) else ())
    selected_columns = _metric_columns(
        requested,
        available_metrics,
        need_final_price_diff=final_price_diff_bps is not None,
        need_slippage=slippage_bps is not None,
    )
    runs = [read_result_columns(root, metrics=selected_columns) for root in roots]

    def replay(selection: HeatmapSelection, mode: str):
        try:
            results, ordinal = _source(runs, selection, slices)
        except ValueError as exc:
            print(exc, flush=True)
            return None
        candidate = results.candidate_at(ordinal)
        if candidate.candidate_id != candidate_id(ordinal):
            raise ValueError("selected candidate does not match the stored result row")
        coordinates = ", ".join(
            f"{name}={value}" for name, value in selection.coordinates.items()
        )
        print(f"replay ordinal={ordinal} ({coordinates})", flush=True)
        with tempfile.TemporaryDirectory(prefix="fxopt-replay-") as output:
            summary = trace_stored_candidate(
                results.run_id, results.metadata,
                candidate=candidate, ordinal=ordinal, output_dir=output,
                trace_interval=200, trace_actions=False,
                yb_mode=shiftclick_yb_mode if mode == "shift" else "off",
                yb_cash_multiplier=shiftclick_yb_cash_multiplier if mode == "shift" else None,
                evaluator=shiftclick_evaluator if mode == "shift" else None,
                excluded_time_ranges=shiftclick_excluded_time_ranges if mode == "shift" else None,
            )
            title = f"{results.run_id}: {ordinal}"
            if mode == "shift" and shiftclick_excluded_time_ranges:
                days = ", ".join(datetime.fromtimestamp(start, timezone.utc).date().isoformat()
                                 for start, _ in shiftclick_excluded_time_ranges)
                title += f" | replay excludes UTC {days}; grid unchanged"
            figure = shiftclick_figure(summary, title=title)
        figure.show()
        return figure

    dataset = _dataset(runs, slices)
    runs = [replace(run, metrics={}) for run in runs]  # replay needs only the grid; free the full metric columns
    raw_axes = runs[0].metadata["axes"]
    aliases = {
        name: axis.key
        for name, axis in zip(sorted(raw_axes), dataset.axes[:len(raw_axes)], strict=True)
    }
    return HeatmapExplorer(
        dataset,
        metrics=tuple(metrics),
        ncol=columns,
        x_axis=aliases.get(x_axis, x_axis),
        y_axis=aliases.get(y_axis, y_axis),
        log_axes=tuple(aliases.get(name, name) for name in log_axes),
        max_pricethr=max_price_diff_bps,
        slipthr=slippage_bps,
        final_pdiffthr=final_price_diff_bps,
        run_id=" vs ".join(run.run_id for run in runs),
        on_replay=replay,
        freeze_colorbar=len(runs) > 1 if freeze_colorbar is None else freeze_colorbar,
    )


__all__ = ["open_fxopt_explorer"]
