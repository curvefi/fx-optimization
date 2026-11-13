"""Rebuild the finalist simulator inputs (WETH, cbBTC and WBTC pools in crvUSD) from the compressed sources in data/market
(Git LFS), offline, and check them against data/market/finalist-inputs.json.

Outputs, under data/market (git-ignored, about 3 GB):
  pyth/ethusd-20261109/reports-20250324-20261109.npz          ETH/USD reports: the tracked file to 2026-10-01 plus the tail
  pyth/btcusd-20261109/reports-20250324-20261109.npz          BTC/USD reports (a source, used as it is)
  pyth/derived-wbtc-20261113/curve-exact-full/c839d/reports.npz
                                                              BTC/USD reports plus the WBTC/BTC rate of Curve pool 0x839d
  binance/spot/blocks-20250324-d25-20261109/{eth,btc,wbtc}-d22-blocks-20250324-20261109.npz
                                                              block tapes (one row per 12 s slot)
Block tape: price = the asset in USDC (Binance, per slot at +0..+4 s), arb_price = price at +1 s divided by q (the Curve
crvUSD rate in USDC), and the crvUSD aggregator arrays; the WBTC tape multiplies both prices by the Binance WBTC/BTC factor.
WBTC rate: the Curve pool's price_oracle at each 12 s sample, from the end-of-block snapshots and the seed read at the first
block, spot + (ema - spot) exp(-(t - t_snapshot) / 866 s), using only snapshots strictly before the sample.
Each output is packed deterministically (stored entries, fixed timestamps) and published with a dataset.json only when its
SHA-256 equals the manifest's; otherwise nothing is replaced. The hashes were made with numpy 2.5.2 on macOS arm64; another
platform whose np.exp rounds differently stops here. The arrays equal those of the files the 2026-11-13 finalist runs read.
usage (from curve-fx-optimization): uv run python scripts/data/rebuild_finalist_inputs.py [--write-manifest]
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MARKET = ROOT / "data" / "market"
MANIFEST = MARKET / "finalist-inputs.json"
PRIM = MARKET / "primitives-d25-20250324-20261109"
ETH_BASE = MARKET / "pyth/ethusd/reports-20250324-20261001.npz"
ETH_TAIL = MARKET / "pyth/ethusd-20261109/tail-20261001-20261109.npz"
BTC = MARKET / "pyth/btcusd-20261109/reports-20250324-20261109.npz"
CURVE = MARKET / "curve-wrapper-oracles-20261112"
SOURCES = [ETH_BASE, ETH_TAIL, BTC, BTC.with_name("dataset.json"), *(PRIM / f"{n}.npz" for n in ("eth-usdc", "btc-usdc", "crvusd", "wbtc-factor")),
           CURVE / "cbbtc_wbtc_839d.npz", CURVE / "seed.json"]
TAPES = MARKET / "binance/spot/blocks-20250324-d25-20261109"
ORACLE = ("oracle_live", "oracle_cached", "oracle_cached_ts", "oracle_rule")
MA_EXP_TIME = 866.0  # s, the Curve pool's ma_exp_time (no change over the window)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def write(path: Path, arrays: dict[str, np.ndarray], dataset_id: str, expected: str | None) -> str:
    """A plain NPZ with stored entries and fixed timestamps, published with its fxopt-dataset-v1 manifest only when its
    SHA-256 is `expected` (any, when None); otherwise the previous file and manifest stay. Returns the SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as archive:
            for name, array in arrays.items():
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, np.asanyarray(array), allow_pickle=False)
                archive.writestr(zipfile.ZipInfo(f"{name}.npy", (1980, 1, 1, 0, 0, 0)), buffer.getvalue())
        digest = sha256(temporary)
        if expected is not None and digest != expected:
            return digest
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    manifest = path.with_name("dataset.json")
    files = json.loads(manifest.read_text())["files"] if manifest.exists() else {}
    files[path.name] = {"bytes": path.stat().st_size, "sha256": digest}
    manifest.write_text(json.dumps({"format": "fxopt-dataset-v1", "dataset_id": dataset_id, "revision": "20261113",
                                    "files": files, "provenance": {"builder": "scripts/data/rebuild_finalist_inputs.py"}},
                                   indent=2) + "\n")
    print("wrote", path.relative_to(ROOT), flush=True)
    return digest


def tape(usdc: dict, crvusd: dict, factor: np.ndarray | None) -> dict[str, np.ndarray]:
    price, arb = usdc["price"], usdc["price"][:, 1] / crvusd["q"]
    if factor is not None:
        price, arb = price * factor[:, None], arb * factor
    return {**usdc, "price": price, "arb_price": arb, **{o: crvusd[o] for o in ORACLE}}


def curve_rate(reports: dict, snapshots: dict, seed: dict) -> dict[str, np.ndarray]:
    seed_ts = int(seed["ts"])
    keep = snapshots["ts"] > seed_ts
    at = np.concatenate([[seed_ts], snapshots["ts"][keep]]).astype(float)
    ema = np.concatenate([[float(int(seed["price_oracle_wei"])) / 1e18], snapshots["price_oracle"][keep]])
    spot = np.concatenate([[float(int(seed["last_price_wei"])) / 1e18], snapshots["last_price"][keep]])
    grid = np.arange(seed_ts + 12, int(reports["ts"][-1]) + 13, 12).astype(float)
    i = np.searchsorted(at, grid, side="left") - 1
    assert np.all(i >= 0) and np.all(np.diff(at) >= 0)
    rate = spot[i] + (ema[i] - spot[i]) * np.exp(-(grid - at[i]) / MA_EXP_TIME)
    return {"ts": reports["ts"], "price": reports["price"], "rate_ts": grid, "rate": rate,
            "bank_period_s": np.float64(1.0)}


def main(write_manifest: bool) -> int:
    expected = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"sources": {}, "outputs": {}}
    rel = lambda path: str(path.relative_to(ROOT))  # noqa: E731
    for path in SOURCES:
        if not path.exists() or path.stat().st_size < 1000 and path.suffix == ".npz":
            raise SystemExit(f"missing source {rel(path)}: run git lfs pull")
        digest = sha256(path)
        if not write_manifest and expected["sources"].get(rel(path), {}).get("sha256") != digest:
            raise SystemExit(f"source {rel(path)} differs from the manifest")
        expected["sources"][rel(path)] = {"bytes": path.stat().st_size, "sha256": digest}

    base, tail = load(ETH_BASE), load(ETH_TAIL)
    assert tail["ts"][0] > base["ts"][-1]
    outputs = {MARKET / "pyth/ethusd-20261109/reports-20250324-20261109.npz":
               ({"ts": np.concatenate([base["ts"], tail["ts"]]), "price": np.concatenate([base["price"], tail["price"]])},
                "pyth-ethusd-whole-second-20261109")}
    btc = load(BTC)
    outputs[MARKET / "pyth/derived-wbtc-20261113/curve-exact-full/c839d/reports.npz"] = (
        curve_rate(btc, load(CURVE / "cbbtc_wbtc_839d.npz"), json.loads((CURVE / "seed.json").read_text())),
        "pyth-btc-curve-oracle-cbbtc_wbtc_839d")
    crvusd, factor = load(PRIM / "crvusd.npz"), load(PRIM / "wbtc-factor.npz")["factor"]
    eth_usdc, btc_usdc = load(PRIM / "eth-usdc.npz"), load(PRIM / "btc-usdc.npz")
    for name, usdc, f in (("eth", eth_usdc, None), ("btc", btc_usdc, None), ("wbtc", btc_usdc, factor)):
        assert len(usdc["price"]) == len(crvusd["q"]) == len(factor) and int(usdc["t0"]) == int(crvusd["t0"])
        outputs[TAPES / f"{name}-d22-blocks-20250324-20261109.npz"] = (tape(usdc, crvusd, f), "d22-block-tapes")

    failed = []
    for path, (arrays, dataset_id) in outputs.items():
        want = None if write_manifest else expected["outputs"].get(rel(path), {}).get("sha256", "")
        digest = write(path, arrays, dataset_id, want)
        if write_manifest:
            expected["outputs"][rel(path)] = {"bytes": path.stat().st_size, "sha256": digest}
        elif digest != want:
            failed.append(rel(path))
    if write_manifest:
        MANIFEST.write_text(json.dumps(expected, indent=2) + "\n")
        print("wrote", rel(MANIFEST))
    if failed:
        raise SystemExit("outputs differ from the manifest (not written): " + ", ".join(failed))
    print("all outputs match", rel(MANIFEST))
    return 0


if __name__ == "__main__":
    raise SystemExit(main("--write-manifest" in sys.argv[1:]))
