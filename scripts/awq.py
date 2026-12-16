"""Offline activation-aware W4A32 experiment for one linear layer. Requires NumPy."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path, columns=None):
    if path.suffix == ".npy":
        a = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        size = path.stat().st_size
        if not columns or columns < 1 or not size or size % (4 * columns):
            raise ValueError("raw little-endian FP32 inputs require --columns and complete rows")
        a = np.memmap(path, dtype="<f4", mode="r", shape=(size // (4 * columns), columns))
    if a.ndim != 2 or not a.size or a.dtype != np.dtype("<f4"):
        raise ValueError(f"{path} must be a nonempty FP32 matrix")
    if columns is not None and a.shape[1] != columns:
        raise ValueError(f"wrong column count for {path}")
    for i in range(0, len(a), 256):
        if not np.isfinite(a[i:i+256]).all():
            raise ValueError(f"nonfinite data in {path}")
    return a


def scales(x, alpha):
    if alpha == 0:
        return np.ones(x.shape[1], dtype=np.float32)
    mag = np.zeros(x.shape[1], dtype=np.float64)
    for i in range(0, len(x), 256):
        mag += np.abs(x[i:i+256]).sum(axis=0, dtype=np.float64)
    s = np.maximum(mag / max(mag.max(), 1e-30), 1e-4) ** alpha
    return (s / np.sqrt(s.min() * s.max())).astype("<f4")


def pack(w, scale, group):
    # Include zero in each range so padding and all-zero rows encode exactly.
    a = w * scale
    pad = (-a.shape[1]) % group
    if pad:
        a = np.pad(a, ((0, 0), (0, pad)))
    a = a.reshape(len(a), -1, group)
    lo = np.minimum(a.min(axis=2), 0)
    hi = np.maximum(a.max(axis=2), 0)
    step = (hi - lo) / 15
    step[step == 0] = 1
    zero = np.rint(-lo / step).clip(0, 15).astype(np.uint8)
    q = (np.rint(a / step[..., None]) + zero[..., None]).clip(0, 15).astype(np.uint8)
    packed = q[..., ::2] | (q[..., 1::2] << 4)
    return packed, step, zero


def unpack(packed, step, zero, columns):
    q = np.empty((*packed.shape[:2], packed.shape[2] * 2), dtype=np.float32)
    q[..., ::2] = packed & 15
    q[..., 1::2] = packed >> 4
    q -= zero[..., None]
    q *= step[..., None]
    return q.reshape(len(q), -1)[:, :columns]


def score(w, x, scale, group):
    # Score the serialized arithmetic directly. Bound temporary arrays by
    # chunks of rows in both the activation and weight matrices.
    error = energy = peak = 0.0
    for i in range(0, len(w), 128):
        rows = w[i:i+128]
        restored = unpack(*pack(rows, scale, group), w.shape[1])
        for j in range(0, len(x), 256):
            a = x[j:j+256]
            ref = a @ rows.T
            pred = (a / scale) @ restored.T
            delta = pred.astype(np.float64) - ref
            error += float(np.square(delta).sum())
            energy += float(np.square(ref, dtype=np.float64).sum())
            peak = max(peak, float(np.abs(delta).max()))
    if not np.isfinite([error, energy, peak]).all():
        raise ValueError("nonfinite projection")
    return dict(mse=error / (len(w) * len(x)), max_abs=peak,
                relative_l2=float(np.sqrt(error / energy)) if energy else None)


def search(w, calibration, heldout, group, steps):
    if not (2 <= group <= 1024 and group % 2 == 0 and 1 <= steps <= 100):
        raise ValueError("expected even group 2..1024 and steps 1..100")
    if w.shape[1] != calibration.shape[1] or w.shape[1] != heldout.shape[1]:
        raise ValueError("input width mismatch")
    if calibration.shape == heldout.shape and all(
            np.array_equal(calibration[i:i+256], heldout[i:i+256])
            for i in range(0, len(heldout), 256)):
        raise ValueError("calibration and held-out sets must be distinct")
    trials = []
    for i in range(steps + 1):
        alpha = i / steps
        s = scales(calibration, alpha)
        trials.append(dict(alpha=alpha, **score(w, calibration, s, group)))
    # Stable tie-break picks the unscaled reference when scaling adds no value.
    best = min(trials, key=lambda trial: trial["mse"])
    s = scales(calibration, best["alpha"])
    baseline = score(w, heldout, scales(calibration, 0), group)
    selected = score(w, heldout, s, group)
    report = dict(format="ml2-awq-w4a32-v1", rows=len(w), columns=w.shape[1], group=group,
                  calibration_rows=len(calibration), heldout_rows=len(heldout),
                  calibration=trials, alpha=best["alpha"], heldout_baseline=baseline,
                  heldout_selected=selected, accepted=selected["mse"] <= baseline["mse"])
    return s, report


def export(path, w, scale, report):
    if not report["accepted"]:
        raise ValueError("held-out MSE regression. Export blocked")
    if path.suffix != ".npz":
        raise ValueError("use a new .npz output")
    group = report["group"]
    groups = (w.shape[1] + group - 1) // group
    packed = np.empty((len(w), groups, group // 2), dtype=np.uint8)
    step = np.empty((len(w), groups), dtype="<f4")
    zero = np.empty(step.shape, dtype=np.uint8)
    for i in range(0, len(w), 128):
        sl = slice(i, i+128)
        packed[sl], step[sl], zero[sl] = pack(w[sl], scale, group)
    with path.open("xb") as f:
        np.savez(f, q4=packed, step=step, zero=zero, channel_scale=scale,
                 report=json.dumps(report, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "calibration", "heldout", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--columns", type=int, help="FP32 row width for headerless binary")
    p.add_argument("--group", type=int, default=128)
    p.add_argument("--steps", type=int, default=10)
    args = p.parse_args()
    paths = (args.weights, args.calibration, args.heldout)
    try:
        if any(path.suffix.lower() == ".gguf" for path in paths):
            raise ValueError("GGUF input unsupported. Supply original FP32 layer data")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            w, calibration, heldout = (read(path, args.columns) for path in paths)
            s, report = search(w, calibration, heldout, args.group, args.steps)
            print(json.dumps(report, allow_nan=False, indent=2))
            export(args.output, w, s, report)
    except (ValueError, OSError, FloatingPointError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()

