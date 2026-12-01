"""Cut a cleaned recording into labelled windows and compute channel-summary features.

Labels (see config.LABELS):
    0 non_seizure | 1 pre_seizure (pre_sec before onset) | 2 seizure | 3 post_seizure (post_sec after offset)
A window gets a zone's label only if it lies fully inside that zone; windows
crossing a zone boundary are dropped.

Features: 8 per-channel measures (line length, log variance, log power in 6 bands),
each summarised across channels (median, 90th percentile) -> 16 features that do not
depend on how many electrodes a patient has or where they are.

Run to process every run in data/raw and save data/processed/<base>_features.npz:
    py src/segmentation.py
"""
import warnings

import numpy as np
from scipy.signal import welch

from config import LABELS


def window_labels(starts_sec, win_sec, onset, offset, pre_sec, post_sec, end_sec):
    """Label each window start; -1 means 'crosses a zone boundary, drop it'."""
    zones = [(0, 0.0, onset - pre_sec), (1, onset - pre_sec, onset), (2, onset, offset),
             (3, offset, offset + post_sec), (0, offset + post_sec, end_sec)]
    y = np.full(len(starts_sec), -1)
    for lab, z0, z1 in zones:
        inside = (starts_sec >= z0) & (starts_sec + win_sec <= z1)
        y[inside] = lab
    return y


def channel_features(seg, sfreq, bands):
    """Per-channel feature matrix (n_features, n_channels) and names for one window."""
    f, p = welch(seg, sfreq, nperseg=int(sfreq), axis=1)
    rows = {"line_length": np.log(np.abs(np.diff(seg, axis=1)).mean(axis=1) + 1e-30),
            "log_var": np.log(seg.var(axis=1) + 1e-30)}
    for name, (lo, hi) in bands.items():
        rows[f"pow_{name}"] = np.log(p[:, (f >= lo) & (f < hi)].mean(axis=1) + 1e-30)
    return np.array(list(rows.values())), list(rows)


SUMMARIES = {"median": lambda v: np.median(v, axis=1),
             "p90": lambda v: np.percentile(v, 90, axis=1),
             "mean": lambda v: v.mean(axis=1),
             "max": lambda v: v.max(axis=1)}


def segment(raw, onset, offset, cfg_seg, cfg_feat):
    """Return dict with window start times t, labels y, features F and feature names."""
    sfreq = raw.info["sfreq"]
    data = raw.get_data()
    win, step = int(cfg_seg["win_sec"] * sfreq), int(cfg_seg["step_sec"] * sfreq)
    starts = np.arange(0, data.shape[1] - win + 1, step)
    t = starts / sfreq
    y = window_labels(t, cfg_seg["win_sec"], onset, offset,
                      cfg_seg["pre_sec"], cfg_seg["post_sec"], data.shape[1] / sfreq)

    F, names = [], None
    for s in starts:
        per_ch, base_names = channel_features(data[:, s:s + win], sfreq, cfg_feat["bands"])
        F.append(np.concatenate([SUMMARIES[k](per_ch) for k in cfg_feat["summary"]]))
        names = names or [f"{n}_{k}" for k in cfg_feat["summary"] for n in base_names]
    F = np.array(F)

    # Normalise against the start of the recording (uses no labels).
    base = t + cfg_seg["win_sec"] <= cfg_seg["baseline_sec"]
    if t[base].size and t[base][-1] + cfg_seg["win_sec"] > onset - cfg_seg["pre_sec"]:
        warnings.warn("baseline period overlaps the pre-seizure zone; shorten baseline_sec")
    if base.sum() < 5:
        warnings.warn("fewer than 5 baseline windows; normalising with the whole recording")
        base = np.ones(len(t), bool)
    F = (F - F[base].mean(axis=0)) / (F[base].std(axis=0) + 1e-9)

    keep = y >= 0
    return dict(t=t[keep], y=y[keep], F=F[keep], feature_names=names,
                n_dropped=int((~keep).sum()))


def describe(y):
    return ", ".join(f"{int((y == k).sum())} {name}" for k, name in LABELS.items())


if __name__ == "__main__":
    from config import load_config
    from data_loader import find_runs, load_recording
    from pre_process import clean

    cfg = load_config()
    out_dir = cfg["data"]["raw_dir"].parent / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    for base in find_runs(cfg["data"]["raw_dir"], cfg["data"]["runs"]):
        print(base)
        raw, channels, _, onset, offset = load_recording(
            base, cfg["data"]["raw_dir"], cfg["events"]["onset_marker"], cfg["events"]["offset_marker"])
        clean(raw, channels, cfg["preprocess"])
        seg = segment(raw, onset, offset, cfg["segmentation"], cfg["features"])
        print(f"  {len(seg['y'])} windows: {describe(seg['y'])} (dropped {seg['n_dropped']})")
        np.savez_compressed(out_dir / f"{base}_features.npz", t=seg["t"], y=seg["y"], F=seg["F"],
                            feature_names=np.array(seg["feature_names"]),
                            label_names=np.array([LABELS[k] for k in sorted(LABELS)]),
                            onset=onset, offset=offset)
