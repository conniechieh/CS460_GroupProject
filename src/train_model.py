"""Train and evaluate seizure models end to end. This is the project's main entry point.

    py src/train_model.py

Two tasks:
    early_warning : pre-seizure (pre_sec before onset) vs non-seizure
    detection     : seizure vs everything else (non, pre, post)

Evaluation:
    2+ seizures -> leave-one-seizure-out (train on the others, test on the held-out one)
    1 seizure   -> alternating time blocks within the recording with a gap (demo only)

Outputs in results/: results.csv, predictions_<run>.csv, importance_<task>.csv,
and figures/predictions.png.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import LABELS, load_config
from data_loader import find_runs, load_recording
from models import feature_importance, get_model
from pre_process import clean
from segmentation import describe, segment
from visualize import plot_predictions

TASKS = {"early_warning": ([1], [0]), "detection": ([2], [0, 1, 3])}


def prepare_runs(cfg):
    runs = []
    for base in find_runs(cfg["data"]["raw_dir"], cfg["data"]["runs"]):
        print(base)
        raw, channels, _, onset, offset = load_recording(
            base, cfg["data"]["raw_dir"], cfg["events"]["onset_marker"], cfg["events"]["offset_marker"])
        clean(raw, channels, cfg["preprocess"])
        seg = segment(raw, onset, offset, cfg["segmentation"], cfg["features"])
        print(f"  {len(seg['y'])} windows: {describe(seg['y'])}")
        runs.append(dict(name=base, onset=onset, offset=offset, **seg))
    if not runs:
        raise SystemExit(f"No runs found in {cfg['data']['raw_dir']}")
    return runs


def fit(cfg, F, y, pos, neg):
    m = np.isin(y, pos + neg)
    lab = np.isin(y[m], pos)
    if lab.all() or not lab.any():
        return None                                   # need both classes to train
    return get_model(cfg["model"]).fit(F[m], lab)


def predict_loso(cfg, runs, pos, neg):
    """Leave-one-seizure-out: probability for every window of each held-out run."""
    probs = []
    for i, R in enumerate(runs):
        others = [r for j, r in enumerate(runs) if j != i]
        clf = fit(cfg, np.vstack([r["F"] for r in others]), np.concatenate([r["y"] for r in others]), pos, neg)
        probs.append(clf.predict_proba(R["F"])[:, 1] if clf else np.full(len(R["t"]), np.nan))
    return probs


def predict_blocked(cfg, R, pos, neg):
    """One recording: alternate time blocks as test sets; drop overlapping windows from training."""
    ev, seg = cfg["evaluation"], cfg["segmentation"]
    block = (R["t"] // ev["block_sec"]).astype(int)
    too_close = seg["win_sec"] + ev["gap_windows"] * seg["step_sec"]
    prob = np.full(len(R["t"]), np.nan)
    for k in (0, 1):
        te = block % 2 == k
        dist = np.abs(R["t"][:, None] - R["t"][te][None, :]).min(axis=1)
        tr = dist >= too_close
        clf = fit(cfg, R["F"][tr], R["y"][tr], pos, neg)
        if clf:
            prob[te] = clf.predict_proba(R["F"][te])[:, 1]
    return prob


def alarms(t, prob, threshold, consecutive):
    """Start times of alarms: `consecutive` windows in a row above threshold."""
    above = np.nan_to_num(prob) > threshold
    run = np.convolve(above, np.ones(consecutive, int), "valid") == consecutive
    rising = np.flatnonzero(run & ~np.r_[False, run[:-1]])
    return t[rising + consecutive - 1]                # time the alarm would actually fire


def score(cfg, task, R, prob, pos, neg):
    m = np.isin(R["y"], pos + neg) & ~np.isnan(prob)
    lab = np.isin(R["y"][m], pos)
    row = dict(task=task, run=R["name"], n_pos=int(lab.sum()), n_neg=int((~lab).sum()),
               auc=roc_auc_score(lab, prob[m]) if 0 < lab.sum() < len(lab) else np.nan)

    al = alarms(R["t"], prob, cfg["model"]["threshold"], cfg["model"]["consecutive"])
    seg = cfg["segmentation"]
    pre_start, post_end = R["onset"] - seg["pre_sec"], R["offset"] + seg["post_sec"]
    if task == "detection":
        hits = al[(al >= pre_start) & (al <= R["offset"])]
        row["detect_latency_s"] = round(hits[0] - R["onset"], 1) if hits.size else np.nan
        false = al[(al < pre_start) | (al > post_end)]          # non-seizure time before and after
        nonseiz_sec = (pre_start - R["t"][0]) + max(R["t"][-1] + seg["win_sec"] - post_end, 0)
    else:
        # early-warning model is only meaningful before onset (it never saw seizure windows)
        warn = al[(al >= pre_start) & (al < R["onset"])]
        row["warning_lead_s"] = round(R["onset"] - warn[0], 1) if warn.size else np.nan
        false = al[al < pre_start]
        nonseiz_sec = pre_start - R["t"][0]
    hours = max(nonseiz_sec, 1) / 3600
    row["false_alarms"] = int(false.size)
    row["false_alarms_per_hour"] = round(false.size / hours, 1)
    return row


def main():
    cfg = load_config()
    runs = prepare_runs(cfg)
    scheme = "leave-one-seizure-out" if len(runs) >= 2 else "blocked CV within one recording (demo only)"
    out = cfg["data"]["results_dir"]
    out.mkdir(parents=True, exist_ok=True)

    rows, curves = [], {}
    for task, (pos, neg) in TASKS.items():
        probs = predict_loso(cfg, runs, pos, neg) if len(runs) >= 2 else [predict_blocked(cfg, runs[0], pos, neg)]
        for R, prob in zip(runs, probs):
            rows.append(score(cfg, task, R, prob, pos, neg))
            curves.setdefault(R["name"], {})[task] = prob

        # Which features matter? Fit once on all data (for interpretation only, not scoring).
        clf = fit(cfg, np.vstack([r["F"] for r in runs]), np.concatenate([r["y"] for r in runs]), pos, neg)
        if clf:
            imp = pd.Series(feature_importance(clf, runs[0]["feature_names"])).sort_values(key=abs, ascending=False)
            imp.rename("importance").to_csv(out / f"importance_{task}.csv", index_label="feature")

    for R in runs:
        pd.DataFrame(dict(t=R["t"], label=[LABELS[v] for v in R["y"]], **curves[R["name"]])) \
          .to_csv(out / f"predictions_{R['name']}.csv", index=False)

    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    print(f"\nEvaluation: {scheme}\n{res.to_string(index=False)}")

    fig_path = plot_predictions(runs, curves, cfg, scheme)
    print(f"\nSaved {out / 'results.csv'} and {fig_path}")


if __name__ == "__main__":
    main()
