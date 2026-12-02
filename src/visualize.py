"""Project figures.

    py src/visualize.py filter     before/after band-pass comparison for the first run
                                   (train_model.py makes figures/predictions.png itself)
"""
import sys

import matplotlib
if __name__ != "__main__" or "--show" not in sys.argv:
    matplotlib.use("Agg")
else:
    matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import numpy as np

# Validated categorical slots 1-2 (blue, orange) + neutral inks/surfaces
C_1, C_2 = "#2a78d6", "#eb6834"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ZONE_SEIZURE, ZONE_PREPOST = "#e4e3df", "#f0efec"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SURFACE,
})


def shade_zones(ax, onset, offset, pre_sec, post_sec, shift=0.0, xlim=None, label=True):
    """Shade pre-seizure / seizure / post-seizure zones (times shifted by -shift)."""
    for z0, z1, color, name in [(onset - pre_sec, onset, ZONE_PREPOST, "pre"),
                                (onset, offset, ZONE_SEIZURE, "seizure"),
                                (offset, offset + post_sec, ZONE_PREPOST, "post")]:
        lo, hi = z0 - shift, z1 - shift
        if xlim:
            lo, hi = max(lo, xlim[0]), min(hi, xlim[1])
        if hi <= lo:
            continue
        ax.axvspan(lo, hi, color=color, lw=0, zorder=0)
        if label:
            ax.text((lo + hi) / 2, 0.97, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", color=INK_2, fontsize=8)


def plot_predictions(runs, curves, cfg, scheme):
    """Held-out probability over time: one row per run x task."""
    seg, thr = cfg["segmentation"], cfg["model"]["threshold"]
    tasks = list(next(iter(curves.values())))
    fig, axes = plt.subplots(len(runs) * len(tasks), 1, figsize=(12, 2.2 * len(runs) * len(tasks)),
                             squeeze=False, facecolor=SURFACE)
    for i, R in enumerate(runs):
        for j, task in enumerate(tasks):
            ax = axes[i * len(tasks) + j, 0]
            shade_zones(ax, R["onset"], R["offset"], seg["pre_sec"], seg["post_sec"])
            centre = R["t"] + seg["win_sec"] / 2
            shown = R["t"] < R["onset"] if task == "early_warning" else np.ones(len(centre), bool)
            ax.plot(centre[shown], curves[R["name"]][task][shown], color=C_1, lw=1.5)
            if task == "early_warning":   # model never saw seizure windows; later output is meaningless
                ax.text(R["onset"] + 2, 0.75, "only judged before onset", color=INK_2, fontsize=8, va="center")
            ax.set_xlim(0, R["t"][-1] + seg["win_sec"])
            ax.axhline(thr, color=INK_2, lw=1, ls=":")
            ax.text(1.0, thr, " threshold", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", color=INK_2, fontsize=8)
            ax.set_ylim(-0.02, 1.02)
            ax.set_ylabel("P(" + ("pre-seizure" if task == "early_warning" else "seizure") + ")")
            ax.set_title(f"{task.replace('_', ' ')}  ·  {R['name']}", loc="left", fontsize=9, fontweight="bold")
            ax.grid(axis="y", color=GRID, lw=0.6)
    axes[-1, 0].set_xlabel("Time (s)")
    fig.suptitle(f"Held-out predictions ({scheme})", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    out = cfg["data"]["figures_dir"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "predictions.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_filter_comparison(cfg, base, l_freq=1.0, h_freq=50.0, channels=("AD1", "ATT1", "G8", "G16"), pad=10.0):
    """Raw vs band-passed traces around onset and offset, plus average power spectrum."""
    from data_loader import load_recording
    from pre_process import select_channels

    seg = cfg["segmentation"]
    raw, chans, _, onset, offset = load_recording(base, cfg["data"]["raw_dir"],
                                                  cfg["events"]["onset_marker"], cfg["events"]["offset_marker"])
    select_channels(raw, chans, auto_reject=False, verbose=False)
    after = raw.copy().filter(l_freq, h_freq, verbose="error")
    channels = [c for c in channels if c in raw.ch_names] or raw.ch_names[:4]
    sf = raw.info["sfreq"]
    data_b = raw.get_data(picks=channels) * 1e6
    data_a = after.get_data(picks=channels) * 1e6

    psd_b = raw.compute_psd(fmax=200, verbose="error")
    psd_a = after.compute_psd(fmax=200, verbose="error")
    freqs = psd_b.freqs
    mean_b, mean_a = psd_b.get_data().mean(0) * 1e12, psd_a.get_data().mean(0) * 1e12

    fig = plt.figure(figsize=(16, 7.5), facecolor=SURFACE)
    gs = fig.add_gridspec(len(channels), 4, width_ratios=[1, 1, 0.12, 0.9], wspace=0.12, hspace=0.35)
    for col, (title, centre) in enumerate([("Seizure onset", onset), ("Seizure offset", offset)]):
        a, b = int((centre - pad) * sf), int((centre + pad) * sf)
        t = np.arange(a, b) / sf - centre
        for i, ch in enumerate(channels):
            ax = fig.add_subplot(gs[i, col], sharey=fig.axes[-len(channels)] if col else None)
            shade_zones(ax, onset, offset, seg["pre_sec"], seg["post_sec"], shift=centre,
                        xlim=(-pad, pad), label=(i == 0))
            ax.axvline(0, color=INK_2, lw=1, ls="--", zorder=1)
            xb = data_b[i, a:b] - data_b[i, a:b].mean()
            ax.plot(t, xb, color=C_1, lw=1, alpha=0.8, label="Before (raw)", zorder=2)
            ax.plot(t, data_a[i, a:b], color=C_2, lw=1.1, label=f"After ({l_freq:g}-{h_freq:g} Hz)", zorder=3)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_xlim(-pad, pad)
            ax.set_xticks(np.linspace(-pad, pad, 5))
            if col == 0:
                ax.set_ylabel(f"{ch}\n(µV)", rotation=0, ha="right", va="center", color=INK)
            else:
                ax.tick_params(labelleft=False)
            if i == 0:
                ax.set_title(f"{title} ({centre:.2f} s)", loc="left", fontweight="bold", pad=8)
            if i < len(channels) - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(f"Time from {title.split()[-1]} (s)")
            if col == 0 and i == 0:
                fig.legend(*ax.get_legend_handles_labels(), loc="upper right", ncol=2,
                           frameon=False, bbox_to_anchor=(0.9, 0.985))

    ax = fig.add_subplot(gs[:, 3])
    ax.axvspan(l_freq, h_freq, color=GRID, alpha=0.5, lw=0)
    ax.text(np.sqrt(l_freq * h_freq), 0.98, "passband", transform=ax.get_xaxis_transform(),
            ha="center", va="top", color=INK_2, fontsize=8)
    ax.loglog(freqs[1:], mean_b[1:], color=C_1, lw=2)
    ax.loglog(freqs[1:], mean_a[1:], color=C_2, lw=2)
    ax.grid(which="major", color=GRID, lw=0.6)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (µV²/Hz)")
    ax.set_title(f"Average power spectrum, {len(raw.ch_names)} channels", loc="left", fontweight="bold", pad=8)
    for f, lab in [(60, "60 Hz\nline noise"), (180, "180 Hz")]:
        j = np.argmin(np.abs(freqs - f))
        ax.annotate(lab, (freqs[j], mean_b[j]), xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8, color=INK_2)
    fig.suptitle(f"{l_freq:g}-{h_freq:g} Hz band-pass filter: before vs after",
                 x=0.06, ha="left", fontsize=13, fontweight="bold", color=INK)

    out = cfg["data"]["figures_dir"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "filter_before_after.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    return path


def plot_pipeline(cfg, base):
    """Overview graphic: pipeline steps (from config) + label timeline for one recording."""
    import mne
    import pandas as pd
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    from data_loader import seizure_times
    from segmentation import window_labels

    raw_dir = cfg["data"]["raw_dir"]
    vhdr = next(raw_dir.rglob(f"{base}_ieeg.vhdr"))
    info = mne.io.read_raw_brainvision(vhdr, preload=False, verbose="error")
    duration, n_ch = info.times[-1], len(info.ch_names)
    chans = pd.read_csv(vhdr.parent / f"{base}_channels.tsv", sep="\t")
    n_good = int(((chans["type"].str.upper() == "ECOG") & (chans["status"].str.lower() == "good")).sum())
    onset, offset = seizure_times(pd.read_csv(vhdr.parent / f"{base}_events.tsv", sep="\t"),
                                  cfg["events"]["onset_marker"], cfg["events"]["offset_marker"])
    seg, pre, feat = cfg["segmentation"], cfg["preprocess"], cfg["features"]
    starts = np.arange(0, duration - seg["win_sec"] + 1e-9, seg["step_sec"])
    y = window_labels(starts, seg["win_sec"], onset, offset, seg["pre_sec"], seg["post_sec"], duration)
    n_feat = (2 + len(feat["bands"])) * len(feat["summary"])

    steps = [
        ("1  Load", "data_loader.py", [f"{n_ch} channels", f"{duration:.0f} s at {info.info['sfreq']:.0f} Hz",
                                       "onset/offset from events.tsv"]),
        ("2  Clean", "pre_process.py", [f"keep {n_good} good ECoG ch.",
                                        f"notch {pre['line_freq']}/{2*pre['line_freq']}/{3*pre['line_freq']} Hz",
                                        f"band-pass {pre['l_freq']:g}–{pre['h_freq']:g} Hz", "common average ref"]),
        ("3  Segment", "segmentation.py", [f"{seg['win_sec']:g} s windows, {seg['step_sec']:g} s step",
                                           "label by zone (below)", f"{int((y >= 0).sum())} windows kept"]),
        ("4  Features", "segmentation.py", ["line length, variance,", f"power in {len(feat['bands'])} bands",
                                            "→ summarised over channels", f"   ({', '.join(feat['summary'])})",
                                            f"= {n_feat} features / window"]),
        ("5  Model", "models.py", [cfg["model"]["name"].replace("_", " ") + " regression"
                                   if cfg["model"]["name"] == "logistic" else cfg["model"]["name"].replace("_", " "),
                                   "class-balanced", "early warning + detection"]),
        ("6  Evaluate", "train_model.py", ["leave-one-seizure-out", "(blocked CV if 1 seizure)",
                                           "AUC · latency", "false alarms per hour"]),
    ]

    fig = plt.figure(figsize=(15, 6.2), facecolor=SURFACE)
    ax = fig.add_axes([0, 0.36, 1, 0.56])
    ax.set_xlim(0, len(steps)); ax.set_ylim(0, 1); ax.axis("off")
    bw, gap = 0.84, 0.16
    for i, (title, file, lines) in enumerate(steps):
        x0 = i + gap / 2
        ax.add_patch(FancyBboxPatch((x0, 0.04), bw, 0.9, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#ffffff", ec=GRID, lw=1.2))
        ax.text(x0 + 0.06, 0.86, title, fontsize=12, fontweight="bold", color=INK, va="top")
        ax.text(x0 + 0.06, 0.73, file, fontsize=8.5, color=C_1, va="top", family="monospace")
        for k, line in enumerate(lines):
            ax.text(x0 + 0.06, 0.6 - k * 0.1, line, fontsize=9, color=INK_2, va="top")
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x0 + bw + 0.01, 0.49), (x0 + bw + gap - 0.01, 0.49),
                                         arrowstyle="-|>", mutation_scale=14, color=INK_2, lw=1.2))

    # Label timeline
    tl = fig.add_axes([0.05, 0.1, 0.9, 0.16])
    zones = [(0, onset - seg["pre_sec"], "#ffffff", "non-seizure", 0),
             (onset - seg["pre_sec"], onset, ZONE_PREPOST, "pre", 1),
             (onset, offset, ZONE_SEIZURE, "seizure", 2),
             (offset, offset + seg["post_sec"], ZONE_PREPOST, "post", 3),
             (offset + seg["post_sec"], duration, "#ffffff", "non-seizure", 0)]
    for z0, z1, color, name, lab in zones:
        tl.add_patch(FancyBboxPatch((z0, 0), z1 - z0, 1, boxstyle="square,pad=0", fc=color, ec=INK_2, lw=0.8))
        n = int(((starts >= z0) & (starts + seg["win_sec"] <= z1) & (y == lab)).sum())
        txt = f"{name}\n{n} windows" if z1 - z0 > 15 else f"{name}\n{n}"
        tl.text((z0 + z1) / 2, 0.5, txt, ha="center", va="center", fontsize=8.5,
                color=INK if lab == 2 else INK_2, fontweight="bold" if lab == 2 else "normal")
    for t_mark, lab in [(onset, f"onset {onset:.2f} s"), (offset, f"offset {offset:.2f} s")]:
        tl.annotate(lab, (t_mark, 1), xytext=(0, 6), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, color=INK)
    tl.set_xlim(0, duration); tl.set_ylim(0, 1)
    tl.set_yticks([]); tl.spines[["left", "top", "right"]].set_visible(False)
    tl.set_xlabel("Recording time (s)")
    fig.text(0.05, 0.31, f"How windows are labelled  ·  {base}", fontsize=10, fontweight="bold", color=INK)

    fig.suptitle("Seizure detection pipeline", x=0.012, y=0.985, ha="left", fontsize=15,
                 fontweight="bold", color=INK)
    fig.text(0.012, 0.925, "py src/train_model.py  runs every step; settings in config.yaml",
             fontsize=9.5, color=INK_2, family="monospace")
    out = cfg["data"]["figures_dir"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pipeline.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def pretty_feature(name):
    """'pow_high_gamma_p90' -> 'high-gamma power (p90)'."""
    base, summ = name.rsplit("_", 1)
    base = base.replace("pow_", "").replace("high_gamma", "high-gamma").replace("_", " ")
    if base not in ("line length", "log var"):
        base += " power"
    return f"{base.replace('log var', 'variance')} ({summ})"


def plot_model_explainer(cfg, base, n_top=3):
    """What the detection model does: top features over time, weights, held-out probability."""
    import pandas as pd

    from train_model import alarms, prepare_runs

    res_dir = cfg["data"]["results_dir"]
    pred_path, imp_path = res_dir / f"predictions_{base}.csv", res_dir / "importance_detection.csv"
    if not (pred_path.exists() and imp_path.exists()):
        raise SystemExit("Run `py src/train_model.py` first (needs results/predictions_*.csv and importance_*.csv)")
    pred = pd.read_csv(pred_path)
    imp = pd.read_csv(imp_path, index_col="feature")["importance"]
    all_runs = prepare_runs(cfg)
    R = next(r for r in all_runs if r["name"] == base)
    n_other = len(all_runs) - 1
    subtitle = (f"{base}  ·  held-out = model trained only on the other {n_other} patient"
                f"{'s' if n_other > 1 else ''}; weights fit on all {len(all_runs)}"
                if n_other else f"{base}  ·  one seizure, blocked CV — a demo, not yet a test on new patients")
    seg, thr, n_consec = cfg["segmentation"], cfg["model"]["threshold"], cfg["model"]["consecutive"]
    centre = R["t"] + seg["win_sec"] / 2

    fig = plt.figure(figsize=(15, 8), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], height_ratios=[1.25, 1], wspace=0.42, hspace=0.42)

    # A: top features over time
    ax = fig.add_subplot(gs[0, 0])
    shade_zones(ax, R["onset"], R["offset"], seg["pre_sec"], seg["post_sec"])
    top = imp.reindex(imp.abs().sort_values(ascending=False).index)[:n_top]
    colors = [C_1, C_2, "#1baf7a"]
    for (feat, w), color in zip(top.items(), colors):
        j = R["feature_names"].index(feat)
        ax.plot(centre, R["F"][:, j], color=color, lw=1.6, label=pretty_feature(feat))
    ax.axhline(0, color=INK_2, lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.15 * (hi - lo))   # headroom for zone labels
    ax.set_xlim(0, centre[-1] + 1)
    ax.set_ylabel("z-score vs first 60 s")
    ax.set_title("A   What the model looks at: its top features over time", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.6)

    # B: weights
    axw = fig.add_subplot(gs[:, 1])
    order = imp.sort_values()
    ypos = np.arange(len(order))
    axw.barh(ypos, order.values, height=0.7, color=[C_1 if v > 0 else C_2 for v in order.values])
    axw.set_yticks(ypos, [pretty_feature(f) for f in order.index], fontsize=8.5)
    axw.axvline(0, color=INK_2, lw=0.8)
    axw.set_xlabel("weight (on standardised features)")
    axw.set_title("B   How it weighs them", loc="left", fontweight="bold")
    lim = np.abs(order.values).max() * 1.15
    axw.set_xlim(-lim, lim)
    axw.text(lim * 0.97, -1.6, "→ seizure", ha="right", color=INK_2, fontsize=8.5)
    axw.text(-lim * 0.97, -1.6, "not seizure ←", ha="left", color=INK_2, fontsize=8.5)
    axw.set_ylim(-2.2, len(order) - 0.4)
    axw.grid(axis="x", color=GRID, lw=0.6)

    # C: held-out probability + alarm
    axp = fig.add_subplot(gs[1, 0], sharex=ax)
    shade_zones(axp, R["onset"], R["offset"], seg["pre_sec"], seg["post_sec"], label=False)
    prob = pred["detection"].to_numpy()
    axp.plot(pred["t"] + seg["win_sec"] / 2, prob, color=C_1, lw=1.6)
    axp.axhline(thr, color=INK_2, lw=1, ls=":")
    axp.text(1.0, thr, " threshold", transform=axp.get_yaxis_transform(), va="center", fontsize=8, color=INK_2)
    al = alarms(pred["t"].to_numpy(), prob, thr, n_consec)
    al = al[al >= R["onset"] - seg["pre_sec"]]
    if al.size:
        axp.axvline(al[0] + seg["win_sec"] / 2, color=INK, lw=1.2)
        axp.annotate(f"alarm fires\n{al[0] - R['onset']:+.0f} s after onset",
                     (al[0] + seg["win_sec"] / 2, 0.72), xytext=(8, 0), textcoords="offset points",
                     fontsize=8.5, color=INK, va="center")
    axp.set_ylim(-0.02, 1.02)
    axp.set_ylabel("P(seizure)")
    axp.set_xlabel("Recording time (s)")
    axp.set_title("C   What it decides: seizure probability on held-out windows", loc="left",
                  fontweight="bold", pad=20)
    axp.text(0, 1.03, f"alarm = {n_consec} windows in a row above {thr:g}", transform=axp.transAxes,
             fontsize=8.5, color=INK_2, va="bottom", ha="left")
    axp.grid(axis="y", color=GRID, lw=0.6)

    fig.suptitle("What the seizure detection model is doing", x=0.012, y=0.995, ha="left",
                 fontsize=15, fontweight="bold", color=INK)
    fig.text(0.012, 0.945, subtitle, fontsize=9.5, color=INK_2)
    out = cfg["data"]["figures_dir"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model_explainer.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


if __name__ == "__main__":
    from config import load_config
    from data_loader import find_runs

    kinds = {"filter": plot_filter_comparison, "pipeline": plot_pipeline, "model": plot_model_explainer}
    if len(sys.argv) < 2 or sys.argv[1] not in kinds:
        raise SystemExit(__doc__)
    cfg = load_config()
    path = kinds[sys.argv[1]](cfg, find_runs(cfg["data"]["raw_dir"], cfg["data"]["runs"])[0])
    print("Saved", path)
    if "--show" in sys.argv:
        plt.show()
