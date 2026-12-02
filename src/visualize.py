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
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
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


def plot_model_explainer(cfg, _base=None, n_top=3, pre_pad=60.0, post_pad=40.0):
    """What the detection model does, for every patient: top features over time (A),
    held-out probability with alarm (B), and the model's weights (C)."""
    import pandas as pd

    from train_model import alarms, prepare_runs

    res_dir = cfg["data"]["results_dir"]
    imp_path = res_dir / "importance_detection.csv"
    if not imp_path.exists():
        raise SystemExit("Run `py src/train_model.py` first (needs results/importance_detection.csv)")
    imp = pd.read_csv(imp_path, index_col="feature")["importance"]
    runs = prepare_runs(cfg)
    for R in runs:
        R["pred"] = pd.read_csv(res_dir / f"predictions_{R['name']}.csv")
    seg, thr, n_consec = cfg["segmentation"], cfg["model"]["threshold"], cfg["model"]["consecutive"]
    n = len(runs)
    short = lambda b: b.split("_")[0].replace("sub-", "")
    top = imp.reindex(imp.abs().sort_values(ascending=False).index)[:n_top]
    colors = [C_1, C_2, "#1baf7a"]
    xmax = max(R["offset"] - R["onset"] for R in runs) + post_pad

    fig = plt.figure(figsize=(17, 2.5 * n + 2.4), facecolor=SURFACE)
    gs = fig.add_gridspec(n, 4, width_ratios=[1.35, 1.35, 0.42, 1], wspace=0.28, hspace=0.5)

    for i, R in enumerate(runs):
        dur = R["offset"] - R["onset"]
        t_rel = R["t"] + seg["win_sec"] / 2 - R["onset"]
        for col in (0, 1):
            ax = fig.add_subplot(gs[i, col])
            ax.axvspan(-seg["pre_sec"], 0, color=ZONE_PREPOST, lw=0, zorder=0)
            ax.axvspan(0, dur, color=ZONE_SEIZURE, lw=0, zorder=0)
            ax.axvspan(dur, dur + seg["post_sec"], color=ZONE_PREPOST, lw=0, zorder=0)
            ax.axvline(0, color=INK_2, lw=1, ls="--")
            ax.set_xlim(-pre_pad, xmax)
            ax.grid(axis="y", color=GRID, lw=0.6)
            if col == 0:
                for (feat, _), color in zip(top.items(), colors):
                    ax.plot(t_rel, R["F"][:, R["feature_names"].index(feat)], color=color, lw=1.4,
                            label=pretty_feature(feat))
                ax.axhline(0, color=INK_2, lw=0.8)
                ax.set_ylabel(f"{short(R['name'])}\nz vs first 60 s", color=INK)
            else:
                prob = R["pred"]["detection"].to_numpy()
                ax.plot(R["pred"]["t"] + seg["win_sec"] / 2 - R["onset"], prob, color=C_1, lw=1.6)
                ax.axhline(thr, color=INK_2, lw=1, ls=":")
                ax.set_ylim(-0.02, 1.02)
                ax.set_ylabel("P(seizure)")
                al = alarms(R["pred"]["t"].to_numpy(), prob, thr, n_consec)
                al = al[(al >= R["onset"] - seg["pre_sec"]) & (al <= R["offset"])]
                if al.size:
                    xa = al[0] - R["onset"]
                    ax.plot([xa], [thr], marker="v", ms=9, color=INK, zorder=5)
                    ax.annotate(f"alarm {xa:+.0f} s", (xa, thr), xytext=(6, 10),
                                textcoords="offset points", fontsize=8.5, color=INK)
                else:
                    ax.text(0.02, 0.85, "no alarm (missed)", transform=ax.transAxes, ha="left",
                            fontsize=8.5, color=INK)
            if i == 0 and col == 1:   # zone labels on B only; A's top carries the legend
                for x, name in [(-seg["pre_sec"] / 2, "pre"), (dur / 2, "seizure"), (dur + seg["post_sec"] / 2, "post")]:
                    ax.text(x, 1.02, name, transform=ax.get_xaxis_transform(), ha="center",
                            va="bottom", fontsize=8, color=INK_2)
            if i == 0:
                ax.set_title(["A   What it looks at: top features",
                              "B   What it decides: held-out seizure probability"][col],
                             loc="left", fontweight="bold", pad=18)
                if col == 0:
                    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", ncol=n_top,
                               frameon=False, fontsize=9, bbox_to_anchor=(0.12, 1 - 0.95 / fig.get_figheight()))
            if i == n - 1:
                ax.set_xlabel("Time from seizure onset (s)")

    # C: weights (fit on all patients, for interpretation)
    axw = fig.add_subplot(gs[:, 3])
    order = imp.sort_values()
    ypos = np.arange(len(order))
    axw.barh(ypos, order.values, height=0.7, color=[C_1 if v > 0 else C_2 for v in order.values])
    axw.set_yticks(ypos, [pretty_feature(f) for f in order.index], fontsize=8)
    axw.axvline(0, color=INK_2, lw=0.8)
    axw.set_xlabel("weight (on standardised features)")
    axw.set_title("C   How it weighs every feature", loc="left", fontweight="bold", pad=18)
    lim = np.abs(order.values).max() * 1.15
    axw.set_xlim(-lim, lim)
    axw.text(lim * 0.97, -1.8, "→ seizure", ha="right", color=INK_2, fontsize=8.5)
    axw.text(-lim * 0.97, -1.8, "not seizure ←", ha="left", color=INK_2, fontsize=8.5)
    axw.set_ylim(-2.5, len(order) - 0.4)
    axw.grid(axis="x", color=GRID, lw=0.6)

    fig.suptitle(f"What the seizure detection model is doing  ·  {n} patients", x=0.012, y=0.995,
                 ha="left", fontsize=15, fontweight="bold", color=INK)
    sub = (f"B: each patient tested with a model trained only on the other {n - 1}. "
           f"A and C: features and weights from a model fit on all {n} (for interpretation). "
           f"Alarm = {n_consec} windows in a row above {thr:g}." if n > 1
           else "One seizure, blocked CV: a demo, not a test on new patients.")
    fig.text(0.012, 1 - 0.6 / fig.get_figheight(), sub, fontsize=9.5, color=INK_2)
    out = cfg["data"]["figures_dir"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model_explainer.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def active_channel_fraction(raw, cfg, z_thresh=3.0):
    """Per window: % of channels whose line length is > z_thresh SD above that channel's
    own first `baseline_sec` seconds. Shows whether a seizure is focal or widespread."""
    seg = cfg["segmentation"]
    sf = raw.info["sfreq"]
    data = raw.get_data()
    win, step = int(seg["win_sec"] * sf), int(seg["step_sec"] * sf)
    starts = np.arange(0, data.shape[1] - win + 1, step)
    ll = np.log(np.array([np.abs(np.diff(data[:, s:s + win], axis=1)).mean(axis=1) for s in starts]) + 1e-30)
    t = starts / sf
    base = t + seg["win_sec"] <= seg["baseline_sec"]
    z = (ll - ll[base].mean(axis=0)) / (ll[base].std(axis=0) + 1e-9)
    return t, 100 * (z > z_thresh).mean(axis=1)


def plot_cross_patient(cfg, _base=None, pre_pad=60.0, post_pad=40.0):
    """Cross-patient summary: held-out detection probability and % active channels per
    patient (aligned to onset), plus AUC and alarm latency per patient."""
    import pandas as pd

    from data_loader import find_runs, load_recording
    from pre_process import clean
    from train_model import alarms

    res_dir, seg = cfg["data"]["results_dir"], cfg["segmentation"]
    if not (res_dir / "results.csv").exists():
        raise SystemExit("Run `py src/train_model.py` first")
    res = pd.read_csv(res_dir / "results.csv")
    bases = find_runs(cfg["data"]["raw_dir"], cfg["data"]["runs"])
    short = {b: b.split("_")[0].replace("sub-", "") for b in bases}
    thr, n_consec = cfg["model"]["threshold"], cfg["model"]["consecutive"]

    rows = []
    for b in bases:
        print(f"  {short[b]}: computing active channels")
        raw, chans, _, onset, offset = load_recording(b, cfg["data"]["raw_dir"],
                                                      cfg["events"]["onset_marker"], cfg["events"]["offset_marker"])
        clean(raw, chans, cfg["preprocess"])
        t_act, frac = active_channel_fraction(raw, cfg)
        pred = pd.read_csv(res_dir / f"predictions_{b}.csv")
        al = alarms(pred["t"].to_numpy(), pred["detection"].to_numpy(), thr, n_consec)
        al = al[(al >= onset - seg["pre_sec"]) & (al <= offset)]
        rows.append(dict(base=b, onset=onset, offset=offset, n_ch=len(raw.ch_names),
                         t_act=t_act, frac=frac, pred=pred, alarm=al[0] if al.size else None))

    n = len(rows)
    xmax = max(r["offset"] - r["onset"] for r in rows) + post_pad
    fig = plt.figure(figsize=(16, 2.3 * n + 2.2), facecolor=SURFACE)
    gs = fig.add_gridspec(n, 3, width_ratios=[1.35, 1.35, 1], wspace=0.28, hspace=0.55)

    for i, r in enumerate(rows):
        dur = r["offset"] - r["onset"]
        for col in (0, 1):
            ax = fig.add_subplot(gs[i, col])
            ax.axvspan(-seg["pre_sec"], 0, color=ZONE_PREPOST, lw=0, zorder=0)
            ax.axvspan(0, dur, color=ZONE_SEIZURE, lw=0, zorder=0)
            ax.axvline(0, color=INK_2, lw=1, ls="--")
            if col == 0:
                ax.plot(r["pred"]["t"] + seg["win_sec"] / 2 - r["onset"], r["pred"]["detection"], color=C_1, lw=1.6)
                ax.axhline(thr, color=INK_2, lw=1, ls=":")
                ax.set_ylim(-0.02, 1.02)
                ax.set_ylabel(f"{short[r['base']]}\nP(seizure)", color=INK)
                if r["alarm"] is not None:
                    xa = r["alarm"] - r["onset"]
                    ax.plot([xa], [thr], marker="v", ms=9, color=INK, zorder=5)
                    ax.annotate(f"alarm {xa:+.0f} s", (xa, thr), xytext=(6, 10),
                                textcoords="offset points", fontsize=8.5, color=INK)
                else:
                    ax.text(0.99, 0.85, "no alarm", transform=ax.transAxes, ha="right", fontsize=8.5, color=INK)
            else:
                ax.plot(r["t_act"] + seg["win_sec"] / 2 - r["onset"], r["frac"], color=C_2, lw=1.6)
                ax.set_ylim(0, 100)
                ax.set_ylabel("% channels\nactive")
                ax.text(0.99, 0.85, f"{r['n_ch']} channels", transform=ax.transAxes, ha="right",
                        fontsize=8.5, color=INK_2)
            ax.set_xlim(-pre_pad, xmax)
            ax.grid(axis="y", color=GRID, lw=0.6)
            if i == 0:
                ax.text(-seg["pre_sec"] / 2, 1.02, "pre", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8, color=INK_2)
                ax.text(dur / 2, 1.02, "seizure", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8, color=INK_2)
                ax.set_title(["Model: seizure probability (held-out patient)",
                              "Why: share of channels with unusual activity"][col],
                             loc="left", fontweight="bold", pad=18)
            if i == n - 1:
                ax.set_xlabel("Time from seizure onset (s)")

    # AUC per patient, both tasks (dot plot)
    pts = [short[b] for b in bases]
    y = np.arange(n)[::-1]
    axa = fig.add_subplot(gs[: max(1, n // 2 + n % 2), 2])
    for task, color, dy in [("detection", C_1, 0.12), ("early_warning", C_2, -0.12)]:
        auc = [res.query("task == @task and run == @b")["auc"].iloc[0] for b in bases]
        axa.scatter(auc, y + dy, s=60, color=color, edgecolor=SURFACE, lw=2, zorder=3,
                    label=task.replace("_", " "))
        for a, yy in zip(auc, y + dy):
            axa.text(a + 0.015, yy, f"{a:.2f}", ha="left", va="center", fontsize=8, color=INK_2)
    axa.axvline(0.5, color=INK_2, lw=1, ls=":")
    axa.text(0.505, -0.75, "chance", fontsize=8, color=INK_2)
    axa.set_yticks(y, pts)
    axa.set_ylim(-0.9, n - 0.3)
    axa.set_xlim(0.4, 1.08)
    axa.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axa.set_xlabel("AUC (held-out)")
    axa.set_title("How well it separates classes", loc="left", fontweight="bold", pad=18)
    axa.legend(loc="lower left", frameon=False, fontsize=8.5, bbox_to_anchor=(0, 1.0), ncol=2,
               borderaxespad=0.1, handletextpad=0.3)
    axa.grid(axis="x", color=GRID, lw=0.6)

    # Detection alarm latency
    axl = fig.add_subplot(gs[max(1, n // 2 + n % 2):, 2]) if n > 1 else None
    if axl is not None:
        lat = [res.query("task == 'detection' and run == @b")["detect_latency_s"].iloc[0] for b in bases]
        axl.barh(y, np.nan_to_num(lat), height=0.55, color=C_1)
        for yy, v in zip(y, lat):
            axl.text((0 if np.isnan(v) else v) + 1.5, yy, "missed" if np.isnan(v) else f"{v:.0f} s",
                     va="center", fontsize=8.5, color=INK)
        axl.set_yticks(y, pts)
        axl.set_xlim(0, max(np.nan_to_num(lat).max() * 1.3, 10))
        axl.set_xlabel("Seconds from onset to alarm")
        axl.set_title("How fast it raises the alarm", loc="left", fontweight="bold", pad=10)
        axl.grid(axis="x", color=GRID, lw=0.6)

    fig.suptitle(f"Seizure detection across {n} patients", x=0.012, ha="left", y=0.995,
                 fontsize=15, fontweight="bold", color=INK)
    fig.text(0.012, 1 - 0.62 / fig.get_figheight(),
             "Each patient tested with a model trained only on the others (leave-one-seizure-out). "
             "Active = line length > 3 SD above that channel's first 60 s.",
             fontsize=9.5, color=INK_2)
    out = cfg["data"]["figures_dir"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cross_patient.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


if __name__ == "__main__":
    from config import load_config
    from data_loader import find_runs

    kinds = {"filter": plot_filter_comparison, "pipeline": plot_pipeline, "model": plot_model_explainer,
             "patients": plot_cross_patient}
    if len(sys.argv) < 2 or sys.argv[1] not in kinds:
        raise SystemExit(__doc__)
    cfg = load_config()
    path = kinds[sys.argv[1]](cfg, find_runs(cfg["data"]["raw_dir"], cfg["data"]["runs"])[0])
    print("Saved", path)
    if "--show" in sys.argv:
        plt.show()
