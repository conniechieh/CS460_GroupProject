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


if __name__ == "__main__":
    from config import load_config
    from data_loader import find_runs

    if len(sys.argv) < 2 or sys.argv[1] != "filter":
        raise SystemExit(__doc__)
    cfg = load_config()
    path = plot_filter_comparison(cfg, find_runs(cfg["data"]["raw_dir"], cfg["data"]["runs"])[0])
    print("Saved", path)
    if "--show" in sys.argv:
        plt.show()
