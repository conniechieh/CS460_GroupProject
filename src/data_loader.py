"""Load BrainVision iEEG recordings plus their BIDS sidecar files.

Expected layout (data/ is git-ignored, download from OpenNeuro ds003029):
    data/raw/<base>_ieeg.vhdr   header  (references the .eeg and .vmrk by name,
    data/raw/<base>_ieeg.eeg    data     so keep the original BIDS file names --
    data/raw/<base>_ieeg.vmrk   markers  don't rename, no " (1)" suffixes)
    data/raw/<base>_channels.tsv  channel types + good/bad status
    data/raw/<base>_events.tsv    seizure onset/offset annotations

Run directly to open an interactive plot of the first run:  py src/data_loader.py
"""
from pathlib import Path

import mne
import pandas as pd

from config import load_config


def find_runs(raw_dir, runs="all"):
    """Return base names (without _ieeg.vhdr) of runs that have their .eeg data file."""
    raw_dir = Path(raw_dir)
    bases = sorted(p.name[: -len("_ieeg.vhdr")] for p in raw_dir.rglob("*_ieeg.vhdr")
                   if p.with_suffix(".eeg").exists())
    if runs != "all":
        bases = [b for b in bases if b in set(runs)]
    return bases


def _marker_time(events, markers, pick):
    """Time of a marker row. `markers` is a name or a list of synonyms (clinicians label the
    same event differently, e.g. 'offset' / 'seizure off'). Exact trial_type matches first;
    else rows whose first word is a marker name, ignoring '?' (uncertain marks such as
    '?onset ?TT1 then PST'). `pick` is 'min' (earliest) or 'max' (latest)."""
    names = [markers] if isinstance(markers, str) else list(markers)
    names = [n.lower() for n in names]
    tt = events["trial_type"].astype(str).str.strip().str.lower()
    rows = events.loc[tt.isin(names), "onset"]
    if rows.empty:
        first_word = tt.str.replace("?", "", regex=False).str.split().str[0]
        rows = events.loc[first_word.isin(names), "onset"]
    return getattr(rows, pick)()


def seizure_times(events, onset_marker="onset", offset_marker="offset"):
    """Return (onset, offset) in seconds from an events table."""
    onset = _marker_time(events, onset_marker, "min")
    offset = _marker_time(events, offset_marker, "max")
    if pd.isna(onset) or pd.isna(offset):
        raise ValueError(f"events.tsv has no '{onset_marker}' / '{offset_marker}' rows")
    return float(onset), float(offset)


def load_recording(base, raw_dir, onset_marker="onset", offset_marker="offset",
                   keep_all_markers=False):
    """Return (raw, channels, events, onset, offset) for one recording.

    By default the numbered "Stimulus/S ..." markers from the .vmrk file are
    replaced by two annotations, "seizure_onset" and "seizure_offset".
    """
    raw_dir = Path(raw_dir)
    vhdr = next(raw_dir.rglob(f"{base}_ieeg.vhdr"))
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="error")
    channels = pd.read_csv(vhdr.parent / f"{base}_channels.tsv", sep="\t")
    events = pd.read_csv(vhdr.parent / f"{base}_events.tsv", sep="\t")
    onset, offset = seizure_times(events, onset_marker, offset_marker)

    if not keep_all_markers:
        raw.set_annotations(mne.Annotations(
            onset=[onset, offset], duration=[0.0, 0.0],
            description=["seizure_onset", "seizure_offset"],
            orig_time=raw.annotations.orig_time))
    return raw, channels, events, onset, offset


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("QtAgg")  # interactive window (needs PyQt6)

    cfg = load_config()
    bases = find_runs(cfg["data"]["raw_dir"], cfg["data"]["runs"])
    if not bases:
        raise SystemExit(f"No *_ieeg.vhdr + .eeg pairs found in {cfg['data']['raw_dir']}")
    raw, _, _, onset, offset = load_recording(bases[0], cfg["data"]["raw_dir"],
                                              cfg["events"]["onset_marker"], cfg["events"]["offset_marker"])
    print(raw.info)
    print(f"{bases[0]}: {raw.times[-1]:.1f} s, {len(raw.ch_names)} channels, "
          f"seizure {onset:.2f} -> {offset:.2f} s")
    raw.plot(duration=10, n_channels=20, scalings="auto", block=True)  # arrows scroll, +/- amplitude
