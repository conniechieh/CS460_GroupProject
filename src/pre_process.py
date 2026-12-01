"""Clean a raw ECoG recording: channel selection, filtering, re-referencing."""
import numpy as np


def select_channels(raw, channels, auto_reject=True, verbose=True):
    """Keep only channels listed as ECOG and 'good' in channels.tsv.

    Drops EKG, DC trigger lines, duplicate $G11/$G12, N/A, and clinically
    marked bad contacts. Optionally also drops channels that are flat or
    far noisier than the rest (std < median/10 or > median*10).
    Modifies raw in place and returns it.
    """
    status = channels["status"].astype(str).str.lower()
    ctype = channels["type"].astype(str).str.upper()
    keep = channels.loc[(ctype == "ECOG") & (status == "good"), "name"].tolist()
    keep = [ch for ch in keep if ch in raw.ch_names]
    dropped = sorted(set(raw.ch_names) - set(keep))
    raw.pick(keep)
    raw.set_channel_types({ch: "ecog" for ch in raw.ch_names})

    auto_bad = []
    if auto_reject:
        std = raw.get_data().std(axis=1)
        med = np.median(std)
        auto_bad = [ch for ch, s in zip(raw.ch_names, std) if s < med / 10 or s > med * 10]
        if auto_bad:
            raw.drop_channels(auto_bad)
    if verbose:
        print(f"  kept {len(raw.ch_names)} ECoG channels; dropped {len(dropped)} "
              f"(+{len(auto_bad)} auto-flagged)")
    return raw


def filter_signal(raw, line_freq=60.0, l_freq=0.5, h_freq=200.0):
    """Notch out line noise + harmonics below h_freq, then band-pass. In place."""
    notches = np.arange(line_freq, h_freq + 1, line_freq)
    if len(notches):
        raw.notch_filter(notches, verbose="error")
    raw.filter(l_freq, h_freq, verbose="error")
    return raw


def rereference(raw, reference="average"):
    """Re-reference in place (default: common average of all channels)."""
    raw.set_eeg_reference(reference, ch_type="ecog", verbose="error")
    return raw


def clean(raw, channels, cfg_pre):
    """Full cleaning pipeline using the `preprocess` section of config.yaml."""
    select_channels(raw, channels, auto_reject=cfg_pre["auto_reject"])
    filter_signal(raw, cfg_pre["line_freq"], cfg_pre["l_freq"], cfg_pre["h_freq"])
    rereference(raw, cfg_pre["reference"])
    return raw
