# CS460 Group Project: Seizure Detection from Intracranial EEG

Can a simple model tell, from 2-second windows of intracranial EEG (ECoG), **whether a seizure is happening** (detection) and **whether one is about to start** (early warning)?

![Pipeline overview](figures/pipeline.png)

## Data
[OpenNeuro ds003029](https://openneuro.org/datasets/ds003029) (Epilepsy iEEG multicenter), BIDS format. For each run, put these five files in `data/raw/` (git-ignored) **with their original names**. The `.vhdr` looks up the `.eeg` and `.vmrk` by name, so don't rename them.

```
sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-01_ieeg.vhdr
sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-01_ieeg.eeg
sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-01_ieeg.vmrk
sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-01_channels.tsv
sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-01_events.tsv
```

Add more runs the same way. Every `*_ieeg.vhdr` in `data/raw/` is used, so **each run needs its `.vhdr`**; runs without one are skipped. Currently used: run-01 of `sub-pt01`, `sub-pt2` and `sub-pt3`.

Pitfalls seen so far:
- **The `.vhdr` must stay plain text.** Opening and saving it in TextEdit or Word turns it into `.vhdr.rtf`, which can't be read. Re-download it instead.
- **Clinicians name events differently.** Seizure start/end are matched against the lists in `config.yaml` (`onset_marker`, `offset_marker`); pt3, for example, ends with `seizure off` rather than `offset`. Add a new name there if a run fails with "no onset/offset rows".

## Setup and run
```
py -m pip install -r requirements.txt
py src/train_model.py          # load -> clean -> window -> features -> train -> evaluate
py src/visualize.py filter     # before/after band-pass figure
py src/visualize.py pipeline   # pipeline overview graphic
py src/visualize.py model      # what the model is doing (run train_model.py first)
py src/visualize.py patients   # cross-patient summary (run train_model.py first)
py src/data_loader.py          # scroll through the raw recording
```
Outputs: `results/results.csv`, `results/predictions_<run>.csv`, `results/importance_<task>.csv`, `figures/*.png`.

All settings (filter band, window length, label zones, model) live in **`config.yaml`**.

## Pipeline
| Step | File | What it does |
|---|---|---|
| Load | `src/data_loader.py` | BrainVision recording + `channels.tsv` + `events.tsv`; seizure onset/offset |
| Clean | `src/pre_process.py` | Keep good ECoG channels; 60/120/180 Hz notch; 0.5–200 Hz band-pass; common average reference |
| Segment | `src/segmentation.py` | 2 s windows (1 s step), labelled by zone; 8 per-channel features summarised across channels (median, 90th percentile, max) = 24 features; normalised to the first 60 s of each recording |
| Model | `src/models.py` | Regularised, class-balanced logistic regression (random forest optional) |
| Evaluate | `src/train_model.py` | Leave-one-seizure-out with 2+ seizures; blocked CV with gaps for a single seizure |
| Figures | `src/visualize.py` | Pipeline, filter comparison, model explainer, cross-patient summary |

**Labels:** non-seizure · pre-seizure (10 s before onset) · seizure (onset → offset) · post-seizure (10 s after offset). Windows crossing a zone boundary are dropped.

**Tasks:** early warning = pre-seizure vs non-seizure; detection = seizure vs everything else.

**Metrics:** AUC; detection latency (first alarm of 3 consecutive windows above 0.5, relative to onset); warning lead time; false alarms per hour of non-seizure time.

## Current status
Three patients (pt01, pt2, pt3), one seizure each, evaluated **leave-one-seizure-out**: each patient is tested with a model trained only on the other two.

![Seizure detection across patients](figures/cross_patient.png)

**Detection works when a seizure involves most channels, and is late or missed when it starts in a few.** The middle column shows the share of channels with unusual activity: pt01's seizure reaches ~70% of channels within 15 s; pt2 stays at 5–10% for 45 s before spreading; pt3 builds slowly and fades. The model's probability (left) follows that curve.

Adding the **max over channels** as a feature summary (alongside median and p90) helped the focal seizures:

| Tested on | Detection AUC (median+p90 → +max) | Alarm | False alarms |
|---|---|---|---|
| pt01 | 0.999 → 0.997 | 2 s → 2 s | 1 → 0 |
| pt2 | 0.76 → **0.89** | 54 s → **41 s** | 0 → 0 |
| pt3 | 0.60 → **0.72** | 52 s → missed | 0 → 0 |

pt3 separates better overall, but its probability peaks at 0.55 for only two windows, so the 3-window alarm never fires.

**Early warning does not work yet.** AUCs are 0.87 / 0.85 / 0.89, but the pre-seizure probability hovers near 0.5 long before onset and crosses the threshold repeatedly (0–4 false alarms per patient), so these numbers reflect noise.

![What the model is doing](figures/model_explainer.png)

**A.** The model's top features are line length, beta power and gamma power on the **busiest channel** (max). They jump 10–30 SD above baseline at pt01's onset, spike briefly at pt2's focal onset before plateauing until the spread, and reach only 2–8 SD in pt3. **B.** Held-out probability tracks those features. **C.** Max and p90 features push toward "seizure"; widespread slow activity (median theta, median variance) pushes away.

**Next steps**
1. Choose the alarm threshold from the training patients instead of a fixed 0.5 (pt3 would likely be caught near 0.4), without looking at the test patient.
2. Add more patients from ds003029, so each test model learns from more than two seizures.
3. Revisit or drop early warning if more data doesn't help.

## Figures
| File | Made by |
|---|---|
| `figures/pipeline.png` | `py src/visualize.py pipeline` |
| `figures/model_explainer.png` | `py src/visualize.py model` |
| `figures/cross_patient.png` | `py src/visualize.py patients` |
| `figures/predictions.png` | `py src/train_model.py` |
| `figures/filter_before_after.png` | `py src/visualize.py filter` |
