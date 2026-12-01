# CS460 Group Project: Seizure Detection from Intracranial EEG

Can a simple model tell, from 2-second windows of intracranial EEG (ECoG), **whether a seizure is happening** (detection) and **whether one is about to start** (early warning)?

## Data
[OpenNeuro ds003029](https://openneuro.org/datasets/ds003029) (Epilepsy iEEG multicenter), BIDS format. For each run, put these five files in `data/raw/` (git-ignored) **with their original names**. The `.vhdr` looks up the `.eeg` and `.vmrk` by name, so don't rename them.

```
sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-01_ieeg.vhdr
sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-01_ieeg.eeg
sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-01_ieeg.vmrk
sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-01_channels.tsv
sub-pt01_ses-presurgery_task-ictal_acq-ecog_run-01_events.tsv
```

Add more runs the same way. Every `*_ieeg.vhdr` in `data/raw/` is used.

## Setup and run
```
py -m pip install -r requirements.txt
py src/train_model.py          # load -> clean -> window -> features -> train -> evaluate
py src/visualize.py filter     # before/after band-pass figure
py src/data_loader.py          # scroll through the raw recording
```
Outputs: `results/results.csv`, `results/predictions_<run>.csv`, `results/importance_<task>.csv`, `figures/*.png`.

All settings (filter band, window length, label zones, model) live in **`config.yaml`**.

## Pipeline
| Step | File | What it does |
|---|---|---|
| Load | `src/data_loader.py` | BrainVision recording + `channels.tsv` + `events.tsv`; seizure onset/offset |
| Clean | `src/pre_process.py` | Keep good ECoG channels; 60/120/180 Hz notch; 0.5–200 Hz band-pass; common average reference |
| Segment | `src/segmentation.py` | 2 s windows (1 s step), labelled by zone; 8 per-channel features summarised across channels (median, 90th percentile); normalised to the first 60 s of each recording |
| Model | `src/models.py` | Regularised, class-balanced logistic regression (random forest optional) |
| Evaluate | `src/train_model.py` | Leave-one-seizure-out with 2+ seizures; blocked CV with gaps for a single seizure |
| Figures | `src/visualize.py` | Filter comparison, held-out probability over time |

**Labels:** non-seizure · pre-seizure (10 s before onset) · seizure (onset → offset) · post-seizure (10 s after offset). Windows crossing a zone boundary are dropped.

**Tasks:** early warning = pre-seizure vs non-seizure; detection = seizure vs everything else.

**Metrics:** AUC; detection latency (first alarm of 3 consecutive windows above 0.5, relative to onset); warning lead time; false alarms per hour before the pre-seizure zone.

## Current status
One seizure (pt01 run 01), so evaluation is blocked CV within that recording, which is a demo, not a real test. Detection already separates seizure from non-seizure well. Early warning has only 8 pre-seizure windows and is not yet meaningful. **Next step: add more runs and patients** so leave-one-seizure-out applies.
