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

Add more runs the same way. Every `*_ieeg.vhdr` in `data/raw/` is used, so **each run needs its `.vhdr`**; runs without one are skipped. Currently used: `sub-pt01` run-01 and `sub-pt2` run-01.

## Setup and run
```
py -m pip install -r requirements.txt
py src/train_model.py          # load -> clean -> window -> features -> train -> evaluate
py src/visualize.py filter     # before/after band-pass figure
py src/visualize.py pipeline   # pipeline overview graphic
py src/visualize.py model      # what the model is doing (run train_model.py first)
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
Two patients (pt01, pt2), one seizure each, evaluated **leave-one-seizure-out**: each patient is tested with a model trained only on the other patient.

| Tested on | Task | AUC | Alarm | False alarms |
|---|---|---|---|---|
| pt01 | detection | 0.997 | 2 s after onset | 2 (after the seizure; 44/h) |
| pt2 | detection | 0.88 | 54 s after onset | 0 |
| pt01 | early warning | 0.80 | none | 1 |
| pt2 | early warning | 0.66 | 5.9 s before onset | 6 (225/h) |

- **Detection transfers between patients.** pt01's seizure is caught within 2 s by a model that never saw pt01.
- **Focal onsets are caught late.** pt2's seizure starts in a few contacts (TT1, PST) at 105.9 s and spreads widely at 155–165 s. The model fires at the spread, because the features summarise all 62 channels and a few active contacts barely move the median or 90th percentile.
- **Early warning does not work yet.** Pre-seizure probability is noisy and often above threshold long before onset.

![What the model is doing](figures/model_explainer.png)

**A.** On pt01, gamma and beta power on the most active channels rise 30–55 standard deviations above baseline during the seizure. Delta power (slow waves) rises too and **stays high after the seizure**, as the brain recovers. **B.** Delta, gamma and beta power on the busiest channels (p90) carry the most weight. **C.** That lingering delta power explains the false alarms after pt01's seizure.

**Next steps**
1. Add a summary that tracks the few most active channels (e.g. `summary: [median, p90, max]` in `config.yaml`) to catch focal onsets sooner.
2. Add more patients from ds003029; two seizures is the bare minimum for leave-one-seizure-out.
3. Revisit or drop early warning if more data doesn't help.

## Figures
| File | Made by |
|---|---|
| `figures/pipeline.png` | `py src/visualize.py pipeline` |
| `figures/model_explainer.png` | `py src/visualize.py model` |
| `figures/predictions.png` | `py src/train_model.py` |
| `figures/filter_before_after.png` | `py src/visualize.py filter` |
