# Survival analysis (OP-OS CC / EC)

The primary endpoint is all-cause overall survival (OS), as in Methods lines 571–578. Train CC and EC separately, and use the same patient splits/settings for every encoder comparator. The encoder is frozen: use saved per-sequence embeddings from `create_feature_data.py`. This package trains only the R2T-MIL aggregator and one scalar relative-risk head. It does not include the original trained heads or clinical data.

For frozen-feature survival only, install the matching PyTorch wheel and `python -m pip install -r requirements-survival.txt`. This smaller dependency specification is not a verified clean-environment lockfile. MRI extraction still needs the full requirements.

## Inputs and migration

Feature archive: `{'patient_id': list[str], 'feat': FloatTensor[N,D], 'path': optional list[str]}`. Each volume has one canonical globally unique patient ID; all volumes of the same patient share that ID. Each split CSV or XLSX has one row per patient:

```csv
patient_id,OS_time,OS_event
siteA-001,730,1
siteA-002,1095,0
```

Times are days from the study-defined index date; 1=death, 0=right-censored. The OS-only alias `patient_id,time_days,event` is also supported. Optional `--endpoint dfs` requires `DFS_time,DFS_event`; `--endpoint joint` requires both OS and DFS columns and retains the supplied script's shared scalar score and sum of two Cox losses. Confirm DFS event definition and time origin before use. Missing/invalid outcomes and duplicate patients fail explicitly. No automatic folds, no patient basename inference, no implicit oversampling. Prepare the original train/validation/test memberships and reconcile aliases across institutions before running. The supplied legacy script appears to interchange `train_fold0` and `val_fold0`; do not assume the file names alone prove their actual content.

For old `path/feat` archives, prepare a CSV/XLSX with exact stored volume `path` and canonical `patient_id` (one row per volume), then:

```bash
python -m survival.convert_legacy --inputs old_features.pt --mapping volume_ids.csv --output features/converted.pt
```

Multiple input archives may be specified. `--trusted-pickle` is an explicit opt-in for trusted local legacy files only; arbitrary pickle deserialization can execute code. Do not use it on untrusted downloads. The converter rejects unmapped or duplicate volumes. The code cannot detect aliases assigned different IDs by the data curator. Never publish identifiable paths or IDs.

## Training

```bash
python survival_tasks.py --features features/GynoMRFound.pt \
  --train manifests/cc_train.csv --val manifests/cc_val.csv \
  --test manifests/cc_test.csv --endpoint os --output runs/CC_OS
```

Repeat with EC manifests and a distinct output. Add `--external-test manifests/cc_external.csv` if a genuine independent external cohort exists. Defaults: AdamW, LR 1e-6, 200 epochs, batch size 64, cosine schedule, mlp_dim 2048, trans_dim 128, trans_dropout 0.1, dropout 0.5. No early stopping by default; select the highest validation C-index (mean OS/DFS C-index for optional joint mode). The source script's seed 3407, weight decay 1e-5, 20-sequence cap and zero padding are retained; train-only random sequence permutation/truncation and fixed evaluation ordering are used. The original study's precise risk-set batching, padding/order and selection protocol still require run logs. Zero padding is retained without adding a new attention mask; this is a modeling choice, not proof of exact original performance.

Cox loss uses logsumexp and Breslow ties within each mini-batch, with the original supplied script's mean over all batch patients (`--normalization batch`). `--normalization event` is an explicitly different sensitivity option. Mini-batch risk sets approximate the full-cohort Cox likelihood. Event-free batches are skipped; singleton batches are shape-safe. Train/validation/test IDs must be disjoint. No test metric is used for model selection.

## Outputs and independent evaluation

`config.json` records resolved settings, counts, input SHA256 and device; `history.csv` records epoch metrics; `best.pt` is the selected head; `development_state.json` stores the training-only median score, Breslow baseline cumulative hazard, training censoring KM and calibration group cutpoints. `summary.json` and per-split folders contain predictions, OS/DFS times/events, high-risk group, C-index and percentile bootstrap CI (1,000 unstratified patient resamples, seed 42, valid replicate count), KM curves/censor marks/at-risk table, log-rank p, univariable Cox HR and exploratory Schoenfeld residual–time Spearman diagnostic, and calibration at 1,095 and 1,825 days. HRs are unpenalized; the old script used penalizer 0.2, so these are not claimed as exact old HRs. Baseline, threshold and cutpoints are never fitted on validation/test. IPCW Brier uses the training censoring distribution (requires censoring transportability); unsupported horizons or zero censoring support are flagged. Sparse groups, separation, undefined concordance and no-event bootstraps are not fabricated. PH trend is exploratory, not a formal scaled-residual global test or proof of PH.

```bash
python -m survival.evaluate --run runs/CC_OS --features features/new_cohort.pt \
  --manifest manifests/new_cohort.csv --output runs/CC_OS_external
```

The evaluation-only command uses the locked head and development state; it rejects known training/validation IDs. Match encoder checkpoint, feature extraction, ordering and time origin manually. Outputs contain private patient-level predictions; share only permitted de-identified results. No absolute-risk clinical use is validated.

## Competing risks

All-cause OS has no competing cause of death. For a separate recurrence endpoint with recorded competing death, provide `patient_id,time_days,event_type` (0=censored, 1=recurrence, 2=death before recurrence, other positive codes as defined). The optional descriptive Aalen–Johansen command is:

```bash
python -m survival.competing_risks --manifest recurrence.csv --cause 1 --output cif.csv
```

This is not a trained competing-risk model or a clinical recurrence result. A composite DFS definition may count death as an event instead; confirm definitions. The supplied OS tables do not contain competing event types.

## Reproduce the audit

```bash
python -m unittest discover -s tests -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python examples/smoke_survival.py --output /tmp/gyno-survival-smoke
python -m survival.source_audit --cc 'OP-OS(CC).xlsx' --ec 'OP-OS(EC).xlsx' --output runs/source_audit
```

The smoke uses random synthetic features, not clinical performance. The source audit uses existing prediction rows from the submitted `Clinical_Tasks` workbooks; it does not fit an MRI model or reconstruct the original development baseline. The earlier rebuttal's five-fold cross-fitted recalibration on the internal-test scores remains explicitly exploratory and separate from the new development-only workflow.
