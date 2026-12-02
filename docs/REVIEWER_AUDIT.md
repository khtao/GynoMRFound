# Code revision audit (R20–R22, Appendix A)

Basis: submitted main.pdf (Methods lines 430–479, 560–600); reviewer evidence attachment, pp. 3–9 and 12; supplied GynoMRFound-main.zip; author-provided Hugging Face URLs. The supplied archive already repaired some earlier defects. This revision extends it rather than treating the reviewer's historical code as the current version.

| Reviewer item | Revision and location | Verification / remaining boundary |
|---|---|---|
| A.1.1 | `model/model_GynoMR.py`: retain mean-pooled forward_feature; add forward_both; `checkpoints.py`, `create_feature_data.py`: preserve tokenizer, CLS and metadata head weights for inference, validate required names/shapes | Contract tests with artificial state dictionaries passed; actual public ViT checkpoint still untested |
| A.1.2 | `finetune_segmentation.py`: required total channels, UMD 5; mask range checks; nearest-neighbor label spacing and rotation; fixed visual slice axis | Static check; real MONAI five-channel smoke test blocked by environment; UT-EndoMRI rater-to-label mapping still needed |
| A.2.1 | `requirements.txt`: documented torch/torchvision install, compatible ranges, no fake local pretrained_models pip package | Candidate specification; resolver/clean install not verified |
| A.2.2 | Explicit nibabel, openpyxl, imagecodecs; headless OpenCV | NIfTI and JPEGXL IO untested locally |
| A.3 | No hardcoded GPU; explicit volume/patient manifests; maintained package import `data.augmentations`; explicit cache path and spacing; patient membership safeguards | Manifest tests and CLI help passed where dependencies available; pretraining/cache end-to-end unavailable |
| A.4 | English README, worked NIfTI phantom generator, CI, legacy glossary; no patient images distributed | CI workflow included but not executed on GitHub; full NIfTI test pending |
| A.5 | Separate compatible Source Data requirements; original three figure scripts copied | Figure 2(d) executed successfully on submitted summary workbooks; Figure_2-7 and Supp Fig 3 pending clean environment |
| A.6, R20–R21 | Methods-aligned defaults; classification/report task LR required, legacy rates separately recorded; 50-epoch patience; segmentation 400 epochs; dedicated OS/DFS survival training and evaluation entry points | RRTMIL classification/report synthetic one-epoch train/val/test passed; historical logs and exact per-task configurations not provided |
| R10, code availability | Author-provided URLs and download script; strict loading failures surfaced | PG/RC and other trained heads/splits not supplied; public download and checkpoint compatibility not verified |
| R17 / STARD-AI | README describes software versions, processing, manifest/partition assumptions, threshold, output auditability and limitations (items 12–15, 18–23, 40) | Full study checklist, original participant flow, clinical protocols and final page references are a manuscript-level task, not established by this code |

## Deliberate choices requiring author review

- A strict pretraining metadata-membership policy replaces the earlier fallback that could admit unrelated volumes. Distinct train/validation patient directories are checked; site-level alias reconciliation requires author IDs. Old LMDB caches must be rebuilt with documented spacing.
- Frozen-feature scripts now use explicit patient IDs rather than path suffix inference. Padding, sampling and class oversampling may differ from historical runs; legacy settings are retained for comparison, not claimed as verified. The code is intentionally not benchmark-identical until exact splits and settings are available.
- MIL-Report uses the supplied 26-group, 79-logit layout and original grouped CE plus auxiliary BCE; interpretation requires the original semantic ontology and label map.
- The dedicated survival package is derived from the author-supplied OS/DFS scripts, with manuscript defaults, batch-normalized Breslow loss, explicit splits, development-only baseline/threshold and locked evaluation. OS is primary; shared-risk joint OS/DFS is optional. The original head and exact historical training protocol remain unverified. No clinical external calibration claim.
- Segmentation initializes only the encoder for UNETR comparisons as specified in the manuscript. Foreground-only validation Dice is explicitly chosen; original test aggregation and rater masks must be checked. No new segmentation results claimed.
- OpenMind/CLIP/TLI historical training checkpoints, logs and exact configs are not bundled. A spacing parameter supports TLI setup but cannot reproduce results without its actual weights/training data. Attention Rollout is not reimplemented without the original normalization and aggregation source.
- The reviewer suggests independent public deployment; this archive is a local candidate only, not a GitHub commit, downloaded checkpoint validation or public release. Do not claim otherwise in the rebuttal.

## Survival-specific response (Reviewer 1 statistical comment 5)

- Original supplied training script used 20 epochs, LR 1e-3, mlp_dim 768, dropout 0.1, shared OS/DFS loss and early stopping after 3 epochs without improvement; manuscript OS defaults take precedence. Retain source seed, batch loss normalization, weight decay and bag cap as documented choices.
- Original dataset silently skipped invalid outcomes, matched by basename and created five-fold splits with remainder loss; replace with canonical IDs, explicit manifests, exact legacy conversion and overlap rejection. Apparent train/val file reversal must be checked by authors.
- Add C-index CI, KM/log-rank, HR, exploratory Schoenfeld residual trend, development-derived Breslow baseline, fixed threshold and IPCW calibration. For all-cause OS competing causes of death are not competing events; optional descriptive cumulative incidence requires distinct event types.
- Source audit actually reran on the submitted score tables: CC 0.813 (0.699–0.904), EC 0.692 (0.542–0.829), 1,000 valid replicates each. These are score-level results only.
- Both synthetic training modes and locked evaluation ran; see test report for exact limitations. No public release, actual head retraining or independent clinical calibration claimed.
