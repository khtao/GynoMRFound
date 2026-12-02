# Verification record — 2026-12-02, survival revision

Environment: Python 3, PyTorch 2.10.0+cpu, NumPy/pandas/SciPy installed; CUDA, MONAI, NiBabel, timm and lifelines unavailable. This is not the proposed PyTorch 2.6/MONAI 1.5 clean environment. The preceding revision's dependency-install attempt failed at MONAI. Survival no longer requires lifelines; it uses NumPy/SciPy, PyTorch, pandas and matplotlib. No actual pretrained encoder or trained clinical head was supplied locally or run.

| Check | Outcome |
|---|---|
| Python compileall | PASS |
| Contract tests | 15 passed; 2 imaging tests skipped (17 total) |
| OS R2T-MIL synthetic train/val/test/external-test | Completed 2 epochs; checkpoint, predictions, KM and calibration artifacts verified |
| Joint shared-risk OS/DFS synthetic workflow | Completed 2 epochs; checkpoint, both endpoints and four split outputs verified |
| Smoke wrapper | Tool timeout near final joint assertions; both child CLIs reported completion, then independent artifact assertions passed. Do not claim a clean wrapper exit. |
| Locked evaluation-only CLI | PASS, exit 0; identical saved external-test predictions |
| Source Data OP-OS(CC/EC) audit | PASS, 145/218 records, 20/18 deaths; C-index 0.812916/0.692127; 1,000 valid bootstrap replicates each; PH diagnostics agree with previous analysis |
| Classification/MIL-Report and Figure 2(d) | Classification and MIL-Report rerun successfully (exit 0); Figure 2(d) passed in preceding revision |
| Public checkpoint download, actual MRI inference, MONAI five-channel segmentation, full pretraining, original patient-level model retraining | NOT VERIFIED |
| GitHub CI | Updated workflow included, NOT RUN remotely |

Source audit uses the submitted internal-test score tables, not MRI inference. CIs are unstratified row bootstrap with seed 42, conditional on each row representing an independent patient. No original development baseline or competing-event types were available. Synthetic scores are not clinical performance. No patient images or original clinical data are included in the code package. See `logs/` and `source_os_audit.json`.
