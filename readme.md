# GynoMRFound — revision candidate

An MRI Foundation Model for Versatile Clinical Applications in Gynecological Cancer via Report Metadata Learning.

![Framework](assets/framework.png)

This is a **research-use release candidate** revised against the submitted manuscript (Methods, lines 430–479 and 560–600) and reviewer Appendix A. It is not a clinical diagnostic tool. See `docs/REVIEWER_AUDIT.md` for verification scope, changes and limitations. The original repository implementation is not evidence of a successful independent clinical reproduction.

## 1. Installation

Use Python 3.11 or 3.12 in a clean environment. The target package versions follow the reviewer’s PyTorch 2.6 / MONAI 1.5 setup; the complete environment still needs confirmation on the target GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Choose exactly one of the following PyTorch builds:
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
# CPU only: python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Select GPUs outside the code (`CUDA_VISIBLE_DEVICES=0`), or use `--device cpu`. On CPU, full-size 3D ViT inference is memory intensive. All commands below are run from the repository root. Do not execute untrusted checkpoint files. The supplied loader uses tensor-only loading.

## 2. Author-provided public checkpoints

- GynoMRFound: https://huggingface.co/khtao/GynoMRFound
- Baseline weights and accompanying model definitions: https://huggingface.co/khtao/pretrained_models

```bash
python download_models.py
# To include baseline model definitions and weights:
python download_models.py --baselines
```

Expected GynoMRFound path: `pretrained_models/GynoMRFound/pretrained_GynoMRFound_best.pth`. If the hosted path differs, download the file through the model page and pass its actual location with `--checkpoint`. The downloader assumes the original filename cited by the reviewer. Use `--revision` to select a verified repository revision; record commit IDs and checksums for formal reproduction. Baseline downloads are not Python packages on PyPI. The external baseline definitions may require additional dependencies; each baseline must be checked against its actual released checkpoint. The code now raises an error on missing or mismatched weights instead of using random weights silently.

## 3. Worked example: NIfTI to frozen 768-dimensional features

```bash
python examples/make_synthetic.py
python create_feature_data.py --manifest examples/generated/volumes.csv \
  --data_root examples/generated --output examples/generated/features.pt --device cpu
```

The generated phantom is not patient data and its scores have no clinical meaning. For real inputs, use single-channel 3D NIfTI volumes, one row per sequence, with stable pseudonymous patient IDs (include center namespace if necessary):

```csv
path,patient_id,label
patient001/t2.nii.gz,centerA-001,1
patient001/adc.nii.gz,centerA-001,1
patient002/t2.nii.gz,centerA-002,0
```

CSV, TSV, XLSX and a JSON array of records are supported. `label` is optional for encoder inference. There is no inference of patient identity from directories in this interface. Output tensors include `feat` (N × 768 for GynoMRFound), `attribute_logits` (N × 27), `attribute_probabilities` (sigmoid of the raw logits), paths and patient IDs. `forward_feature`, `forward_both` and `forward` use the same pooling computation; `forward_both` returns features and **raw logits**, not probabilities. The 0.5 probability threshold is used for binary attribute classification in the revision, not a clinical treatment threshold.

Preprocessing follows the submitted feature-extraction path: resample to `(2,2,1.5)` mm, center crop or pad to 128³, Z-score normalize. Spacing is in the input voxel-axis order; no additional canonical orientation transform has been introduced. This does not establish acceptable clinical sequence/orientation/thickness limits. Convert DICOM or 4D acquisitions to appropriate single 3D NIfTI volumes using a documented protocol before inference. For the TLI ablation use `--spacing 2 2 6` **and the corresponding TLI checkpoint**; changing spacing alone on the released full-model weights is not reproduction of the trained TLI model.

## 4. Pretraining

```bash
python pretrain_GynoMR.py --data_root /data/pretrain_mri \
  --lmdb_root /data/cache/gyno_2_2_1p5 \
  --train_meta manifests/pretrain_train.xlsx --val_meta manifests/pretrain_val.xlsx \
  --save_path runs/pretrained_GynoMRFound.pth --epochs 500 --batch_size 8 --lr 1e-4
```

Metadata spreadsheets use `path` (volume path or unique patient directory, relative to data_root or absolute) and `structure` (27 binary digits stored as text; empty for reconstruction-only volumes). Use disjoint patient metadata tables. JPEG XL caching uses imagecodecs and tifffile; cache entries store the resampling spacing; rebuild older caches or TLI caches at a new path. Pretraining uses masked reconstruction and unmasked metadata prediction, loss `L_recon + 0.5 L_meta`, 75% masking, 128³ input and 16³ patches. For TLI, use identical settings except `--spacing 2 2 6` and a distinct output/cache path. OpenMind MAE3D and CLIP are additional author experiments, not claimed as fully reproduced by this script. Only the GynoMRFound training path is provided here.

## 5. Patient-level clinical tasks, MIL-Report and survival

The new manifest interface replaces private-path scripts. For each task prepare separate train, validation and test CSVs with one row per patient; use exactly the patient IDs in the saved feature file. The scripts reject overlapping patient IDs and missing feature records. For classification, labels must be integer indices in `0..num_classes-1`. Use the original study splits to reproduce reported numbers; these are not supplied here.

```bash
python classification_tasks.py --features features/GynoMRFound.pt \
  --train manifests/train.csv --val manifests/val.csv --test manifests/test.csv \
  --num_classes 2 --lr 1e-5 --output runs/PG_example
python report_generation.py --features features/GynoMRFound.pt \
  --train manifests/report_train.csv --val manifests/report_val.csv --test manifests/report_test.csv \
  --lr 1e-5 --output runs/MIL_Report_example
python survival_tasks.py --features features/GynoMRFound.pt \
  --train manifests/os_train.csv --val manifests/os_val.csv --test manifests/os_test.csv \
  --output runs/OS_example
```

Legacy task-specific learning rates and oversampling ratios from the uploaded code are recorded in `docs/legacy_task_settings.csv`; the new interface does not automatically apply historical oversampling. The `1e-5` classification and report commands are illustrative, **not** a verified PG-specific study hyperparameter. Report input uses `patient_id,structure_class`, with the original ordered 26 categorical digits (leading zeros retained); the 79 output logits are grouped according to the supplied source code. The grouped cross-entropy plus auxiliary absence BCE is preserved from the submitted code; this specific loss should be confirmed in Methods. For survival, see [the complete OS/DFS workflow](docs/SURVIVAL.md). The dedicated `survival/` package replaces the previous reference implementation and supports development-derived baseline hazard, locked thresholds, and held-out evaluation. The paper describes OS; joint OS/DFS is optional and not claimed as the original experiment. R2GenGPT is separate: https://github.com/khtao/R2GenGPT (Qwen3-1.7B, up to 50 epochs in the manuscript).

Classification and MIL-Report runs save `config.json`, `best.pt`, and `test_predictions.pt`; survival saves its own documented per-split outputs. Selection is by validation AUROC or C-index, never test labels. AUROC is undefined when the required classes are absent; undefined report groups are omitted from the macro average and retained as NaN in outputs. Legacy bag padding/caps of 20 (classification) and 30 (MIL-Report) are retained as configurable defaults; the survival cap of 20 is inherited from the author-supplied script. `--max_feat 1` or `3` can support a controlled sequence-count evaluation, but cap 20 is not literally “all sequences” for longer bags. Sequence identities, selection order and exact original balancing/sampling policies require author confirmation. Legacy task scripts have been retained as non-supported `.txt` references in `legacy/` for comparison, not runnable reproduction claims.

## 6. Segmentation

Provide separate training and validation `image,label` CSVs with disjoint patients and co-registered integer-label NIfTI masks. The code checks duplicate image paths across partitions and label ranges, but patient-level partitioning and mask correspondence must be ensured by the data curator.

```bash
python finetune_segmentation.py --model GynoMRFound --data_path /data/UMD \
  --train_manifest manifests/umd_train.csv --val_manifest manifests/umd_val.csv \
  --num_classes 5 --lr 5e-4 --batch_size 2 --epochs 400
```

`--num_classes` counts **background plus foreground**. UMD: 5 channels for labels 0–4; the manuscript also specifies four foreground categories for UT-EndoMRI, so use 5 only after constructing the agreed labelmap. Do not combine its multiple rater masks or infer the rater-selection policy automatically. For a binary lesion segmentation use 2 channels. Mask interpolation is nearest-neighbor. The validation checkpoint uses foreground Dice, excluding classes with no evaluable observations; this convention must be compared to the original evaluation script before claiming exact Dice reproduction. Use `--model UNETRScratch`, `UNet` or `UNETR` for corresponding comparators; GynoMRFound and UNETR transfer encoder weights only into a matched decoder. The actual baseline checkpoint format still needs verification. The selected model is saved under `segmentation_results/`; exact independent test masks/splits are outside this archive.

## 7. Methods-aligned defaults

| Stage | Settings |
|---|---|
| Pretraining | NAdam, LR 1e-4, batch 8, 500 epochs, cosine schedule, 0.75 masking, metadata weight 0.5 |
| Clinical classification / MIL-Report | R2T-MIL, mlp_dim 2048, trans_dim 128, trans_dropout 0.1, dropout 0.8, NAdam, task-specific LR, batch 32, 200 epochs, patience 50, cosine schedule |
| Survival | Same R2T-MIL dimensions, dropout 0.5, AdamW LR 1e-6, batch 64, 200 epochs, cosine schedule, negative partial log likelihood |
| Segmentation | UNETR, AdamW LR 5e-4, batch 2, 400 epochs, Dice + CE, validation-selected checkpoint |

Weight decay, seed, and bag caps not specified in Methods are retained from supplied code where available; otherwise they are explicitly documented implementation choices. No exact clinical reproduction is claimed without the corresponding trained heads, preprocessing details, and original splits.

## 8. Figure-level regeneration

`source_data_reproduction/` contains the replacement dependency file and copies of the three provided Source Data scripts. They are separate from model training. See the directory README for running them alongside original workbooks. Figure-level regeneration from stored predictions is not model-level validation.

## 9. Verification and release scope

The repository includes tests, a synthetic NIfTI example generator, and a CI workflow. The current audit environment lacks MONAI/NiBabel and a CUDA GPU; clean-environment installation, public-checkpoint inference, actual five-channel UNETR fine-tuning, CI execution and original patient-level reproduction are not confirmed. The current survival audit passed 15 contract tests (2 imaging tests skipped), and OS and joint OS/DFS synthetic training/evaluation completed. The earlier classification/report workflows and Figure 2(d) were verified in the preceding revision; see the current test record. See `docs/TEST_REPORT.md`. The user must upload the revision to GitHub/Hugging Face and run the workflow in a clean target environment before reporting a successful public release. PG/RC heads, private splits, original trained survival head, 27-to-79 semantic ontology and validated radiology report extraction rules have not been manufactured. No real patient images or original workbook data are included in this code package.
## Legacy label glossary

Task tables shipped with the study use Chinese column names. The English task
keys used in `classification_tasks.py` map to them as follows:

| Task key | Column |
| --- | --- |
| `INV_Cervix_EC` | 侵犯宫颈 |
| `BP_Ki67_Pelvic` | KI67 |
| `INV_Ovary_EC` | 卵巢 |
| `INV_Parametrium_CC` | 宫旁浸润 |
| `DDx_LNM_CC` | 淋巴结转移（0：无；1：有） |
| `BP_P53_Pelvic` | P53 |
| `INV_Myometrium_EC` | 肌层深度：0：无；1：小于1/2；2：大于1/2；3：全层） |
| `INV_Tube_EC` | 输卵管 |
| `BP_ER_Pelvic` | ER |
| `PathC_LVSI_CC` | 脉管癌栓或神经束 |
| `BP_PR_Pelvic` | PR |
| `PathC_pStage_EC` | 病理分期 |
| `PathC_Grade_CC` | 分化程度（0：高分化；1：中分化；2低分化） |

