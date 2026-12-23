# DANN · 3D MRI

SF-DANN stores the source encoder's feature means and standard deviations. Adaptation uses diagonal Gaussian replay, gradient reversal and mirrored-view consistency. This variant changes the training protocol of conventional DANN. It never reads source images during adaptation.

Use a four-input, four-output UNet3d state dict. Provide BraTS-GLI source and BraTS-SSA target case folders with `<case>-{t1c,t1n,t2w,t2f}.nii.gz` and optional `<case>-seg.nii.gz` for evaluation. Images are symmetrically padded to at least 218 per axis, resized to 128³ and normalized over nonzero voxels. Labels use nearest-neighbor interpolation. ET includes 3, TC includes 1 and 3, and WT includes 1, 2 and 3.

Run from the repository root with the runtime extras installed. Set the environment variables below to your local paths. Use new output directories. The default device is CPU. Append `--device cuda:0` for GPU execution.

```sh
python -m pip install -e '.[runtime]'
python feature_level_alignment/DANN/three_d/tta3dMRI.py prepare --data "$MEDSEG_SOURCE_ROOT" --weights "$MEDSEG_MODEL_PATH" --out "$MEDSEG_CHECKPOINT_DIR"
python feature_level_alignment/DANN/three_d/tta3dMRI.py adapt --data "$MEDSEG_TARGET_ROOT" --weights "$MEDSEG_MODEL_PATH" --reference "$MEDSEG_REFERENCE_PATH" --out "$MEDSEG_OUTPUT_DIR" --evaluate
```

Omit `--evaluate` for unlabeled data. Evaluation reads masks only after predictions are saved. The output includes `cases.csv` and `summary.json` with per-metric counts, means and population standard deviations. HD95 pools bidirectional surface distances in grid units. Undefined values are excluded from that metric only. An empty prediction with nonempty truth contributes zeros for Dice, JI and sensitivity. PPV and HD95 are missing in that case.
