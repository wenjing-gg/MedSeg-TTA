# STDR · 3D MRI

This BraTS variant clusters the pooled encoder features of at least 30 source scans into 30 anchors. The five closest and five farthest target scans calibrate four in-plane mirror views by agreement with the median probability consensus across ET, TC and WT. Half of the final weight is reserved for the unmodified view. The segmentation model stays frozen.

Use a four-channel, four-class UNet3d state dict. Each case directory contains the case ID followed by `-{t1c,t1n,t2w,t2f}.nii.gz`. Use GLI for source preparation and SSA for adaptation (at least 10 cases). Only evaluation reads `-seg.nii.gz`. Set the variables below to your local paths. Use new output folders. Allow 128 MiB of temporary space per target scan for view probabilities.

```sh
python -m pip install -e '.[runtime]'
python input_level_transformation/STDR/three_d/tta3d.py prepare --data "$MEDSEG_SOURCE_ROOT" --weights "$MEDSEG_MODEL_PATH" --out "$MEDSEG_CHECKPOINT_DIR"
python input_level_transformation/STDR/three_d/tta3d.py adapt --data "$MEDSEG_TARGET_ROOT" --weights "$MEDSEG_MODEL_PATH" --reference "$MEDSEG_CHECKPOINT_DIR/centers.npy" --out "$MEDSEG_OUTPUT_DIR" --evaluate
```

Append `--device cuda:0` for GPU use. Omit `--evaluate` for unlabeled inference. Outputs include selected case IDs, view weights and predicted labels. Evaluation reports per-case scores and population statistics by region on the 128³ grid. HD95 uses voxel units. Empty predictions with positive truth count as zero for Dice, sensitivity and JI, with undefined PPV and HD95 excluded from their respective means.
