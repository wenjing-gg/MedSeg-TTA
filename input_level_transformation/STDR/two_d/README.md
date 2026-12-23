# STDR · 2D fundus

This 2D fundus variant fits 30 source centers and selects five near and five far target samples. It calibrates six gamma and mirror views without updating network weights, thresholds foreground probability at 0.7 and retains the largest eight-connected component.

Use a UNet2d state dict or a checkpoint containing `model_state_dict`. Each split needs `image/*.tif`. Evaluation pairs each stem with `mask/<stem>-1.tif` and thresholds grayscale masks above 127. At least 30 source and 10 target images are required. The evaluation grid is 256 × 256 pixels.

Run from the repository root with the runtime extras installed. Set the variables below to your local paths. Use new output directories. The default device is CPU. Append `--device cuda:0` for GPU execution.

```sh
python -m pip install -e '.[runtime]'
python input_level_transformation/STDR/two_d/tta2d.py prepare --data "$MEDSEG_SOURCE_ROOT" --weights "$MEDSEG_MODEL_PATH" --out "$MEDSEG_CHECKPOINT_DIR"
python input_level_transformation/STDR/two_d/tta2d.py adapt --data "$MEDSEG_TARGET_ROOT" --weights "$MEDSEG_MODEL_PATH" --reference "$MEDSEG_CHECKPOINT_DIR/centers.npy" --out "$MEDSEG_OUTPUT_DIR" --evaluate
```

Omit `--evaluate` for unlabeled data. Evaluation reads masks only after predictions are saved. The output includes `cases.csv` and `summary.json` with per-metric counts, means and population standard deviations. HD95 pools bidirectional surface distances in grid units. Undefined values are excluded from that metric only. An empty prediction with nonempty truth contributes zeros for Dice, JI and sensitivity. PPV and HD95 are missing in that case.
