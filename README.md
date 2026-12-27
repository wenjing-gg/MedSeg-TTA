# MedSeg-TTA

**A Large-Scale Benchmark for Source-Free Test-Time Adaptation in Medical Image Segmentation**

[Paper](https://arxiv.org/abs/2512.02497) · [Leaderboard](https://wenjing-gg.github.io/MedSeg-TTA/#modalities) · [Paradigm comparisons](https://wenjing-gg.github.io/MedSeg-TTA/#overview) · [Results (JSON)](site/data/leaderboard.json)

MedSeg-TTA compares 20 test-time adaptation methods on seven medical image segmentation tasks. Each task keeps the anatomy and imaging modality fixed and changes the dataset. The benchmark asks when adaptation improves a frozen source model’s predictions and whether better overlap also means more accurate boundaries.

[![MedSeg-TTA benchmark and evaluation protocol](site/assets/framework.png)](fig/framework.pdf)

<details>
<summary>Figures from the paper</summary>

[Adaptation paradigms](fig/paradigm.pdf) · [Dataset construction](fig/dataset.pdf) · [Domain shifts](fig/domain.pdf) · [Benchmark framework](fig/framework.pdf)

Source and target examples: [MRI](site/assets/figures/MRI.png) · [CT](site/assets/figures/CT.png) · [RFP](site/assets/figures/RFP.png) · [US](site/assets/figures/US.png) · [PATH](site/assets/figures/PATH.png) · [DER](site/assets/figures/DER.png) · [CXR](site/assets/figures/CXR.png)

</details>

## Tasks

| Modality | Segmentation task | Source | Target |
| --- | --- | --- | --- |
| MRI | Brain tumor (ET, TC, WT) | BraTS-GLI2024 | BraTS-SSA |
| CT | Liver | LiTS | SLIVER07 |
| US | Thyroid nodule | TN3K | DDTI |
| PATH | Colorectal glands | CRAG | GlaS |
| DER | Skin lesion | ISIC-2017 | PH² |
| RFP | Optic structures | RIGA+ (MES) | RIGA+ (MB), Q1 subset |
| CXR | Lung fields | SZ-CXR | Montgomery |

For CT, use the LiTS source checkpoint and supply SLIVER07 as the target at runtime. Pair each NIfTI volume in `image` with a mask of the same name in `mask`, using 1 for the liver and 0 for background.

## Methods

The four groups follow the paper and the leaderboard. Each method links to its entry points.

| Adaptation paradigm | Methods |
| --- | --- |
| Input-level Transformation | [AIF-SFDA](input_level_transformation/AIF-SFDA/), [STDR](input_level_transformation/STDR/), [RSA](input_level_transformation/RSA/), [SFDA-FSM](input_level_transformation/SFDA-FSM/), [DL-TTA](input_level_transformation/DL-TTA/) |
| Feature-level Alignment | [GraTa](feature_level_alignment/GraTa/), [UDA-MIMA](feature_level_alignment/UDA-MIMA/), [DeTTA](output_level_regularization/DeTTA/), [TestFit](feature_level_alignment/Testfit/), [DANN](feature_level_alignment/DANN/) |
| Output-level Regularization | [SmaRT](output_level_regularization/SmaRT/), [DG-TTA](output_level_regularization/DG-TTA/), [SaTTCA](output_level_regularization/SaTTCA/), [UPL-SFDA](output_level_regularization/UPL-SFDA/), [TENT](output_level_regularization/tent/) |
| Prior Estimation | [ProSFDA](prior_estimation/ProSFDA/), [ExploringTTA](prior_estimation/ExploringTTA/), [PASS](prior_estimation/PASS/), [VPTTA](prior_estimation/VPTTA/), [AdaMI](prior_estimation/AdaMI/) |

## Reading the results

The leaderboard reports mean ± standard deviation over valid cases for each metric. Higher Dice, Jaccard index (JI), sensitivity (Sen) and positive predictive value (PPV) are better; lower 95th-percentile Hausdorff distance (HD95) is better. For MRI, we report Dice, HD95, Sen and PPV separately for enhancing tumor (ET), tumor core (TC) and whole tumor (WT).

If both masks are empty, Dice and JI equal 1; if only one is empty, they equal 0. Sen requires a nonempty reference, PPV a nonempty prediction and HD95 two nonempty masks.

Each paradigm score averages its five methods equally. MRI counts as one task, with equal weight for ET, TC and WT. A relative Dice drop of at least 10% from source to target before adaptation defines a strong shift; smaller drops are mild.

## Getting started

From the repository root, use Python 3.12 for the legacy scripts. Install PyTorch and a matching torchvision build for your hardware, then run:

```bash
python -m pip install -e ".[runtime]"
python -m medseg_tta validate-structure
python -m medseg_tta show-method dg_tta
```

For example, 2D DG-TTA uses a single-channel U-Net and reads paired files from the `image` and `mask` subdirectories of the target dataset. Encode binary masks as 0 and 255: the loader treats values above 127 as foreground.

Set `MEDSEG_TARGET_ROOT` to the target dataset, `MEDSEG_MODEL_PATH` to the source checkpoint and `MEDSEG_CHECKPOINT_DIR` to a writable output directory.

```bash
python -m medseg_tta run-legacy dg_tta two_d/tta2d.py \
  --target_dir "$MEDSEG_TARGET_ROOT" \
  --model_path "$MEDSEG_MODEL_PATH" \
  --checkpoint_dir "$MEDSEG_CHECKPOINT_DIR"
```

Other entry points use their own arguments and may require additional dependencies. For optional pretrained backbones in GraTa, ProSFDA, PASS and VPTTA, set `MEDSEG_BACKBONE_PATH` separately from the segmentation checkpoint. Use `python -m medseg_tta show-method` followed by a method name to find its scripts. Obtain images and annotations from the providers listed in [ASSETS.md](ASSETS.md).

## Citation and license

Please cite [MedSeg-TTA (arXiv:2512.02497)](https://arxiv.org/abs/2512.02497) using the [BibTeX entry on arXiv](https://arxiv.org/bibtex/2512.02497), together with the original papers for the methods and datasets you use.

The benchmark framework is released under the [MIT License](LICENSE). Third-party implementations and datasets retain their [original terms](ASSETS.md).
