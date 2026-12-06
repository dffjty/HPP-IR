# HPP–IR: Hierarchical Progressive Prompting for All-in-One Weather-Degraded Image Restoration

Official PyTorch implementation of the paper **HPP–IR**, published in *IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)*, vol. 36, no. 11, pp. 17170–17183, 2026.

**Authors:** Jiafeng Li, Tongyu Jia, Meng Zhou, Jing Zhang, Li Zhuo

[![Paper](https://img.shields.io/badge/IEEE%20Xplore-Paper-00629B.svg)](https://ieeexplore.ieee.org/document/11622519)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTCSVT.2026.3716423-4B32C3.svg)](https://doi.org/10.1109/TCSVT.2026.3716423)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

---

## News

- **[2026-12] Code released.** Training, inference and evaluation scripts for the model reported in the paper are now publicly available.

## Highlights

All-in-one image restoration aims to recover clean images from haze, rain, raindrops and snow with **a single set of weights**. HPP–IR is a **two-level collaborative prompting** architecture built on a lightweight U-Net backbone:

1. **Degradation-Feature Prompt Module (DFPM)** — a parallel branch that re-injects the raw degraded image into every deeper encoder stage, so that high-frequency weather cues are not diluted by deep semantics. Inside each DFPM the prior is recalibrated by global context and then refined by a 3×3 convolution:

   $$x_0' = \mathrm{Conv}_{3\times3}\!\Big(x_0 \cdot \sigma\big(\mathrm{Conv}_{1\times1}(\mathrm{GAP}(x_0))\big)\Big)$$

2. **Cross-Layer Prompt Component (CLPC)** — embedded in the encoder–decoder skip connections. It converts the preserved degradation priors into input-conditioned prompts and fuses them with the encoder features, selectively amplifying restoration-relevant responses while suppressing irrelevant noise.

3. **Pearson Correlation Coefficient (PCC) loss** — a parameter-free, correlation-aware constraint that preserves the intrinsic pixel-intensity ordering destroyed by weather effects: $L = L_{rec} + \alpha L_{cor}$, with $\alpha = 1$.

The full model has **14.82 M** parameters and **78.35 GMacs**, and runs in **0.04 s** on a 256×256 image (0.15 s at 512×512) on an RTX 3090. The two prompting components together cost only **0.28 M** parameters (≈1.9 %) and **1.91 GMacs** (≈2.4 %), yet bring a **1.19 dB** average PSNR gain over the backbone.

## Results

Average PSNR / SSIM over the four in-domain benchmarks and the unseen rain–haze coupled set (Table I of the paper). Best results in the paper's Table I are highlighted in red, second best in blue and third best in green; here the proposed model is shown in bold.

| Methods | SOTS (haze) | Rain1400 | Raindrop | Snow100K-L | Average | Coupled (zero-shot) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| MPRNet | 26.64 / 0.9428 | 32.44 / 0.9366 | 29.39 / 0.9000 | 28.53 / 0.9000 | 29.25 / 0.9200 | 16.35 / 0.5725 |
| AirNet | 27.83 / 0.9503 | 24.73 / 0.7890 | 26.17 / 0.8674 | 26.04 / 0.8789 | 26.19 / 0.8714 | 16.07 / 0.5832 |
| TransWeather | 25.40 / 0.9332 | 30.14 / 0.8968 | 28.84 / 0.8420 | 28.84 / 0.9260 | 28.31 / 0.9245 | 15.10 / 0.5666 |
| WGWS-Net | 27.97 / 0.9213 | 32.49 / 0.9324 | 31.35 / 0.9228 | 27.49 / 0.8870 | 29.83 / 0.9159 | 25.15 / 0.8933 |
| PromptIR | 24.43 / 0.8870 | 30.82 / 0.9131 | 30.06 / 0.8578 | 26.88 / 0.8800 | 27.80 / 0.8934 | 13.67 / 0.5720 |
| GridFormer | 26.86 / 0.9070 | 31.90 / 0.9033 | 32.23 / 0.9334 | 29.36 / 0.9083 | 30.09 / 0.9130 | 16.63 / 0.5851 |
| Histoformer | 28.69 / 0.9017 | 32.21 / 0.9194 | 30.38 / 0.8908 | 29.70 / 0.9129 | 30.25 / 0.9062 | 26.53 / 0.8830 |
| MEASNet | 28.39 / 0.9687 | 31.29 / 0.9167 | 29.15 / 0.8818 | 30.37 / 0.9139 | 29.80 / 0.9203 | 15.15 / 0.5920 |
| AdaIR | 29.86 / 0.9747 | 31.38 / 0.9182 | 30.74 / 0.9155 | 29.34 / 0.8669 | 30.33 / 0.9238 | 14.42 / 0.5793 |
| AWRaCLe | 27.22 / 0.9280 | 31.48 / 0.9172 | 29.45 / 0.9075 | 29.16 / 0.8990 | 29.33 / 0.9129 | 13.59 / 0.5814 |
| MPMF-Net | 27.24 / 0.9298 | 29.17 / 0.8852 | 26.04 / 0.8766 | 26.26 / 0.8652 | 27.18 / 0.8892 | 16.90 / 0.5854 |
| BaryIR | 27.80 / 0.9339 | 29.95 / 0.8972 | 26.76 / 0.8685 | 26.51 / 0.8684 | 27.76 / 0.8920 | 16.56 / 0.5926 |
| **HPP–IR (ours)** | **29.32 / 0.9321** | **33.19 / 0.9510** | **31.01 / 0.9465** | **30.15 / 0.9355** | **30.92 / 0.9413** | **28.95 / 0.8988** |

All numbers are measured on the full official test sets of RESIDE-SOTS, Rain1400, Raindrop and Snow100K-L, following the protocol of Sec. IV-A. The validation folders used during training contain only a small subset of each test set, so the PSNR/SSIM printed in the training log are **not** directly comparable with the table above; use `test.py` + `evaluate_psnr_ssim.py` on the complete test sets for the final scores.

## Installation

```bash
git clone https://github.com/dffjty/HPP-IR.git
cd HPP-IR
conda create -n hppir python=3.10 -y
conda activate hppir
pip install -r requirements.txt
```

## Datasets

We follow the standard all-in-one restoration protocol:

| Degradation | Training set | Testing set |
|---|---|---|
| Haze | RESIDE-OTS (72,135) | SOTS (500) |
| Rain streaks | Rain1400 (12,600) | Rain1400 test (1,400) |
| Raindrops | Raindrop (861) | Raindrop test-a (58) |
| Snow | Snow100K (50,000) | Snow100K-L (16,801) |

The rain–haze **coupled** dataset is never used for training; it is only used for zero-shot generalisation.

Arrange the data as follows (low- and high-quality images must share the same file names):

```
datasets/
├── train/
│   ├── input/        # degraded images, all four degradations mixed
│   └── gt/           # corresponding clean images
└── test/
    ├── haze/         {input, target}
    ├── rain/         {input, target}
    ├── raindrop/     {input, target}
    └── snow/         {input, target}
```

The paths can be changed in `options/train_HPP-IR.yml` (`datasets.train.dataroot_*`).

## Training

```bash
python train.py -opt options/train_HPP-IR.yml
```

Logs, checkpoints and training states are written to `experiments/HPP-IR/`; TensorBoard records go to `tb_logger/HPP-IR/`. The default schedule is the one used for the released model: **300K iterations of progressive (coarse-to-fine) training**, i.e. batch size / patch size `[10, 6, 6, 2, 2]` / `[128, 160, 160, 256, 256]` over five stages (`[92K, 84K, 56K, 36K, 32K]` iterations), a first cycle with a fixed learning rate followed by a cosine-annealing cycle down to `1e-6`. On a 24 GB GPU you can switch to the paper's `[4, 2, 2, 1, 1]` batches (see the comments in the option file). Training resumes automatically from the latest state in `experiments/HPP-IR/training_states/`.

> **Loss.** `L1Loss` provides `L_rec` and the PCC term provides `L_cor`; the total loss is `L_rec + 1.0 * L_cor`. The correlation weight can be changed through `train.seq_opt.loss_weight`.

## Inference

```bash
python test.py \
    -i datasets/test/haze/input \
    -o results/haze \
    -w experiments/HPP-IR/models/net_g_300000.pth
```

The input is padded to a multiple of 16 (four encoder stages) and cropped back afterwards, so images of arbitrary resolution are supported.

## Evaluation

```bash
python evaluate_psnr_ssim.py --gt datasets/test/haze/target --pred results/haze
```

`--y_channel` reports the Y-channel PSNR/SSIM used in the paper's tables. A second script, `params_flops.py`, reproduces the parameter count, MACs and runtime reported in Table II:

```bash
python params_flops.py --res 256
```

## Pretrained model

The checkpoint of the released HPP-IR model — DFPM exactly as in Eq. (1) (GAP → 1×1 conv → Sigmoid → 3×3 conv), joint L1 + PCC training, 300K iterations — is attached to the [**v1.0.0 release**](https://github.com/dffjty/HPP-IR/releases/tag/v1.0.0):

```bash
wget https://github.com/dffjty/HPP-IR/releases/download/v1.0.0/HPP-IR_TCSVT2026.pth
python test.py -i datasets/test/haze/input -o results/haze -w HPP-IR_TCSVT2026.pth
```

The file stores the weights under the `params` key (the training-time format); `test.py` also accepts plain state dicts and `params_ema`.

## Repository structure

```
HPP-IR/
├── hpp_ir/
│   ├── data/                       # paired-image dataset, transforms, prefetcher
│   ├── metrics/                    # PSNR / SSIM / NIQE
│   ├── models/
│   │   ├── archs/
│   │   │   ├── hpp_ir_arch.py      # HPP-IR backbone: DFPM + U-Net + CLPC insertion
│   │   │   └── matching_modules.py # CLPC: spatial + channel prompt matching
│   │   ├── losses/                 # L1, MSE, SSIM, perceptual ...
│   │   ├── image_restoration_model.py  # optimisation / validation loop, PCC loss
│   │   └── base_model.py
│   └── utils/
├── options/
│   ├── train_HPP-IR.yml
│   └── test_HPP-IR.yml
├── train.py                        # progressive training with the joint loss
├── test.py                         # inference on a folder of degraded images
├── evaluate_psnr_ssim.py           # PSNR / SSIM evaluation
├── params_flops.py                 # parameter / MACs / runtime report
└── requirements.txt
```

## Paper ↔ code map

| Paper | Implementation |
|---|---|
| DFPM, Eq. (1) | `hpp_ir/models/archs/hpp_ir_arch.py` → `SkipPatchEmbed` (GAP → 1×1 conv → Sigmoid → channel modulation → 3×3 conv) |
| CLPC / skip-connection prompting, Eq. (2)–(4) | `hpp_ir/models/archs/matching_modules.py` → `SpChMatchingModule1/2/3`, applied to the encoder output of levels 1–3 |
| Progressive DFPM insertion (from the 2nd stage on) | `hpp_ir_arch.py` → `skip_patch_embed1/2/3` and `reduce_chan_level_*` |
| PCC loss, Eq. (6)–(7) | `hpp_ir/models/image_restoration_model.py` → `pearson_correlation_loss` / `compute_correlation_loss` |
| Total loss, Eq. (8) | `image_restoration_model.py` → `optimize_parameters` (`l_pix + l_pear`) |
| Progressive training schedule | `train.py` + `datasets.train.mini_batch_sizes / iters / gt_sizes` |

## Citation

If you find this work useful, please cite:

```bibtex
@ARTICLE{11622519,
  author={Li, Jiafeng and Jia, Tongyu and Zhou, Meng and Zhang, Jing and Zhuo, Li},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  title={HPP--IR: Hierarchical Progressive Prompting for All-in-One Weather-Degraded Image Restoration},
  year={2026},
  volume={36},
  number={11},
  pages={17170-17183},
  doi={10.1109/TCSVT.2026.3716423}
}
```

## Acknowledgements

This code is built on [BasicSR](https://github.com/XPixelGroup/BasicSR) and follows the lightweight transformer design of [Restormer](https://github.com/swz30/Restormer) and [Histoformer](https://github.com/sytuo/Histoformer). We thank the authors of these projects for releasing their code.

## Contact

- Jiafeng Li — <lijiafeng@bjut.edu.cn>
- Tongyu Jia — <jiaty@emails.bjut.edu.cn>

Please open a GitHub Issue for questions about the code.
