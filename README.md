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

1. **Degradation-Feature Prompt Module (DFPM)** — a parallel branch that re-injects the raw degraded image into every deeper encoder stage, so that high-frequency weather cues are not diluted by the growing semantic abstraction of the encoder. The prior of each stage is first recalibrated with global context and then refined with local context, which lets a single module cover both globally distributed atmospheric effects and fine-grained particles.

2. **Cross-Layer Prompt Component (CLPC)** — embedded in the encoder–decoder skip connections. It converts the preserved degradation priors into input-conditioned prompts and fuses them with the encoder features, selectively amplifying restoration-relevant responses while suppressing irrelevant noise.

3. **Pearson Correlation Coefficient (PCC) loss** — a parameter-free, correlation-aware constraint that preserves the intrinsic pixel-intensity ordering destroyed by weather effects: $L = L_{rec} + \alpha L_{cor}$, with $\alpha = 1$.

The full model has **14.82 M** parameters and **78.35 GMacs**, and runs in **0.04 s** on a 256×256 image (0.15 s at 512×512) on an RTX 3090. The two prompting components together cost only **0.28 M** parameters (≈1.9 %) and **1.91 GMacs** (≈2.4 %), yet bring a **1.19 dB** average PSNR gain over the backbone.

## Results

Restoration examples on the four benchmarks and on the rain–haze coupled set are shown in Figs. 5–9 of the paper; full-resolution comparisons are linked below:

- Dehazing (SOTS), deraining (Rain1400), raindrop removal, desnowing (Snow100K-L) — *link to be added*
- Rain–haze coupled set — *link to be added*

Overall, HPP-IR reaches **30.92 dB / 0.9413** average PSNR/SSIM over the four benchmarks and **28.95 dB / 0.8988** on the rain–haze coupled set; the complete comparison table is Table I of the paper. All scores are measured on the full official test sets following the protocol of Sec. IV-A — the small subsets used for validation during training are not directly comparable with these numbers.

## Installation

```bash
git clone https://github.com/dffjty/HPP-IR.git
cd HPP-IR
conda create -n hppir python=3.10 -y
conda activate hppir
pip install -r requirements.txt
```

## Datasets

The training set is a mixed subset of the weather-degraded images used in the paper; low- and high-quality images share the same file names. Both a Google Drive and a Baidu Netdisk mirror are provided.

### Download

The whole release is hosted as **one shared folder** on each mirror, keeping the layout below.

- **Google Drive** — https://drive.google.com/drive/folders/1VoSV5tpc9PG0IjlOw-KO_m95ALDqQgc3
- **Baidu Netdisk** — https://pan.baidu.com/s/1tkGTrgYBUzzHT6aX9zgw2Q?pwd=sipl (code: `sipl`)

Contents of the folder:

| Archive | Extract to |
|---|---|
| `train/input.zip` | `datasets/train/input/` |
| `train/gt.zip` | `datasets/train/gt/` |
| `test/haze.zip` | `datasets/test/haze/` |
| `test/rain.zip` | `datasets/test/rain/` |
| `test/raindrop.zip` | `datasets/test/raindrop/` |
| `test/snow.zip` | `datasets/test/snow/` |
| `test/couple.zip` | `datasets/test/coupled/` |

Arrange the data as follows:

```
datasets/
├── train/
│   ├── input/        # degraded images
│   └── gt/           # corresponding clean images
└── test/
    ├── haze/         {input, target}
    ├── rain/         {input, target}
    ├── raindrop/     {input, target}
    ├── snow/         {input, target}
    └── coupled/      {input, target}
```

### Paths

Every path in this repository is relative to the repository root, so the layout above is all you need after a fresh clone. If your data lives elsewhere, edit the dataset roots in `options/train_HPP-IR.yml`:

```yaml
datasets:
  train:
    dataroot_gt: datasets/train/gt/           # <- your path
    dataroot_lq: datasets/train/input/        # <- your path
  val_hazy:
    dataroot_gt: datasets/test/haze/target/   # <- your path
    dataroot_lq: datasets/test/haze/input/    # <- your path
  # val_rain1400 / val_raindrop / val_snow_l follow the same pattern
```

The same applies to `--weights` in the inference command below (point it to the checkpoint you downloaded) and to `--yaml` if you keep your config somewhere else.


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

The checkpoint of the released HPP-IR model (joint L1 + PCC training, 300K iterations) is attached to the [**v1.0.0 release**](https://github.com/dffjty/HPP-IR/releases/tag/v1.0.0):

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
| DFPM, Eq. (1) | `hpp_ir/models/archs/hpp_ir_arch.py` → `SkipPatchEmbed` |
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

For questions about the code, please contact

- Jiafeng Li — <lijiafeng@bjut.edu.cn>
- Tongyu Jia — <jiaty@emails.bjut.edu.cn>

You are also welcome to open a GitHub Issue.
