"""Inference script for HPP-IR (all-in-one weather-degraded image restoration).

Example:
    python test.py -i datasets/SOTS/input -o results/SOTS -w experiments/HPP-IR/models/net_g_300000.pth
"""
import argparse
import glob
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from natsort import natsorted
from tqdm import tqdm

from hpp_ir.models.archs.hpp_ir_arch import HPP_IR


def load_img(filepath):
    """Read an image as float32 RGB in [0, 1], shape (H, W, 3)."""
    img = cv2.imread(filepath, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.float32(img) / 255.


def save_img(filepath, img):
    cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def load_checkpoint(net, weights, device):
    ckpt = torch.load(weights, map_location=device)
    if isinstance(ckpt, dict):
        for key in ('params', 'params_ema', 'state_dict', 'model'):
            if key in ckpt:
                ckpt = ckpt[key]
                break
    ckpt = {k.replace('module.', ''): v for k, v in ckpt.items()}
    net.load_state_dict(ckpt, strict=True)


def main():
    parser = argparse.ArgumentParser(description='HPP-IR inference')
    parser.add_argument('-i', '--input', required=True, help='directory of degraded images')
    parser.add_argument('-o', '--output', default='results', help='directory for restored images')
    parser.add_argument('-w', '--weights', required=True, help='path to the checkpoint (.pth)')
    parser.add_argument('--yaml', default='options/test_HPP-IR.yml', help='path to the network config')
    parser.add_argument('--pad_factor', type=int, default=16,
                        help='pad the input so that H and W are multiples of this factor (4 encoder '
                             'stages -> 16 is sufficient; 128 is a safe fallback)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    # ------------------------------------------------------------------ model
    with open(args.yaml, 'r', encoding='utf-8') as f:
        opt = yaml.safe_load(f)
    net_opt = dict(opt['network_g'])
    net_opt.pop('type', None)
    net = HPP_IR(**net_opt)
    net = net.to(args.device)
    load_checkpoint(net, args.weights, args.device)
    net.eval()
    if args.device.startswith('cuda') and torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
    print(f'===> Loaded weights: {args.weights}')

    # ------------------------------------------------------------------ paths
    os.makedirs(args.output, exist_ok=True)
    files = natsorted(glob.glob(os.path.join(args.input, '*.png'))
                      + glob.glob(os.path.join(args.input, '*.jpg'))
                      + glob.glob(os.path.join(args.input, '*.jpeg'))
                      + glob.glob(os.path.join(args.input, '*.bmp')))
    print(f'===> {len(files)} images found in {args.input}')

    # ------------------------------------------------------------------ inference
    with torch.no_grad():
        for file_ in tqdm(files):
            img = torch.from_numpy(load_img(file_)).permute(2, 0, 1).unsqueeze(0).to(args.device)
            _, _, h, w = img.shape
            factor = args.pad_factor
            H, W = ((h + factor - 1) // factor) * factor, ((w + factor - 1) // factor) * factor
            img = F.pad(img, (0, W - w, 0, H - h), 'reflect')

            restored = net(img)[:, :, :h, :w]
            restored = torch.clamp(restored, 0, 1).cpu().squeeze(0).permute(1, 2, 0).numpy()
            restored = np.clip(restored * 255., 0, 255).astype(np.uint8)

            name = os.path.splitext(os.path.basename(file_))[0]
            save_img(os.path.join(args.output, f'{name}.png'), restored)


if __name__ == '__main__':
    main()
