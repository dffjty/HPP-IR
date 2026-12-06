"""Compute PSNR / SSIM between a result folder and the corresponding GT folder.

Images are paired by file name (stem). Example:
    python evaluate_psnr_ssim.py --gt datasets/SOTS/gt --pred results/SOTS
"""
import argparse
import os

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')


def read(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', required=True, help='folder with ground-truth images')
    parser.add_argument('--pred', required=True, help='folder with restored images')
    parser.add_argument('--y_channel', action='store_true', help='evaluate on the Y channel (YCbCr)')
    args = parser.parse_args()

    pred_files = sorted(f for f in os.listdir(args.pred) if f.lower().endswith(IMG_EXT))
    total_psnr, total_ssim, count, missing = 0., 0., 0, 0

    for f in pred_files:
        gt_path = os.path.join(args.gt, f)
        if not os.path.exists(gt_path):
            gt_path = os.path.join(args.gt, os.path.splitext(f)[0] + '.png')
        gt, pred = read(gt_path), read(os.path.join(args.pred, f))
        if gt is None or pred is None or gt.shape != pred.shape:
            missing += 1
            continue

        if args.y_channel:
            gt = cv2.cvtColor(gt, cv2.COLOR_RGB2YCrCb)[..., 0]
            pred = cv2.cvtColor(pred, cv2.COLOR_RGB2YCrCb)[..., 0]
            p = psnr(gt, pred, data_range=255)
            s = ssim(gt, pred, data_range=255, win_size=7 if min(gt.shape) >= 7 else 5)
        else:
            p = psnr(gt, pred, data_range=255)
            win = min(7, min(gt.shape[:2]) if min(gt.shape[:2]) % 2 else min(gt.shape[:2]) - 1)
            s = ssim(gt, pred, data_range=255, win_size=max(win, 3), channel_axis=-1)

        total_psnr += p
        total_ssim += s
        count += 1
        print(f'{f}: PSNR={p:.4f} SSIM={s:.4f}')

    if count == 0:
        raise RuntimeError('No valid image pairs found, please check --gt / --pred.')
    print('=' * 50)
    print(f'Pairs: {count}  (skipped: {missing})')
    print(f'Average PSNR: {total_psnr / count:.4f}')
    print(f'Average SSIM: {total_ssim / count:.4f}')


if __name__ == '__main__':
    main()
