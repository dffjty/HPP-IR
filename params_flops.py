"""Report the parameter count / MACs / runtime of HPP-IR (Table II of the paper).

    python params_flops.py                 # 256x256, MACs + params
    python params_flops.py --res 512
"""
import argparse
import time

import torch
import yaml

from hpp_ir.models.archs.hpp_ir_arch import HPP_IR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--yaml', default='options/test_HPP-IR.yml')
    parser.add_argument('--res', type=int, default=256, help='square input resolution')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    with open(args.yaml, 'r', encoding='utf-8') as f:
        net_opt = dict(yaml.safe_load(f)['network_g'])
    net_opt.pop('type', None)
    net = HPP_IR(**net_opt).to(args.device).eval()

    params = sum(p.numel() for p in net.parameters())
    print(f'Params: {params / 1e6:.2f} M')

    try:
        from ptflops import get_model_complexity_info
        macs, _ = get_model_complexity_info(
            net, (3, args.res, args.res), as_strings=True, print_per_layer_stat=False,
            verbose=False)
        print(f'MACs @ {args.res}x{args.res}: {macs}')
    except ImportError:
        print('ptflops is not installed, skip the MACs report (pip install ptflops).')

    x = torch.randn(1, 3, args.res, args.res).to(args.device)
    with torch.no_grad():
        for _ in range(10):  # warm-up
            net(x)
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            net(x)
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        print(f'Runtime @ {args.res}x{args.res}: {(time.time() - t0) / 50 * 1000:.1f} ms')


if __name__ == '__main__':
    main()
