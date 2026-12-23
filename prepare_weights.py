"""Extract the ImageNet backbone weights of SeaFormer-L from the official classification checkpoint.

The official `SeaFormer_L_cls_79.9.pth.tar` (https://github.com/fudan-zvg/SeaFormer, ImageNet-1K
classification, 79.9 top-1) stores the raw and the EMA weights together with the optimizer state.
This script keeps the EMA weights without the classifier and saves them as a plain state dict:

  python prepare_weights.py --src SeaFormer_L_cls_79.9.pth.tar --dst pretrained/SeaFormer_L_ema_backbone.pth
"""
import argparse
import os

import torch

from seaformer import SeaFormer_L


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True, help='official SeaFormer_L_cls_79.9.pth.tar')
    p.add_argument('--dst', default='pretrained/SeaFormer_L_ema_backbone.pth')
    args = p.parse_args()
    # The official file also holds an argparse.Namespace, so it cannot be read with weights_only=True.
    ckpt = torch.load(args.src, map_location='cpu', weights_only=False)
    sd = {k: v for k, v in ckpt['state_dict_ema'].items() if not k.startswith('linear.')}
    missing, unexpected = SeaFormer_L().load_state_dict(sd, strict=False)
    assert not unexpected and sorted(missing) == ['linear.bias', 'linear.weight'], (missing, unexpected)
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(sd, args.dst)
    print(f'{len(sd)} tensors -> {args.dst}')


if __name__ == '__main__':
    main()
