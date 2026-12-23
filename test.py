"""Evaluate a LightAVSeg checkpoint on AVSBench (the same evaluation as the end of train.py).

  python test.py --task binary --subsets v1s --ckpt results/lightavseg_s4/best.pth              # S4
  python test.py --task binary --subsets v1m --ckpt results/lightavseg_ms3_initS4/best.pth      # MS3
  python test.py --task semantic --ckpt results/lightavseg_avss/best.pth                        # AVSS

Prints one JSON line with mIoU and F-score. The pretrained weights are not needed: a checkpoint
stores every weight of the model.
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from data import AVSClips
from model import LightAVSeg
from train import NUM_CLASSES, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--root', default=os.environ.get('AVSBENCH_ROOT', 'data/AVSBench'), help='AVSBench folder')
    p.add_argument('--task', default='binary', choices=['binary', 'semantic'])
    p.add_argument('--subsets', nargs='+', default=None, help='default v1s (binary) / v1s v1m v2 (semantic)')
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--workers', type=int, default=10)
    args = p.parse_args()
    semantic = args.task == 'semantic'
    args.subsets = args.subsets or (['v1s', 'v1m', 'v2'] if semantic else ['v1s'])
    num_classes = NUM_CLASSES if semantic else 1
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = LightAVSeg(num_classes=num_classes).cuda()
    model.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
    ds = AVSClips(args.root, args.subsets, args.split, args.task, 10 if semantic else 5)
    miou, fs = evaluate(model, DataLoader(ds, batch_size=4, num_workers=args.workers, pin_memory=True), num_classes)
    print(json.dumps({'task': args.task, 'subsets': args.subsets, 'split': args.split, 'videos': len(ds),
                      'miou': miou, 'f': fs}), flush=True)


if __name__ == '__main__':
    main()
