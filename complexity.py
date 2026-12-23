"""Parameters and FLOPs of the LightAVSeg re-implementation, per frame (one 224x224 frame + its 1-s audio window).

FLOPs are counted with torch.utils.flop_counter.FlopCounterMode, which counts one multiply-add as
2 FLOPs. Runs on the CPU with random weights (neither number depends on the weights).

  python complexity.py
"""
import argparse
import json

import torch
from torch.utils.flop_counter import FlopCounterMode

from model import LightAVSeg


def n_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def gflops(fn):
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        fn()
    return fc.get_total_flops() / 1e9


def backbone_only(model, x):
    for i in range(5):
        x = model.stage(x, i)
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--res', type=int, default=224)
    args = p.parse_args()
    frame, wav = torch.randn(1, 1, 3, args.res, args.res), torch.randn(1, 1, 32000)
    for name, num_classes in (('S4 / MS3 (1 class)', 1), ('AVSS (71 classes)', 71)):
        m = LightAVSeg(num_classes=num_classes).eval()
        total = gflops(lambda: m(frame, wav))
        visual = gflops(lambda: backbone_only(m, frame[0]))
        audio = gflops(lambda: m.audio(wav[0]))
        p_all, p_vis, p_aud = n_params(m), n_params(m.visual), n_params(m.audio)
        print(json.dumps({
            'model': name,
            'params_M': {'total': round(p_all, 2), 'visual_backbone': round(p_vis, 2), 'audio_encoder': round(p_aud, 2),
                         'interaction_decoder_head': round(p_all - p_vis - p_aud, 2)},
            'gflops': {'total': round(total, 2), 'visual_backbone': round(visual, 2), 'audio_encoder': round(audio, 2),
                       'interaction_decoder_head': round(total - visual - audio, 2)}}))


if __name__ == '__main__':
    main()
