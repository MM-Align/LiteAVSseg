"""Train LightAVSeg on S4 / MS3 (binary) or AVSS (71 classes); single GPU or torchrun DDP.

Paper recipe (Sec. 4.2): 224x224 input, 60 epochs, AdamW lr 1e-4, batch 8, tau 0.1, lambda 0.5,
L = (Dice + BCE) + lambda * L_msa. AVSS: CE replaces Dice+BCE (the paper only gives the binary
loss), L_msa uses the binary sounding-foreground mask as in Eq. 9. Constant learning rate
("other settings follow AVSegFormer"). Best epoch on val; test reported once.

  python train.py --task binary --subsets v1s --out runs/lightavseg_s4          # S4
  python train.py --task binary --subsets v1m --out runs/lightavseg_ms3         # MS3
  python train.py --task semantic --out runs/lightavseg_avss                    # AVSS (10 frames)

The dataset folder comes from --root or $AVSBENCH_ROOT, the pretrained weights from --weights or
$LIGHTAVSEG_WEIGHTS (see README.md).
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

from data import AVSClips
from metrics import avss_accumulate, avss_summary, f_measure, mask_iou
from model import LightAVSeg, msa_loss

NUM_CLASSES = 71


def losses(logits, align, batch, num_classes, lam):
    valid = batch['valid'].flatten().cuda()
    target = batch['masks'].flatten(0, 1).cuda()
    lv, tv = logits[valid].float(), target[valid]
    if num_classes == 1:
        l, t = lv[:, 0], tv.float()
        p = l.sigmoid()
        dice = 1 - (2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
        seg = F.binary_cross_entropy_with_logits(l, t) + dice.mean()
    else:
        seg = F.cross_entropy(lv, tv)
    msa = msa_loss(align, (target > 0).float(), valid)
    return seg, msa, seg + lam * msa


@torch.no_grad()
def evaluate(model, loader, num_classes):
    """(mIoU, F) of `model` on `loader`: per-video average (binary) or class average (AVSS)."""
    model.eval()
    if num_classes == 1:
        sums = torch.zeros(3, device='cuda')
    else:
        acc = [torch.zeros(num_classes, device='cuda') for _ in range(3)]
    for batch in loader:
        logits, _ = model(batch['frames'].cuda(non_blocking=True), batch['audio'].cuda(non_blocking=True))
        T = batch['frames'].shape[1]
        if num_classes == 1:
            for b in range(batch['frames'].shape[0]):
                v = batch['valid'][b].cuda()
                pred, gt = logits[b * T:(b + 1) * T, 0][v], batch['masks'][b].cuda()[v]
                sums += torch.tensor([mask_iou(pred, gt), f_measure(pred, gt), 1.0], device='cuda')
        else:
            for a, x in zip(acc, avss_accumulate(logits, batch['masks'].flatten(0, 1).cuda())):
                a += x
    if num_classes == 1:
        if dist.is_initialized():
            dist.all_reduce(sums)
        res = ((sums[0] / sums[2]).item(), (sums[1] / sums[2]).item())
    else:
        if dist.is_initialized():
            for a in acc:
                dist.all_reduce(a)
        res = avss_summary(*acc)
    model.train()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default=os.environ.get('AVSBENCH_ROOT', 'data/AVSBench'), help='AVSBench folder')
    p.add_argument('--weights', default=os.environ.get('LIGHTAVSEG_WEIGHTS', 'pretrained'),
                   help='folder with the SeaFormer-L and PANNs MobileNetV2 weights')
    p.add_argument('--task', default='binary', choices=['binary', 'semantic'])
    p.add_argument('--subsets', nargs='+', default=None, help='default v1s (binary) / v1s v1m v2 (semantic)')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--bs', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--tau', type=float, default=0.1)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--max_iters', type=int, default=0, help='stop every epoch after this many iterations (debugging)')
    p.add_argument('--init', default='', help='start from a checkpoint (e.g. S4 best.pth for MS3)')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    semantic = args.task == 'semantic'
    args.subsets = args.subsets or (['v1s', 'v1m', 'v2'] if semantic else ['v1s'])
    T = 10 if semantic else 5
    num_classes = NUM_CLASSES if semantic else 1

    ddp_on = 'WORLD_SIZE' in os.environ
    if ddp_on:
        dist.init_process_group('nccl')
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp_on else (0, 1)
    main_proc = rank == 0
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if main_proc:
        os.makedirs(args.out, exist_ok=True)
        json.dump({**vars(args), 'world_size': world}, open(os.path.join(args.out, 'args.json'), 'w'), indent=2)
        log = open(os.path.join(args.out, 'log.jsonl'), 'a')

    train_ds = AVSClips(args.root, args.subsets, 'train', args.task, T)
    sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True) if ddp_on else None
    train_loader = DataLoader(train_ds, batch_size=args.bs, sampler=sampler, shuffle=sampler is None, drop_last=True,
                              num_workers=args.workers, pin_memory=True, persistent_workers=True)

    def eval_loader(split):
        ds = AVSClips(args.root, args.subsets, split, args.task, T)
        return DataLoader(Subset(ds, range(rank, len(ds), world)), batch_size=4, num_workers=args.workers,
                          pin_memory=True)

    val_loader = eval_loader('val')
    model = LightAVSeg(num_classes=num_classes, tau=args.tau, weights=args.weights).cuda()
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location='cpu'))
    net = DDP(model, device_ids=[torch.cuda.current_device()]) if ddp_on else model
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr)
    if main_proc:
        n_all = sum(q.numel() for q in model.parameters())
        n_tr = sum(q.numel() for q in model.parameters() if q.requires_grad)
        print(f'world {world} train {len(train_ds)} iters/epoch {len(train_loader)} params {n_all / 1e6:.1f}M '
              f'(trainable {n_tr / 1e6:.1f}M)', flush=True)

    best, step, t0 = -1.0, 0, time.time()
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for it, batch in enumerate(train_loader):
            logits, align = net(batch['frames'].cuda(non_blocking=True), batch['audio'].cuda(non_blocking=True))
            seg, msa, loss = losses(logits, align, batch, num_classes, args.lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if main_proc and step % 50 == 0:
                print(f'ep {epoch} it {it}/{len(train_loader)} seg {seg.item():.4f} msa {msa.item():.4f} '
                      f'{time.time() - t0:.0f}s', flush=True)
            if args.max_iters and it + 1 >= args.max_iters:
                break
        miou, fs = evaluate(model, val_loader, num_classes)
        rec = {'epoch': epoch, 'step': step, 'val_miou': miou, 'val_f': fs, 'time': round(time.time() - t0)}
        if main_proc:
            torch.save(model.state_dict(), os.path.join(args.out, 'last.pth'))
            if miou > best:
                best = miou
                torch.save(model.state_dict(), os.path.join(args.out, 'best.pth'))
                rec['best'] = True
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + '\n')
            log.flush()

    if ddp_on:
        dist.barrier()
    model.load_state_dict(torch.load(os.path.join(args.out, 'best.pth'), map_location='cuda'))
    miou, fs = evaluate(model, eval_loader('test'), num_classes)
    if main_proc:
        rec = {'test_miou': miou, 'test_f': fs, 'best_val_miou': best}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + '\n')
    if ddp_on:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
