"""LightAVSeg (Zhong et al., ICML 2026), re-implemented from the paper (no official code is available).

Visual stream: SeaFormer-L (ImageNet, fine-tuned), stages V1..V5 at strides 4..64
(64 / 128 / 192 / 256 / 320 channels). Audio stream: frozen PANNs MobileNetV2 (AudioSet), one 1-s
window per frame -> A0 [B*T, 1024, 1, 1].

Reciprocal Audio-Visual Encoder, every stage i (Eq. 2-3):
    A_i = Conv1x1(A_{i-1}) * hsigmoid(Conv1x1(MaxPool(V_i)))       (HAR)
    V~enc_i = V_i + broadcast(A_i)                                  (AGVE)
and stage i+1 is computed from V~enc_i, so the backbone "listens" throughout.
Cross-Modal Fusion Decoder, top-down i = 5..1 (Eq. 4-6):
    A*_i = ReLU(Conv1x1([A'_{i-1}, A'_i]))   A'_{i-1}: previous decoder state, A'_i: encoder A_i
    Â_i = A*_i * hsigmoid(Conv1x1(MaxPool(V~enc_i)))
    V~dec_i = V~enc_i + broadcast(Conv1x1(Â_i))
Multi-scale alignment loss (Eq. 7-9) on the 3 finest decoder stages:
    s_i = sigmoid(cos(V~dec_i per pixel, Â_i) / tau), upsampled, BCE with the foreground mask.

Not specified in the paper (our choices): the decoder's visual path is an FPN (1x1 lateral of
V~dec_i to 128 channels + upsampled coarser level, 3x3 conv-BN-ReLU); for the top stage the
"previous decoder state" is the encoder's A_5; the head is 3x3 conv-BN-ReLU + 1x1 conv at
stride 4, bilinearly upsampled to the input size.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from panns import PANNsMobileNetV2
from seaformer import SeaFormer_L

STAGE_CH = [64, 128, 192, 256, 320]
SEAFORMER_FILE = 'SeaFormer_L_ema_backbone.pth'      # written by prepare_weights.py
PANNS_FILE = 'MobileNetV2_mAP=0.383.pth'             # official PANNs release


def conv1x1(cin, cout):
    return nn.Conv2d(cin, cout, 1)


def hsigmoid(x):
    return F.relu6(x + 3) / 6


def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class LightAVSeg(nn.Module):
    """weights: folder holding the two pretrained files above (needed for training), or None to build the
    network without them (a trained checkpoint stores every weight, the frozen audio encoder included)."""

    def __init__(self, num_classes=1, dec_dim=128, audio_dim=1024, msa_stages=3, tau=0.1, weights=None):
        super().__init__()
        self.num_classes, self.tau, self.msa_stages = num_classes, tau, msa_stages
        C = STAGE_CH
        self.visual = SeaFormer_L()
        if weights:
            self.visual.load_state_dict(torch.load(os.path.join(weights, SEAFORMER_FILE), map_location='cpu',
                                                   weights_only=True), strict=False)
        del self.visual.linear, self.visual.avgpool
        self.audio = PANNsMobileNetV2(ckpt=os.path.join(weights, PANNS_FILE) if weights else None)
        for p in self.audio.parameters():
            p.requires_grad = False

        prev = [audio_dim] + C[:-1]
        self.har_a = nn.ModuleList([conv1x1(prev[i], C[i]) for i in range(5)])
        self.har_v = nn.ModuleList([conv1x1(C[i], C[i]) for i in range(5)])

        nxt = C[1:] + [C[4]]                     # channel of the previous (coarser) decoder state
        self.dec_prev = nn.ModuleList([conv1x1(nxt[i], C[i]) for i in range(5)])
        self.dec_enc = nn.ModuleList([conv1x1(C[i], C[i]) for i in range(5)])
        self.dec_fuse = nn.ModuleList([conv1x1(2 * C[i], C[i]) for i in range(5)])
        self.dec_gate = nn.ModuleList([conv1x1(C[i], C[i]) for i in range(5)])
        self.dec_inject = nn.ModuleList([conv1x1(C[i], C[i]) for i in range(5)])
        self.lateral = nn.ModuleList([conv1x1(C[i], dec_dim) for i in range(5)])
        self.smooth = nn.ModuleList([conv_bn_relu(dec_dim, dec_dim) for _ in range(5)])
        self.head = nn.Sequential(conv_bn_relu(dec_dim, dec_dim), nn.Conv2d(dec_dim, num_classes, 1))

    def train(self, mode=True):
        super().train(mode)
        self.audio.eval()                        # frozen, BN statistics included
        return self

    def stage(self, x, i):
        """SeaFormer stage i (0-4): its MobileNetV2 blocks, then a transformer layer on each of the last
        len(depths) stages (SeaFormer-L: stages 2-4)."""
        x = getattr(self.visual, f'smb{i + 1}')(x)
        j = i - (5 - len(self.visual.depths))
        return getattr(self.visual, f'trans{j + 1}')(x) if j >= 0 else x

    def forward(self, frames, audio):
        """frames [B,T,3,H,W]; audio [B,T,samples@32k] (one 1-s window per frame).
        Returns logits [B*T, K, H, W] and the multi-scale alignment logits list (sim / tau)."""
        B, T = frames.shape[:2]
        x = frames.flatten(0, 1)
        H, W = x.shape[-2:]
        with torch.no_grad():
            a = self.audio(audio.flatten(0, 1).float())[:, :, None, None]   # A0 [BT,1024,1,1]

        enc_v, enc_a = [], []
        for i in range(5):                                                   # Reciprocal AV encoder
            x = self.stage(x, i)
            v1 = F.adaptive_max_pool2d(x, 1)
            a = self.har_a[i](a) * hsigmoid(self.har_v[i](v1))
            x = x + a
            enc_v.append(x)
            enc_a.append(a)

        prev, feat, align = enc_a[4], None, []
        for i in range(4, -1, -1):                                           # Cross-modal fusion decoder
            v = enc_v[i]
            a_star = F.relu(self.dec_fuse[i](torch.cat([self.dec_prev[i](prev), self.dec_enc[i](enc_a[i])], 1)))
            a_hat = a_star * hsigmoid(self.dec_gate[i](F.adaptive_max_pool2d(v, 1)))
            v_dec = v + self.dec_inject[i](a_hat)
            if i < self.msa_stages:
                sim = (F.normalize(v_dec.float(), dim=1) * F.normalize(a_hat.float(), dim=1)).sum(1, keepdim=True)
                align.append(sim / self.tau)
            lat = self.lateral[i](v_dec)
            feat = lat if feat is None else lat + F.interpolate(feat, size=lat.shape[-2:], mode='bilinear', align_corners=False)
            feat = self.smooth[i](feat)
            prev = a_hat
        logits = F.interpolate(self.head(feat), size=(H, W), mode='bilinear', align_corners=False)
        return logits, align


def msa_loss(align, fg, valid):
    """Eq. 9: BCE between upsampled sigmoid(sim/tau) maps and the foreground mask, averaged over scales."""
    loss = 0
    for s in align:
        p = torch.sigmoid(F.interpolate(s, size=fg.shape[-2:], mode='bilinear', align_corners=False))[:, 0]
        loss = loss + F.binary_cross_entropy(p[valid].clamp(1e-6, 1 - 1e-6), fg[valid])
    return loss / len(align)
