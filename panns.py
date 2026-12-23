"""PANNs MobileNetV2 audio encoder (Kong et al., 2020), AudioSet-pretrained, used frozen.

Network copied from the official PANNs repository (https://github.com/qiuqiangkong/audioset_tagging_cnn,
pytorch/models.py: MobileNetV2, InvertedResidual). The torchlibrosa front-end is replaced by an
equivalent torch.stft + the checkpoint's own mel filterbank (logmel_extractor.melW): 32 kHz,
n_fft 1024, hop 320, periodic hann, centre / reflect padding, power -> 10 * log10(max(1e-10, x)).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SR, N_FFT, HOP, MELS = 32000, 1024, 320, 64


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        hidden_dim = round(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup
        if expand_ratio == 1:
            layers = [nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim, bias=False),
                      nn.AvgPool2d(stride), nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
                      nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup)]
        else:
            layers = [nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False), nn.BatchNorm2d(hidden_dim),
                      nn.ReLU6(inplace=True),
                      nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim, bias=False),
                      nn.AvgPool2d(stride), nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
                      nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup)]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res_connect else self.conv(x)


class PANNsMobileNetV2(nn.Module):
    """waveform [N, samples] at 32 kHz -> 1024-d embedding (fc1 output, the PANNs 'embedding').

    ckpt: path of the official `MobileNetV2_mAP=0.383.pth`, or None to build the network without loading it.
    """

    def __init__(self, ckpt=None):
        super().__init__()
        self.register_buffer('melW', torch.zeros(N_FFT // 2 + 1, MELS))
        self.register_buffer('window', torch.hann_window(N_FFT, periodic=True))
        self.bn0 = nn.BatchNorm2d(64)
        setting = [[1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2],
                   [6, 96, 3, 2], [6, 160, 3, 1], [6, 320, 1, 1]]
        feats = [nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1, bias=False), nn.AvgPool2d(2),
                               nn.BatchNorm2d(32), nn.ReLU6(inplace=True))]
        c_in = 32
        for t, c, n, s in setting:
            for i in range(n):
                feats.append(InvertedResidual(c_in, c, s if i == 0 else 1, t))
                c_in = c
        feats.append(nn.Sequential(nn.Conv2d(c_in, 1280, 1, 1, 0, bias=False), nn.BatchNorm2d(1280),
                                   nn.ReLU6(inplace=True)))
        self.features = nn.Sequential(*feats)
        self.fc1 = nn.Linear(1280, 1024)
        if ckpt:
            sd = torch.load(ckpt, map_location='cpu', weights_only=True)['model']
            own = {k: v for k, v in sd.items() if k in self.state_dict()}
            own['melW'] = sd['logmel_extractor.melW']
            missing, _ = self.load_state_dict(own, strict=False)
            assert missing == ['window'], missing

    def logmel(self, wav):
        spec = torch.stft(wav, N_FFT, HOP, N_FFT, self.window, center=True, pad_mode='reflect',
                          return_complex=True).abs() ** 2                 # [N, F, frames]
        mel = torch.matmul(spec.transpose(1, 2), self.melW)                # [N, frames, 64]
        return 10.0 * torch.log10(torch.clamp(mel, min=1e-10)).unsqueeze(1)

    def forward(self, wav):
        x = self.logmel(wav)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        x = self.features(x)
        x = torch.mean(x, dim=3)
        x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
        return F.relu(self.fc1(x))
