"""AVSBench clips for LightAVSeg, read from the AVSBench-semantic release layout:

    <root>/metadata.csv                       columns uid, split (train / val / test), label (v1s / v1m / v2), ...
    <root>/<label>/<uid>/frames/<t>.jpg       one frame per second (v1s, v1m: 5 frames; v2: 10 frames)
    <root>/<label>/<uid>/labels_semantic/<t>.png   class-id mask of every annotated frame
    <root>/<label>/<uid>/audio.wav

Frames: squash-resized to 224x224, ImageNet-normalised. Masks: nearest-resized to 224x224, binary
(S4 / MS3: class id > 0) or AVSS class ids; `valid` marks annotated frames (v1s train: frame 0 only).
Audio: mono, resampled to 32 kHz (PANNs), frame t gets the 1-s window starting at t seconds.
Clips shorter than `num_frames` are padded with zero frames, zero audio and all-background masks.
"""
import csv
import os

import numpy as np
import soundfile as sf
import torch
import torchaudio
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

SR = 32000
SIZE = 224


class AVSClips(Dataset):
    def __init__(self, root, subsets, split, task='binary', num_frames=5):
        self.root, self.task, self.T = root, task, num_frames
        with open(os.path.join(root, 'metadata.csv')) as f:
            self.rows = [r for r in csv.DictReader(f) if r['split'] == split and r['label'] in subsets]
        self.tf = transforms.Compose([transforms.ToTensor(),
                                      transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r, T = self.rows[i], self.T
        d = os.path.join(self.root, r['label'], r['uid'])
        n = min(len(os.listdir(os.path.join(d, 'frames'))), T)
        frames = torch.zeros(T, 3, SIZE, SIZE)
        masks = torch.zeros(T, SIZE, SIZE, dtype=torch.long)
        valid = torch.zeros(T, dtype=torch.bool)
        for t in range(n):
            img = Image.open(os.path.join(d, 'frames', f'{t}.jpg')).convert('RGB')
            frames[t] = self.tf(img.resize((SIZE, SIZE), Image.BILINEAR))
            lp = os.path.join(d, 'labels_semantic', f'{t}.png')
            if os.path.exists(lp):
                lab = np.array(Image.open(lp).resize((SIZE, SIZE), Image.NEAREST)).astype(np.int64)
                masks[t] = torch.from_numpy(lab > 0 if self.task == 'binary' else lab).long()
                valid[t] = True
        data, sr = sf.read(os.path.join(d, 'audio.wav'), dtype='float32', always_2d=True)
        wav = torch.from_numpy(data.T.copy()).mean(0)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        wav = torch.nn.functional.pad(wav, (0, max(0, T * SR - wav.shape[0])))
        audio = torch.zeros(T, SR)
        audio[:n] = wav[:n * SR].view(n, SR)
        return {'frames': frames, 'audio': audio, 'masks': masks, 'valid': valid,
                'uid': r['uid'], 'subset': r['label']}
