# LightAVSeg: unofficial re-implementation

A PyTorch re-implementation of **LightAVSeg** (Zhong et al., *LightAVSeg: Lightweight Audio-Visual Segmentation*, ICML 2026, [arXiv:2605.08805](https://arxiv.org/abs/2605.08805)) for AVSBench S4, MS3 and AVSS.

The paper comes without code or weights, so this implementation follows its text (Sec. 3 and Sec. 4.2). Where the paper leaves a detail open, the choice made here is listed under [What is implemented](#what-is-implemented). The training logs behind every number below are in `results/`, next to the checkpoints when these are distributed with the code.

## Results against the paper

Test set, mIoU / F-score (%). Each of our numbers is a single run with seed 123; seed variance was not measured.

| | S4 | MS3 | AVSS | Params | GFLOPs |
|---|---|---|---|---|---|
| LightAVSeg, paper | 75.6 / 86.2 | 50.4 / 62.6 | 30.6 / 36.4 | 20.5M | 2.70 |
| This re-implementation | 76.6 / 86.7 | 53.7 / 63.9 (init. from S4)<br>46.6 / 58.8 (init. from ImageNet) | 26.6 / 31.3 | 20.1M | 4.65 (S4, MS3)<br>4.71 (AVSS) |
| Difference | +1.0 / +0.5 | +3.3 / +1.3<br>−3.8 / −3.8 | −4.0 / −5.1 | −0.4M | +1.95<br>+2.01 |

How to read the differences:

- **S4** is reproduced, 1.0 mIoU above the paper.
- **MS3** depends on the initialisation, which the paper does not state. Starting from the ImageNet backbone gives 46.6; starting from our S4 checkpoint gives 53.7. The paper's 50.4 lies between the two.
- **AVSS** is 4.0 mIoU below the paper. The paper gives the segmentation loss only for the binary tasks and does not describe the mask decoder, so the AVSS setting here (cross-entropy over 71 classes, the decoder below) is our own.
- **Parameters** match (20.1M against 20.5M, frozen audio encoder included).
- **FLOPs** do not match: this model costs about 1.7× the paper's. The backbone accounts for 2.32 G and the audio encoder for 0.08 G, which leaves the paper only about 0.3 G for everything else. Our interaction modules, decoder and head take 2.25 G, almost all of it in the 3×3 convolutions of the decoder and head at stride 4. The interaction modules themselves (HAR, AGVE, CMFD) act on pooled vectors and cost next to nothing. The paper's mask decoder must therefore be much lighter than ours, but it is not described.
- **Latency** is not reproduced. The paper measures 163.4 ms per frame on a Snapdragon 8 Elite CPU with TNN and 15.9 ms on a GPU.

FLOPs are counted per frame (one 224×224 frame and its 1-second audio window) with `torch.utils.flop_counter.FlopCounterMode`, which counts one multiply-add as 2 FLOPs. The paper does not name its counter. Its two audio-encoder variants differ by 1.67 G (VGGish 4.37 G, MobileNetV2 2.70 G), and our counter gives 1.65 G for the same swap, so the two conventions agree.

### Runs

| Run | Task | Initialisation | Selected epoch | Val mIoU / F | Test mIoU / F | Paper |
|---|---|---|---|---|---|---|
| `lightavseg_s4` | S4 | ImageNet | 45 | 75.75 / 85.98 | 76.63 / 86.70 | 75.6 / 86.2 |
| `lightavseg_ms3` | MS3 | ImageNet | 41 | 53.42 / 69.04 | 46.64 / 58.80 | 50.4 / 62.6 |
| `lightavseg_ms3_initS4` | MS3 | `lightavseg_s4` | 5 | 59.46 / 72.34 | 53.69 / 63.87 | 50.4 / 62.6 |
| `lightavseg_avss` | AVSS | ImageNet | 54 | 25.62 / 30.47 | 26.58 / 31.31 | 30.6 / 36.4 |

Epochs are counted from 0. Every run trains for 60 epochs, keeps the epoch with the best validation mIoU and tests that checkpoint once. On one NVIDIA H100, S4 takes about 1 hour, MS3 about 8 minutes and AVSS about 3 hours.

`results/<run>/` holds what `train.py` wrote for each run: `args.json`, `log.jsonl` (validation scores of every epoch and the final test line), `train.log` and `best.pth` (78 MB each; a code-only archive leaves the checkpoints out). Absolute paths in `args.json` were replaced by relative ones; nothing else was edited. `test.py` on these checkpoints returns the logged test numbers to within 0.01.

## What is implemented

| Part | This implementation | Basis |
|---|---|---|
| Visual backbone | SeaFormer-L with the official ImageNet-1K weights (EMA), fine-tuned. Five stages at strides 4 / 8 / 16 / 32 / 64 with 64 / 128 / 192 / 256 / 320 channels. | Paper |
| Audio backbone | PANNs MobileNetV2 pretrained on AudioSet, frozen (batch-norm statistics included). Each frame gets the 1-second window starting at its timestamp, encoded to a 1024-d vector. | The paper uses a frozen AudioSet-pretrained MobileNetV2 on 96×64 log-mel patches at 16 kHz. We keep the front-end the PANNs weights were trained with (32 kHz, 64 mel bins, dB scale), re-implemented with `torch.stft`; it matches the original torchlibrosa front-end to 2e-6. |
| Encoder interaction (HAR + AGVE) | At all five stages: `A_i = Conv(A_{i-1}) ⊙ hσ(Conv(MaxPool(V_i)))`, `Ṽ_i = V_i + A_i`. Stage i+1 takes `Ṽ_i` as input. | Eq. 2–3 |
| Decoder (CMFD) | Top-down over stages 5 to 1: `A* = ReLU(Conv([A'_prev, A'_enc]))`, `Â = A* ⊙ hσ(Conv(MaxPool(Ṽ)))`, `Ṽ_dec = Ṽ + Conv(Â)`. | Eq. 4–6 |
| Decoder visual path | FPN: `Ṽ_dec` is projected to 128 channels by a 1×1 convolution, added to the upsampled coarser level and passed through 3×3 Conv-BN-ReLU. At the top stage, the "previous decoder state" is the encoder's `A_5`. | **Not specified in the paper; our choice** |
| Segmentation head | 3×3 Conv-BN-ReLU and a 1×1 convolution at stride 4, bilinearly upsampled to 224×224. | **Not specified in the paper; our choice** |
| Alignment loss `L_msa` | On the three finest decoder scales: `sigmoid(cos(Ṽ_dec, Â) / τ)`, upsampled, binary cross-entropy against the foreground mask. τ = 0.1, λ = 0.5. | Eq. 7–10 |
| Training | 224×224 input, 60 epochs, AdamW, learning rate 1e-4 (constant), batch size 8. S4 and MS3: Dice + BCE. AVSS: cross-entropy over 71 classes on 10-frame clips, with `L_msa` on the binary foreground mask. | Sec. 4.2. The AVSS loss and the learning-rate schedule are not given ("other settings follow AVSegFormer"). |
| Model selection | Best validation mIoU over the 60 epochs. | Our choice |

## Data and evaluation protocol

All three tasks read the AVSBench-semantic release, which contains the S4 videos as subset `v1s`, the MS3 videos as `v1m`, and the new videos as `v2`.

| Task | Subsets | Train / val / test videos | Frames per clip |
|---|---|---|---|
| S4 | `v1s` | 3452 / 740 / 740 | 5 |
| MS3 | `v1m` | 296 / 64 / 64 | 5 |
| AVSS | `v1s` + `v1m` + `v2` | 8498 / 1304 / 1554 | 10 |

- Frames are resized to 224×224 without keeping the aspect ratio. Masks are resized to 224×224 with nearest-neighbour interpolation, and metrics are computed at that size.
- S4 and MS3 use the semantic masks binarised (class id > 0).
- The loss is computed on annotated frames only. In the S4 training split, only the first frame of each clip is annotated.
- AVSS clips have 10 frames. The 5-frame clips of `v1s` and `v1m` are padded with zero frames, zero audio and all-background masks, as in the official AVSS data loader. Padded frames carry no loss in training and are scored like any other frame in evaluation.
- Metrics follow the official AVSBench code. S4 and MS3: mIoU and F-score (β² = 0.3, maximum over 255 thresholds) per video, averaged over videos. AVSS: mIoU and F-score averaged over the 71 classes, background included.

## Setup

```bash
pip install -r requirements.txt
```

The released runs were trained on one NVIDIA H100. The code was re-checked with Python 3.10, PyTorch 2.7.1 and CUDA 12.8.

### Data

Download AVSBench-semantic from the [official AVSBench page](https://github.com/OpenNLPLab/AVSBench). The code expects this layout:

```
AVSBench/
├── metadata.csv            # columns: vid, uid, s_min, s_sec, a_obj, split, label
├── v1s/<uid>/frames/0.jpg … 4.jpg
│            /labels_semantic/0.png …
│            /audio.wav
├── v1m/<uid>/…
└── v2/<uid>/frames/0.jpg … 9.jpg, labels_semantic/0.png … 9.png, audio.wav
```

Point the scripts at it with `--root`, with the environment variable `AVSBENCH_ROOT`, or by linking it to `data/AVSBench`.

### Pretrained weights

Training needs two files in `pretrained/` (or in the folder given by `--weights` or `LIGHTAVSEG_WEIGHTS`). Evaluation of a trained checkpoint needs neither.

1. **SeaFormer-L.** Download the ImageNet-1K classification checkpoint `SeaFormer_L_cls_79.9.pth.tar` from the [official SeaFormer repository](https://github.com/fudan-zvg/SeaFormer), then extract the backbone weights:
   ```bash
   python prepare_weights.py --src SeaFormer_L_cls_79.9.pth.tar --dst pretrained/SeaFormer_L_ema_backbone.pth
   ```
2. **PANNs MobileNetV2.** Download `MobileNetV2_mAP=0.383.pth` from the [PANNs release on Zenodo](https://zenodo.org/record/3987831) into `pretrained/`.

## Usage

Run the commands from this folder.

Train (single GPU; each run tests its selected checkpoint at the end):

```bash
python train.py --task binary --subsets v1s --out runs/lightavseg_s4                                               # S4
python train.py --task binary --subsets v1m --out runs/lightavseg_ms3                                              # MS3 from ImageNet
python train.py --task binary --subsets v1m --init runs/lightavseg_s4/best.pth --out runs/lightavseg_ms3_initS4    # MS3 from S4
python train.py --task semantic --out runs/lightavseg_avss                                                         # AVSS
```

`run_all.sh` runs the four in this order on one GPU:

```bash
AVSBENCH_ROOT=/path/to/AVSBench GPU=0 ./run_all.sh
```

Evaluate a checkpoint:

```bash
python test.py --task binary --subsets v1s --ckpt results/lightavseg_s4/best.pth           # S4
python test.py --task binary --subsets v1m --ckpt results/lightavseg_ms3_initS4/best.pth   # MS3
python test.py --task semantic --ckpt results/lightavseg_avss/best.pth                     # AVSS
```

Count parameters and FLOPs (CPU, no data or weights needed):

```bash
python complexity.py
```

## Files

| File | Content |
|---|---|
| `model.py` | LightAVSeg: reciprocal audio-visual encoder (HAR, AGVE), cross-modal fusion decoder (CMFD), FPN path, head, `L_msa` |
| `seaformer.py` | SeaFormer backbone, from the official repository with the mmcv dependency removed |
| `panns.py` | PANNs MobileNetV2 with a `torch.stft` log-mel front-end |
| `data.py` | AVSBench clip loader |
| `metrics.py` | S4 / MS3 and AVSS metrics |
| `train.py` | Training, validation after every epoch, final test |
| `test.py` | Evaluation of a checkpoint |
| `complexity.py` | Parameters and FLOPs, split into backbone, audio encoder and the rest |
| `prepare_weights.py` | Extracts the SeaFormer-L backbone weights from the official checkpoint |
| `run_all.sh` | The four training runs of the table |
| `results/` | Logs and checkpoints of the four runs reported above |

## Citation and acknowledgements

If you use this code, please cite the original paper:

```bibtex
@inproceedings{zhong2026lightavseg,
  title     = {{LightAVSeg}: Lightweight Audio-Visual Segmentation},
  author    = {Zhong, Qing and Ding, Guodong and Liu, Lingqiao and Feng, Zaiwen and Wu, Lin Yuanbo and Yao, Angela},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026},
  note      = {arXiv:2605.08805}
}
```

This is not the authors' code, and the numbers in the "This re-implementation" row are ours, not theirs.

The backbone code comes from [SeaFormer](https://github.com/fudan-zvg/SeaFormer), the audio encoder from [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn), and the data and metrics from [AVSBench](https://github.com/OpenNLPLab/AVSBench). Their licences apply to the corresponding files and weights.
