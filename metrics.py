"""AVSBench metrics, with the definitions of the official AVSBench code (https://github.com/OpenNLPLab/AVSBench).

S4 / MS3: `mask_iou` and `Eval_Fmeasure` of avs_s4/utils/utility.py, evaluated per video
(the release tests with batch size 1) and averaged over videos.
AVSS: `_batch_miou_fscore` of avss/utils/compute_color_metrics.py, class-averaged.
"""
import torch


def mask_iou(pred, target, eps=1e-7):
    """pred: logits [N, H, W]; target: {0,1} [N, H, W]. Empty-GT frames score the background IoU."""
    N = pred.size(0)
    num_pixels = pred.size(-1) * pred.size(-2)
    no_obj_flag = target.sum(2).sum(1) == 0
    pred = (torch.sigmoid(pred) > 0.5).int()
    inter = (pred * target).sum(2).sum(1)
    union = torch.max(pred, target).sum(2).sum(1)
    inter_no_obj = ((1 - target) * (1 - pred)).sum(2).sum(1)
    inter[no_obj_flag] = inter_no_obj[no_obj_flag]
    union[no_obj_flag] = num_pixels
    return (torch.sum(inter / (union + eps)) / N).item()


def f_measure(pred, gt, pr_num=255, beta2=0.3):
    """Max over 255 thresholds of the F_beta averaged over frames with non-empty GT (0 if none)."""
    pred = torch.sigmoid(pred)
    keep = gt.flatten(1).float().mean(1) != 0
    if not keep.any():
        return 0.0
    pred, gt = pred[keep].flatten(1), gt[keep].flatten(1).float()
    th = torch.linspace(0, 1 - 1e-10, pr_num, device=pred.device)
    score = torch.zeros(pr_num, device=pred.device)
    for i in range(pred.size(0)):
        y = (pred[i][None] >= th[:, None]).float()        # [pr_num, HW]
        tp = (y * gt[i][None]).sum(1)
        prec, recall = tp / (y.sum(1) + 1e-20), tp / (gt[i].sum() + 1e-20)
        f = (1 + beta2) * prec * recall / (beta2 * prec + recall)
        score += torch.nan_to_num(f, nan=0.0)
    return (score / pred.size(0)).max().item()


def avss_accumulate(logits, target, beta2=0.3):
    """Per-class sums of IoU / F over frames. logits [BF, C, H, W], target [BF, H, W] class ids
    (0 = background). Returns (ious, fscores, cls_count)."""
    nclass = logits.shape[1]
    predict = torch.argmax(logits, 1).float() + 1
    target = target.float() + 1
    predict = predict * (target > 0).float()
    intersection = predict * (predict == target).float()
    ious = torch.zeros(nclass, device=logits.device)
    fscores = torch.zeros(nclass, device=logits.device)
    cls_count = torch.zeros(nclass, device=logits.device)
    for i in range(target.shape[0]):
        area_inter = torch.histc(intersection[i], bins=nclass, min=1, max=nclass)
        area_pred = torch.histc(predict[i], bins=nclass, min=1, max=nclass)
        area_lab = torch.histc(target[i], bins=nclass, min=1, max=nclass)
        area_union = area_pred + area_lab - area_inter
        ious += area_inter / (2.220446049250313e-16 + area_union)
        cls_count[area_union > 0] += 1
        precision, recall = area_inter / area_pred, area_inter / area_lab
        fscore = (1 + beta2) * precision * recall / (beta2 * precision + recall)
        fscores += torch.nan_to_num(fscore, nan=0.0)
    return ious, fscores, cls_count


def avss_summary(ious, fscores, cls_count):
    """mIoU and F averaged over all classes incl. background (classes never present count 0)."""
    miou = torch.nan_to_num(ious / cls_count, nan=0.0).mean().item()
    f = torch.nan_to_num(fscores / cls_count, nan=0.0).mean().item()
    return miou, f
