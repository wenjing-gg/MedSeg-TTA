import torch
import numpy as np
import random
import os
from tqdm import tqdm
from torch.autograd import Variable
from torchvision import transforms
import matplotlib.pyplot as plt
unloader = transforms.ToPILImage()

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def tensor_to_PIL(tensor, is_trans=False):
    unloader = transforms.ToPILImage()
    image = tensor.cpu().clone()
    image = image.squeeze(0)
    image = unloader(image)
    return image

def evaluate(pred, gt):
    if isinstance(pred, (list, tuple)):
        pred = pred[-1]
    pred_binary = (pred >= 0.5).float()
    pred_binary_inverse = (pred_binary == 0).float()
    gt_binary = (gt >= 0.5).float()
    gt_binary_inverse = (gt_binary == 0).float()
    TP = pred_binary.mul(gt_binary).sum()
    FP = pred_binary.mul(gt_binary_inverse).sum()
    TN = pred_binary_inverse.mul(gt_binary_inverse).sum()
    FN = pred_binary_inverse.mul(gt_binary).sum()
    if TP.item() == 0:
        TP = torch.Tensor([1]).cuda()
    Recall = TP / (TP + FN)
    Specificity = TN / (TN + FP)
    Precision = TP / (TP + FP)
    Dice = 2 * Precision * Recall / (Precision + Recall)
    ACC_overall = (TP + TN) / (TP + FP + FN + TN)
    IoU_poly = TP / (TP + FP + FN)
    IoU_bg = TN / (TN + FP + FN)
    IoU_mean = (IoU_poly + IoU_bg) / 2.0
    return (Recall, Specificity, Dice, ACC_overall, IoU_poly, IoU_bg, IoU_mean)

class Metrics(object):

    def __init__(self, metrics_list):
        self.metrics = {}
        for metric in metrics_list:
            self.metrics[metric] = 0

    def update(self, **kwargs):
        for k, v in kwargs.items():
            assert k in self.metrics.keys(), 'The k {} is not in metrics'.format(k)
            if isinstance(v, torch.Tensor):
                v = v.item()
            self.metrics[k] += v

    def mean(self, total):
        mean_metrics = {}
        for k, v in self.metrics.items():
            mean_metrics[k] = v / total
        return mean_metrics

def test(model, dataloader, args, adabn_loader=False):
    metrics = Metrics(['recall', 'specificity', 'Dice', 'ACC_overall', 'IoU_poly', 'IoU_bg', 'IoU_mean'])
    if args.is_adabn:
        model.train()
    else:
        model.eval()
    if args.save_result:
        prediction_dir = os.path.join(args.snapshot_dir, 'predictions')
        os.makedirs(prediction_dir, exist_ok=True)
    with torch.no_grad():
        total_batch = len(dataloader.dataset)
        bar = tqdm(enumerate(dataloader), total=total_batch)
        for i, data in bar:
            img, gt = (data[0]['image'], data[0]['label'])
            img = Variable(img).cuda()
            gt = Variable(gt).cuda()
            gt = gt.unsqueeze(1)
            if args.is_contrast:
                _, output = model(img)
            else:
                output = model(img)
            if args.save_result:
                prediction = (output >= 0.5).float()
                prediction = tensor_to_PIL(prediction)
                name = data[1][0].split('/')[-1]
                prediction.save(os.path.join(prediction_dir, name))
            _recall, _specificity, _Dice, _ACC_overall, _IoU_poly, _IoU_bg, _IoU_mean = evaluate(output, gt)
            metrics.update(recall=_recall, specificity=_specificity, Dice=_Dice, ACC_overall=_ACC_overall, IoU_poly=_IoU_poly, IoU_bg=_IoU_bg, IoU_mean=_IoU_mean)
    metrics_result = metrics.mean(total_batch)
    print('Test Result:')
    print('recall: %.5f, specificity: %.5f, Dice: %.5f, ACC_overall: %.5f, IoU_poly: %.5f, IoU_bg: %.5f, IoU_mean: %.5f' % (metrics_result['recall'], metrics_result['specificity'], metrics_result['Dice'], metrics_result['ACC_overall'], metrics_result['IoU_poly'], metrics_result['IoU_bg'], metrics_result['IoU_mean']))
    print()
    return metrics_result['Dice']

def evaluate_refuge(pred, gt):
    if isinstance(pred, (list, tuple)):
        pred = pred[0]
    pred_binary = (pred >= 0.9995).float()
    pred_binary_inverse = (pred_binary == 0).float()
    gt_binary = (gt >= 0.5).float()
    gt_binary_inverse = (gt_binary == 0).float()
    TP = pred_binary.mul(gt_binary).sum()
    FP = pred_binary.mul(gt_binary_inverse).sum()
    TN = pred_binary_inverse.mul(gt_binary_inverse).sum()
    FN = pred_binary_inverse.mul(gt_binary).sum()
    if TP.item() == 0:
        TP = torch.Tensor([1]).cuda()
    Recall = TP / (TP + FN)
    Specificity = TN / (TN + FP)
    Precision = TP / (TP + FP)
    Dice = 2 * Precision * Recall / (Precision + Recall)
    ACC_overall = (TP + TN) / (TP + FP + FN + TN)
    IoU_poly = TP / (TP + FP + FN)
    IoU_bg = TN / (TN + FP + FN)
    IoU_mean = (IoU_poly + IoU_bg) / 2.0
    return (Recall, Specificity, Dice, ACC_overall, IoU_poly, IoU_bg, IoU_mean)
