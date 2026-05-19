import argparse
import os
import random
import shutil
import sys
import numpy as np
import torch
import torch.nn.functional as F
import yaml
_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'utils')
sys.path.append(_path)
from tqdm import tqdm
from utils.utils import get_logger
from utils_brats import get_data_loader
import heapq
import torch.nn as nn


from networks.net_factory_3d import net_factory_3d
from torch.utils.data import DataLoader


def Savefeat(cfg, logger):
    torch.manual_seed(cfg.get('seed', 1337))
    torch.cuda.manual_seed(cfg.get('seed', 1337))
    np.random.seed(cfg.get('seed', 1337))
    random.seed(cfg.get('seed', 1337))

    
    default_gpu = cfg['model']['default_gpu']
    device = torch.device("cuda:{}".format(default_gpu) if torch.cuda.is_available() else 'cpu')

    def create_model():
        model = net_factory_3d(net_type="nnUNet", in_chns=1,
                            class_num=4)
        return model
    model = create_model()
    model.load_state_dict(torch.load(model_path)["state_dict"])
    print("model_path = ",model_path)

    class_features = Class_Features(numbers=2)
    ncentroids = 30
    CAU_full = torch.load(CAU_full_path)
    CAU_full = CAU_full.reshape(ncentroids, 1, 512)
    class_features.centroids = CAU_full

    i_iter = 0
    cac_list = []
    case_list = []
    print(len(train_loader))

    with torch.no_grad():
        for idx, sampled_batch in enumerate(train_loader):
            image_batch, label_batch, case  = (
                sampled_batch["image"],
                sampled_batch["label"], 
                sampled_batch["name"],
            )
            label_batch = label_batch.squeeze(1)
            image_batch, labels = (
                image_batch.cuda(),
                label_batch.cuda(),
            )
            model.eval()
            feat_cls, output = model(image_batch)      
            batch, w, h,d = labels.size()
            newlabels = labels.reshape([batch, 1, w, h,d]).float()
            newlabels = F.interpolate(newlabels, size=feat_cls.size()[2:], mode='nearest')
            vectors, ids = class_features.calculate_mean_vector(feat_cls, output, newlabels, model)
            single_image_objective_vectors = np.zeros([1, 512])
            case_list.append(case)

            for t in range(len(ids)):
                single_image_objective_vectors[ids[t]] = vectors[t].detach().cpu().numpy().squeeze()
            MSE = class_features.calculate_min_mse(single_image_objective_vectors)
            cac_list.append(MSE)

    lenth = len(train_loader)
    per = 0.1
    selected_lenth = int(per * lenth)
    selected_index_list = list(map(cac_list.index, heapq.nlargest(selected_lenth, cac_list)))
    selected_index_list2 = list(map(cac_list.index, heapq.nsmallest(selected_lenth, cac_list)))
    selected_img_list = []
    for index in selected_index_list:
        selected_img_list.append(case_list[index])
    for index in selected_index_list2:
        selected_img_list.append(case_list[index])
    print("len(selected_img_list)=",len(selected_img_list))
    file = open(os.path.join(logdir, 'selection_%.2f.txt' % per), 'w')
    for i in range(len(selected_img_list)):
        img = str(selected_img_list[i])
        img = img.strip("[]'")
        file.write(img + '\n')
    file.close()


class Class_Features:
    def __init__(self, numbers=19):
        self.class_numbers = numbers
        self.tsne_data = 0
        self.pca_data = 0
        self.class_features = [[] for i in range(self.class_numbers)]
        self.num = np.zeros(numbers)
        self.all_vectors = []
        self.pred_ids = []
        self.ids = []
        self.pred_num = np.zeros(numbers + 1)
        return

    def calculate_mean_vector(self, feat_cls, outputs, labels_val, model):
        
        outputs_softmax = F.softmax(outputs, dim=1)
        tensor1, *_ = torch.split(outputs_softmax, 1, dim=1)
        outputs_argmax=tensor1.float()
        outputs_pred = outputs_argmax
        scale_factor = F.adaptive_avg_pool3d(outputs_pred, 1)
        vectors = []
        ids = []
        for n in range(feat_cls.size()[0]):
            for t in range(1):
                if scale_factor[n][t].item() == 0:
                    print('skip')
                    continue
                if (outputs_pred[n][t] > 0).sum() < 10:
                    print('skip2')
                    continue
                s = feat_cls[n] * outputs_pred[n][t]

                s = torch.mean(s, dim=0).unsqueeze(0)
                max_pool = nn.MaxPool3d(kernel_size=16)
                output = max_pool(s)
                s = output.view(output.size(0), -1)/ scale_factor[n][t]

                vectors.append(s)
                ids.append(t)
        return vectors, ids

    def calculate_min_mse(self, single_image_objective_vectors):
        loss = []
        for centroid in self.centroids:
            new_loss = np.mean((single_image_objective_vectors - centroid) ** 2)
            loss.append(new_loss)
        min_loss = min(loss)
        min_index = loss.index(min_loss)
        return min_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="config")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Configuration file to use"
    )
    parser.add_argument("--source-root", type=str, default=os.getenv('MEDSEG_SOURCE_ROOT'))
    parser.add_argument("--target-root", type=str, default=os.getenv('MEDSEG_TARGET_ROOT'))
    parser.add_argument("--mode", type=str, default="target_to_target")
    parser.add_argument("--img", type=str, default="t1c")
    parser.add_argument(
        "--logdir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--anchors-path",
        type=str,
        required=True,
    )

    args = parser.parse_args()
    if args.mode != 'target_to_target' and not args.source_root:
        parser.error('Set --source-root or MEDSEG_SOURCE_ROOT')
    if args.mode != 'source_to_source' and not args.target_root:
        parser.error('Set --target-root or MEDSEG_TARGET_ROOT')

    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)

    logdir = args.logdir
    os.makedirs(logdir, exist_ok=True)

    print('RUNDIR: {}'.format(logdir))

    logger = get_logger(logdir)
    logger.info('Let the games begin')
    source_root = args.source_root
    target_root = args.target_root
    mode = args.mode
    img = args.img
    train_loader,valloader = get_data_loader(
        source_root=source_root,
        target_root=target_root,
        train_path='train',
        test_path='test',
        batch_train=2,
        batch_test=2,
        nw = 2,
        img=img,
        mode=mode
    )
    model_path = args.model_path
    CAU_full_path = args.anchors_path
    Savefeat(cfg, logger)
