import argparse
import os
import random
import shutil
import sys
import numpy as np
import torch
import torch.nn.functional as F
from utils_brats import get_data_loader
import yaml
_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'utils')
sys.path.append(_path)
from tqdm import tqdm
from utils.utils import get_logger
from loss import get_loss_function
import torch.nn as nn

from networks.net_factory_3d import net_factory_3d

def process_label(label):
    batch, channel, w, h = label.size()
    pred1 = torch.zeros(batch, 3, w, h).cuda()
    id = torch.where(label < 2, label, torch.Tensor([2]).cuda())
    pred1 = pred1.scatter_(1, id.long(), 1)
    return pred1


def Savefeat(cfg, logger):
    torch.manual_seed(cfg.get('seed', 1337))
    torch.cuda.manual_seed(cfg.get('seed', 1337))
    np.random.seed(cfg.get('seed', 1337))
    random.seed(cfg.get('seed', 1337))

    

    train_loader,val_loader = get_data_loader(
        source_root=source_root,
        target_root=target_root,
        train_path='train',
        test_path='test',
        batch_train=1,
        batch_test=1,
        nw = 5,
        img=img,
        mode=mode
    )

    default_gpu = cfg['model']['default_gpu']
    device = torch.device("cuda:{}".format(default_gpu) if torch.cuda.is_available() else 'cpu')

    def create_model():
        model = net_factory_3d(net_type="nnUNet", in_chns=1,
                            class_num=4)
        return model
    model = create_model()
    model.load_state_dict(torch.load(checkpoint)["state_dict"])
    print("load model from {}".format(checkpoint))

    class_features = Class_Features(numbers=2)

    i_iter = 0
    print(len(train_loader))
    full_dataset_objective_vectors = np.zeros([len(train_loader), 1, 512])


    with torch.no_grad():
        for batch_idx, sampled_batch in enumerate(train_loader):
            image_batch, label_batch = (
                sampled_batch["image"],
                sampled_batch["label"],
            )
            label_batch = label_batch.squeeze(1)
            image_batch, labels = (
                image_batch.cuda(),
                label_batch.cuda(),
            )
            model.eval()
            feat_cls, output = model(image_batch)      

            batch, w, h , d= labels.size()
            newlabels = labels.reshape([batch, 1, w, h,d]).float()
            newlabels = F.interpolate(newlabels, size=feat_cls.size()[2:], mode='nearest')
            vectors, ids = class_features.calculate_mean_vector(feat_cls, output, newlabels, model)
            single_image_objective_vectors = np.zeros([1, 512])

            

            for t in range(len(ids)):
                single_image_objective_vectors[ids[t]] = vectors[t].detach().cpu().numpy().squeeze()
            full_dataset_objective_vectors[i_iter, :] = single_image_objective_vectors[:]
            i_iter += 1
            print("i_iter=",i_iter)
    print('full_dataset_objective_vectors=',full_dataset_objective_vectors.shape)
    torch.save(full_dataset_objective_vectors, os.path.join(logdir, 'source_features.pkl'))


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
        tensor1, tensor2,tensor3,tensor4 = torch.split(outputs_softmax, 1, dim=1)
        outputs_argmax=tensor1.float()
        labels_expanded=labels_val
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
    parser.add_argument("--mode", type=str, default="source_to_target")
    parser.add_argument("--img", type=str, default="t2f")
    parser.add_argument(
        "--logdir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
    )
    args = parser.parse_args()
    if args.mode != 'target_to_target' and not args.source_root:
        parser.error('Set --source-root or MEDSEG_SOURCE_ROOT')
    if args.mode != 'source_to_source' and not args.target_root:
        parser.error('Set --target-root or MEDSEG_TARGET_ROOT')
    source_root = args.source_root
    target_root = args.target_root
    mode = args.mode
    img = args.img

    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)

    logdir = args.logdir
    os.makedirs(logdir, exist_ok=True)
    
    
    print('RUNDIR: {}'.format(logdir))
    shutil.copy(args.config, logdir)

    logger = get_logger(logdir)
    logger.info('Let the games begin')
    checkpoint = args.checkpoint

    Savefeat(cfg, logger)
