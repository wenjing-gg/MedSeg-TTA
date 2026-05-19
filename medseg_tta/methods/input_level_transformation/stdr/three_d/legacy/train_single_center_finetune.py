import argparse
import logging
import os
import re
import random
import shutil
import sys
import time
from torch.optim.lr_scheduler import CosineAnnealingLR,CosineAnnealingWarmRestarts
from dataloaders.utils_brats import get_data_loader
import numpy as np
import torch
from loss import CombinedLoss
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import make_grid, save_image
from tqdm import tqdm


from dataloaders import utils
from networks.net_factory_3d import net_factory_3d
from utils import losses, metrics, ramps, util
from val_2D import test_single_volume, test_single_volume_fast

parser = argparse.ArgumentParser()
parser.add_argument("--root_path", type=str,
                    default=None, help="Optional data root")
parser.add_argument("--exp", type=str, default="SCH", help="experiment_data name")
parser.add_argument("--model", type=str, default="unet", help="model_name")
parser.add_argument("--model1", type=str, default="SMU_unet", help="Source_model_name")
parser.add_argument("--max_iterations", type=int,
                    default=16000, help="maximum epoch number to train")
parser.add_argument("--batch_size", type=int, default=2,
                    help="batch_size per gpu")
parser.add_argument("--deterministic", type=int, default=1,
                    help="whether use deterministic training")
parser.add_argument("--base_lr", type=float, default=0.01,
                    help="segmentation network learning rate")
parser.add_argument("--patch_size", type=list,
                    default=[128, 128], help="patch size of network input")
parser.add_argument("--seed", type=int, default=2023, help="random seed")
parser.add_argument("--num_classes", type=int, default=4,
                    help="output channel of network")
parser.add_argument("--load", default=False,
                    action="store_true", help="restore previous checkpoint")
parser.add_argument(
    "--conf_thresh",
    type=float,
    default=0.8,
    help="confidence threshold for using pseudo-labels",
)
parser.add_argument("--source-root", type=str, default=os.getenv('MEDSEG_SOURCE_ROOT'))
parser.add_argument("--target-root", type=str, default=os.getenv('MEDSEG_TARGET_ROOT'))
parser.add_argument("--mode", type=str, default="source_to_target")
parser.add_argument("--img", type=str, default="t2f")
parser.add_argument(
    "--checkpoint",
    type=str,
    required=True,
)
parser.add_argument(
    "--snapshot-root",
    type=str,
    required=True,
)
args = parser.parse_args()
if args.mode != 'target_to_target' and not args.source_root:
    parser.error('Set --source-root or MEDSEG_SOURCE_ROOT')
if args.mode != 'source_to_source' and not args.target_root:
    parser.error('Set --target-root or MEDSEG_TARGET_ROOT')


def kaiming_normal_init_weight(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            torch.nn.init.kaiming_normal_(m.weight)
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
    return model


def xavier_normal_init_weight(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            torch.nn.init.xavier_normal_(m.weight)
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
    return model


def get_current_consistency_weight(epoch):
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def update_ema_variables(model, ema_model, alpha, global_step):
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)


def train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.max_iterations

    def create_model(ema=False):
        model = net_factory_3d(net_type=args.model, in_chns=1,
                            class_num=num_classes)
        if ema:
            for param in model.parameters():
                param.detach_()
        return model

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader,valloader = get_data_loader(
        source_root=source_root,
        target_root=target_root,
        train_path='train',
        test_path='test',
        batch_train=args.batch_size,
        batch_test=args.batch_size,
        nw = 2,
        img=img,
        mode=mode
        )

    model = create_model()
    ema_model = create_model(ema=True)
    model.load_state_dict(torch.load(model_path)["state_dict"])

    iter_num = 0
    start_epoch = 0

    optimizer = optim.SGD(model.parameters(), lr=base_lr,
                          momentum=0.9, weight_decay=0.0001)

    scheduler = CosineAnnealingLR(optimizer, T_max=5, eta_min=0)




    model.train()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights = torch.tensor([0.01, 1.0, 1.0, 1.0], device=device)
    criterion = CombinedLoss(class_weights=class_weights, device=device)

    logging.info("{} iterations per epoch".format(len(trainloader)))

    max_epoch = 200

    iter_num = int(iter_num)

    iterator = tqdm(range(start_epoch, max_epoch), ncols=60)

    best_dice = 0
    train_flag = True
    for epoch_num in range(start_epoch,max_epoch):
        if train_flag :
            train_bar = tqdm(trainloader, desc=f"Epoch {epoch_num + 1}/{max_epoch} Training")
            for i_batch, sampled_batch in enumerate(train_bar):
                image_batch, label_batch = (
                    sampled_batch["image"],
                    sampled_batch["label"],
                )
                label_batch = label_batch.squeeze(1)
                image_batch, label_batch = (
                    image_batch.cuda(),
                    label_batch.cuda(),
                )

                outputs = model(image_batch)

                loss = criterion(outputs, label_batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                iter_num = iter_num + 1
                scheduler.step()


            if epoch_num % 3 == 0:
                model.eval()
                metric_list = 0.0
                with torch.no_grad():
                    for i_batch, sampled_batch in enumerate(valloader):
                        metric_i = test_single_volume_fast(
                            sampled_batch["image"],
                            sampled_batch["label"].squeeze(1),
                            model,
                            classes=num_classes,
                            patch_size=args.patch_size
                        )
                        metric_list += np.array(metric_i)
                    metric_list = metric_list / len(valloader)

                performance = np.mean(metric_list)
                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(
                        snapshot_path,
                        "model_iter_{}_dice_{}.pth".format(
                            iter_num, round(best_performance, 4)),
                    )
                    save_best = os.path.join(
                        snapshot_path, "{}_best_model.pth".format(args.model))
                    util.save_checkpoint(
                        epoch_num, model, optimizer, loss, save_best)

                logging.info(
                    "iteration %d : model_mean_dice: %f" % (
                        iter_num, performance)
                )
            model.train()

            if epoch_num % 5 == 0:
                save_mode_path = os.path.join(
                    snapshot_path, "model_epoch" + str(epoch_num) + ".pth")
                util.save_checkpoint(
                    epoch_num, model, optimizer, loss, save_mode_path)
                logging.info("save model to {}".format(save_mode_path))




if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    source_root = args.source_root
    target_root = args.target_root
    mode = args.mode
    img = args.img

    model_path = args.checkpoint
    snapshot_path = os.path.join(args.snapshot_root, "{}_{}".format(args.model, img))
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)

    logging.basicConfig(
        filename=os.path.join(snapshot_path, "log.txt"),
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    train(args, snapshot_path)
