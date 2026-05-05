import torch
import argparse
import torch.nn as nn
import numpy as np
from torch.autograd import Variable
from utils.metric import Metrics, setup_seed, test
from utils.metric import evaluate
from utils.loss import BceDiceLoss, BCELoss, DiceLoss
from dataset.polyp_dataset import Polyp
from models.deeplab import Deeplab
import os
import time
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
BATCH_SIZE = 8
NUM_WORKERS = 4
POWER = 0.9
INPUT_SIZE = (256, 256)
NUM_CLASSES = 1
GPU = '7'
TRANSFER = True
TARGET_MODE = 'gt'
SAVE_RESULT = True
RANDOM_MIRROR = False
IS_ADABN = True
IS_INVERSE = False
IS_CONTRAST = False

def parse_bool(value):
    if value.lower() in ('true', '1'):
        return True
    if value.lower() in ('false', '0'):
        return False
    raise argparse.ArgumentTypeError('Expected true or false.')

def get_arguments():
    parser = argparse.ArgumentParser(description='DeepLab-ResNet Network')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE, help='Number of images sent to the network in one step.')
    parser.add_argument('--num-workers', type=int, default=NUM_WORKERS, help='number of workers for multithread dataloading.')
    parser.add_argument('--data-dir', type=str, default=os.getenv('MEDSEG_SOURCE_ROOT'), help='Path to the directory containing the source dataset.')
    parser.add_argument('--source-test', type=str, default=None, help='Path to the file listing the images in the source dataset.')
    parser.add_argument('--input-size', type=str, default=INPUT_SIZE, help='Comma-separated string with height and width of source images.')
    parser.add_argument('--is_adabn', type=parse_bool, default=IS_ADABN, help='Whether to apply test mean and var rather than running.')
    parser.add_argument('--is_inverse', type=bool, default=IS_INVERSE, help='Whether to use inversed images.')
    parser.add_argument('--data-dir-target', type=str, default=os.getenv('MEDSEG_TARGET_ROOT'), required=not os.getenv('MEDSEG_TARGET_ROOT'), help='Path to the directory containing the target dataset.')
    parser.add_argument('--target-train', type=str, default=None, help='Path to the file listing the images in the target dataset.')
    parser.add_argument('--target-test', type=str, required=True, help='Path to the file listing the images in the target dataset.')
    parser.add_argument('--num-classes', type=int, default=NUM_CLASSES, help='Number of classes to predict (including background).')
    parser.add_argument('--random-mirror', type=bool, default=RANDOM_MIRROR, help='Whether to randomly mirror the inputs during the training.')
    parser.add_argument('--random-scale', action='store_true', help='Whether to randomly scale the inputs during the training.')
    parser.add_argument('--snapshot-dir', type=str, default=os.getenv('MEDSEG_CHECKPOINT_DIR'), help='Where to save snapshots of the model.')
    parser.add_argument('--restore-from', type=str, default=os.getenv('MEDSEG_MODEL_PATH'), required=not os.getenv('MEDSEG_MODEL_PATH'), help='Pretrained model weights.')
    parser.add_argument('--save-result', type=parse_bool, default=SAVE_RESULT, help='Whether to save the predictions.')
    parser.add_argument('--gpu', type=str, default=GPU, help='choose gpu device.')
    parser.add_argument('--transfer', type=bool, default=TRANSFER, help='choose gpu device.')
    parser.add_argument('--is-contrast', type=bool, default=IS_CONTRAST, help='apply contrast loss.')
    parser.add_argument('--target-mode', type=str, default=TARGET_MODE, help='choose gpu device.')
    parser.add_argument('--adabn-list', help='List of target images for AdaBN.')
    args = parser.parse_args()
    if args.is_adabn and not args.adabn_list:
        parser.error('--adabn-list is required when using AdaBN.')
    if args.save_result and not args.snapshot_dir:
        parser.error('Set --snapshot-dir or MEDSEG_CHECKPOINT_DIR when saving predictions.')
    return args

def main():
    args = get_arguments()
    setup_seed(20)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    test_target = Polyp(root=args.data_dir_target, data_dir=args.target_test, mode='test', is_mirror=args.random_mirror, is_inverse=args.is_inverse)
    adabn_loader = None
    if args.is_adabn:
        adabn_target = Polyp(root=args.data_dir_target, data_dir=args.adabn_list, mode='test', is_mirror=args.random_mirror)
        adabn_loader = torch.utils.data.DataLoader(adabn_target, batch_size=8, shuffle=True, num_workers=args.num_workers)
    test_loader_target = torch.utils.data.DataLoader(test_target, batch_size=1, shuffle=False, num_workers=args.num_workers)
    model = Deeplab(1, pretrained=False).cuda()
    model.load_state_dict(torch.load(args.restore_from))
    dice = test(model, test_loader_target, args, adabn_loader)
if __name__ == '__main__':
    main()
