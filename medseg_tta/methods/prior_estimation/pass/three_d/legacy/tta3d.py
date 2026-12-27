import os
os.environ["CUDA_VISIBLE_DEVICES"] = '0,1,2,3'
import argparse
from time import time
import torch
import numpy as np
from torch.cuda.amp import autocast, GradScaler
from torch.utils import data
import torch.nn as nn
from utils.file_utils import *
from models import *
import models.moment_tta.losses as moment_tta_losses
from models.moment_tta.bounds import *
from typing import Any, Callable, List, Tuple
from base_tta import BaseAdapter
from utils.losses.seg_loss import  BCEDiceLoss
from utils.tools import *
from unet3d_brats import UNet3d
from utils_unet import parse_config, set_random
TENT_Prostate = ['Weighted_self_entropy_loss',
         {'weights':[1], 'idc':[0], 'act':'sigmoid'}]


RN_w_CR = ['RN_w_CR_loss',
         {'idc':[0, 1], 'act':'sigmoid', 'k':4, 'd':4, 'alpha':0.001, 'tag':'3d'}]

LSIZE_RIGA = ['KL_class_ratio_entropy_loss',
         {'weights':[1, 5], 'idc':[0, 1],
         'class_ratio_prior':[0.0708947674981479, 0.01705511685075431], 'act':'sigmoid'}]

LSIZE_Prostate = ['KL_class_ratio_entropy_loss',
         {'weights':[1], 'idc':[0],
         'class_ratio_prior':[0.034565616183810766], 'act':'sigmoid_onelabel'}]



class Offline_Adapter(BaseAdapter):
    def __init__(self, args):
        super(Offline_Adapter, self).__init__(args)
        print('device:', self.device, 'gpus', self.gpus)
        if args.model == 'Moment-TTA':
            self.LOSS_Dict = LSIZE_Prostate
        elif args.model == 'Tent-TTA':
            self.LOSS_Dict = TENT_Prostate
        elif args.model == 'RN-CR-TTA':
            self.LOSS_Dict = RN_w_CR
        else:
            self.LOSS_Dict = LSIZE_Prostate

        self.criterion = BCEDiceLoss().to(self.device)

    def init_from_source_model(self):
        print('init from source model')
        args = self.args
        print('Pretrained model configured:', bool(args.pretrained_model))
        assert isfile(args.pretrained_model), 'missing model checkpoint!'
        self.pretrained_params = torch.load(args.pretrained_model)
        if self.args.arch == 'unet_2d':  
            self.model = UNet(num_classes=self.args.num_classes)
            self.model.load_state_dict(self.pretrained_params['model_state_dict'])
            self.model = self.model.to(self.device)


        elif args.arch == 'unet_2d_sptta':
            self.model = UNet_SPTTA(pretrained_path=args.pretrained_model, num_classes=self.args.num_classes,  patch_size=self.args.patch_size)
            self.model = self.model.to(self.device)
            self.amp_grad_scaler = GradScaler()
            if self.args.only_bn_updated:
                self.model = self.configure_model_2d()
                self.logger.info('normalization statistics updated')
            else:
                self.logger.info('WARNING all var updated')
        elif  args.arch == 'unet_3d':
                print('load unet3d')
                config = parse_config(args.config)
                self.model = UNet3d(config)
                self.model.load_state_dict(self.pretrained_params)
                self.device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
                self.model.to(self.device)
                print('source_model_loaded')
                

        else:
            raise NotImplementedError

    def configure_model_2d(self):
        self.model.train()
        self.model.requires_grad_(False)
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm3d):
                m.requires_grad_(True)


        for name, param in self.model.named_parameters():
            if name.find('prompt') != -1 or name.find('data') != -1:
                param.requires_grad = True
        return self.model
    
  
    def set_train_state(self):
        self.model.train()
     
        
    def optimize_parameters(self, input, loss_fn):
        self.optimizer.zero_grad()

        pred = self.model(input, training=True) 
        loss = loss_fn(pred)

        loss.backward()
        self.optimizer.step()
        
        return pred, loss


    def evaluate(self):
        start_epoch = 0
        if args.continue_training:
            assert isfile(join(self.model_folder, 'model_final.model')), 'missing model checkpoint!'
            params = torch.load(join(self.model_folder, 'model_final.model'))
            self.model.load_state_dict(params['model_state_dict'])
            self.optimizer.load_state_dict(params['optimizer_state_dict'])
            start_epoch = params['epoch']
        self.logger.info('start epoch: {}'.format(start_epoch))

        loss_name, loss_params = self.LOSS_Dict
        self.logger.info('loss_name:{}'.format(loss_name))
        self.logger.info('Loss params:{}'.format(loss_params))

        loss_class = getattr(moment_tta_losses, loss_name)
        loss_fn = loss_class(**loss_params)

        for k, v in self.model.named_parameters():
            if v.requires_grad:
                print('Trainable', k)

        start = time()
        for epoch in range(start_epoch, self.args.num_epochs):
            self.do_prostate_seg_one_epoch(epoch, loss_fn)
           
            if  (epoch + 1) % 1 == 0:
                saved_model = {
                'epoch': epoch + 1,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict()
                }
                print('Saving model_{}.model...'.format('latest'))
                torch.save(saved_model, join(self.model_folder,f'model_{epoch}.model'))
                self.val(epoch)
         
        saved_model = {
            'epoch': epoch + 1,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }
        print('Saving model_{}.model...'.format('final'))
        torch.save(saved_model, join(self.model_folder, 'model_final.model'))
        if isfile(join(self.model_folder, 'model_latest.model')):
            os.remove(join(self.model_folder, 'model_latest.model'))
        total_time = time() - start
        print("Running %d epochs took a total of %.2f seconds." % (args.num_epochs, total_time))

     
      

            
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default="Tent-TTA", required=False,choices=['Moment-TTA', 'Tent-TTA', 'RN-CR-TTA'],
                        help='Model name.')
    parser.add_argument('--arch', default="unet_3d", required=False,
                        help='Network architecture.')
    parser.add_argument('--num_classes', default=4, required=False,
                        help='Num of classes.')
    parser.add_argument('--gpu', type=int, nargs='+', default=[0], required=False,
                        help='Device id.')
    parser.add_argument('--manualseed', type=int, default=100, required=False,
                        help='random seed.')
    parser.add_argument("--log_folder", "--output_dir", default=os.getenv("MEDSEG_OUTPUT_DIR"),
                        required=not os.getenv("MEDSEG_OUTPUT_DIR"), help="Output folder.")
    parser.add_argument('--only_bn_updated', default=True, required=False,
                        help='which part to be updated.')
    parser.add_argument('--tag', default="Base2_test", required=False,
                        help='Run identifier.')
    parser.add_argument('--patch_size', type=int, nargs='+', default=[128, 128], required=False,
                        help='patch size.')
    parser.add_argument('--batch_size', type=int, default=1, required=False,
                        help='batch size.')
    parser.add_argument('--initial_lr', type=float, default=1e-5, required=False,
                        help='initial learning rate.')
    parser.add_argument('--optimizer', type=str, default='adam', required=False,
                        help='optimizer method.')
    parser.add_argument('-c', '--continue_training', default=False, required=False, action='store_true',
                        help="restore from checkpoint and continue training.")
    parser.add_argument('--num_threads', type=int, default=0, required=False,
                        help="Threads number of dataloader.")
    parser.add_argument("--source_root", default=os.getenv("MEDSEG_SOURCE_ROOT"))
    parser.add_argument("-r", "--root", "--target_root", "--target_dir", dest="target_root",
                        default=os.getenv("MEDSEG_TARGET_ROOT"), required=not os.getenv("MEDSEG_TARGET_ROOT"))
    parser.add_argument("--ts_csv", nargs="+", default=[], help="test csv file.")
    default_config = os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "adami", "common", "legacy", "config", "train3d.cfg"
    ))
    parser.add_argument("--config", default=default_config, help="Path to the 3D network configuration.")
    parser.add_argument('--num_epochs', type=int, default=100, required=False,
                        help='num_epochs.')
    parser.add_argument("--pretrained_model", "--checkpoint", "--model_path",
                        default=os.getenv("MEDSEG_MODEL_PATH"), required=not os.getenv("MEDSEG_MODEL_PATH"),
                        help="Pretrained model path.")
    parser.add_argument('--model_episodic', type=bool, default=False, required=False,
                        help='To make adaptation episodic, and reset the  model for each batch, choose True.')
    parser.add_argument('--alpha', type=float, default=0.01, required=False,
                        help='alpha in BN loss.')
    parser.add_argument('--layers', type=int, default=5, required=False,
                        help='layers to calculate bn loss.')
    parser.add_argument('--gamma', type=float, default=0.01, required=False,
                        help='gamma in feature alignment loss.')
    from scripts.tta_configs import Prostate_RUNMC2BMC_config
    parser.set_defaults(**{k: v for k, v in Prostate_RUNMC2BMC_config.items()
                           if k not in {"root", "pretrained_model", "tr_csv", "ts_csv"}})
    args = parser.parse_args()
    args.root = args.target_root
    args.tag = args.tag +'_sptta'
    adpater = Offline_Adapter(args)
    adpater.evaluate()
