from medseg_tta.common.privacy import public_options
from utils.init import init_random_and_cudnn, get_logger
from time import time
from metrics import cal_dice,cal_hd95,cal_sensitivity,cal_ppv,IoU,PA
import torch
import numpy as np
from torch.cuda.amp import autocast, GradScaler
from torch.utils import data
import torch.nn as nn
from utils.file_utils import *
from models.unet import UNet
from datasets.dataloaders.RIGA_dataloader import RIGA_labeled_set, RIGA_unlabeled_set
from datasets.utils.convert_csv_to_list import convert_labeled_list, convert_unlabeled_list
from datasets.utils.transform import collate_fn_tr, collate_fn_ts,  target_collate_fn_tr_fda, collate_fn_ts,collate_fn_tr
from utils.lr import adjust_learning_rate
from utils.metrics.dice import get_hard_dice
from torchvision.utils import make_grid
from tqdm import tqdm
import os 
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
from utils.tools import AverageMeter, create_one_hot_from_2d_label, create_one_hot_from_3d_label



           






    

            
        
       


 

class BaseAdapter(object):
    def __init__(
            self,
            args):

        self.args = args
        self.gpus = tuple(args.gpu)
        self.tag = args.tag
        self.log_folder = os.path.join(args.log_folder, args.model + '_' + args.tag)
        self.patch_size = tuple(args.patch_size)
        self.ts_csv = tuple(args.ts_csv)

        self.tensorboard_folder, self.model_folder, self.visualization_folder, self.metrics_folder = check_folders(self.log_folder)
        self.logger = get_logger(self.log_folder)
        print('Run directory configured')
        self.logger.info('{}-TTA'.format(self.args.model))
        setting = public_options(vars(self.args))
        self.logger.info(setting)
        self.device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')

        self.init_from_source_model()
        if args.model == 'TENT' or args.model == 'TTN'  or args.model == 'TIPI' or args.model == 'EATA'  or args.model == 'CoTTA' or args.model == 'SAR'  or args.model == 'DUA' \
        or args.model == 'Source' or args.model == 'OCL-TTT-OnTheFly':
            self.tr_data_shuffle = False
        elif  args.model == 'OCL-TTT' or args.model == 'DAE-TTA':
            self.tr_data_shuffle = True
        else:
            self.tr_data_shuffle = True
            self.init_optimizer_and_scheduler()

        self.init_dataloader()

    def get_lr(self) -> int:
        return self.optimizer.param_groups[0]['lr']

    def init_dataloader(self):
        from utils_brats_all  import get_data_loader
        batch_train = 1
        batch_test = 1
        num_workers = 0
        source_root = self.args.source_root
        target_root = self.args.target_root
        train_path = 'train'
        test_path = 'test'
        mode = 'target_to_target'
        img = 'all'
        self.tr_dataloader,self.ts_dataloader = get_data_loader(source_root=source_root,
                                               target_root=target_root,
                                               train_path=train_path,
                                               test_path=test_path,
                                               batch_train=batch_train,
                                               batch_test=batch_test,
                                               nw = num_workers,
                                               img=img,
                                               mode=mode)

    def init_optimizer_and_scheduler(self):

        params = filter(lambda p: p.requires_grad, self.model.parameters())

        if self.args.optimizer == 'sgd':
            print('******SGD************')
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.args.initial_lr, momentum=0.99, nesterov=True)

        elif self.args.optimizer == 'adam':
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.initial_lr, betas=(0.9, 0.999), weight_decay=0.0)

        else:
            raise NotImplementedError

        if hasattr(self.args, 'lr_scheduler'):
            if self.args.scheduler == 'StepLR':
                self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=int(self.config.patience * 0.8), gamma=0.5)
        else:
            self.scheduler = None

    def init_from_source_model(self):

        self.recorder.logger.info('use: %d gpus', torch.cuda.device_count())
        print('use: %d gpus', torch.cuda.device_count())
        assert isfile(self.args.pretrained_model), 'missing model checkpoint!'
        params = torch.load(self.args.pretrained_model)
        if self.args.arch == 'unet_3d':
            if self.args.only_bn_updated:
                self.model = self.configure_model_2d()
                self.logger.info('normalization statistics updated')
            else:
                self.logger.info('WARNING all var updated')
        else:
            raise NotImplementedError

    def check_resume(self):
        pass

    def set_input(self, sample):
        input, target = sample
        self.input = input.to(self.device)
        self.target = target.to(self.device)

    def forward(self, input):
        pred = self.model(input)
        return pred

    def backward(self, pred, loss_fn):

        loss = loss_fn(pred)
        loss.backward()
        return loss

    def optimize_parameters(self, input, loss_fn):
        self.optimizer.zero_grad()
        pred = self.forward(input)
        loss = self.backward(pred, loss_fn)
        self.optimizer.step()
        return pred, loss

    def set_train_state(self):
        self.model.train()

    def configure_model_2d(self):
        self.model.train()
        self.model.requires_grad_(False)
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm3d):
                m.requires_grad_(True)
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
        return self.model
    
    def do_lung_lobe_seg_one_epoch(self, epoch, loss_fn):
        self.logger.info('Epoch {}:'.format(epoch))
        start_epoch = time()
        self.set_train_state()
        lr = adjust_learning_rate(self.optimizer, epoch, self.args.initial_lr, self.args.num_epochs)
        self.logger.info('  lr: {}'.format(lr))
    
        train_loss_list = list()
        train_dice_list = {'0':[], '1':[], '2':[], '3':[], '4':[], '5':[]}
        for iter, batch in tqdm(enumerate(self.tr_dataloader)):
            data, seg = batch
            data = data.to(self.device)
            assert data.max() <= 1 and data.min() >= 0
            seg = seg.to(self.device)
            self.optimizer.zero_grad()
            output, loss = self.optimize_parameters(data, loss_fn)
            train_loss_list.append(loss.detach().cpu().numpy())

            output_softmax = torch.softmax(output, dim=1)
            one_hot_seg = torch.from_numpy(create_one_hot_from_2d_label(seg.cpu().numpy(), self.args.num_classes))
            for c in range(self.args.num_classes):
                pred = output_softmax[:, c]
                train_dice_list[str(c)].append(get_hard_dice(pred.cpu(), one_hot_seg[:, c]))
            del seg
        mean_tr_loss = np.mean(train_loss_list)
        self.logger.info(' Tr loss: {}'.format(mean_tr_loss))
        
        mean_tr_dice = dict()
        for c in range(self.args.num_classes):
            mean_tr_dice[str(c)] = np.mean(train_dice_list[str(c)])
            self.logger.info('  Tr class-{} dice: {}'.format(c, mean_tr_dice[str(c)]))
            
        time_per_epoch = time() - start_epoch
        self.logger.info('  Durations: {}'.format(time_per_epoch))

    def do_prostate_seg_one_epoch(self, epoch, loss_fn):
        self.logger.info('Epoch {}:'.format(epoch))
        start_epoch = time()
        self.set_train_state()
        lr = adjust_learning_rate(self.optimizer, epoch, self.args.initial_lr, self.args.num_epochs)
        self.logger.info('  lr: {}'.format(lr))
    
        train_loss_list = list()
        train_dice_list = list()
        train_hd95_list = list()
        train_bar  = tqdm(self.tr_dataloader)
        for i, (data, seg, _, C) in enumerate(train_bar):
            data = data.to(self.device)
            seg = seg.to(self.device)
            self.optimizer.zero_grad()
            output, loss = self.optimize_parameters(data, loss_fn)
            train_loss_list.append(loss.detach().cpu().numpy())
            dice1,dice2,dice3=cal_dice(output.cpu(),seg.cpu().squeeze(1))
            dice_avg  = (dice1 + dice2 + dice3) / 3
            train_dice_list.append(dice_avg)
            hd95_ec,hd95_co,hd95_wt=cal_hd95(output.cpu(),seg.cpu().squeeze(1))
            hd95_avg = (hd95_wt + hd95_co + hd95_ec) / 3
            train_hd95_list.append(hd95_avg)
            train_bar.desc = f"Epoch [{epoch + 1}] dice:[{dice_avg}] hd95:[{hd95_avg}] Train"
            del seg
        mean_tr_loss = np.mean(train_loss_list)
        self.logger.info(' Tr loss: {}'.format(mean_tr_loss))
        

        mean_tr_dice = np.mean(train_dice_list)
        self.logger.info('  Tr-dice: {}'.format(mean_tr_dice))
            
        time_per_epoch = time() - start_epoch
        self.logger.info('  Durations: {}'.format(time_per_epoch))
    def val(self, epoch):
        self.logger.info('Val Epoch {}:'.format(epoch))
        start_epoch = time()
        dice_wt_list, dice_co_list, dice_ec_list = [], [], []
        hd95_wt_list, hd95_co_list, hd95_ec_list = [], [], []
        IoU_wt_list, IoU_co_list, IoU_ec_list = [], [], []
        Sen_wt_list, Sen_co_list, Sen_ec_list = [], [], []
        PPV_wt_list, PPV_co_list, PPV_ec_list = [], [], []

        train_bar  = tqdm(self.ts_dataloader)
        with torch.no_grad():
            for i, (data, seg, _, C) in enumerate(train_bar):
                data = data.to(self.device)
                seg = seg.to(self.device).squeeze(1)
                output= self.forward(data)
                dice_ec,dice_co,dice_wt = cal_dice(output, seg)
                hd95_ec, hd95_co, hd95_wt = cal_hd95(output, seg)
                IoU_ec, IoU_co, IoU_wt = IoU(output, seg)
                PPV_ec, PPV_co, PPV_wt = cal_ppv(output, seg)
                sensitivity_ec, sensitivity_co, sensitivity_wt = cal_sensitivity(output, seg)
                dice_avg = (dice_ec + dice_co + dice_wt) / 3
                hd95_avg = (hd95_ec + hd95_co + hd95_wt) / 3
                train_bar.desc = f"Val Epoch [{epoch + 1}] dice:[{dice_avg}] hd95:[{hd95_avg}]"
                del seg
                dice_wt_list.append(dice_wt)
                dice_co_list.append(dice_co)
                dice_ec_list.append(dice_ec)
                hd95_wt_list.append(hd95_wt)    
                hd95_co_list.append(hd95_co)
                hd95_ec_list.append(hd95_ec)
                IoU_wt_list.append(IoU_wt)
                IoU_co_list.append(IoU_co)
                IoU_ec_list.append(IoU_ec)
                Sen_wt_list.append(sensitivity_wt)
                Sen_co_list.append(sensitivity_co)
                Sen_ec_list.append(sensitivity_ec)
                PPV_wt_list.append(PPV_wt)
                PPV_co_list.append(PPV_co)
                PPV_ec_list.append(PPV_ec)
        dice_co_list = tensor2numpy(dice_co_list)
        dice_ec_list = tensor2numpy(dice_ec_list)
        dice_wt_list = tensor2numpy(dice_wt_list)
        hd95_wt_list = tensor2numpy(hd95_wt_list)
        hd95_co_list = tensor2numpy(hd95_co_list)
        hd95_ec_list = tensor2numpy(hd95_ec_list)

        IoU_wt_list = tensor2numpy(IoU_wt_list)
        IoU_co_list = tensor2numpy(IoU_co_list)
        IoU_ec_list = tensor2numpy(IoU_ec_list)

        PPV_wt_list = tensor2numpy(PPV_wt_list)
        PPV_co_list = tensor2numpy(PPV_co_list)
        PPV_ec_list = tensor2numpy(PPV_ec_list)

        Sen_wt_list = tensor2numpy(Sen_wt_list)
        Sen_co_list = tensor2numpy(Sen_co_list)
        Sen_ec_list = tensor2numpy(Sen_ec_list)
        dice_ec_avg = np.mean(dice_ec_list)
        dice_co_avg = np.mean(dice_co_list)
        dice_wt_avg = np.mean(dice_wt_list)
        hd95_ec_avg = np.mean(hd95_ec_list)
        hd95_co_avg = np.mean(hd95_co_list)
        hd95_wt_avg = np.mean(hd95_wt_list)
        PPV_ec_avg = np.mean(PPV_ec_list)
        PPV_co_avg = np.mean(PPV_co_list)
        PPV_wt_avg = np.mean(PPV_wt_list)
        Sen_ec_avg = np.mean(Sen_ec_list)
        Sen_co_avg = np.mean(Sen_co_list)
        Sen_wt_avg = np.mean(Sen_wt_list)
        IoU_ec_avg = np.mean(IoU_ec_list)
        IoU_co_avg = np.mean(IoU_co_list)
        IoU_wt_avg = np.mean(IoU_wt_list)

        dice_ec_std  = np.std(dice_ec_list)
        dice_co_std  = np.std(dice_co_list)
        dice_wt_std  = np.std(dice_wt_list)
        hd95_ec_std = np.std(hd95_ec_list)
        hd95_co_std = np.std(hd95_co_list)
        hd95_wt_std = np.std(hd95_wt_list)
        ppv_ec_std = np.std(PPV_ec_list)
        ppv_co_std = np.std(PPV_co_list)
        ppv_wt_std = np.std(PPV_wt_list)
        Sen_ec_std = np.std(Sen_ec_list)
        Sen_co_std = np.std(Sen_co_list)
        Sen_wt_std = np.std(Sen_wt_list)
        IoU_ec_std = np.std(IoU_ec_list)
        IoU_co_std = np.std(IoU_co_list)
        IoU_wt_std = np.std(IoU_wt_list)
        result_txt = os.path.join(self.metrics_folder, "results.txt")
        with open(result_txt, 'a',encoding="UTF-8") as f:
            f.write(f"\nEpoch: {epoch}\n")
            f.write(f"Dice_ec: {dice_ec_avg:.4f} ± {dice_ec_std:.4f}\n")
            f.write(f"Dice_co: {dice_co_avg:.4f} ± {dice_co_std:.4f}\n")
            f.write(f"Dice_wt: {dice_wt_avg:.4f} ± {dice_wt_std:.4f}\n")
            f.write(f"hd95_ec: {hd95_ec_avg:.4f} ± {hd95_ec_std:.4f}\n")
            f.write(f"hd95_co: {hd95_co_avg:.4f} ± {hd95_co_std:.4f}\n")
            f.write(f"hd95_wt: {hd95_wt_avg:.4f} ± {hd95_wt_std:.4f}\n")
            f.write(f"Sen_ec: {Sen_ec_avg:.4f} ± {Sen_ec_std:.4f}\n")
            f.write(f"Sen_co: {Sen_co_avg:.4f} ± {Sen_co_std:.4f}\n")
            f.write(f"Sen_wt: {Sen_wt_avg:.4f} ± {Sen_wt_std:.4f}\n")
            f.write(f"PPV_ec: {PPV_ec_avg:.4f} ± {ppv_ec_std:.4f}\n")
            f.write(f"PPV_co: {PPV_co_avg:.4f} ± {ppv_co_std:.4f}\n")
            f.write(f"PPV_wt: {PPV_wt_avg:.4f} ± {ppv_wt_std:.4f}\n")
            f.write(f"IOU_ec: {IoU_ec_avg:.4f} ± {IoU_ec_std:.4f}\n")
            f.write(f"IOU_co: {IoU_co_avg:.4f} ± {IoU_co_std:.4f}\n")
            f.write(f"IOU_wt: {IoU_wt_avg:.4f} ± {IoU_wt_std:.4f}\n")



        


        time_per_epoch = time() - start_epoch
        self.logger.info('  Durations: {}'.format(time_per_epoch))


    def do_disc_cup_seg_one_epoch(self, epoch, loss_fn):
        self.logger.info('Epoch {}:'.format(epoch))
        start_epoch = time()
        self.set_train_state()
        lr = adjust_learning_rate(self.optimizer, epoch, self.args.initial_lr, self.args.num_epochs)
        self.logger.info('  lr: {}'.format(lr))

        train_loss_list = list()
        train_disc_dice_list = list()
        train_cup_dice_list = list()
        for iter, batch in enumerate(self.ts_dataloader):
            data = torch.from_numpy(batch['data']).to(self.device).to(dtype=torch.float32)
            seg = torch.from_numpy(batch['seg']).to(self.device).to(dtype=torch.float32)
            output, loss = self.optimize_parameters(data, loss_fn)
            train_loss_list.append(loss.detach().cpu().numpy())
            output_sigmoid = torch.sigmoid(output)
            train_disc_dice_list.append(get_hard_dice(output_sigmoid[:, 0].cpu(), (seg[:, 0] > 0).cpu() * 1.0))
            train_cup_dice_list.append(get_hard_dice(output_sigmoid[:, 1].cpu(), (seg[:, 0] == 2).cpu() * 1.0))
            del seg
        mean_tr_loss = np.mean(train_loss_list)
        mean_tr_disc_dice = np.mean(train_disc_dice_list)
        mean_tr_cup_dice = np.mean(train_cup_dice_list)
        self.logger.info('  Tr loss: {}\n'
                         '  Tr disc dice: {}; Cup dice: {}'.format(mean_tr_loss, mean_tr_disc_dice, mean_tr_cup_dice))

        time_per_epoch = time() - start_epoch
        self.logger.info('  Durations: {}'.format(time_per_epoch))





def tensor2numpy(tensor_list):
    return [x.cpu().numpy() if isinstance(x, torch.Tensor) else x for x in tensor_list]
