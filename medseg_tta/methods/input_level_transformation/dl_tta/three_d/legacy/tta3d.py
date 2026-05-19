from utils_u import parse_config, set_random
from unet3d import UNet3d
from unet import UNet
from memory import Memory
import torch
import matplotlib
import os
import argparse
from utils_brats_all import get_data_loader

import numpy as np
from loss import CombinedLoss
from utils.loss import DiceLoss, entropy_loss
from tqdm import tqdm
from metrics import cal_hd95,cal_dice,cal_RVE,IoU,PA,cal_sensitivity,cal_ppv
from metrics import cal_hd95
matplotlib.use('Agg')

import torch
import torch.nn as nn

from train.configs import set_configs
from train.model_trainer_segmentation import ModelTrainerSegmentation
from train.api import API

def train(config, train_loader, valid_loader, list_data):
    print("start")
    exp_name = config['train']['exp_name']
    dataset = config['train']['dataset']
    num_classes = 4

    device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'

    upl_model = UNet3d(config)
    
    if config['train'].get('model_path'):
        upl_model.load_state_dict(torch.load(config['train']['model_path'], map_location=device))
        print('load model')
    
    for param in upl_model.parameters():
        param.requires_grad = True
    upl_model.to(device)
    class_weights = torch.tensor([0.05, 2.0, 0.1, 0.5], device=device)
    dice_reduction='macro'
    criterion = CombinedLoss(
        ce_weight=2.0,
        dice_weight=3.0,
        dice_reduction=dice_reduction,
        class_weights=class_weights,
        device=device
    )
    
    optimizer = torch.optim.AdamW(upl_model.parameters(), lr=config['train']['lr'])

    num_epochs = 10
    start_epoch = 0
    valid_epochs = config['train'].get('valid_epoch', 1)
    best_dice = 10000
    output_dir = config['train']['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    validation_results_file = os.path.join(output_dir, "dice.txt")

    model_dir = config['train'].get('checkpoint_dir') or output_dir
    os.makedirs(model_dir, exist_ok=True)


    def train_source(image, label):
        upl_model.imgA = image.to(device)
        upl_model.labA = label.long().squeeze(1).to(device)
        upl_model.enc_opt.zero_grad()
        upl_model.aux_dec1_opt.zero_grad()
        
        blocks, latent_A = upl_model.enc(upl_model.imgA)
        upl_model.aux_seg_1 = upl_model.aux_dec1(latent_A, blocks)
        
        loss = criterion(upl_model.aux_seg_1, upl_model.labA)
        loss.backward()
        optimizer.step()

        upl_model.enc_opt.step()
        upl_model.aux_dec1_opt.step()
        
        return loss.item()

    def evaluate_source(image, label):
        upl_model.eval()
        
        image = image.to(device)
        label = label.long().squeeze(1).to(device)
        
        with torch.no_grad():
            blocks, latent_A = upl_model.enc(image)
            aux_seg_1 = upl_model.aux_dec1(latent_A, blocks)
            
            
            
            dice1, dice2, dice3 = cal_dice(aux_seg_1, label)
            hd95_ec, hd95_co, hd95_wt = cal_hd95(aux_seg_1, label)
            RVE_ec, RVE_co, RVE_wt = cal_RVE(aux_seg_1, label)
            iou_ec, iou_co, iou_wt = IoU(aux_seg_1, label)
            pa_ec, pa_co, pa_wt = PA(aux_seg_1, label, num_classes)
            sensitivity_ec, sensitivity_co, sensitivity_wt = cal_sensitivity(aux_seg_1, label)
            ppv_ec, ppv_co, ppv_wt = cal_ppv(aux_seg_1, label)


        
        return dice1, dice2, dice3,hd95_ec, hd95_co, hd95_wt,RVE_ec, RVE_co, RVE_wt,iou_ec, iou_co, iou_wt,pa_ec, pa_co, pa_wt,sensitivity_ec, sensitivity_co, sensitivity_wt,ppv_ec, ppv_co, ppv_wt

    train_flag = True
    for epoch in range(start_epoch,num_epochs):
        running_loss = 0.0
        train_loss = 0.0
        dice1_train = 0.0
        dice2_train = 0.0
        dice3_train = 0.0
        if train_flag:

            upl_model.train()
            train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} Training")
            dice1_total = 0.0
            dice2_total = 0.0
            dice3_total = 0.0
            batch_count = 0

            for i, (image, label, _, C) in enumerate(train_bar):
                loss = train_source(image, label)
                
                
                batch_count += 1
                
                
                train_bar.desc = f"Epoch [{epoch + 1}/{num_epochs}]] loss:[{loss:.4f}] Training"

        if epoch % 1 == 0:
            if train_flag :
                torch.save(upl_model.state_dict(), os.path.join(model_dir, f"model-{epoch}.pth"))
            

        if (epoch + 2) % 1 == 0:
            upl_model.eval()
            metrics = {
                'dice1': [], 'dice2': [], 'dice3': [],
                'RVE_wt': [], 'RVE_co': [], 'RVE_ec': [],
                'iou_wt': [], 'iou_co': [], 'iou_ec': [],
                'pa_wt': [], 'pa_co': [], 'pa_ec': [],
                'sensitivity_wt': [], 'sensitivity_co': [], 'sensitivity_ec': [],
                'ppv_wt': [], 'ppv_co': [], 'ppv_ec': [],
                'hd95_wt': [], 'hd95_co': [], 'hd95_ec': []
            }
            
            valid_bar = tqdm(valid_loader, desc=f"Epoch {epoch + 1}/{num_epochs} Validation")
            with torch.no_grad():
                for image, label, _, _ in valid_bar:
                    dice1, dice2, dice3, hd95_ec, hd95_co, hd95_wt, RVE_ec, RVE_co, RVE_wt, iou_ec, iou_co, iou_wt, pa_ec, pa_co, pa_wt, sensitivity_ec, sensitivity_co, sensitivity_wt, ppv_ec, ppv_co, ppv_wt = evaluate_source(image, label)
                    
                    metrics['dice1'].append(dice1)
                    metrics['dice2'].append(dice2)
                    metrics['dice3'].append(dice3)
                    metrics['RVE_wt'].append(RVE_wt)
                    metrics['RVE_co'].append(RVE_co)
                    metrics['RVE_ec'].append(RVE_ec)
                    metrics['iou_wt'].append(iou_wt)
                    metrics['iou_co'].append(iou_co)
                    metrics['iou_ec'].append(iou_ec)
                    metrics['pa_wt'].append(pa_wt)
                    metrics['pa_co'].append(pa_co)
                    metrics['pa_ec'].append(pa_ec)
                    metrics['sensitivity_wt'].append(sensitivity_wt)
                    metrics['sensitivity_co'].append(sensitivity_co)
                    metrics['sensitivity_ec'].append(sensitivity_ec)
                    metrics['ppv_wt'].append(ppv_wt)
                    metrics['ppv_co'].append(ppv_co)
                    metrics['ppv_ec'].append(ppv_ec)
                    metrics['hd95_wt'].append(hd95_wt)
                    metrics['hd95_co'].append(hd95_co)
                    metrics['hd95_ec'].append(hd95_ec)
                    
                    hd95mean = (hd95_wt + hd95_co + hd95_ec) / 3
                    dice_mean = (dice1 + dice2 + dice3) / 3
                    valid_bar.desc = f"Epoch [{epoch + 1}/{num_epochs}] dice:[{dice_mean}] hd95:[{hd95mean}] Validation"
            
            results = {}
            for key, values in metrics.items():
                avg = np.mean(values)
                std = np.std(values)
                results[key] = (avg, std)
            
            avg_dice = (results['dice1'][0] + results['dice2'][0] + results['dice3'][0]) / 3
            
            with open(validation_results_file, 'a') as f:
                f.write(f"Epoch: {epoch + 1}/{num_epochs}\n")
                f.write(f"Val Dice: ET {results['dice1'][0]:.4f}±{results['dice1'][1]:.4f} TC {results['dice2'][0]:.4f}±{results['dice2'][1]:.4f} WT {results['dice3'][0]:.4f}±{results['dice3'][1]:.4f}\n")
                f.write(f"Val HD95: ET {results['hd95_ec'][0]:.4f}±{results['hd95_ec'][1]:.4f} TC {results['hd95_co'][0]:.4f}±{results['hd95_co'][1]:.4f} WT {results['hd95_wt'][0]:.4f}±{results['hd95_wt'][1]:.4f}\n\n")
                f.write(f"Val RVE: ET {results['RVE_ec'][0]:.4f}±{results['RVE_ec'][1]:.4f} TC {results['RVE_co'][0]:.4f}±{results['RVE_co'][1]:.4f} WT {results['RVE_wt'][0]:.4f}±{results['RVE_wt'][1]:.4f}\n")
                f.write(f"Val IoU: ET {results['iou_ec'][0]:.4f}±{results['iou_ec'][1]:.4f} TC {results['iou_co'][0]:.4f}±{results['iou_co'][1]:.4f} WT {results['iou_wt'][0]:.4f}±{results['iou_wt'][1]:.4f}\n")
                f.write(f"Val PA: ET {results['pa_ec'][0]:.4f}±{results['pa_ec'][1]:.4f} TC {results['pa_co'][0]:.4f}±{results['pa_co'][1]:.4f} WT {results['pa_wt'][0]:.4f}±{results['pa_wt'][1]:.4f}\n")
                f.write(f"Val Sensitivity: ET {results['sensitivity_ec'][0]:.4f}±{results['sensitivity_ec'][1]:.4f} TC {results['sensitivity_co'][0]:.4f}±{results['sensitivity_co'][1]:.4f} WT {results['sensitivity_wt'][0]:.4f}±{results['sensitivity_wt'][1]:.4f}\n")
                f.write(f"Val PPV: ET {results['ppv_ec'][0]:.4f}±{results['ppv_ec'][1]:.4f} TC {results['ppv_co'][0]:.4f}±{results['ppv_co'][1]:.4f} WT {results['ppv_wt'][0]:.4f}±{results['ppv_wt'][1]:.4f}\n")
                if train_flag ==True:
                    if avg_dice < best_dice:
                        best_dice = avg_dice
                        torch.save(upl_model.state_dict(), os.path.join(model_dir, f"best-model-NEW.pth"))
                train_flag = True
        

    print("Training completed successfully!")

import torch.backends.cudnn as cudnn
import random
import copy

def tensor2numpy(tensor_list):
    return [x.cpu().numpy() if isinstance(x, torch.Tensor) else x for x in tensor_list]
def deterministic(seed):
     cudnn.benchmark = False
     cudnn.deterministic = True
     np.random.seed(seed)
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     random.seed(seed)
def test_time(config,test_data, device, args):
        num_classes =4
        def evaluate_source(image, label):
            model_adapt.eval()
            
            image = image.to(device)
            label = label.long().squeeze(1).to(device)
            
            with torch.no_grad():
                blocks, latent_A = model_adapt.enc(image)
                aux_seg_1 = model_adapt.aux_dec1(latent_A, blocks)
                
                
                
                dice1, dice2, dice3 = cal_dice(aux_seg_1, label)
                hd95_ec, hd95_co, hd95_wt = cal_hd95(aux_seg_1, label)
                RVE_ec, RVE_co, RVE_wt = cal_RVE(aux_seg_1, label)
                iou_ec, iou_co, iou_wt = IoU(aux_seg_1, label)
                pa_ec, pa_co, pa_wt = PA(aux_seg_1, label, num_classes)
                sensitivity_ec, sensitivity_co, sensitivity_wt = cal_sensitivity(aux_seg_1, label)
                ppv_ec, ppv_co, ppv_wt = cal_ppv(aux_seg_1, label)


            
            return dice1, dice2, dice3,hd95_ec, hd95_co, hd95_wt,RVE_ec, RVE_co, RVE_wt,iou_ec, iou_co, iou_wt,pa_ec, pa_co, pa_wt,sensitivity_ec, sensitivity_co, sensitivity_wt,ppv_ec, ppv_co, ppv_wt

        model = UNet3d(config)
        
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        os.makedirs(args.output_dir, exist_ok=True)
        print('load model')
        deterministic(2025)
        metrics = {
            'test_acc': 0,
            'test_loss': 0,
        }
        best_dice = 0.
        dice_buffer = []
        
        model_adapt = copy.deepcopy(model)
        model_adapt.to(device)
        model_adapt.train()
        for m in model_adapt.modules():
            if isinstance(m, nn.BatchNorm3d):
                m.requires_grad_(True)
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None

        params = model_adapt.parameters()
        optimizer = torch.optim.SGD(params, lr=0.0001)
        criterion = DiceLoss().to(device)
        loss_all = 0
        test_acc = 0.
        num_epochs = 100
        train_flag = True
        for epoch in range(num_epochs):
            loss_all = 0
            test_acc = 0.
            
            test_bar = tqdm(test_data, desc=f"Testing")
            for i, (data, target, _, C) in enumerate(test_bar):
                data = data.to(device)
                model_adapt.enc_opt.zero_grad()
                model_adapt.aux_dec1_opt.zero_grad()
                blocks, latent_A = model_adapt.enc(data)
                output = model_adapt.aux_dec1(latent_A, blocks)
                
             
                loss_entropy_before = entropy_loss(output, c=4)        
                all_loss = loss_entropy_before
                weight = 1
                all_loss = weight*all_loss
                optimizer.zero_grad()
                all_loss.backward()
                optimizer.step()
                  
                test_bar.set_description(f"Testing: Loss: {all_loss.item():.4f}")
            if (epoch + 2) % 1 == 0:
                    model_adapt.eval()
                    metrics = {
                        'dice1': [], 'dice2': [], 'dice3': [],
                        'RVE_wt': [], 'RVE_co': [], 'RVE_ec': [],
                        'iou_wt': [], 'iou_co': [], 'iou_ec': [],
                        'pa_wt': [], 'pa_co': [], 'pa_ec': [],
                        'sensitivity_wt': [], 'sensitivity_co': [], 'sensitivity_ec': [],
                        'ppv_wt': [], 'ppv_co': [], 'ppv_ec': [],
                        'hd95_wt': [], 'hd95_co': [], 'hd95_ec': []
                    }
                    
                    valid_bar = tqdm(test_data, desc=f"Epoch {epoch + 1}/{num_epochs} Validation")
                    with torch.no_grad():
                        for image, label, _, _ in valid_bar:
                            dice1, dice2, dice3, hd95_ec, hd95_co, hd95_wt, RVE_ec, RVE_co, RVE_wt, iou_ec, iou_co, iou_wt, pa_ec, pa_co, pa_wt, sensitivity_ec, sensitivity_co, sensitivity_wt, ppv_ec, ppv_co, ppv_wt = evaluate_source(image, label)
                            
                            metrics['dice1'].append(dice1)
                            metrics['dice2'].append(dice2)
                            metrics['dice3'].append(dice3)
                            metrics['RVE_wt'].append(RVE_wt)
                            metrics['RVE_co'].append(RVE_co)
                            metrics['RVE_ec'].append(RVE_ec)
                            metrics['iou_wt'].append(iou_wt)
                            metrics['iou_co'].append(iou_co)
                            metrics['iou_ec'].append(iou_ec)
                            metrics['pa_wt'].append(pa_wt)
                            metrics['pa_co'].append(pa_co)
                            metrics['pa_ec'].append(pa_ec)
                            metrics['sensitivity_wt'].append(sensitivity_wt)
                            metrics['sensitivity_co'].append(sensitivity_co)
                            metrics['sensitivity_ec'].append(sensitivity_ec)
                            metrics['ppv_wt'].append(ppv_wt)
                            metrics['ppv_co'].append(ppv_co)
                            metrics['ppv_ec'].append(ppv_ec)
                            metrics['hd95_wt'].append(hd95_wt)
                            metrics['hd95_co'].append(hd95_co)
                            metrics['hd95_ec'].append(hd95_ec)
                            
                            hd95mean = (hd95_wt + hd95_co + hd95_ec) / 3
                            dice_mean = (dice1 + dice2 + dice3) / 3
                            valid_bar.desc = f"Epoch [{epoch + 1}/{num_epochs}] dice:[{dice_mean}] hd95:[{hd95mean}] Validation"
                    
                    results = {}
                    for key, values in metrics.items():
                        values=tensor2numpy(values)
                        avg = np.mean(values)
                        std = np.std(values)
                        results[key] = (avg, std)
                    
                    avg_dice = (results['dice1'][0] + results['dice2'][0] + results['dice3'][0]) / 3
                    validation_results_file = os.path.join(args.output_dir, 'metrics.txt')
                    with open(validation_results_file, 'a') as f:
                        f.write(f"Epoch: {epoch + 1}/{num_epochs}\n")
                        f.write(f"Val Dice: ET {results['dice1'][0]:.4f}±{results['dice1'][1]:.4f} TC {results['dice2'][0]:.4f}±{results['dice2'][1]:.4f} WT {results['dice3'][0]:.4f}±{results['dice3'][1]:.4f}\n")
                        f.write(f"Val HD95: ET {results['hd95_ec'][0]:.4f}±{results['hd95_ec'][1]:.4f} TC {results['hd95_co'][0]:.4f}±{results['hd95_co'][1]:.4f} WT {results['hd95_wt'][0]:.4f}±{results['hd95_wt'][1]:.4f}\n\n")
                        f.write(f"Val RVE: ET {results['RVE_ec'][0]:.4f}±{results['RVE_ec'][1]:.4f} TC {results['RVE_co'][0]:.4f}±{results['RVE_co'][1]:.4f} WT {results['RVE_wt'][0]:.4f}±{results['RVE_wt'][1]:.4f}\n")
                        f.write(f"Val IoU: ET {results['iou_ec'][0]:.4f}±{results['iou_ec'][1]:.4f} TC {results['iou_co'][0]:.4f}±{results['iou_co'][1]:.4f} WT {results['iou_wt'][0]:.4f}±{results['iou_wt'][1]:.4f}\n")
                        f.write(f"Val PA: ET {results['pa_ec'][0]:.4f}±{results['pa_ec'][1]:.4f} TC {results['pa_co'][0]:.4f}±{results['pa_co'][1]:.4f} WT {results['pa_wt'][0]:.4f}±{results['pa_wt'][1]:.4f}\n")
                        f.write(f"Val Sensitivity: ET {results['sensitivity_ec'][0]:.4f}±{results['sensitivity_ec'][1]:.4f} TC {results['sensitivity_co'][0]:.4f}±{results['sensitivity_co'][1]:.4f} WT {results['sensitivity_wt'][0]:.4f}±{results['sensitivity_wt'][1]:.4f}\n")
                        f.write(f"Val PPV: ET {results['ppv_ec'][0]:.4f}±{results['ppv_ec'][1]:.4f} TC {results['ppv_co'][0]:.4f}±{results['ppv_co'][1]:.4f} WT {results['ppv_wt'][0]:.4f}±{results['ppv_wt'][1]:.4f}\n")
                    if epoch % 5==0:
                        if avg_dice < best_dice:
                            best_dice = avg_dice
                            os.makedirs(args.checkpoint_dir, exist_ok=True)
                            torch.save(model_adapt.state_dict(), os.path.join(args.checkpoint_dir, "best-model-NEW.pth"))
                    train_flag = True
        loss = loss_all / len(test_data)
        acc = 1 - loss  
        metrics['test_loss'] = loss
        metrics["test_acc"] = acc
        return metrics

def main():
    parser = argparse.ArgumentParser(description='config file')
    default_config = os.path.normpath(
        os.path.join(os.path.dirname(__file__), '..', '..', 'common', 'legacy', 'config', 'train3d.cfg')
    )
    parser.add_argument('--config', type=str, default=default_config,
                        help='Path to the configuration file')
    parser.add_argument('--target_root', required=True, help='BraTS target data directory')
    parser.add_argument('--model_path', required=True, help='Pretrained model file')
    parser.add_argument('--output_dir', required=True, help='Evaluation output directory')
    parser.add_argument('--checkpoint_dir', help='Checkpoint directory (defaults to --output_dir)')
    args = parser.parse_args()
    args.checkpoint_dir = args.checkpoint_dir or args.output_dir
    config = parse_config(args.config)
    _, test_loader = get_data_loader(
        source_root=None,
        target_root=args.target_root,
        train_path='',
        test_path='',
        batch_train=1,
        batch_test=1,
        nw=0,
        img='all',
        mode='target_to_target',
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_time(config=config, test_data=test_loader, device=device, args=args)
        
if __name__ == '__main__':
    set_random()
    main()
