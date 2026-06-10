from utils_brats_all import parse_config, set_random
from unet3d import UNet3d

import torch
import matplotlib
import os
import argparse
from utils_brats_all import get_data_loader

import nibabel as nb
import numpy as np
from loss import CombinedLoss
from tqdm import tqdm
from metrics import cal_hd95,cal_dice,cal_RVE,IoU,PA,cal_sensitivity,cal_ppv
from metrics import cal_hd95
matplotlib.use('Agg')
import torch
import torch.nn as nn


def train(config, train_loader, valid_loader, list_data):
    exp_name = config['train']['exp_name']
    dataset = config['train']['dataset']
    device = config['train']['gpu']
    num_classes = 4

    model = UNet3d().to(device)
    if config['train'].get('resume_checkpoint'):
        model.load_state_dict(torch.load(config['train']['resume_checkpoint']))
        print('load model')
    
    for param in model.parameters():
        param.requires_grad = True

    class_weights = torch.tensor([0.005, 8.0, 0.1, 0.5], device=device)
    dice_reduction='macro'
    criterion = CombinedLoss(
        ce_weight=2.0,
        dice_weight=3.0,
        dice_reduction=dice_reduction,
        class_weights=class_weights,
        device=device
    )
    
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['train']['lr'])

    num_epochs = 400
    start_epoch = 0
    valid_epochs = config['train'].get('valid_epoch', 1)
    best_dice = 10000
    output_dir = config["train"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    validation_results_file = os.path.join(output_dir, "validation.txt")

    model_dir = config["train"]["checkpoint_dir"]
    os.makedirs(model_dir, exist_ok=True)


    def train_source(image, label, epoch):
        model.imgA = image.to(device)
        model.labA = label.long().squeeze(1).to(device)
        optimizer.zero_grad()
        out = model.forward(model.imgA)
        loss = criterion(out, model.labA)
        loss.backward()
        optimizer.step()
        
        return loss.item()
    def evaluate_source(image, label):
        image = image.to(device)
        label = label.long().squeeze(1).to(device)
        
        with torch.no_grad():
            aux_seg_1 = model.forward(image)
            dice1, dice2, dice3 = cal_dice(aux_seg_1, label)
            hd95_ec, hd95_co, hd95_wt = cal_hd95(aux_seg_1, label)
            RVE_ec, RVE_co, RVE_wt = cal_RVE(aux_seg_1, label)
            iou_ec, iou_co, iou_wt = IoU(aux_seg_1, label)
            sensitivity_ec, sensitivity_co, sensitivity_wt = cal_sensitivity(aux_seg_1, label)

        
        return dice1, dice2, dice3,hd95_ec, hd95_co, hd95_wt,RVE_ec, RVE_co, RVE_wt,iou_ec, iou_co, iou_wt, sensitivity_ec, sensitivity_co, sensitivity_wt
    train_flag = True
    for epoch in range(start_epoch,num_epochs):
        print(epoch)
        running_loss = 0.0
        train_loss = 0.0
        if train_flag:

            model.train()
            train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} Training")
            batch_count = 0

            for i, (image, label, _, C) in enumerate(train_bar):
                loss = train_source(image, label, epoch)
                batch_count += 1
                train_bar.desc = f"Epoch [{epoch + 1}/{num_epochs}]] loss:[{loss:.4f}] Training"
        if epoch % 1 == 0:
            if train_flag :
                torch.save(model.state_dict(), os.path.join(model_dir, f"model-{epoch}.pth"))
            

        if (epoch + 1) % 10 == 0:

            
            model.eval()
            val_loss = 0.0
            dice1_val = 0.0
            dice2_val = 0.0
            dice3_val = 0.0
            iou_wt_val = 0
            iou_co_val = 0
            iou_ec_val = 0
            sensitivity_wt_val = 0
            sensitivity_co_val = 0
            sensitivity_ec_val = 0
            hd95_list_wt = []
            hd95_list_co = []
            hd95_list_ec = []
            valid_bar = tqdm(valid_loader, desc=f"Epoch {epoch + 1}/{num_epochs} Validation")
            with torch.no_grad():
                for image, label, _, _  in valid_bar:

                    dice1, dice2, dice3,hd95_ec, hd95_co, hd95_wt,RVE_ec, RVE_co, RVE_wt,iou_ec, iou_co, iou_wt, sensitivity_ec, sensitivity_co, sensitivity_wt = evaluate_source(image, label)
                    
                    dice1_val += dice1
                    dice2_val += dice2
                    dice3_val += dice3
                    RVE_wt_val += RVE_wt
                    RVE_co_val += RVE_co
                    RVE_ec_val += RVE_ec
                    iou_wt_val += iou_wt
                    iou_co_val += iou_co
                    iou_ec_val += iou_ec
                    sensitivity_ec_val += sensitivity_ec
                    sensitivity_co_val += sensitivity_co
                    sensitivity_wt_val += sensitivity_wt


                    hd95_list_wt.append(hd95_wt)
                    hd95_list_co.append(hd95_co)
                    hd95_list_ec.append(hd95_ec)
                    hd95mean = (hd95_wt + hd95_co + hd95_ec) / 3
                    dice_mean = (dice1 + dice2 + dice3) / 3
                    valid_bar.desc = f"Epoch [{epoch + 1}/{num_epochs}] dice:[{dice_mean}] hd95:[{hd95mean}] Validation"
                    

                avg_dice1_val = dice1_val / len(valid_loader)
                avg_dice2_val = dice2_val / len(valid_loader)
                avg_dice3_val = dice3_val / len(valid_loader)
                avg_RVE_wt = RVE_wt_val / len(valid_loader)
                avg_RVE_co = RVE_co_val / len(valid_loader)
                avg_RVE_ec = RVE_ec_val / len(valid_loader)
                avg_iou_wt = iou_wt_val / len(valid_loader)
                avg_iou_co = iou_co_val / len(valid_loader)
                avg_iou_ec = iou_ec_val / len(valid_loader)
                avg_sensitivity_wt = sensitivity_wt_val / len(valid_loader)
                avg_sensitivity_co = sensitivity_co_val / len(valid_loader)
                avg_sensitivity_ec = sensitivity_ec_val / len(valid_loader)

                avg_hd95_wt = np.nanmean(hd95_list_wt)
                avg_hd95_co = np.nanmean(hd95_list_co)
                avg_hd95_ec = np.nanmean(hd95_list_ec)
                avg_dice = (avg_dice1_val + avg_dice2_val + avg_dice3_val) / 3

                with open(validation_results_file, 'a') as f:
                    f.write(f"Epoch: {epoch + 1}/{num_epochs}\n")
                        
                    f.write(f"Val Dice: ET {avg_dice1_val:.3f} TC {avg_dice2_val:.3f} WT {avg_dice3_val:.3f}\n")
                    f.write(f"Val HD95: ET {avg_hd95_ec:.3f} TC {avg_hd95_co:.3f} WT {avg_hd95_wt:.3f}\n\n")
                    f.write(f"Val RVE: ET {avg_RVE_ec:.3f} TC {avg_RVE_co:.3f} WT {avg_RVE_wt:.3f}\n")
                    f.write(f"Val IoU: ET {avg_iou_ec:.3f} TC {avg_iou_co:.3f} WT {avg_iou_wt:.3f}\n")
                    f.write(f"Val PA: ET {avg_pa_ec:.3f} TC {avg_pa_co:.3f} WT {avg_pa_wt:.3f}\n")
                    f.write(f"Val Sensitivity: ET {avg_sensitivity_ec:.3f} TC {avg_sensitivity_co:.3f} WT {avg_sensitivity_wt:.3f}\n")
                    f.write(f"Val PPV: ET {avg_ppv_ec:.3f} TC {avg_ppv_co:.3f} WT {avg_ppv_wt:.3f}\n")

                if train_flag ==True:
                    if avg_dice < best_dice:
                        best_dice = avg_dice
                        torch.save(model.state_dict(), os.path.join(model_dir, f"best-model.pth"))
                train_flag = True
        

    print("Training completed successfully!")
def main():
    parser = argparse.ArgumentParser(description='config file')
    parser.add_argument('--config', type=str, required=True, help='Path to the source training configuration')
    parser.add_argument('--source_root', default=os.getenv("MEDSEG_SOURCE_ROOT"))
    parser.add_argument('--output_dir', default=os.getenv("MEDSEG_OUTPUT_DIR"))
    parser.add_argument('--checkpoint_dir', default=os.getenv("MEDSEG_CHECKPOINT_DIR"))
    parser.add_argument('--checkpoint', '--model_path', nargs='?', const="default",
                        help="Optional checkpoint to resume from")
    args = parser.parse_args()
    if args.checkpoint == "default":
        args.checkpoint = os.getenv("MEDSEG_MODEL_PATH")
        if not args.checkpoint:
            parser.error("Pass a checkpoint path or set MEDSEG_MODEL_PATH")
    config = parse_config(args.config)
    source_root = args.source_root or config['train'].get('data_root_brats')
    if not source_root:
        parser.error("Pass --source_root or set MEDSEG_SOURCE_ROOT")
    if not (args.output_dir or args.checkpoint_dir):
        parser.error("Pass --output_dir or set MEDSEG_OUTPUT_DIR")
    config['train']['output_dir'] = args.output_dir or args.checkpoint_dir
    config['train']['checkpoint_dir'] = args.checkpoint_dir or args.output_dir
    config['train']['resume_checkpoint'] = args.checkpoint
    list_data = []
    dataset = config['train']['dataset']
    
    if dataset == 'brats':

        
        batch_train = 4
        batch_test = 4
        num_workers = 4
        train_path = 'train'
        test_path = 'test'
        mode = 'source_to_source'
        img = 'all'
        train_loader,test_loader = get_data_loader(source_root=source_root,
                                               target_root=None,
                                               train_path=train_path,
                                               test_path=test_path,
                                               batch_train=batch_train,
                                               batch_test=batch_test,
                                               nw = num_workers,
                                               img=img,
                                               mode=mode)
            
        list_data = train(config,train_loader,test_loader,list_data)
        
if __name__ == '__main__':
    set_random()
    main()
