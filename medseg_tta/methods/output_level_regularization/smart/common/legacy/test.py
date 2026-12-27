from unet3d import UNet3d, TAdaBN3D
from autoaugment import LearnableImageNetPolicy
import torch
import os
from metrics import *
from augmodel import Augmentmodel
import numpy as np
from utils_brats_all import parse_config, set_random
import monai.losses as losses
dice_loss = losses.DiceLoss()
from loss import CombinedLoss
from shape_analysis_functions import cnh_loss,ih_loss
import torch.nn.functional as F
import argparse
from test_targetCT import get_ct_test_loader

def test(config, upl_model, test_loader, exp_name, device, epoch=0):
    def to_float(x):
        if isinstance(x, torch.Tensor):
            return float(x.detach().cpu().item())
        else:
            return float(x)

    for data_loader in [test_loader]:
        dice_wt_list = []
        hd95_list_wt = []
        IoU_list_wt = []
        sen_list_wt = []
        ppv_list_wt = []

        with torch.no_grad():
            upl_model.eval()
            skip_num = 0
            for it, (image, label, xt_name) in enumerate(test_loader):
                image = image.to(device, non_blocking=True)
                label = label.long().to(device, non_blocking=True).squeeze(1) 

                aux_seg_1 = upl_model.forward(image)

                dice1, dice2, dice3 = cal_dice(aux_seg_1, label)  
                dice_wt_list.append(to_float(dice3))

                hd95_ec, hd95_co, hd95_wt = cal_hd95(aux_seg_1, label)
                hd95_list_wt.append(to_float(hd95_wt))

                IoU_ec, IoU_co, IoU_wt = IoU(aux_seg_1, label)
                IoU_list_wt.append(to_float(IoU_wt))

                sen_ec, sen_co, sen_wt = cal_sensitivity(aux_seg_1, label)
                sen_list_wt.append(to_float(sen_wt))

                ppv_ec, ppv_co, ppv_wt = cal_ppv(aux_seg_1, label)
                ppv_list_wt.append(to_float(ppv_wt))

        avg_dice_wt = np.nanmean(dice_wt_list)
        std_dice_wt = np.nanstd(dice_wt_list)

        avg_hd95_wt = np.nanmean(hd95_list_wt)
        std_hd95_wt = np.nanstd(hd95_list_wt)

        avg_IoU_wt = np.nanmean(IoU_list_wt)
        std_IoU_wt = np.nanstd(IoU_list_wt)

        avg_sen_wt = np.nanmean(sen_list_wt)
        std_sen_wt = np.nanstd(sen_list_wt)

        avg_ppv_wt = np.nanmean(ppv_list_wt)
        std_ppv_wt = np.nanstd(ppv_list_wt)

        output_result = []
        output_result.append(f"WT_Dice_mean : {avg_dice_wt}")
        output_result.append(f"WT_Dice_std  : {std_dice_wt}")
        output_result.append(f"WT_HD95_mean : {avg_hd95_wt}")
        output_result.append(f"WT_HD95_std  : {std_hd95_wt}")
        output_result.append(f"WT_IoU_mean  : {avg_IoU_wt}")
        output_result.append(f"WT_IoU_std   : {std_IoU_wt}")
        output_result.append(f"WT_sen_mean  : {avg_sen_wt}")
        output_result.append(f"WT_sen_std   : {std_sen_wt}")
        output_result.append(f"WT_ppv_mean  : {avg_ppv_wt}")
        output_result.append(f"WT_ppv_std   : {std_ppv_wt}")

        results_dir = config["train"]["output_dir"]
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, 'metrics.txt'), 'a') as file:
            for line in output_result:
                file.write(line + "\n")

        for line in output_result:
            print(line)

        return avg_dice_wt



                
def get_model_module(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model

def momentum_update_key_encoder(model, momentum_model):
    for param_q, param_k in zip(
        model.parameters(), momentum_model.parameters()
    ):
        param_k.data = param_k.data * 0.95 + param_q.data * 0.05
    return momentum_model

def total_variation_loss_3d(pred):
    dz = torch.abs(pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :])
    dy = torch.abs(pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :])
    dx = torch.abs(pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1])
    return (dz.mean() + dy.mean() + dx.mean())

def gradient_loss_3d(pred):
    dz = pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :]
    dy = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
    dx = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
    return (dz.abs().mean() + dy.abs().mean() + dx.abs().mean())

def compactness_loss_3d(pred, epsilon=1e-6):
    volume = torch.sum(pred, dim=[2, 3, 4]) + epsilon
    surface = total_variation_loss_3d(pred) * pred.shape[2] * pred.shape[3] * pred.shape[4]
    loss = torch.mean(surface / volume)
    return loss
    
def train(config,train_loader,test_loader,source_model):
    print("train")
    exp_name = config['train']['exp_name']
    dataset = config['train']['dataset']
    device = config['train']['gpu']
    checkpoint = torch.load(source_model)
    upl_model = UNet3d().to(device)
    upl_model.load_state_dict(checkpoint['model_state_dict'])
    momentum_model = UNet3d().to(device)
    momentum_model.load_state_dict(checkpoint['model_state_dict'])
    print('source_model_created')
    class_weights = torch.tensor([1.0, 2.0, 1.5, 1.5], device=device)
    dice_reduction='macro'
    criterion = CombinedLoss(
        ce_weight=3.0,
        dice_weight=2.0,
        dice_reduction=dice_reduction,
        class_weights=class_weights,
        device=device
    )
    dice_loss = losses.DiceLoss(to_onehot_y=True, softmax=True)
    aug_num = 1
    print('source_model_loaded')
    aug_model = Augmentmodel(upl_model).to(device)
    aug_momentum_model = Augmentmodel(momentum_model).to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, aug_model.parameters()),lr=config['train']['lr'])
    num_epochs = 1000
    best_dice = 0.
    model_dir = config["train"]["checkpoint_dir"]
    os.makedirs(model_dir, exist_ok=True)
    train_flag = True
    aug_model = aug_model.to(device)
    for epoch in range(num_epochs):
        if train_flag:
            pesudo_labels = []
            with torch.no_grad():
                for i, (B, B_label,  _) in enumerate(train_loader):
                    
                    B = B.to(device)
                    pesudo_label = aug_momentum_model(B, aug = 0)
                    pesudo_labels.append(pesudo_label.detach())
            aug_model.train()
            for module in aug_model.modules():
                if isinstance(module, TAdaBN3D) or isinstance(module, LearnableImageNetPolicy):
                    module.train()
                else:
                    module.eval()
            for i, (B, B_label, _) in enumerate(train_loader):
                B_label = B_label.long().squeeze(1).to(device)
                B = B.to(device)
                optimizer.zero_grad() 
                for j in range(aug_num):
                    out = aug_model(B, aug = 0)
                    total_loss = torch.tensor(0.0).to(device)
                    
                    out = aug_model(B, aug = 0)
                   
                    for k in range(out.size(0)):
                        input_i = out[k].unsqueeze(0)
                        loss_dice = dice_loss(input_i, B_label.unsqueeze(1)) 
                        loss_ao = ih_loss(input_i) / 10
                        loss_tu = cnh_loss(input_i) / 5
                        weighted_loss_i = (loss_ao + loss_tu + loss_dice)
                        print(loss_dice,loss_ao,loss_tu)
                        total_loss += weighted_loss_i
                    if total_loss != 0:
                        total_loss.backward() 
                optimizer.step()
                
        if (epoch+1) % 1 == 0:
            current_dice = test(config,upl_model,test_loader,exp_name=exp_name,device = device,epoch = epoch)
            if (current_dice) > best_dice:
                best_dice = current_dice
                best_epoch = '{}/model-{}-{}-{}.pth'.format(model_dir, 'best', str(epoch), np.round(best_dice,3))
                torch.save(upl_model.state_dict(), best_epoch)
            best_epoch = '{}/model-{}.pth'.format(model_dir, str(epoch))
            torch.save(upl_model.state_dict(), best_epoch)   
        momentum_model = momentum_update_key_encoder(upl_model,momentum_model)
    if train_flag and (epoch+1) % 10 == 0:
        torch.save(upl_model.state_dict(), os.path.join(model_dir, 'model-latest.pth'))

    upl_model.load_state_dict(torch.load(best_epoch,map_location='cpu'),strict=True)
    upl_model.eval()
    print("test")
    test(config,upl_model,test_loader,exp_name=exp_name,device = device)
    
def main():
    parser = argparse.ArgumentParser(description='config file')
    parser.add_argument('--config', type=str,
                        default=os.path.join(os.path.dirname(__file__), "config", "train3d.cfg"))
    parser.add_argument('--checkpoint', '--model_path', default=os.getenv("MEDSEG_MODEL_PATH"))
    parser.add_argument('--target_dir', '--target_root', default=os.getenv("MEDSEG_TARGET_ROOT"),
                        help='SLIVER07 target root containing image/ and mask/')
    parser.add_argument('--image_dir')
    parser.add_argument('--mask_dir')
    parser.add_argument('--output_dir', default=os.getenv("MEDSEG_OUTPUT_DIR"))
    parser.add_argument('--checkpoint_dir', default=os.getenv("MEDSEG_CHECKPOINT_DIR"))
    args = parser.parse_args()
    config = parse_config(args.config)
    source_model = args.checkpoint or config['train'].get('source_model_root')
    if not source_model:
        parser.error("Pass --checkpoint or set MEDSEG_MODEL_PATH")
    if not (args.target_dir or (args.image_dir and args.mask_dir)):
        parser.error("Pass --target_dir, set MEDSEG_TARGET_ROOT or provide --image_dir and --mask_dir")
    if not args.output_dir:
        parser.error("Pass --output_dir or set MEDSEG_OUTPUT_DIR")
    config['train']['output_dir'] = args.output_dir
    config['train']['checkpoint_dir'] = args.checkpoint_dir or args.output_dir
    target_test_loader, _ = get_ct_test_loader(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        target_dir=args.target_dir,
        batch_size=1,
        num_workers=0,
        image_size=(128, 128, 128),
        spacing=(1.0, 1.0, 1.0),
        intensity_range=(-200, 400)
    )
    print("数据加载完成")

    train(config,target_test_loader,target_test_loader,source_model)
        
if __name__ == '__main__':
    
    set_random()
    torch.manual_seed(0.95)
    torch.cuda.manual_seed(0.95) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True 
    main()
