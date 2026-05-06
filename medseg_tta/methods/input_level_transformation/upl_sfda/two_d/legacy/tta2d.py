from utils import parse_config, set_random,niiDataset
from unet import UNet
from torch.utils.data import DataLoader
import torch
import matplotlib
import os
import argparse
import datetime
from pathlib import Path
from test_run import test
from metrics import dice_eval
import numpy as np
from tqdm import tqdm
import itertools

matplotlib.use('Agg')
def get_data_loader(config,dataset,target):
    batch_size = config['train']['batch_size']
    if dataset in ('mms', 'ssa'):
        data_root = config['train']['data_root_mms']
        train_img = os.path.join(data_root, 'train', 'img', target)
        train_lab = os.path.join(data_root, 'train', 'lab', target)
        valid_img, valid_lab = train_img, train_lab
        test_img, test_lab = train_img, train_lab
    elif dataset == 'fb':
        data_root = config['train']['data_root_fb']
        train_img = os.path.join(data_root, 'image', 'train')
        train_lab = os.path.join(data_root, 'label', 'train')
        valid_img = os.path.join(data_root, 'image', 'valid')
        valid_lab = os.path.join(data_root, 'label', 'valid')
        test_img = os.path.join(data_root, 'image', 'test')
        test_lab = os.path.join(data_root, 'label', 'test')

    train_test = niiDataset(train_img,train_lab, dataset=dataset, target = target, phase = 'train')
    train_loader = DataLoader(train_test, batch_size = batch_size,shuffle=True, drop_last=True)
    val_dataset = niiDataset(valid_img,valid_lab, dataset=dataset, target = target, phase = 'valid')
    valid_loader = DataLoader(val_dataset, batch_size=1,shuffle=False, drop_last=False)
    test_dataset = niiDataset(test_img,test_lab, dataset=dataset, target = target, phase = 'test')
    test_loader = DataLoader(test_dataset, batch_size=1,shuffle=False, drop_last=False)
    return train_loader,valid_loader,test_loader

def train(config,train_loader,valid_loader,test_loader,target,list_data):
    exp_name = config['train']['exp_name']
    dataset = config['train']['dataset']
    if dataset=='fb':
        num_classes = config['network']['n_classes_fb']
    elif dataset=='mms':
        num_classes = config['network']['n_classes_mms']
    device = torch.device('cuda:{}'.format(config['train']['gpu']))
    upl_model = UNet(config).to(device)
    upl_model.train()
    if dataset == 'fb':
        upl_model.load_state_dict(torch.load(config['train']['source_model_root_fb'],map_location='cpu'),strict=False)
    elif dataset == 'mms':
        upl_model.load_state_dict(torch.load(config['train']['source_model_root_mms'],map_location='cpu'),strict=False)
    dec1 = upl_model.aux_dec1.state_dict()
    upl_model.aux_dec2.load_state_dict(dec1)
    upl_model.aux_dec3.load_state_dict(dec1)
    upl_model.aux_dec4.load_state_dict(dec1)
    num_epochs = config['train']['num_epochs']
    valid_epochs = config['train']['valid_epoch']
    j = 0
    best_dice = 0.
    for epoch in range(num_epochs):
        train_bar = tqdm(itertools.islice(train_loader, 3), desc=f"Epoch [{epoch + 1}/{num_epochs}] Training", mininterval=0.1)
        print(f"train_loader size: {len(train_loader)}")
        for i, (B, B_label, _, _) in enumerate(train_bar):
            print("成功进入训练")
            B = B.to(device).detach()
            B_label = B_label.to(device).detach()
            if config['train']['train_target']:
                upl_model.save_nii(B)
                upl_model.trian_target(B)  
            else:
                upl_model.train_source(B,B_label) 
        if (epoch+1) % valid_epochs == 0:
            current_dice = 0.
            with torch.no_grad():
                upl_model.eval()
                for it,(xt,xt_label,xt_name,lab_Imag) in enumerate(itertools.islice(train_loader, 5)):  
                    xt = xt.to(device)
                    xt_label = xt_label.numpy().squeeze().astype(np.uint8)
                    output = upl_model.test_with_name(xt)
                    output = output.squeeze(0)
                    output = torch.argmax(output,dim=1)        
                    output_ = output.cpu().numpy()
                    xt = xt.detach().cpu().numpy().squeeze()
                    output = output_.squeeze()
                    one_case_dice = dice_eval(output,xt_label,num_classes) * 100
                    one_case_dice = np.array(one_case_dice)
                    one_case_dice = np.mean(one_case_dice,axis=0) 
                    current_dice += one_case_dice
            avg_dice = current_dice / (it + 1)
            if avg_dice > best_dice:    
                best_dice = avg_dice
                model_dir = os.path.join(config['train']['output_dir'], f"{exp_name}_{target}", config['train']['run_id'])
                os.makedirs(model_dir, exist_ok=True)
                best_epoch = os.path.join(model_dir, f'model-best-{j + 1}-{best_dice}.pth')
                torch.save(upl_model.state_dict(), best_epoch)
                torch.save(upl_model.state_dict(), os.path.join(model_dir, f"model-latest-{config['train']['run_id']}.pth"))
    upl_model.load_state_dict(torch.load(best_epoch,map_location='cpu'),strict=False)
    upl_model.eval()
    test(config,upl_model,valid_loader,test_loader,list_data)
    return list_data
    
    

def mian():
    parser = argparse.ArgumentParser(description='config file')
    parser.add_argument('--config', type=str, default=str(Path(__file__).resolve().parents[2] / "common" / "legacy" / "config" / "train2d.cfg"),
                        help='Path to the configuration file')
    parser.add_argument('--model_path')
    parser.add_argument('--output_dir')
    parser.add_argument('--data_root')
    args = parser.parse_args()
    config = parse_config(args.config)
    train_cfg = config['train']
    output_dir = args.output_dir or train_cfg.get('output_dir') or os.getenv('MEDSEG_OUTPUT_DIR')
    if not output_dir:
        parser.error('Provide --output_dir or set MEDSEG_OUTPUT_DIR')
    train_cfg['output_dir'] = output_dir
    train_cfg['run_id'] = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    list_data = []
    dataset = train_cfg['dataset']
    suffix = 'fb' if dataset == 'fb' else 'mms'
    data_key = f'data_root_{suffix}'
    model_key = f'source_model_root_{suffix}'
    train_cfg[data_key] = args.data_root or train_cfg.get(data_key) or os.getenv('MEDSEG_DATA_ROOT')
    train_cfg[model_key] = args.model_path or train_cfg.get(model_key) or os.getenv('MEDSEG_MODEL_PATH')
    if not train_cfg[data_key] or not train_cfg[model_key]:
        parser.error('Provide --data_root and --model_path or set MEDSEG_DATA_ROOT and MEDSEG_MODEL_PATH')
    
    if dataset == 'mms':
        for target in ['B','C','D']:
            config['train']['dataset'] = dataset
            list_data.append(dataset)
            list_data.append(target)
            train_loader,valid_loader,test_loader = get_data_loader(config,dataset,target)
            list_data = train(config,train_loader,valid_loader,test_loader,target,list_data)
    elif dataset == 'ssa':
        for target in ['t1n','t2f','t2w']:
            config['train']['dataset'] = dataset
            list_data.append(dataset)
            list_data.append(target)
            train_loader,valid_loader,test_loader = get_data_loader(config,dataset,target)
            list_data = train(config,train_loader,valid_loader,test_loader,target,list_data)
    elif dataset == 'fb':
        for target in ['fb']:
            config['train']['dataset'] = dataset
            list_data.append(dataset)
            list_data.append(target)
            train_loader,valid_loader,test_loader = get_data_loader(config,dataset,target)
            list_data = train(config,train_loader,valid_loader,test_loader,target,list_data)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"upl_sfda_{train_cfg['run_id']}.txt"), 'w') as file:
        for line in list_data:
            file.write(line + "\n")
        
if __name__ == '__main__':
    set_random()
    mian()
