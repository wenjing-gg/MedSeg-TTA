from __future__ import print_function

import importlib
import random
import subprocess

import cv2
import torch
import numpy as np
from PIL import Image

from .logger import init_logger


def tensor2im(input_image, image_type=np.uint8):
    if not isinstance(input_image, np.ndarray):
        if isinstance(input_image, torch.Tensor):
            image_tensor = input_image.data
        else:
            return input_image
        image_numpy = image_tensor[0].cpu().float().numpy()
        if image_numpy.shape[0] == 1:
            image_numpy = np.tile(image_numpy, (3, 1, 1))
        image_numpy = np.transpose(image_numpy, (1, 2, 0)) * 255.0
    else:
        image_numpy = input_image
    return image_numpy.astype(image_type)


def multi_class_segmentation_reduce_dim(segmentation_prediction):
    channel_size = segmentation_prediction.shape[1]
    if channel_size == 1:
        segmentation_prediction = torch.sigmoid(segmentation_prediction)
        segmentation_prediction = torch.concat([1 - segmentation_prediction, segmentation_prediction], dim=1)
    else:
        segmentation_prediction = torch.softmax(segmentation_prediction, dim=1)
    return torch.max(segmentation_prediction, dim=1, keepdim=True)


def color_multi_class_label(label, class_num, color_map=cv2.COLORMAP_JET):
    if class_num == 1:
        return label
    if isinstance(label, torch.Tensor):
        label = label.detach().cpu().numpy()
    visualization = (label.astype(np.float32) * 255 / (class_num - 1)).astype(np.uint8)
    visualization = np.transpose(visualization, (0, 2, 3, 1))
    visualization = cv2.applyColorMap(visualization, color_map)
    visualization = np.transpose(visualization, (0, 3, 1, 2))
    return torch.from_numpy(visualization)


def save_image(image_numpy, image_path, aspect_ratio=1.0):

    image_pil = Image.fromarray(image_numpy)
    h, w, _ = image_numpy.shape

    if aspect_ratio > 1.0:
        image_pil = image_pil.resize((h, int(w * aspect_ratio)), Image.BICUBIC)
    if aspect_ratio < 1.0:
        image_pil = image_pil.resize((int(h / aspect_ratio), w), Image.BICUBIC)
    image_pil.save(image_path)


def print_stat(var_to_print, var_name='', print_to_log=True, val=True, shp=False):
    stat_info = '' if var_name == '' else '%s: ' % var_name
    if shp:
        stat_info += 'shape = %s, ' % str(var_to_print.shape)
    if val:
        stat_info += 'min = %.3f, max = %.3f' % (var_to_print.min(), var_to_print.max())
    if print_to_log:
        logger.info(stat_info)
    else:
        print(stat_info)


def get_class_from_subclasses(cls, subclass_name, allow_case=True, allow_underline=False):
    if allow_case:
        subclass_name = subclass_name.lower()
    if allow_underline:
        subclass_name = subclass_name.replace('_', '')

    for subclass in cls.__subclasses__():
        temp_subclass_name = subclass.__name__
        if allow_case:
            temp_subclass_name = temp_subclass_name.lower()
        if allow_underline:
            temp_subclass_name = temp_subclass_name.replace('_', '')
        if temp_subclass_name == subclass_name:
            return subclass
    raise NotImplementedError('Subclass not found: ' + subclass_name)


def import_class_from_module(module_name, cls_name_to_find, allow_case=True, allow_underline=False):
    if allow_case:
        cls_name_to_find = cls_name_to_find.lower()
    if allow_underline:
        cls_name_to_find = cls_name_to_find.replace('_', '')

    for cls_name, cls in importlib.import_module(module_name).__dict__.items():
        if allow_case:
            cls_name = cls_name.lower()
        if allow_underline:
            cls_name = cls_name.replace('_', '')
        if cls_name == cls_name_to_find:
            return cls
    else:
        raise NotImplementedError('Class not found: ' + cls_name_to_find)


def find_freest_gpus(gpu_num=1):
    try:
        memory_free_info = subprocess.check_output(
            'nvidia-smi --query-gpu=memory.free --format=csv,nounits,noheader',
            shell=True, encoding='utf-8')
        memory_free_values = [(gpu_index, int(free_mem)) for gpu_index, free_mem in
                              enumerate(memory_free_info.strip().split('\n'))]
        memory_free_values = sorted(memory_free_values, key=lambda x: -x[1])
        return [gpu_index for gpu_index, _ in memory_free_values[:gpu_num]]
    except Exception as e:
        logger.error('Failed to find free GPUs:\r\n' + str(e))
        exit(0)


def set_all_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if seed == 0:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
