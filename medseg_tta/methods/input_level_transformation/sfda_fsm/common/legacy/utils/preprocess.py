import argparse
import os
import random
import numpy as np
from PIL import Image

def revise_label(label_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    dir_list = os.listdir(label_dir)
    for i in dir_list:
        label = Image.open(os.path.join(label_dir, i)).convert('L')
        label = np.asarray(label, np.uint8)
        label_copy = label.copy()
        label_copy[np.where(label > 128)] = 255
        label_copy[np.where(label <= 128)] = 0
        label_copy = Image.fromarray(label_copy)
        label_copy.save(os.path.join(output_dir, i))

def split_dataset(image_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    dir_list = os.listdir(image_dir)
    random.shuffle(dir_list)
    train_file = open(os.path.join(output_dir, 'train.lst'), 'w')
    test_file = open(os.path.join(output_dir, 'test.lst'), 'w')
    for i in range(len(dir_list)):
        if i < 4 / 5 * len(dir_list):
            train_file.write(dir_list[i])
            train_file.write('\n')
        else:
            test_file.write(dir_list[i])
            test_file.write('\n')
    train_file.close()
    test_file.close()
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', required=True)
    parser.add_argument('--output_dir', default=os.getenv('MEDSEG_OUTPUT_DIR'), required=not os.getenv('MEDSEG_OUTPUT_DIR'))
    args = parser.parse_args()
    split_dataset(args.image_dir, args.output_dir)
