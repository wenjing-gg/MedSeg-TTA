import csv
import os

in_res = (128, 128, 128)
out_res = (16, 16, 16)
win_min, win_max = (-1350, 150)
model_path = os.getenv('MEDSEG_MODEL_PATH')
csv_path = os.getenv('MEDSEG_CSV_PATH')
log_path = os.getenv('MEDSEG_OUTPUT_DIR')
data_base = os.getenv('MEDSEG_DATA_ROOT')
dataset_list = [1, 2]
batch_size = 2
num_workers = 4
max_lr = 0.001
min_lr = 1e-06
epochs = 60
smooth = 1e-06
weight_decay = 1e-05
batch_size_test = 1
test_epoch = 10
test_batch_size = 1
test_lr = 1e-05
threshold = 1
diameter_rate = [0.8, 0.02]
test_set = (0, 1)
size_code = {1: 'micro', 2: 'small', 3: 'medium', 4: 'mess'}

def require_dataset_csv():
    if not csv_path:
        raise ValueError('Set MEDSEG_CSV_PATH to a populated dataset index')
    with open(csv_path, newline='', encoding='utf-8-sig') as stream:
        if next(csv.DictReader(stream), None) is None:
            raise ValueError('MEDSEG_CSV_PATH must contain at least one data row')
    return csv_path
