import torch.utils.data

from data.base_dataset import BaseDataset
from utils import logger, get_class_from_subclasses, import_class_from_module, lightning_fabric_utils


def get_option_setter(dataset_name):
    dataset_cls = import_class_from_module('data.' + dataset_name + '_dataset', dataset_name + 'dataset',
                                           allow_case=True, allow_underline=True)
    assert issubclass(dataset_cls, BaseDataset)
    return dataset_cls.modify_commandline_options


def create_dataset(opt):
    return CustomDatasetDataLoader(opt)


class CustomDatasetDataLoader:

    def __init__(self, opt):
        self.opt = opt
        dataset_cls = import_class_from_module('data.' + opt.dataset_name + '_dataset', opt.dataset_name + 'dataset',
                                               allow_case=True, allow_underline=True)
        assert issubclass(dataset_cls, BaseDataset)
        self.dataset = dataset_cls(opt)
        logger.info("dataset [%s] was created" % type(self.dataset).__name__)
        self.dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=opt.batch_size,
            shuffle=not opt.serial_batches,
            num_workers=opt.num_workers,
            drop_last=opt.drop_last)
        if opt.use_lightning_fabric:
            self.dataloader = lightning_fabric_utils.get_fabric().setup_dataloaders(self.dataloader)

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        for i, data in enumerate(self.dataloader):
            yield data
