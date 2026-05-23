import os
import torch
from collections import OrderedDict
from abc import ABC, abstractmethod

from utils import logger, optimizers, schedulers, lightning_fabric_utils
from utils.metrics import MyMetrics


class BaseModel(ABC):

    def __init__(self, opt):
        self.opt = opt
        self.gpu_ids = opt.gpu_ids
        if opt.use_lightning_fabric:
            self.device = lightning_fabric_utils.get_device()
        else:
            self.device = torch.device('cuda:{}'.format(self.gpu_ids[0])) if self.gpu_ids else torch.device('cpu')

        self.save_dir = os.path.join(opt.results_dirname, opt.name, opt.secondary_dirname, 'train', 'checkpoints')
        os.makedirs(self.save_dir, exist_ok=True)
        self.net_main = None
        self.loss_names = []
        self.model_names = []
        self.visual_names = []
        self.optimizers = []
        self.image_paths = []
        if not opt.is_train:
            self.metrics = MyMetrics(opt, self.device)

    @staticmethod
    def modify_commandline_options(parser, is_train):
        return parser

    @abstractmethod
    def set_input(self, data_dict):
        pass

    @abstractmethod
    def forward(self):
        pass

    @abstractmethod
    def optimize_parameters(self):
        pass

    def set_optimizers(self):
        model_list = [getattr(self, net_name) for net_name in self.model_names]
        self.optimizers = [optimizers.CommonOptimizer(self.opt, model.parameters()) for model in model_list]
        self.schedulers = [schedulers.get_scheduler(optimizer, self.opt) for optimizer in self.optimizers]

        if self.opt.use_lightning_fabric:
            for model, optimizer in zip(model_list, self.optimizers):
                lightning_fabric_utils.get_fabric().setup(model, optimizer)

    def set_model_dicts(self):
        if self.opt.load_epoch is not None:
            load_path_list = [os.path.join(self.save_dir, '%s_%s_%s_%s.pth' % (
                self.opt.load_epoch, model_name, self.opt.name, self.opt.secondary_dirname)) for model_name in
                              self.model_names]
            self.load_networks(load_path_list)
        elif self.opt.load_path is not None:
            if len(self.opt.load_path) != len(self.model_names):
                raise ValueError('The number of load paths should be the same as the number of models.')
            self.load_networks(self.opt.load_path)

    def setup(self):
        if self.opt.is_train:
            self.set_optimizers()

        self.set_model_dicts()
        self.print_networks()

    def load_networks(self, load_filename_list):
        for load_filename, model_name in zip(load_filename_list, self.model_names):
            logger.debug('loading the model %s from %s' % (model_name, load_filename))
            net = getattr(self, model_name)
            if isinstance(net, torch.nn.DataParallel):
                net = net.module
            state_dict = torch.load(load_filename, map_location=str(self.device))
            net.load_state_dict(state_dict)

    def print_networks(self):
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, name)
                num_params = 0
                for param in net.parameters():
                    num_params += param.numel()
                logger.debug(net)
                logger.debug('[Network %s] Total number of parameters : %.3f M' % (name, num_params / 1e6))

    def train(self):
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, name)
                net.train()

    def eval(self):
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, name)
                net.eval()

    @torch.no_grad()
    def test(self):
        self.forward()
        self.update_metrics()
        self.compute_visuals()

    @abstractmethod
    def compute_visuals(self):
        pass

    def get_image_paths(self):
        return self.image_paths

    def optimizers_zero_grad(self):
        for optimizer in self.optimizers:
            optimizer.zero_grad()

    def optimizers_step(self):
        for optimizer in self.optimizers:
            optimizer.step()

    def update_learning_rate(self):
        old_lr = self.optimizers[0].param_groups[0]['lr']
        for scheduler in self.schedulers:
            scheduler.step()

        lr = self.optimizers[0].param_groups[0]['lr']
        logger.info('learning rate %.7f -> %.7f' % (old_lr, lr))

    def get_current_visuals(self):
        visual_ret = OrderedDict()
        for name in self.visual_names:
            if isinstance(name, str):
                visual_ret[name] = getattr(self, name)
        return visual_ret

    def get_current_losses(self):
        errors_ret = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                errors_ret[name] = float(getattr(self, name))
        return errors_ret

    def save_networks(self, prefix):
        for model_name in self.model_names:
            save_filename = '%s_%s_%s_%s.pth' % (prefix, model_name, self.opt.name, self.opt.secondary_dirname)
            save_path = os.path.join(self.save_dir, save_filename)
            net = getattr(self, model_name)
            if len(self.gpu_ids) > 0 and torch.cuda.is_available():
                torch.save(net.cpu().state_dict(), save_path)
                net.to(device=self.device)
            else:
                torch.save(net.cpu().state_dict(), save_path)

    def backward_loss(self, loss, retain_graph=False):
        if self.opt.use_lightning_fabric:
            lightning_fabric_utils.get_fabric().backward(loss, retain_graph=retain_graph)
        else:
            loss.backward(retain_graph=retain_graph)

    @staticmethod
    def set_requires_grad(nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    @abstractmethod
    def update_metrics(self):
        pass

    def get_metric_results(self):
        return self.metrics.compute()
