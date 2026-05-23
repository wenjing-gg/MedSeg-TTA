import abc
import inspect
from functools import partial

import torch


def get_scheduler_cls(lr_scheduler):
    if lr_scheduler == 'constant':
        return ConstantScheduler
    elif lr_scheduler == 'linear':
        return LinearScheduler
    else:
        return CommonScheduler


def get_scheduler(optimizer, opt):
    scheduler_cls = get_scheduler_cls(opt.lr_scheduler)
    scheduler = scheduler_cls(opt, optimizer)
    return scheduler


def get_option_setter(scheduler_name):
    dataset_class = get_scheduler_cls(scheduler_name)
    return partial(dataset_class.modify_commandline_options, lr_scheduler=scheduler_name)


class BaseScheduler(abc.ABC):

    @staticmethod
    def modify_commandline_options(parser, *args, **kwargs):
        return parser

    def __init__(self, opt, optimizer):
        self.optimizer = optimizer
        self.opt = opt

    @abc.abstractmethod
    def step(self, *args, **kwargs):
        pass


class ConstantScheduler(BaseScheduler):

    def step(self):
        pass


class LinearScheduler(BaseScheduler):

    @staticmethod
    def modify_commandline_options(parser, *args, **kwargs):
        parser.add_argument('--decay_epochs_num', type=int, required=True,
                            help='in the last decay_epochs_num epochs, the lr is linearly decayed to 0')
        return parser

    def __init__(self, opt, optimizer):
        super().__init__(opt, optimizer)
        self.called_times = 0

    def step(self):
        self.called_times += 1
        if self.called_times > self.opt.decay_epochs_num:
            lr = self.opt.optimizer_lr * (
                        self.opt.epochs_num - self.called_times + 1) / self.opt.decay_epochs_num
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
        else:
            pass


def get_scheduler_cls_by_name(name):
    for scheduler_name, scheduler_cls in inspect.getmembers(torch.optim.lr_scheduler, inspect.isclass):
        if scheduler_name.lower() == name.lower():
            return scheduler_cls
    raise NotImplementedError('Scheduler [%s] not recognized.' % name)


class CommonScheduler(BaseScheduler):

    @staticmethod
    def modify_commandline_options(parser, *args, **kwargs):
        scheduler_cls = get_scheduler_cls_by_name(kwargs['lr_scheduler'])
        for arg_name, arg_parameter in inspect.signature(scheduler_cls.__init__).parameters.items():
            if arg_name in ['self', 'optimizer']:
                continue
            if arg_parameter.default == inspect.Parameter.empty:
                parser.add_argument('--lr_scheduler_' + arg_name, required=True)
            else:
                parser.add_argument('--lr_scheduler_' + arg_name, default=arg_parameter.default)
        return parser

    def __init__(self, opt, optimizer):
        super(CommonScheduler, self).__init__(opt, optimizer)
        self.scheduler = get_scheduler_cls_by_name(opt.lr_scheduler)(optimizer,
                                                                     **{k.replace('lr_scheduler_', ''): v for k, v in
                                                                        vars(opt).items() if
                                                                        k.startswith('lr_scheduler_')})

    def step(self, *args, **kwargs):
        self.scheduler.step(*args, **kwargs)
