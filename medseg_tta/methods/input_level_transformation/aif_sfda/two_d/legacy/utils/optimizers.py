import inspect

import torch

from utils import get_class_from_subclasses


class CommonOptimizer:

    @staticmethod
    def modify_commandline_options(parser, optimizer_name):
        optimizer_cls = get_class_from_subclasses(torch.optim.Optimizer, optimizer_name, allow_case=True,
                                                  allow_underline=False)
        for arg_name, arg_parameter in inspect.signature(optimizer_cls.__init__).parameters.items():
            if arg_name in ['self', 'params']:
                continue
            if arg_parameter.default == inspect.Parameter.empty:
                parser.add_argument('--optimizer_' + arg_name, required=True)
            else:
                parser.add_argument('--optimizer_' + arg_name, default=arg_parameter.default)
        return parser

    def __init__(self, opt, params, model_name=None):
        optimizer_cls = get_class_from_subclasses(torch.optim.Optimizer, opt.optimizer, allow_case=True,
                                                  allow_underline=False)
        self.optimizer = optimizer_cls(params, **{k.replace('optimizer_', ''): v for k, v in vars(opt).items()
                                                  if k.startswith('optimizer_')})

    def __getattr__(self, name):
        return getattr(self.optimizer, name)
