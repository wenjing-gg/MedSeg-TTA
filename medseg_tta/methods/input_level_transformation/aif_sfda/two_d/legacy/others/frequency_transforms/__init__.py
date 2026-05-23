import abc

import torch

from utils import import_class_from_module


class FrequencyTransformPrototype(abc.ABC):
    @abc.abstractmethod
    def function(self, img):
        pass

    @abc.abstractmethod
    def inverse_function(self, frequency_map):
        pass

    def __call__(self, img, inverse=False):
        return self.function(img) if not inverse else self.inverse_function(img)

    def normalize_frequency_map(self, frequency_map, visual=False):
        return torch.sigmoid(frequency_map)


def get_frequency_transform(transform_name):
    return import_class_from_module('others.frequency_transforms.' + transform_name, transform_name, allow_case=True)
