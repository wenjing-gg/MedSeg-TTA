import torch

from others.losses import CustomLoss


class TVNorm(CustomLoss):
    def __init__(self, do_horizontal=True, do_vertical=True, beta=1):
        super(TVNorm, self).__init__()
        self.do_horizontal = do_horizontal
        self.do_vertical = do_vertical
        assert do_horizontal or do_vertical, 'do_horizontal and do_vertical cannot be both False'
        self.beta = beta

    def __call__(self, x):
        result = 0
        if self.do_horizontal:
            result += torch.sum(torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:]))
        if self.do_vertical:
            result += torch.sum(torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :]))
        return result ** (self.beta / 2)

    def forward(self, x):
        return self.__call__(x)


class PerimeterAreaRatio(CustomLoss):
    def __init__(self, epsilon=1e-6):
        super(PerimeterAreaRatio, self).__init__()
        self.epsilon = epsilon

    def forward(self, image):
        horizontal_gradient = torch.abs(image[:, :, :, :-1] - image[:, :, :, 1:])
        vertical_gradient = torch.abs(image[:, :, :-1, :] - image[:, :, 1:, :])
        return torch.sum(image) / (torch.sum(torch.sqrt(horizontal_gradient ** 2 + vertical_gradient ** 2)) + self.epsilon)
