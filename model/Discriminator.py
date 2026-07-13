import torch
import torch.nn as nn
import torch.nn.functional as F
from fvcore.nn import sigmoid_focal_loss_jit

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None



class SpectralDiscriminator(nn.Module):
    def __init__(self):
        super(SpectralDiscriminator, self).__init__()
        # 保持输入通道数为1
        self.reducer = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 3), padding=1, bias=False),  # 从1通道到16通道的卷积层
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=(3, 3), padding=1, bias=False), # 进一步增加通道数
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),  # 将空间尺寸缩放为 (1, 1)
            nn.Conv2d(32, 1, kernel_size=(1, 1), bias=False)  # 输出为1
        ).cuda()

        # 初始化卷积层的权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.01)

    def forward(self, x, domain_label=0, alpha=0.1):
        # 应用GradReverse反向传播
        x = GradReverse.apply(x, alpha)
        x = self.reducer(x)
        x = torch.flatten(x, 1)

        # 根据domain_label来计算损失
        if domain_label == 0:  # yuanyu
            domain_l = torch.zeros(x.size()).float().cuda()
            loss = sigmoid_focal_loss_jit(x, domain_l, alpha=0.25, gamma=2, reduction="mean")
        else:  # mubiaoyu
            domain_l = torch.ones(x.size()).float().cuda()
            loss = sigmoid_focal_loss_jit(x, domain_l, alpha=0.25, gamma=2, reduction="mean")

        return {"loss_spectral_d": loss}