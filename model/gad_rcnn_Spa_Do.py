# Copyright (c) Facebook, Inc. and its affiliates.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['toolbar'] = 'None'
import logging
import pdb
import numpy as np
from typing import Dict, List, Optional, Tuple
import torch
from torch import nn
import scipy.io
import scipy.io as sio
from detectron2.config import configurable
from detectron2.data.detection_utils import convert_image_to_rgb
from detectron2.structures import ImageList, Instances
from detectron2.utils.events import get_event_storage
from detectron2.utils.logger import log_first_n
from detectron2.modeling.da_modules.image_level_discriminators import Discriminator

from detectron2.modeling.backbone import Backbone, build_backbone
from detectron2.modeling.postprocessing import detector_postprocess
from detectron2.modeling.proposal_generator import build_proposal_generator
from detectron2.modeling.roi_heads import build_roi_heads
# from .build import META_ARCH_REGISTRY
from detectron2.modeling import META_ARCH_REGISTRY, build_model
import torch.nn.functional as F
__all__ = ["GAD_Spa_Do_GeneralizedRCNN_", "GAD_Spa_Do_ProposalNetwork"]
import cv2
from datetime import datetime
from sklearn.decomposition import PCA
from model.Loss_Spectral_calibration import spectral_match_loss_all_classes
import torch.nn.functional as F
from model.Discriminator import SpectralDiscriminator
from detectron2.structures import Boxes
from scipy.io import savemat
import glob
def to_numpy_recursive(obj):
    """
    递归地将对象中的 torch.Tensor (包括GPU) 转成 numpy 数组
    """
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy()
    elif isinstance(obj, dict):
        return {k: to_numpy_recursive(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_numpy_recursive(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(to_numpy_recursive(v) for v in obj)
    else:
        return obj




class StablePCAReducer(nn.Module):
    """
    将 HSI (B,C,H,W) 使用固定 PCA 投影到 3 通道，并允许一个小的可学习残差：
        y = (W0 + α * ΔW) @ (x - mu)
    - W0, mu 来自离线 PCA（numpy 加载）
    - α 很小（如 0.05），可设为常数或可学习的标量（默认常数）
    - 可选 simplex 约束：将 (W0 + ΔW) 通过 softmax 投到概率单纯形上，保证非负&和为1（更物理）
    """
    def __init__(self,
                 W0_np,        # numpy array, shape (3, C)
                 mu_np,        # numpy array, shape (C,)
                 finetune_scale=0.05,   # α，小残差门控系数
                 learn_alpha=False,     # α 是否可学习
                 use_simplex=False,     # 是否做非负&和为1的约束
                 eps=1e-6):
        super().__init__()
        W0 = torch.from_numpy(W0_np).float()          # (3, C)
        mu = torch.from_numpy(mu_np).float()          # (C,)

        # 注册为 buffer（不参与梯度），保持固定 PCA
        self.register_buffer("W0", W0)               # (3, C)
        self.register_buffer("mu", mu)               # (C,)
        self.eps = eps
        self.use_simplex = use_simplex

        # 残差 ΔW，可学习；初始化为 0
        self.deltaW = nn.Parameter(torch.zeros_like(W0))  # (3, C)

        # α：常量或可学习标量（用 sigmoid 保持在 [0, finetune_scale]）
        if learn_alpha:
            # 初始化很小，保证一开始几乎就是纯 PCA
            self._alpha_logit = nn.Parameter(torch.logit(torch.tensor(0.1)))  # ≈0.1
            self.register_buffer("_alpha_max", torch.tensor(float(finetune_scale)))
            self.alpha_is_learnable = True
        else:
            self.register_buffer("alpha_const", torch.tensor(float(finetune_scale)))
            self.alpha_is_learnable = False

    def effective_alpha(self):
        if self.alpha_is_learnable:
            # α = α_max * sigmoid(logit)
            return self._alpha_max * torch.sigmoid(self._alpha_logit)
        else:
            return self.alpha_const

    def _mixing_weights(self):
        """
        生成最终的权重矩阵 Weff: (3, C)
        - 如果 use_simplex=True：做非负&和为1约束，物理可解释为"谱带加权平均"
        - 否则：直接线性相加 W0 + α*ΔW，并用一个小的范数约束（通过 tanh 限幅）
        """
        alpha = self.effective_alpha()

        if self.use_simplex:
            # 将 (W0 + α*ΔW) 经 softmax 到 simplex：每个输出通道对 C 个波段是一个概率分布
            logits = self.W0 + alpha * self.deltaW
            # 数值稳定：减去每行最大值
            logits = logits - logits.max(dim=1, keepdim=True)[0]
            W = torch.softmax(logits, dim=1)  # (3, C), 每行和为1、非负
        else:
            # 线性 + 限幅（避免 ΔW 爆）
            W = self.W0 + alpha * torch.tanh(self.deltaW)
            # 可选：按行做 L2 归一化，避免能量漂移太大
            row_norm = (W.pow(2).sum(dim=1, keepdim=True) + self.eps).sqrt()
            W = W / row_norm

        return W  # (3, C)

    def forward(self, x):
        """
        x: (B, C, H, W)
        输出: (B, 3, H, W)
        """
        B, C, H, W = x.shape
        # 中心化：x - mu
        x_center = x - self.mu.view(1, C, 1, 1)

        # 权重 (3, C) → (3, C, 1, 1) 作为 1x1 卷积核
        W = self._mixing_weights().view(3, C, 1, 1)

        # 线性投影
        y = F.conv2d(x_center, W, bias=None, stride=1, padding=0)  # (B,3,H,W)
        return y


def robust_minmax(x, eps=1e-6):
    # x: (B,1,H,W)
    # 每张图做 min-max，避免被极端值拖垮
    x = x.clamp_min(0)  # 如果你已对残差取绝对值，这句可省
    x_min = x.amin(dim=(2,3), keepdim=True)
    x_max = x.amax(dim=(2,3), keepdim=True)
    return (x - x_min) / (x_max - x_min + eps)

class ResidualSpectralAttention(nn.Module):
    """
    输入：残差立方体 (B,270,H,W)
    输出：对齐到各 FPN 层的注意力并进行门控
    """
    def __init__(self, mode="affine", alpha=1.0, aggregator="l2",
                 learnable=False, detach_residual=True, smooth_ks=3):
        super().__init__()
        assert mode in ["affine", "gate"]
        assert aggregator in ["l2", "meanabs", "var", "learned"]
        self.mode = mode
        self.alpha = alpha
        self.aggregator = aggregator
        self.detach_residual = detach_residual
        self.smooth = smooth_ks if smooth_ks and smooth_ks > 1 else None

        # 可学习聚合：1x1 从 270→1（带正权重，稳定）
        if aggregator == "learned":
            self.reduce = nn.Conv2d(270, 1, kernel_size=1, bias=False)
            if not learnable:
                for p in self.reduce.parameters():
                    p.requires_grad = False
        else:
            self.reduce = None

    def _aggregate(self, R):
        """
        R: (B,270,H,W) -> A: (B,1,H,W)
        """
        if self.detach_residual:
            R = R.detach()
        # 统一先取绝对值：强调“偏差强度”
        Rabs = R.abs()

        if self.aggregator == "l2":
            A = torch.sqrt((Rabs ** 2).sum(dim=1, keepdim=True) + 1e-6)
        elif self.aggregator == "meanabs":
            A = Rabs.mean(dim=1, keepdim=True)
        elif self.aggregator == "var":
            # 方差对“多带异常”更敏感
            mu = Rabs.mean(dim=1, keepdim=True)
            A = ((Rabs - mu) ** 2).mean(dim=1, keepdim=True)
        elif self.aggregator == "learned":
            A = self.reduce(Rabs)  # (B,1,H,W)
        else:
            raise ValueError("unknown aggregator")

        # 可选平滑（抑制棋盘格/插值伪影）
        if self.smooth:
            pad = self.smooth // 2
            A = F.avg_pool2d(A, kernel_size=self.smooth, stride=1, padding=pad)

        # 鲁棒归一化到[0,1]
        A = robust_minmax(A)
        return A

    def forward(self, fpn_feats: dict, residual_cube: torch.Tensor):
        """
        fpn_feats: {'p2':(B,C,H2,W2), 'p3':..., 'p4':..., 'p5':...}
        residual_cube: (B,270,H,W)
        return: 同键的门控后特征
        """
        A0 = self._aggregate(residual_cube)
        out = {}
        for k, P in fpn_feats.items():
            B, C, H, W = P.shape
            A = F.interpolate(A0, size=(H, W), mode='bilinear', align_corners=False)  # (B,1,H,W)
            gate = torch.sigmoid(self.alpha * A)
            if self.mode == "gate":
                out[k] = P * gate
            else:  # affine
                out[k] = P * (1.0 + gate)
        return out



class SpectralSmooth(nn.Module):
    def __init__(self, ksize=5, sigma=1.5):
        super().__init__()
        half = ksize // 2
        xs = torch.arange(-half, half+1, dtype=torch.float32)
        w = torch.exp(-0.5*(xs/sigma)**2); w = w / w.sum()
        self.register_buffer('w', w.view(1,1,ksize))
        self.pad = half
    def forward(self, x):  # [B,C,H,W]
        B,C,H,W = x.shape
        seq = x.permute(0,2,3,1).reshape(-1,1,C)
        y = F.conv1d(seq, self.w, padding=self.pad)
        return y.reshape(B,H,W,C).permute(0,3,1,2)



def build_rbf_basis(wavelengths, K=16, sigma=None, device='cuda'):
    """
    wavelengths: 1D tensor [C], 例如 linspace(400, 1000, C)
    返回 B: [C, K]
    """
    C = wavelengths.numel()
    wl = wavelengths.view(C, 1).to(device)  # [C,1]
    centers = torch.linspace(wl.min(), wl.max(), steps=K, device=device).view(1, K)  # [1,K]
    if sigma is None:
        sigma = (wl.max() - wl.min()) / K * 1.5
    phi = torch.exp(-0.5 * ((wl - centers) / sigma)**2)           # [C,K]
    phi = phi / (phi.sum(dim=0, keepdim=True) + 1e-8)             # 每个基底归一
    return phi  # B

class RBFHSIDecoder(nn.Module):
    """
    输入 RGB 特征（或图像）-> 预测系数 A -> 用固定 RBF 基底 B 重建 HSI
    """
    def __init__(self, in_ch=3, K=16, C=270, wavelengths=None, sigma_scale=1.5):
        super().__init__()
        self.K, self.C = K, C
        self.sigma_scale = sigma_scale
        if wavelengths is None:
            wavelengths = torch.linspace(400., 1000., steps=C)
        self.register_buffer('wavelengths', wavelengths)
        self.coeff_head = nn.Conv2d(in_ch, K, kernel_size=1, bias=True)
        # Softplus 保证非负，稳定贴合先验；也可改 Sigmoid 让值在[0,1]
        self.softplus = nn.Softplus(beta=1.0)
        # B 在 forward 里按当前设备生成/缓存
        self._B = None

    def _get_B(self, x):
        if (self._B is None) or (self._B.device != x.device):
            # 使用 sigma_scale 计算 sigma
            wl = self.wavelengths.to(x.device)
            sigma = (wl.max() - wl.min()) / self.K * self.sigma_scale
            self._B = build_rbf_basis(wl, K=self.K, sigma=sigma, device=x.device)  # [C,K]
        return self._B

    def forward(self, rgb_like):            # [B,3,H,W] 或上游特征的3通道版本
        A = self.softplus(self.coeff_head(rgb_like))            # [B,K,H,W]
        B = self._get_B(rgb_like)                               # [C,K]
        # 线性重建：bchw = ck ⊗ bkhw
        hsi_hat = torch.einsum('ck,bkhw->bchw', B, A)           # [B,C,H,W]
        return hsi_hat, A                                       # 返回 A 以便额外正则


def _open_uniform_knot_vector(num_ctrl: int, degree: int):
    """开放均匀结点向量，长度 = num_ctrl + degree + 1，范围[0,1]."""
    K = num_ctrl
    p = degree
    n_knots = K + p + 1
    knots = torch.zeros(n_knots, dtype=torch.float32)
    # 端点重复 p+1 次
    knots[:p+1] = 0.0
    knots[-(p+1):] = 1.0
    if K - p - 1 > 0:  # 内部结点均匀分布在(0,1)
        interior = torch.linspace(0, 1, steps=K - p, dtype=torch.float32)[1:-1]
        knots[p+1: p+1+len(interior)] = interior
    return knots  # [K+p+1]

@torch.no_grad()
def build_bspline_basis(wavelengths: torch.Tensor, K: int, degree: int = 3, device=None):
    """
    wavelengths: [C] 真实波长（任意等/不等间隔）→ 先归一化到[0,1]
    返回 B: [C, K] 的三次B样条基底
    """
    if device is None:
        device = wavelengths.device
    wl = wavelengths.to(device).float()
    C = wl.numel()
    # 归一化到[0,1]
    wl01 = (wl - wl.min()) / (wl.max() - wl.min() + 1e-12)  # [C]

    p = degree
    knots = _open_uniform_knot_vector(K, p).to(device)       # [K+p+1]

    # 基函数 N_{i,0}
    # 注意右端点包含：让最后一个点落到最后区间
    Cidx = wl01.unsqueeze(1)                                 # [C,1]
    t_i   = knots[:-1].unsqueeze(0)                          # [1,K+p]
    t_ip1 = knots[1:].unsqueeze(0)                           # [1,K+p]

    N = ((Cidx >= t_i) & (Cidx < t_ip1)).float()             # [C, K+p]
    # 让 x=1 精确落在最后一个基函数上
    N[-1, -1] = 1.0

    # Cox–de Boor 递推到阶 p
    for r in range(1, p+1):
        # i 从 0 到 K+p-1-r
        denom1 = (knots[r: -1] - knots[:-(r+1)]).unsqueeze(0)  # [1, K+p-r]
        denom2 = (knots[r+1:] - knots[1:-(r)]).unsqueeze(0)    # [1, K+p-r]
        term1 = 0.0
        term2 = 0.0
        if denom1.numel() > 0:
            coef1 = (Cidx - knots[:-(r+1)].unsqueeze(0)) / (denom1 + 1e-12)  # [C, K+p-r]
            term1 = coef1 * N[:, :-(1)].clone()[:, :coef1.shape[1]]
        if denom2.numel() > 0:
            coef2 = (knots[r+1:].unsqueeze(0) - Cidx) / (denom2 + 1e-12)     # [C, K+p-r]
            term2 = coef2 * N[:, 1:].clone()[:, :coef2.shape[1]]
        N = term1 + term2  # [C, K+p-r]

    # 递推结束后，列数应为 K
    B = N[:, :K]                                              # [C, K]
    # 数值清理
    B = torch.clamp(B, min=0.0)
    row_sum = B.sum(dim=1, keepdim=True) + 1e-12
    B = B / row_sum                                           # 每个波长处基函数求和为1
    return B  # [C, K]

# ---------- Decoder ----------
class BSplineHSIDecoder(nn.Module):
    """
    输入 RGB 特征（或图像）-> 预测系数 A -> B-spline 基底 B 重建 HSI
    - degree: 核心是三次(3)，可改 2/4
    - K: 控制点/基函数数目（越大越细致；32~64 常见）
    """
    def __init__(self, in_ch=3, K=32, C=270, degree=3, wavelengths=None,
                 nonneg='softplus', normalize_coeff=False):
        super().__init__()
        self.K, self.C, self.degree = K, C, degree
        if wavelengths is None:
            wavelengths = torch.linspace(400., 1000., steps=C)
        self.register_buffer('wavelengths', wavelengths.float())
        self.coeff_head = nn.Conv2d(in_ch, K, kernel_size=1, bias=True)

        if nonneg == 'softplus':
            self._act = nn.Softplus(beta=1.0)
        elif nonneg == 'sigmoid':
            self._act = nn.Sigmoid()
        elif nonneg is None:
            self._act = nn.Identity()
        else:
            raise ValueError("nonneg ∈ {'softplus','sigmoid', None}")

        self.normalize_coeff = normalize_coeff  # 若为True，对通道K做softmax归一
        self._B = None  # 缓存 B 基矩阵

    def _get_B(self, x):
        if (self._B is None) or (self._B.device != x.device):
            self._B = build_bspline_basis(
                self.wavelengths.to(x.device), K=self.K, degree=self.degree, device=x.device
            )  # [C,K]
        return self._B

    def forward(self, rgb_like):        # [B, in_ch, H, W]
        A = self._act(self.coeff_head(rgb_like))              # [B,K,H,W]
        if self.normalize_coeff:
            A = torch.softmax(A, dim=1)                       # 系数加单纯形约束（可选）
        B = self._get_B(rgb_like)                             # [C,K]
        hsi_hat = torch.einsum('ck,bkhw->bchw', B, A)         # [B,C,H,W]
        return hsi_hat, A



def _as_float32_image_list(img_list):
    # ImageList 不会就地改 dtype，重新构造
    return ImageList(img_list.tensor.float(), img_list.image_sizes)





def safe_gate(features, f_sal,
                              alpha=(1.0, 0.5, 0.25, 0.125),
                              clamp_nonneg=True,  # 只增强：将 S 截到 >=0
                              s_max=1.0):         # 可选：限制 S 的上界，防止爆
    # p2
    S2 = F.interpolate(f_sal, size=features['p2'].shape[2:], mode='bilinear', align_corners=False)
    if clamp_nonneg: S2 = S2.clamp_min(0)
    if s_max is not None: S2 = S2.clamp(max=s_max)
    features['p2'] = features['p2'] * (alpha[0] * S2) + features['p2']  # = features * (1 + α S)

    # p3
    S3 = F.interpolate(f_sal, size=features['p3'].shape[2:], mode='bilinear', align_corners=False)
    if clamp_nonneg: S3 = S3.clamp_min(0)
    if s_max is not None: S3 = S3.clamp(max=s_max)
    features['p3'] = features['p3'] * (alpha[1] * S3) + features['p3']

    # p4
    S4 = F.interpolate(f_sal, size=features['p4'].shape[2:], mode='bilinear', align_corners=False)
    if clamp_nonneg: S4 = S4.clamp_min(0)
    if s_max is not None: S4 = S4.clamp(max=s_max)
    features['p4'] = features['p4'] * (alpha[2] * S4) + features['p4']

    # p5（如需）
    if 'p5' in features:
        S5 = F.interpolate(f_sal, size=features['p5'].shape[2:], mode='bilinear', align_corners=False)
        if clamp_nonneg: S5 = S5.clamp_min(0)
        if s_max is not None: S5 = S5.clamp(max=s_max)
        features['p5'] = features['p5'] * (alpha[3] * S5) + features['p5']

    return features

def sam_batch(hsi, prior_spectrum):
    """
    批量计算高光谱图像与多个先验光谱的谱角相似度。

    hsi: 高光谱图像，(batchsize, C, H, W)
    prior_spectrum: 先验光谱，(C, number)

    返回: 与每个先验光谱的谱角相似度，(batchsize, number, H, W)
    """
    # 归一化 hsi 和 prior_spectrum
    hsi_norm = hsi / (torch.norm(hsi, dim=1, keepdim=True) + 1e-6)  # (batchsize, C, H, W)
    prior_norm = prior_spectrum / (torch.norm(prior_spectrum, dim=0, keepdim=True) + 1e-6)  # (C, number)

    # 计算余弦相似度：hsi 和 prior_spectrum 是 (batchsize, C, H, W) 和 (C, number)，
    # 所以可以使用矩阵乘法（内积）来计算每个像素与每个先验光谱的相似度
    cosine_similarity = torch.einsum('bchw,cd->bdhw', hsi_norm, prior_norm)  # (batchsize, number, H, W)

    # 使用 arccos 计算谱角，注意范围在 [0, π] 内
    sam = torch.acos(torch.clamp(cosine_similarity, min=-1.0, max=1.0))

    return sam


def generate_saliency_maps(HSI, prior_spectrum, tau: float = 0.1, eps: float = 1e-6):
    """
    返回“匹配度”显著图，值越大表示越接近先验（用 softmin 将较小谱角映射为较大权重）
    """
    # 先算谱角 (B, K, H, W)
    angles = sam_batch(HSI, prior_spectrum)  # 角度越小越好
    min_angle = angles.min(dim=1).values  # (B,H,W)
    sal = 1.0 - (min_angle /  torch.pi)       # 角度小→sal大
    return sal


def get_gt_y(gt_instances, image_size):
    """
    从 gt_instances 中根据 bbox 提取出显著性图 Y
    Args:
        gt_instances (list[Instances]): 包含多个 Instances 对象的列表
        image_size (tuple): 图像的高和宽 (H, W)

    Returns:
        Y (Tensor): 对应的显著性图 (B, 1, H, W)，其中 B 为批大小，H 和 W 为图像高度和宽度
    """
    # 获取图像的高度和宽度
    B, H, W = image_size
    # 获取第一个实例的设备信息，假设所有实例在同一设备上
    device = gt_instances[0].gt_boxes.device

    # 初始化显著性图 Y
    Y = torch.zeros(B, 1, H, W, device=device)

    # 遍历每个实例（每个图像对应一个 Instances 对象）
    for b in range(B):
        instance = gt_instances[b]  # 获取当前图像的 Instances 对象
        gt_boxes = instance.gt_boxes.tensor  # (num_instances, 4) -> (x1, y1, x2, y2)
        gt_classes = instance.gt_classes  # 获取类别标签

        # 遍历每个实例的 bbox
        for i in range(gt_boxes.size(0)):
            x1, y1, x2, y2 = gt_boxes[i].int()

            # 确保 bounding box 在图像的边界内
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(W - 1, x2)
            y2 = min(H - 1, y2)

            # 设置显著性图中的对应区域为1
            Y[b, 0, y1:y2 + 1, x1:x2 + 1] = 1.0  # 给 bounding box 区域赋值为 1

    return Y


    # 输出层 out_mu
    nn.init.xavier_uniform_(self.out_mu.weight, gain=1.0)
    nn.init.zeros_(self.out_mu.bias)

    # 输出层 out_logvar —— 初始 logvar 不宜太大，设成接近 0（即方差=1）
    nn.init.xavier_uniform_(self.out_logvar.weight, gain=0.01)
    nn.init.constant_(self.out_logvar.bias, 0.0)


class SaliencyHead(nn.Module):
    def __init__(self, in_channels: int, spec_planes: int = 32,
                 fuse_hidden: int = 16, logvar_clamp=(-8.0, 4.0)):
        super().__init__()
        self.C = in_channels
        self.logvar_min, self.logvar_max = logvar_clamp

        # 像素级光谱混合：等价于 1x1xC 的卷积，但不会产生 (B,P,C,H,W) 激活
        self.spec_mlp = nn.Linear(in_channels, spec_planes, bias=False)

        self.fuse = nn.Sequential(
            nn.Conv2d(spec_planes, fuse_hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(fuse_hidden),
            nn.SiLU(inplace=True),
        )
        self.out_mu = nn.Sequential(nn.Conv2d(fuse_hidden, 1, kernel_size=1),)

        self.out_logvar = nn.Conv2d(fuse_hidden, 1, kernel_size=1)
        self.init_weights()

    def init_weights(self):
        # spec_mlp：像素级光谱混合，kaiming_normal 最合适
        nn.init.kaiming_normal_(self.spec_mlp.weight, nonlinearity="linear")

        # fuse conv: Conv2d + SiLU，一般用 kaiming_normal
        for m in self.fuse.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, hsi: torch.Tensor):
        B, C, H, W = hsi.shape
        assert C == self.C

        x = hsi.permute(0, 2, 3, 1).contiguous().view(-1, C)     # (B*H*W, C)
        f_spec = self.spec_mlp(x).view(B, H, W, -1).permute(0, 3, 1, 2).contiguous()  # (B,P,H,W)

        f = self.fuse(f_spec)

        S_mu_logits = self.out_mu(f)
        S_logvar = self.out_logvar(f)
        if self.logvar_min is not None or self.logvar_max is not None:
            S_logvar = torch.clamp(S_logvar, self.logvar_min, self.logvar_max)
        return S_mu_logits, S_logvar


def hetero_bce_loss(mu_logits, logvar, target, eps=1e-6, clamp_s=(-5.0, 5.0)):
    """
    mu_logits: (B,1,H,W) 作为 logits（未过sigmoid）
    logvar   : (B,1,H,W) 预测 log-variance
    target   : (B,1,H,W) in {0,1}
    L = exp(-s) * BCEWithLogits + s, 其中 s=clamp(logvar)
    """
    target = target.clamp_(0.0, 1.0)
    s = torch.clamp(logvar, clamp_s[0], clamp_s[1])
    bce = F.binary_cross_entropy_with_logits(mu_logits, target, reduction='none')
    inv_var = torch.exp(-s)
    loss_map = inv_var * bce + s
    loss_map = torch.nan_to_num(loss_map, nan=0.0, posinf=1e4, neginf=0.0)
    return loss_map.mean()

class ConvBlock(nn.Module):
    """Conv(3x3, same padding) + Norm + ReLU"""
    def __init__(self, in_ch, out_ch, use_groupnorm=False):
        super().__init__()
        Norm = (lambda c: nn.GroupNorm(num_groups=16, num_channels=c)) if use_groupnorm \
               else (lambda c: nn.BatchNorm2d(c))
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            Norm(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class AutoencoderReconstructorSkip(nn.Module):
    """
    对称的编码器-解码器，通道降维→升维；每一级有 U-Net 式跳连（concat 后再 3x3 融合）
    - 仅通道维度变化，H,W 恒定（无池化/上采样）
    - 输入输出形状: (B, in_ch, H, W) -> (B, in_ch, H, W)
    """
    def __init__(
        self,
        in_ch: int = 270,
        widths: List[int] = [128],   # 编码路径逐级通道
        bottleneck_ch: int = 64,          # 瓶颈通道
        use_groupnorm: bool = False,
        final_activation: str = None      # "sigmoid"/"tanh"/"relu"/None
    ):
        super().__init__()
        self.in_ch = in_ch
        self.widths = list(widths)
        self.bottleneck_ch = bottleneck_ch

        # ------ Encoder ------
        enc = []
        prev = in_ch
        for w in self.widths:
            enc.append(ConvBlock(prev, w, use_groupnorm))
            prev = w
        self.encoder = nn.ModuleList(enc)

        # ------ Bottleneck ------
        self.bottleneck = ConvBlock(prev, bottleneck_ch, use_groupnorm)
        prev = bottleneck_ch

        # ------ Decoder ------
        # 反向恢复：每一级把当前特征与对应 encoder 特征 concat，
        # 通道会变成 (prev + skip_ch)，用 ConvBlock 融合到目标 w
        dec = []
        fuse = []
        for w in reversed(self.widths):
            # 融合 conv： (prev + w) -> w
            fuse.append(ConvBlock(prev + w, w, use_groupnorm))
            # 再接一个细化 conv： w -> w  （可选，保留表征能力）
            dec.append(ConvBlock(w, w, use_groupnorm))
            prev = w
        self.fuse_blocks = nn.ModuleList(fuse)  # 与 skip 拼接后的融合
        self.decoder = nn.ModuleList(dec)

        # ------ Output head ------
        self.head = nn.Conv2d(prev, in_ch, kernel_size=3, padding=1, bias=True)

        # ------ Optional final activation ------
        act = (final_activation or "").lower()
        if act == "sigmoid":
            self.final_act = nn.Sigmoid()
        elif act == "tanh":
            self.final_act = nn.Tanh()
        elif act == "relu":
            self.final_act = nn.ReLU(inplace=True)
        else:
            self.final_act = nn.Identity()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # 编码：收集每一级的特征作为 skip
        skips = []
        h = x
        for enc_block in self.encoder:
            h = enc_block(h)
            skips.append(h)

        # 瓶颈
        h = self.bottleneck(h)

        # 解码：反向取 skip，concat 后融合
        for fuse_block, dec_block, skip in zip(self.fuse_blocks, self.decoder, reversed(skips)):
            h = torch.cat([h, skip], dim=1)   # 通道拼接
            h = fuse_block(h)                 # 融合到目标通道
            h = dec_block(h)                  # 细化

        # 输出到原始通道
        out = self.head(h)
        out = self.final_act(out)
        return out




def calc_mean_std(x):
    batch_size, channels = x.size()[:2]
    x = x.view(batch_size, channels, -1)
    mean = torch.mean(x, dim=2).view(batch_size, channels, 1, 1)
    std = torch.std(x, dim=2).view(batch_size, channels, 1, 1)
    return mean, std


def downsample_for_spectral(x, factor=2):
    # x: (B, C, H, W)
    H, W = x.shape[-2:]
    Hs, Ws = (max(1, H // factor), max(1, W // factor))
    return F.interpolate(x, size=(Hs, Ws), mode='bilinear', align_corners=False)

# AdaIN层
class AdaIN(nn.Module):
    def __init__(self):
        super(AdaIN, self).__init__()

    def forward(self, content, style):
        size = content.size()
        content_mean, content_std = calc_mean_std(content)
        style_mean, style_std = calc_mean_std(style)
        normalized_content = (content - content_mean.expand(size)) / ( content_std.expand(size) + 1e-5)
        output = normalized_content * style_std.expand(size)  + style_mean.expand(size)
        if torch.isnan(output).any():
            raise RuntimeError("AdaIN 输出包含 NaN")
        if torch.isinf(output).any():
            raise RuntimeError("AdaIN 输出包含 Inf!")
        return output



def normalize_batchwise_zscore(tensor: torch.Tensor) -> torch.Tensor:

    B = tensor.size(0)
    # 计算每个样本的均值和标准差
    mean_vals = tensor.view(B, -1).mean(dim=1).view(B, 1, 1, 1)
    std_vals = tensor.view(B, -1).std(dim=1, unbiased=False).view(B, 1, 1, 1)
    # 防止除以0
    eps = 1e-6
    normalized = (tensor - mean_vals) / (std_vals + eps)
    return normalized



def normalize(arr):
    min_val = np.min(arr)
    max_val = np.max(arr)
    if max_val == min_val:  # 防止全为同一值的情况
        return np.zeros_like(arr)
    normalized_arr = (arr - min_val) / (max_val - min_val)
    return normalized_arr


def plot_tensor(input_tensor):
    """
    输入可以是 (C, H, W) 或 (H, W) 或 (1, H, W)，输出归一化可视化图像
    """
    tensor = input_tensor.detach().cpu()
    print(f"Tensor shape: {tensor.shape}")  # 添加调试信息
    # 确保是至少 2D 的
    if tensor.dim() == 0:
        raise ValueError("Input tensor must be at least 2D.")
    # 保证 tensor 是 numpy 的 H x W 或 H x W x C 格式
    if tensor.dim() == 2:
        img_np = tensor.numpy()
    elif tensor.dim() == 3:
        if tensor.shape[0] == 1 or tensor.shape[0] == 3:
            # 假设是 C x H x W
            tensor = tensor.permute(1, 2, 0)
        img_np = tensor.numpy()
    else:
        raise ValueError(f"Unsupported tensor dimension: {tensor.shape}")

    # 检查尺寸合法性
    if img_np.shape[0] == 0 or img_np.shape[1] == 0:
        raise ValueError(f"Image height and width must be > 0, got shape {img_np.shape}")

    # 归一化
    img_np = normalize(img_np) * 255
    img_np = img_np.astype(np.int64)

    # 时间戳保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 可视化保存
    plt.close('all')
    plt.figure()
    if img_np.ndim == 2:
        plt.imshow(img_np, cmap='gray')
    else:
        plt.imshow(img_np)
    plt.axis('off')
    plt.savefig(f"rgb_{timestamp}.png", dpi=300, bbox_inches='tight', pad_inches=0)
    plt.savefig(f"rgb_{timestamp}.pdf", dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()




def norm_by_mean_std(x, mean, std):
    # x: (B,C,H,W); mean/std: list/tuple/tensor of length C or length 1
    mean = torch.as_tensor(mean, dtype=x.dtype, device=x.device)
    std  = torch.as_tensor(std,  dtype=x.dtype, device=x.device)
    if mean.ndim == 1:
        if mean.numel() == 1:
            mean = mean.repeat(x.shape[1])
        assert mean.numel() == x.shape[1], f"mean channels {mean.numel()} != {x.shape[1]}"
        mean = mean.view(1, -1, 1, 1)
    if std.ndim == 1:
        if std.numel() == 1:
            std = std.repeat(x.shape[1])
        assert std.numel() == x.shape[1], f"std channels {std.numel()} != {x.shape[1]}"
        std = std.view(1, -1, 1, 1)
    return (x - mean) / (std.clamp_min(1e-6))


def tv1_spectral(x):  # [B,C,H,W]
    return (x[:,1:]-x[:,:-1]).abs().mean()
def tv2_spectral(x):
    return (x[:,2:] - 2*x[:,1:-1] + x[:,:-2]).abs().mean()


def spectral_smooth_losses(x):
    # 展平空间维
    x = x.view(x.size(0), x.size(1), -1)  # (N,B,P)
    d1 = x[:, 1:, :] - x[:, :-1, :]
    d2 = x[:, 2:, :] - 2*x[:, 1:-1, :] + x[:, :-2, :]
    L_diff = (d1**2).mean()
    L_curv = (d2**2).mean()
    L_tv   = d1.abs().mean()
    return L_diff + L_curv + L_tv

import copy
from detectron2.checkpoint import DetectionCheckpointer
@META_ARCH_REGISTRY.register()
class GAD_Spa_Do_GeneralizedRCNN_(nn.Module):
    """
    Generalized R-CNN. Any models that contains the following three components:
    1. Per-image feature extraction (aka backbone)
    2. Region proposal generation
    3. Per-region feature extraction and prediction
    """

    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        # backbone_gad: Backbone,
        # backbone_ctf: Backbone,
        proposal_generator: nn.Module,
        roi_heads: nn.Module,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        input_format: Optional[str] = None,
        vis_period: int = 0,
        cfg=None,
    ):
        """
        Args:
            backbone: a backbone module, must follow detectron2's backbone interface
            proposal_generator: a module that generates proposals using backbone features
            roi_heads: a ROI head that performs per-region computation
            pixel_mean, pixel_std: list or tuple with #channels element, representing
                the per-channel mean and std to be used to normalize the input image
            input_format: describe the meaning of channels of input. Needed by visualization
            vis_period: the period to run visualization. Set to 0 to disable.
        """
        super().__init__()
        # self.GAD= GAD()
        self.cfg = cfg
        self.adaIN_gad = AdaIN()
        self.discriminator_spatial = Discriminator(256)
        self.backbone = backbone
        self.proposal_generator = proposal_generator
        self.roi_heads = roi_heads
        self.input_format = input_format
        self.vis_period = vis_period
        # self.band = [169, 219, 269]
        self.band = [80, 150, 240]
        self.alpha = 20.0            # 温度，越大越偏向“最小值”（更尖锐）
        self.pixel_cap = 500
        # self.spectral_band = 270
        self.reconstructor = AutoencoderReconstructorSkip(in_ch=3, bottleneck_ch=16, widths=[32], final_activation=None)
        dev = next(self.parameters()).device if any(True for _ in self.parameters()) else torch.device("cpu")
        # self.PIXEL_MEAN=[123.675, 116.28, 103.53]
        # self.PIXEL_STD=[58.395, 57.12, 57.375]

        # self.expand_band = BSplineHSIDecoder(in_ch=3, K=32, C=270)
        
        if cfg is not None and hasattr(cfg, 'DATASETS'):
            source_name = cfg.DATASETS.TRAIN[0] if cfg.DATASETS.TRAIN else ""
            target_name = cfg.DATASETS.TRAIN[1] if len(cfg.DATASETS.TRAIN) > 1 else ""
            is_simd2m2sodai = "SIMD" in source_name.upper() and "M2SODAI" in target_name.upper()
            if is_simd2m2sodai:
                C_target = 127
            else:
                C_target = 270  # 默认 LWP2.0
        else:
            # 如果没有 cfg，fallback 到自动推断
            w_files = sorted(glob.glob("./pca_out/target_W0_3x*.npy"))
            m_files = sorted(glob.glob("./pca_out/target_mu_*.npy"))
            if len(w_files) == 1 and len(m_files) == 1:
                W0 = np.load(w_files[0])
                C_target = W0.shape[1]
            else:
                C_target = 270  # 默认值
        
        # W0 = np.load("./pca_out/target_W0_3x270.npy")  # shape (3, C)
        # mu = np.load("./pca_out/target_mu_270.npy")  # shape (C,)
        # 加载对应的 PCA 文件
        W0 = np.load(f"./pca_out/target_W0_3x{C_target}.npy")
        mu = np.load(f"./pca_out/target_mu_{C_target}.npy")
        self.reduce_band = StablePCAReducer(
            W0_np=W0,
            mu_np=mu,
            finetune_scale=0.05,  # α，越小越稳，0.02~0.1 之间调
            learn_alpha=False,  # 先固定 α，后面也可开成 True
            use_simplex=False  # 若想要非负&和为1的物理约束，设 True
        )
        self.spectral_band = C_target
        self.smoother =  SpectralSmooth(ksize=5, sigma=1.5)
        # 从 cfg 读取 RBF K 和 sigma_scale，如果没有则使用默认值
        rbf_k = cfg.MODEL.RBF_K if (cfg is not None and hasattr(cfg.MODEL, 'RBF_K')) else 48
        sigma_scale = cfg.MODEL.RBF_SIGMA_SCALE if (cfg is not None and hasattr(cfg.MODEL, 'RBF_SIGMA_SCALE')) else 1.5
        self.expand_band = RBFHSIDecoder(in_ch=3, K=rbf_k, C=self.spectral_band, sigma_scale=sigma_scale)
        self.spectral_head = SaliencyHead(in_channels= self.spectral_band, spec_planes = 32, fuse_hidden= 16).to(dev)
        self.r_att = ResidualSpectralAttention(mode="affine", alpha=1.0, aggregator="l2",
                                        learnable=False, detach_residual=True, smooth_ks=3)
        # 在 __init__ 里
        self.mu_calib = nn.Conv2d(1, 1, kernel_size=1, bias=True)
        nn.init.ones_(self.mu_calib.weight)  # 初始即恒等映射
        nn.init.zeros_(self.mu_calib.bias)

        self.sample_factor = 2
        if vis_period > 0:
            assert input_format is not None, "input_format is required for visualization!"

        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)
        assert (
            self.pixel_mean.shape == self.pixel_std.shape
        ), f"{self.pixel_mean} and {self.pixel_std} have different shapes!"


    @classmethod
    def from_config(cls, cfg):
        # backbone = build_backbone(cfg)
        # backbone_ctf = build_backbone(cfg)
        # 构建主干
        backbone = build_backbone(cfg)
        # 加载预训练权重
        # DetectionCheckpointer(backbone).load(cfg.MODEL.WEIGHTS)
        #
        # # 深拷贝一份
        # backbone_ctf = copy.deepcopy(backbone)
        return {
            "backbone": backbone,
            # "backbone_ctf": backbone_ctf,
            "proposal_generator": build_proposal_generator(cfg, backbone.output_shape()),
            "roi_heads": build_roi_heads(cfg, backbone.output_shape()),
            "input_format": cfg.INPUT.FORMAT,
            "vis_period": cfg.VIS_PERIOD,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "cfg": cfg,  # 把 cfg 传给 __init__
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def visualize_training(self, batched_inputs, proposals):
        """
        A function used to visualize images and proposals. It shows ground truth
        bounding boxes on the original image and up to 20 top-scoring predicted
        object proposals on the original image. Users can implement different
        visualization functions for different models.

        Args:
            batched_inputs (list): a list that contains input to the model.
            proposals (list): a list that contains predicted proposals. Both
                batched_inputs and proposals should have the same length.
        """
        from detectron2.utils.visualizer import Visualizer

        storage = get_event_storage()
        max_vis_prop = 20

        for input, prop in zip(batched_inputs, proposals):
            img = input["image"]
            img = convert_image_to_rgb(img.permute(1, 2, 0), self.input_format)
            v_gt = Visualizer(img, None)
            v_gt = v_gt.overlay_instances(boxes=input["instances"].gt_boxes)
            anno_img = v_gt.get_image()
            box_size = min(len(prop.proposal_boxes), max_vis_prop)
            v_pred = Visualizer(img, None)
            v_pred = v_pred.overlay_instances(
                boxes=prop.proposal_boxes[0:box_size].tensor.cpu().numpy()
            )
            prop_img = v_pred.get_image()
            vis_img = np.concatenate((anno_img, prop_img), axis=1)
            vis_img = vis_img.transpose(2, 0, 1)
            vis_name = "Left: GT bounding boxes;  Right: Predicted proposals"
            storage.put_image(vis_name, vis_img)
            break  # only visualize one image in a batch



    def forward(self, batched_inputs_source: List[Dict[str, torch.Tensor]], batched_inputs_target: Optional[List[Dict[str, torch.Tensor]]] = None, prior_spectrum: Optional[torch.Tensor] = None):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper` .
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:

                * image: Tensor, image in (C, H, W) format.
                * instances (optional): groundtruth :class:`Instances`
                * proposals (optional): :class:`Instances`, precomputed proposals.

                Other information that's included in the original dicts, such as:

                * "height", "width" (int): the output resolution of the model, used in inference.
                  See :meth:`postprocess` for details.

        Returns:
            list[dict]:
                Each dict is the output for one input image.
                The dict contains one key "instances" whose value is a :class:`Instances`.
                The :class:`Instances` object has the following keys:
                "pred_boxes", "pred_classes", "scores", "pred_masks", "pred_keypoints"
        """
        if not self.training:
            return self.inference(batched_inputs_source)
        images_source = self.preprocess_image(batched_inputs_source)
        images_target = self.preprocess_image(batched_inputs_target)
        data_source_nor_rgb = normalize_batchwise_zscore(images_source.tensor.float())
        data_target_nor_hsi = normalize_batchwise_zscore(images_target.tensor.float())
        # data_target_nor_rgb = data_target_nor_hsi[:, self.band, :, :]
        data_target_nor_rgb = self.reduce_band(data_target_nor_hsi)
        if "instances" in batched_inputs_source[0]:
            gt_instances = [x["instances"].to(self.device) for x in batched_inputs_source]
        else:
            gt_instances = None
        
        if prior_spectrum.shape[1] == 4:   # SIMD2M2SODAI：1类 ship
            class_to_prior = {0: prior_spectrum[:, :3]}
            background_prior = prior_spectrum[:, 3:4]
        else:                               # 原 3 类逻辑
            class1 = prior_spectrum[:, :4]
            class2 = prior_spectrum[:, 4:8]
            class3 = prior_spectrum[:, 8:12]
            class_to_prior = {0: class1, 1: class2, 2: class3}
            # class_to_prior = {} 
            background_prior = prior_spectrum[:, 12:13]


        # class1 = prior_spectrum[:, :4]
        # class2 = prior_spectrum[:, 4:8]
        # class3 = prior_spectrum[:, 8:12]
        # class_to_prior = {
        #     0: class1,  # ship
        #     1: class2,  # car
        #     2: class3,  # long_vehicle
        # }

        # background_prior = prior_spectrum[:, 12:13]


        data_source_nor_hsi, _ = self.expand_band(data_source_nor_rgb)
        # data_source_nor_hsi = self.smoother(data_source_nor_hsi).clamp_(0,1)
        # L_tv = 0.1 * tv1_spectral(data_source_nor_hsi) + 0.05 * tv2_spectral(data_source_nor_hsi)


        B, C, H, W = data_source_nor_hsi.shape
        image_size = (B, H, W)
        loss_spec_total, loss_spec_by_class = spectral_match_loss_all_classes(
            hsi=data_source_nor_hsi,
            gt_instances_list=gt_instances,
            class_to_prior=class_to_prior,
            alpha=self.alpha,
            pixel_subsample=self.pixel_cap,
            reduction="mean",
            per_class_weight=None,  # 或者 {0:1.0, 1:0.5, 2:1.2} 这样配权重
            background_prior=background_prior,
            # viz_save_dir="./zhq_diy",
        )
        # loss_spec_calibration = loss_spec_total + L_tv
        loss_spec_calibration = loss_spec_total

        # data_source_nor_hsi_detach = data_source_nor_hsi.detach()

        data_source_nor_hsi_detach = data_source_nor_hsi


        data_source_rec = self.reconstructor(data_source_nor_rgb)
        data_target_rec = self.reconstructor(data_target_nor_rgb)



        # res_source = data_source_rec - data_source_nor_rgb
        # res_target = data_target_rec - data_target_nor_rgb

        res_source = data_source_nor_rgb - data_source_rec
        res_target = data_target_nor_rgb - data_target_rec

        # pdb.set_trace()
        # x_np = data_source_nor_rgb.detach().cpu().numpy()
        # sio.savemat('source_2_original.mat', {'data': x_np})
        # tensor_rgb_4817_original
        # tensor_hsi_379_w

        loss_recon_source = torch.mean((res_source) ** 2)
        loss_recon_target = torch.mean((res_target) ** 2)



        res_source_spectral_mu, res_source_spectral_logvar = self.spectral_head(data_source_nor_hsi_detach)
        res_target_spectral_mu, _ =  self.spectral_head(data_target_nor_hsi)

        # plot_tensor(sam_map_1[0,0, :, :].squeeze())

        res_source_spectral_mu = self.adaIN_gad(res_source_spectral_mu, res_target_spectral_mu)
        # res_target_spectral_mu = self.adaIN_gad(res_target_spectral_mu, res_source_spectral_mu)
        Y = get_gt_y(gt_instances, image_size = image_size)
        loss_spectral_segment = hetero_bce_loss(res_source_spectral_mu, res_source_spectral_logvar, Y)
        # sam_map = generate_saliency_maps(data_target_nor_hsi, prior_spectrum[:, :12]).unsqueeze(1)
        with torch.no_grad():
            sim = generate_saliency_maps(data_target_nor_hsi, prior_spectrum[:, :12]).unsqueeze(1)  # [B,1,H,W], 大=好
            # #消融实验 单背景
            # B2, _, H2, W2 = res_target_spectral_mu.shape
            # sim = torch.full((B2, 1, H2, W2), 0.5, device=res_target_spectral_mu.device)             # 消融：无类别先验


            sim = sim.clamp(0, 1)

            # 逐像素权重 w：只取 top-p% 最可信像素 + 软权重
            p = 0.2  # 20%
            B, _, H, W = sim.shape
            q = torch.quantile(sim.view(B, -1), 1 - p, dim=1, keepdim=True).view(B, 1, 1, 1)
            mask_hard = (sim >= q).float()
            tau = 0.4
            w_soft = torch.exp(-(1.0 - sim) / tau)
            w = (mask_hard * w_soft)
            # 按图像归一化，稳住损失尺度
            w = w / (w.mean(dim=(2, 3), keepdim=True) + 1e-6)



        # 可选：给 mu_t 加一个 1×1 线性标定层（温度+偏置），只在这条损失里用
        mu_tgt_cal = self.mu_calib(res_target_spectral_mu) if hasattr(self, 'mu_calib') else mu_t

        loss_spectral_saliency = F.binary_cross_entropy_with_logits(
            mu_tgt_cal, sim, weight=w, reduction='sum'
        ) / (w.sum() + 1e-6)



        # loss_spectral_saliency = torch.mean((sam_map - res_target_spectral_mu) ** 2)

        res_std = res_source.std(dim=(1, 2, 3), keepdim=True) + 1e-6
        img_std = data_source_nor_rgb.std(dim=(1, 2, 3), keepdim=True) + 1e-6
        alpha = img_std / res_std
        data_source_nor_rgb = data_source_nor_rgb + alpha * res_source

        # res_std = res_target.std(dim=(1, 2, 3), keepdim=True) + 1e-6
        # img_std = data_target_nor_rgb.std(dim=(1, 2, 3), keepdim=True) + 1e-6
        # alpha = img_std / res_std
        # data_target_nor_rgb = data_target_nor_rgb + alpha * res_target

        data_source_nor_rgb = self.adaIN_gad(data_source_nor_rgb, data_target_nor_rgb)
        # data_target_nor_rgb = self.adaIN_gad(data_target_nor_rgb, data_source_nor_rgb)

        S_src = torch.sigmoid(res_source_spectral_mu).detach() - 0.5
        S_tgt = torch.sigmoid(res_target_spectral_mu).detach() - 0.5
        # plot_tensor(S_tgt[3,0,:,:])
        with torch.amp.autocast('cuda'):
            features_Spa_source = self.backbone(data_source_nor_rgb)
            features_Spa_target = self.backbone(data_target_nor_rgb)
            # features_source = safe_gate(features_Spa_source, S_src)
            # features_target = safe_gate(features_Spa_target, S_tgt)
            features_source = safe_gate({k: v.clone() for k, v in features_Spa_source.items()}, S_src)
            features_target = safe_gate({k: v.clone() for k, v in features_Spa_target.items()}, S_tgt)
            # x_np = S_tgt.detach().cpu().numpy()
            #
            # tensor_rgb_4817_original
            # tensor_hsi_379_w
            # features_Spa_target_cpu = to_numpy_recursive(features_Spa_target)
            # sio.savemat('tensor_hsi_32_spe.mat', {'data': x_np})


        # # 缓存到 CPU
        # H_img, W_img = data_target_nor_rgb.shape[-2:]
        # self._cam_cache_hw = (H_img, W_img)
        # self._cam_cache_after = {k: v.detach().float().cpu() for k, v in features_target.items() if
        #                          k in ("p2", "p3", "p4")}
        # self._cam_cache_before = {k: v.detach().float().cpu() for k, v in features_Spa_target.items() if
        #                           k in ("p2", "p3", "p4")}
        # self._cam_cache_S = S_tgt.detach().float().cpu()

        loss_discriminator_spa = self.discriminator_spatial(features_source["p5"], 0, alpha=0.5)["loss_image_d"] + self.discriminator_spatial(features_target["p5"], 1, alpha=0.5)["loss_image_d"]
        images_source = _as_float32_image_list(images_source)
        features_source = {k: v.float() for k, v in features_source.items()}

        if self.proposal_generator is not None:
            proposals, proposal_losses = self.proposal_generator(images_source, features_source, gt_instances)
        else:
            assert "proposals" in batched_inputs_source[0]
            proposals = [x["proposals"].to(self.device) for x in batched_inputs_source]
            proposal_losses = {}

        _, detector_losses = self.roi_heads(images_source, features_source, proposals, gt_instances)
        if self.vis_period > 0:
            storage = get_event_storage()
            if storage.iter % self.vis_period == 0:
                self.visualize_training(batched_inputs_source, proposals)
        losses = {}

        losses["recon/src"] = self.cfg.MODEL.LOSS_RECON * loss_recon_source
        losses["recon/tgt"] = self.cfg.MODEL.LOSS_RECON * loss_recon_target

        losses["adv_spatial"] = self.cfg.MODEL.LOSS_DISCRIMINATOR * loss_discriminator_spa

        losses["spectral/segment"] = self.cfg.MODEL.LOSS_SEG * loss_spectral_segment
        losses["spectral/saliency"] = self.cfg.MODEL.LOSS_SALI * loss_spectral_saliency

        losses["spectral/calibration"] = self.cfg.MODEL.LOSS_CALIBRATION * loss_spec_calibration


        losses.update(detector_losses)
        losses.update(proposal_losses)

        return losses


    def inference(
        self,
        batched_inputs: List[Dict[str, torch.Tensor]],
        detected_instances: Optional[List[Instances]] = None,
        do_postprocess: bool = True,
    ):
        """
        Run inference on the given inputs.

        Args:
            batched_inputs (list[dict]): same as in :meth:`forward`
            detected_instances (None or list[Instances]): if not None, it
                contains an `Instances` object per image. The `Instances`
                object contains "pred_boxes" and "pred_classes" which are
                known boxes in the image.
                The inference will then skip the detection of bounding boxes,
                and only predict other per-ROI outputs.
            do_postprocess (bool): whether to apply post-processing on the outputs.

        Returns:
            When do_postprocess=True, same as in :meth:`forward`.
            Otherwise, a list[Instances] containing raw network outputs.
        """
        assert not self.training

        images = self.preprocess_image(batched_inputs)
        images_nor_ = normalize_batchwise_zscore(images.tensor.float())
        # images_nor_rgb = images_nor_[:, self.band, :, :]



        images_nor_rgb = self.reduce_band(images_nor_)

        res_source = images_nor_rgb - self.reconstructor(images_nor_rgb)
        res_source_spectral_mu, _ = self.spectral_head( images_nor_ )

        res_std = res_source.std(dim=(1, 2, 3), keepdim=True) + 1e-6
        img_std = images_nor_rgb.std(dim=(1, 2, 3), keepdim=True) + 1e-6
        alpha = img_std / res_std
        images_nor_rgb = images_nor_rgb + alpha * res_source

        S_src = torch.sigmoid(res_source_spectral_mu).detach()
        with torch.amp.autocast('cuda'):
            data_nor_rgb = self.backbone(images_nor_rgb)
            features_source = safe_gate(data_nor_rgb, S_src)

        features = features_source
        images = ImageList(images.tensor.float(), images.image_sizes)
        features = {k: v.float() for k, v in features.items()}

        if detected_instances is None:
            if self.proposal_generator is not None:
                proposals, _ = self.proposal_generator(images, features, None)
            else:
                assert "proposals" in batched_inputs[0]
                proposals = [x["proposals"].to(self.device) for x in batched_inputs]

            results, _ = self.roi_heads(images, features, proposals, None)
        else:
            detected_instances = [x.to(self.device) for x in detected_instances]
            results = self.roi_heads.forward_with_given_boxes(features, detected_instances)

        if do_postprocess:
            assert not torch.jit.is_scripting(), "Scripting is not supported for postprocess."
            return GAD_Spa_Do_GeneralizedRCNN_._postprocess(results, batched_inputs, images.image_sizes)
        else:
            return results

    def preprocess_image(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        """
        Normalize, pad and batch the input images.
        """
        # for x in batched_inputs:
        #     A = 1
        #     pdb.set_trace()
        images = [x["image"].to(self.device) for x in batched_inputs]
        # images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.backbone.size_divisibility)
        return images

    @staticmethod
    def _postprocess(instances, batched_inputs: List[Dict[str, torch.Tensor]], image_sizes):
        """
        Rescale the output instances to the target size.
        """
        # note: private function; subject to changes
        processed_results = []
        for results_per_image, input_per_image, image_size in zip(
            instances, batched_inputs, image_sizes
        ):
            height = input_per_image.get("height", image_size[0])
            width = input_per_image.get("width", image_size[1])
            r = detector_postprocess(results_per_image, height, width)
            processed_results.append({"instances": r})
        return processed_results


@META_ARCH_REGISTRY.register()
class GAD_Spa_Do_ProposalNetwork(nn.Module):
    """
    A meta architecture that only predicts object proposals.
    """

    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        proposal_generator: nn.Module,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
    ):
        """
        Args:
            backbone: a backbone module, must follow detectron2's backbone interface
            proposal_generator: a module that generates proposals using backbone features
            pixel_mean, pixel_std: list or tuple with #channels element, representing
                the per-channel mean and std to be used to normalize the input image
        """
        super().__init__()
        self.backbone = backbone
        self.proposal_generator = proposal_generator
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        return {
            "backbone": backbone,
            "proposal_generator": build_proposal_generator(cfg, backbone.output_shape()),
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs):
        """
        Args:
            Same as in :class:`GeneralizedRCNN.forward`

        Returns:
            list[dict]:
                Each dict is the output for one input image.
                The dict contains one key "proposals" whose value is a
                :class:`Instances` with keys "proposal_boxes" and "objectness_logits".
        """
        images = [x["image"].to(self.device) for x in batched_inputs]
        # images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.backbone.size_divisibility)
        images_nor = normalize_batchwise_zscore(images.tensor.float())
        features = self.backbone(images_nor)

        if "instances" in batched_inputs[0]:
            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
        elif "targets" in batched_inputs[0]:
            log_first_n(
                logging.WARN, "'targets' in the model inputs is now renamed to 'instances'!", n=10
            )
            gt_instances = [x["targets"].to(self.device) for x in batched_inputs]
        else:
            gt_instances = None
        proposals, proposal_losses = self.proposal_generator(images, features, gt_instances)
        # In training, the proposals are not useful at all but we generate them anyway.
        # This makes RPN-only models about 5% slower.
        if self.training:
            return proposal_losses

        processed_results = []
        for results_per_image, input_per_image, image_size in zip(
            proposals, batched_inputs, images.image_sizes
        ):
            height = input_per_image.get("height", image_size[0])
            width = input_per_image.get("width", image_size[1])
            r = detector_postprocess(results_per_image, height, width)
            processed_results.append({"proposals": r})
        return processed_results
