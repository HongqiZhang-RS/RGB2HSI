import pdb
import torch
from typing import Dict, Optional, List, Tuple
import math
import os
import torch.nn.functional as F

# ---------- 基础函数 ----------
def sam_angles(x: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    x: [N, C]   N 个像素的光谱
    Y: [C, K]   K 条候选先验光谱
    return: [N, K]  SAM 角度(弧度)
    """
    x_norm = torch.clamp(x.norm(dim=1, keepdim=True), min=eps)
    Y_norm = torch.clamp(Y.norm(dim=0, keepdim=True), min=eps)
    x_u = x / x_norm
    Y_u = Y / Y_norm
    cos_sim = x_u @ Y_u
    cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
    return torch.arccos(cos_sim)

def softmin(values: torch.Tensor, alpha: float, dim: int) -> torch.Tensor:
    """soft-min: -1/alpha * logsumexp(-alpha * x)"""
    return -torch.logsumexp(-alpha * values, dim=dim) / alpha

# ---------- 主函数：支持 [B,C,H,W] + 多类 ----------
@torch.no_grad()  # 如果你需要反传梯度，把这一行删掉（默认需要梯度的话一定删！）
def _clip_box_to_hw(box, H, W):
    x1, y1, x2, y2 = box
    x1 = int(torch.clamp(torch.floor(x1), 0, W-1))
    y1 = int(torch.clamp(torch.floor(y1), 0, H-1))
    x2 = int(torch.clamp(torch.ceil(x2),  0, W))
    y2 = int(torch.clamp(torch.ceil(y2),  0, H))
    return x1, y1, x2, y2

# def spectral_match_loss_all_classes(
#     hsi: torch.Tensor,                         # [B, C, H, W]
#     gt_instances_list: List,                   # 长度 B，每个是 Detectron2 Instances
#     class_to_prior: Dict[int, torch.Tensor],   # {class_id: [C, K]} 的字典
#     alpha: float = 20.0,
#     pixel_subsample: Optional[int] = 4096,
#     reduction: str = "mean",                   # "mean" 或 "sum"
#     per_class_weight: Optional[Dict[int, float]] = None,  # 可选：类别权重
# ) -> (torch.Tensor, Dict[int, torch.Tensor]):
#     """
#     返回:
#       total_loss: 标量
#       per_class_loss: {class_id: 标量}（只含图中出现且在 class_to_prior 里的类别）
#     """
#     assert hsi.dim() == 4, f"hsi must be [B,C,H,W], got {tuple(hsi.shape)}"
#     B, C, H, W = hsi.shape
#     device = hsi.device
#
#     # 把先验放到同设备
#     class_to_prior = {cid: p.to(device) for cid, p in class_to_prior.items()}
#
#     per_class_losses = {}     # {cid: list[loss_of_boxes]}
#     per_class_counts = {}     # {cid: box_count}
#
#     for b in range(B):
#         hsi_b = hsi[b]  # [C,H,W]
#         inst = gt_instances_list[b]
#         boxes = inst.gt_boxes.tensor  # [M,4]  (x1,y1,x2,y2)
#         classes = inst.gt_classes     # [M]
#
#         if boxes.numel() == 0:
#             continue
#         # 按类别分组处理
#         uniq_c = classes.unique()
#         for cid in uniq_c.tolist():
#             if cid not in class_to_prior:
#                 continue  # 没给该类先验，跳过
#             prior = class_to_prior[cid]  # [C,K]
#             assert prior.shape[0] == C, f"class {cid} prior C={prior.shape[0]} != {C}"
#
#             mask = (classes == cid)
#             boxes_c = boxes[mask]
#             if boxes_c.numel() == 0:
#                 continue
#
#             for box in boxes_c:
#                 x1, y1, x2, y2 = _clip_box_to_hw(box, H, W)
#                 if x2 <= x1 or y2 <= y1:
#                     continue
#
#                 # 取框内像素谱 -> [P, C]
#                 patch = hsi_b[:, y1:y2, x1:x2].permute(1, 2, 0).reshape(-1, C)
#                 if patch.numel() == 0:
#                     continue
#
#                 # 可选下采样加速
#                 if pixel_subsample is not None and patch.shape[0] > pixel_subsample:
#                     idx = torch.randperm(patch.shape[0], device=device)[:pixel_subsample]
#                     patch = patch.index_select(0, idx)
#
#                 # [P,K] 每个像素到每条候选先验的 SAM
#                 angles = sam_angles(patch, prior)
#
#                 # 像素对候选集 soft-min（表达“至少一条接近”） -> [P]
#                 pix_softmin = softmin(angles, alpha=alpha, dim=1)
#
#                 # 像素集合再做 soft-min 聚合（对应 -log Σ exp(-α·)） -> 标量
#                 box_loss = softmin(pix_softmin, alpha=alpha, dim=0)
#
#                 per_class_losses.setdefault(cid, []).append(box_loss)
#                 per_class_counts[cid] = per_class_counts.get(cid, 0) + 1
#
#     # 汇总 per-class
#     per_class_loss = {}
#     for cid, lst in per_class_losses.items():
#         if len(lst) == 0:
#             continue
#         s = torch.stack(lst)
#         per_class_loss[cid] = s.mean() if reduction == "mean" else s.sum()
#
#     if len(per_class_loss) == 0:
#         # 没有任何可计算项，返回 0（可导）
#         zero = torch.zeros([], device=device, dtype=hsi.dtype, requires_grad=True)
#         return zero, {}
#
#     # 组装 total（可按权重）
#     total = 0.0
#     for cid, l in per_class_loss.items():
#         w = 1.0 if (per_class_weight is None or cid not in per_class_weight) else per_class_weight[cid]
#         total = total + w * l
#
#     return total, per_class_loss

# import torch
# import torch.nn.functional as F
# from typing import List, Dict, Optional, Tuple
#
# def spectral_match_loss_all_classes(
#     hsi: torch.Tensor,                         # [B, C, H, W]
#     gt_instances_list: List,                   # 长度 B，每个是 Detectron2 Instances
#     class_to_prior: Dict[int, torch.Tensor],   # {class_id: [C, K]} 的字典
#     alpha: float = 20.0,
#     pixel_subsample: Optional[int] = 4096,
#     reduction: str = "mean",                   # "mean" 或 "sum"
#     per_class_weight: Optional[Dict[int, float]] = None,  # 可选：类别权重
#     # --- 新增参数 ---
#     surround_pad: int = 8,                     # 向外扩张多少像素用于取“周围”
#     negative_margin: float = 0.1,              # 希望周围像素与先验至少有这个角度（rad）
#     neg_weight: float = 1.0,                   # 周围（negative）损失的权重
# ) -> (torch.Tensor, Dict[int, torch.Tensor]):
#     """
#     返回:
#       total_loss: 标量
#       per_class_loss: {class_id: 标量}（只含图中出现且在 class_to_prior 里的类别）
#
#     行为：
#       - 框内像素需要**接近**该类的先验（和你原来的 soft-min 聚合一致）
#       - 框周围像素需要**远离**该类的先验；用 hinge(max(0, margin - d)) 来惩罚太接近的周围像素
#     """
#     assert hsi.dim() == 4, f"hsi must be [B,C,H,W], got {tuple(hsi.shape)}"
#     B, C, H, W = hsi.shape
#     device = hsi.device
#
#     # 把先验放到同设备
#     class_to_prior = {cid: p.to(device) for cid, p in class_to_prior.items()}
#
#     per_class_losses = {}     # {cid: list[loss_of_boxes]}
#     per_class_counts = {}     # {cid: box_count}
#
#     for b in range(B):
#         hsi_b = hsi[b]  # [C,H,W]
#         inst = gt_instances_list[b]
#         boxes = inst.gt_boxes.tensor  # [M,4]  (x1,y1,x2,y2)
#         classes = inst.gt_classes     # [M]
#
#         if boxes.numel() == 0:
#             continue
#         # 按类别分组处理
#         uniq_c = classes.unique()
#         for cid in uniq_c.tolist():
#             if cid not in class_to_prior:
#                 continue  # 没给该类先验，跳过
#             prior = class_to_prior[cid]  # [C,K]
#             assert prior.shape[0] == C, f"class {cid} prior C={prior.shape[0]} != {C}"
#
#             mask = (classes == cid)
#             boxes_c = boxes[mask]
#             if boxes_c.numel() == 0:
#                 continue
#
#             for box in boxes_c:
#                 x1, y1, x2, y2 = _clip_box_to_hw(box, H, W)
#                 if x2 <= x1 or y2 <= y1:
#                     continue
#
#                 # --------------------
#                 # 正样本：框内像素 -> [P_in, C]
#                 # --------------------
#                 patch_in = hsi_b[:, y1:y2, x1:x2].permute(1, 2, 0).reshape(-1, C)
#                 if patch_in.numel() == 0:
#                     continue
#
#                 # 下采样
#                 if pixel_subsample is not None and patch_in.shape[0] > pixel_subsample:
#                     idx = torch.randperm(patch_in.shape[0], device=device)[:pixel_subsample]
#                     patch_in = patch_in.index_select(0, idx)
#
#                 # [P_in, K] 每个像素到每条候选先验的 SAM 角度
#                 angles_in = sam_angles(patch_in, prior)  # user-provided function
#                 # 像素对候选集 soft-min -> [P_in]
#                 pix_softmin_in = softmin(angles_in, alpha=alpha, dim=1)
#                 # 像素集合再做 soft-min 聚合 -> 标量（越小越好）
#                 box_pos_loss = softmin(pix_softmin_in, alpha=alpha, dim=0)
#
#                 # --------------------
#                 # 负样本：框周围像素 -> 想让它们远离该类先验
#                 # --------------------
#                 # 扩张框并裁剪到图像范围，得到 surround region，然后去掉原 box 区域
#                 sx1 = max(0, int(x1) - surround_pad)
#                 sy1 = max(0, int(y1) - surround_pad)
#                 sx2 = min(W, int(x2) + surround_pad)
#                 sy2 = min(H, int(y2) + surround_pad)
#
#                 # 如果扩张区域完全等于原 box（pad=0 或超出边界），则周围为空
#                 surround_loss_val = torch.tensor(0.0, device=device, dtype=hsi.dtype, requires_grad=True)
#                 if (sx2 > sx1) and (sy2 > sy1):
#                     # 取扩张区域所有像素
#                     patch_surround_all = hsi_b[:, sy1:sy2, sx1:sx2].permute(1, 2, 0).reshape(-1, C)
#                     if patch_surround_all.numel() > 0:
#                         # 计算对应的 indices，去除原 box 内部像素
#                         # 生成 grid 的坐标以过滤出真正位于扩张区但不在原 box 内的像素
#                         yy = torch.arange(sy1, sy2, device=device)
#                         xx = torch.arange(sx1, sx2, device=device)
#                         Y, X = torch.meshgrid(yy, xx, indexing='ij')  # Y: (sy2-sy1, sx2-sx1)
#                         Y = Y.reshape(-1)
#                         X = X.reshape(-1)
#                         # mask outside original box
#                         outside_mask = (X < x1) | (X >= x2) | (Y < y1) | (Y >= y2)
#                         if outside_mask.any():
#                             coords_idx = torch.nonzero(outside_mask, as_tuple=False).squeeze(1)
#                             patch_surround = patch_surround_all.index_select(0, coords_idx)
#
#                             # 下采样
#                             if pixel_subsample is not None and patch_surround.shape[0] > pixel_subsample:
#                                 idx2 = torch.randperm(patch_surround.shape[0], device=device)[:pixel_subsample]
#                                 patch_surround = patch_surround.index_select(0, idx2)
#
#                             # 计算角度 -> [P_sur, K]
#                             angles_sur = sam_angles(patch_surround, prior)
#                             pix_softmin_sur = softmin(angles_sur, alpha=alpha, dim=1)  # 每像素到最近先验的角度
#
#                             # hinge: 惩罚那些 angle < negative_margin
#                             hinge = F.relu(negative_margin - pix_softmin_sur)  # [P_sur], 大于0表示被惩罚
#                             # pdb.set_trace()
#                             # penalized = hinge > 0
#                             # coords_penalized = torch.stack([X[coords_idx][penalized],Y[coords_idx][penalized]], dim=1)  # shape [N_bad, 2]
#                             # plt.imshow(hsi_b[0].cpu(), cmap='gray')  # 先展示某一波段作为底图
#                             # plt.scatter(coords_penalized[:, 0].cpu(), coords_penalized[:, 1].cpu(),
#                             #             c='red', s=2, alpha=0.6)  # 红点表示惩罚的像素
#                             # plt.axis("off")
#                             # plt.tight_layout()
#                             # # 保存图像
#                             # plt.savefig("penalized_pixels.png", dpi=300)
#                             # plt.close()
#
#                             # plt.show()
#
#
#                             if hinge.numel() > 0:
#                                 # 聚合为标量（这里用 mean 聚合；你可替换成 softmin/其它）
#                                 surround_loss_val = hinge.mean()
#                             else:
#                                 surround_loss_val = torch.tensor(0.0, device=device, dtype=hsi.dtype, requires_grad=True)
#                         else:
#                             surround_loss_val = torch.tensor(0.0, device=device, dtype=hsi.dtype, requires_grad=True)
#
#                 # 合并该框的 loss
#                 box_loss = box_pos_loss + neg_weight * surround_loss_val
#
#                 per_class_losses.setdefault(cid, []).append(box_loss)
#                 per_class_counts[cid] = per_class_counts.get(cid, 0) + 1
#
#     # 汇总 per-class
#     per_class_loss = {}
#     for cid, lst in per_class_losses.items():
#         if len(lst) == 0:
#             continue
#         s = torch.stack(lst)
#         per_class_loss[cid] = s.mean() if reduction == "mean" else s.sum()
#
#     if len(per_class_loss) == 0:
#         # 没有任何可计算项，返回 0（可导）
#         zero = torch.zeros([], device=device, dtype=hsi.dtype, requires_grad=True)
#         return zero, {}
#
#     # 组装 total（可按权重）
#     total = torch.tensor(0.0, device=device, dtype=hsi.dtype, requires_grad=True)
#     for cid, l in per_class_loss.items():
#         w = 1.0 if (per_class_weight is None or cid not in per_class_weight) else per_class_weight[cid]
#         total = total + w * l
#
#     return total, per_class_loss



def spectral_match_loss_all_classes(
    hsi: torch.Tensor,                         # [B, C, H, W]
    gt_instances_list: List,                   # 长度 B，每个是 Detectron2 Instances
    class_to_prior: Dict[int, torch.Tensor],   # {class_id: [C, K_fg]}
    alpha: float = 20.0,
    pixel_subsample: Optional[int] = 4096,     # 正样本像素下采样
    reduction: str = "mean",                   # "mean" | "sum"
    per_class_weight: Optional[Dict[int, float]] = None,

    # ---- 新增：背景先验 & 聚合方式 ----
    background_prior: Optional[torch.Tensor] = None,  # [C, K_bg]
    bg_weight: float = 1.0,                           # 背景损失权重
    bg_pixel_subsample: Optional[int] = 8192,         # 背景像素下采样（框外像素通常很多）
    bg_agg: str = "mean",                             # "mean" | "softmin"（对像素的二次聚合）

    # 可选可视化（保留 & 修复）
    viz_save_dir: Optional[str] = None,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """
    返回:
      total_loss: 标量
      per_class_loss: {class_id: 标量}（仅统计前景类），背景损失不放进去，直接加到 total。
    行为:
      - 框内像素 -> 逼近该类先验（softmin-SAM）
      - 框外像素 -> 逼近背景先验（softmin-SAM）
    """
    assert hsi.dim() == 4, f"hsi must be [B,C,H,W], got {tuple(hsi.shape)}"
    B, C, H, W = hsi.shape
    device = hsi.device

    # 可视化准备
    if viz_save_dir is not None:
        os.makedirs(viz_save_dir, exist_ok=True)

    # 放到同一设备
    class_to_prior = {cid: p.to(device) for cid, p in class_to_prior.items()}
    if background_prior is not None:
        background_prior = background_prior.to(device)
        assert background_prior.dim() == 2 and background_prior.shape[0] == C, \
            f"background_prior must be [C,K_bg], got {tuple(background_prior.shape)}"

    per_class_losses: Dict[int, List[torch.Tensor]] = {}
    per_class_counts: Dict[int, int] = {}

    total_bg_loss = torch.zeros((), device=device, dtype=hsi.dtype)  # 背景总损失

    for b in range(B):
        hsi_b = hsi[b]  # [C,H,W]
        inst = gt_instances_list[b]
        boxes = inst.gt_boxes.tensor  # [M,4]
        classes = inst.gt_classes     # [M]

        # ---------- 前景：按类逐框 ----------
        if boxes.numel() > 0:
            uniq_c = classes.unique()
            for cid in uniq_c.tolist():
                if cid not in class_to_prior:
                    continue
                prior_fg = class_to_prior[cid]  # [C,K_fg]
                assert prior_fg.shape[0] == C

                mask = (classes == cid)
                boxes_c = boxes[mask]
                if boxes_c.numel() == 0:
                    continue

                for ibox, box in enumerate(boxes_c):
                    x1f, y1f, x2f, y2f = box.tolist()

                    ix1 = int(math.floor(x1f))
                    iy1 = int(math.floor(y1f))
                    ix2 = int(math.ceil(x2f))
                    iy2 = int(math.ceil(y2f))

                    # clip 到范围
                    ix1 = max(0, min(ix1, W))
                    iy1 = max(0, min(iy1, H))
                    ix2 = max(0, min(ix2, W))
                    iy2 = max(0, min(iy2, H))
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue

                    # 框内像素 -> [P_in, C]
                    patch_in = hsi_b[:, iy1:iy2, ix1:ix2].permute(1, 2, 0).reshape(-1, C)
                    if patch_in.numel() == 0:
                        continue

                    # 正样本下采样
                    if pixel_subsample is not None and patch_in.shape[0] > pixel_subsample:
                        idx = torch.randperm(patch_in.shape[0], device=device)[:pixel_subsample]
                        patch_in = patch_in.index_select(0, idx)

                    # 与该类先验的角度 [P_in, K_fg] -> softmin over K -> softmin over P
                    angles_in = sam_angles(patch_in, prior_fg)
                    pix_softmin_in = softmin(angles_in, alpha=alpha, dim=1)  # [P_in]
                    box_pos_loss = softmin(pix_softmin_in, alpha=alpha, dim=0)  # scalar

                    per_class_losses.setdefault(cid, []).append(box_pos_loss)
                    per_class_counts[cid] = per_class_counts.get(cid, 0) + 1

        # ---------- 背景：整图“框外像素” ----------
        if background_prior is not None:
            # 前景并集 mask（在 CPU/long，最后再搬运）
            fg_mask = torch.zeros((H, W), dtype=torch.bool, device=device)
            if boxes.numel() > 0:
                # 注意：使用 int 后的闭区间/半开区间一致性
                for box in boxes:
                    x1f, y1f, x2f, y2f = box.tolist()
                    ix1 = int(math.floor(x1f))
                    iy1 = int(math.floor(y1f))
                    ix2 = int(math.ceil(x2f))
                    iy2 = int(math.ceil(y2f))

                    ix1 = max(0, min(ix1, W))
                    iy1 = max(0, min(iy1, H))
                    ix2 = max(0, min(ix2, W))
                    iy2 = max(0, min(iy2, H))
                    if ix2 > ix1 and iy2 > iy1:
                        fg_mask[iy1:iy2, ix1:ix2] = True

            bg_mask = ~fg_mask
            if bg_mask.any():
                # 提取背景像素 [P_bg, C]
                # 为避免一次性展开过大，直接在张量上索引
                # 等价于：hsi_b.permute(1,2,0)[bg_mask].reshape(-1, C)
                # 但下面写法更显式：
                hsi_b_hwC = hsi_b.permute(1, 2, 0).reshape(-1, C)   # [H*W, C]
                bg_flat = bg_mask.view(-1)                          # [H*W]
                patch_bg = hsi_b_hwC.index_select(0, torch.nonzero(bg_flat, as_tuple=False).squeeze(1))  # [P_bg, C]

                # 背景下采样
                if bg_pixel_subsample is not None and patch_bg.shape[0] > bg_pixel_subsample:
                    idx_bg = torch.randperm(patch_bg.shape[0], device=device)[:bg_pixel_subsample]
                    patch_bg = patch_bg.index_select(0, idx_bg)

                if patch_bg.numel() > 0:
                    # 与背景先验的角度 -> softmin over K_bg
                    angles_bg = sam_angles(patch_bg, background_prior)   # [P_bg, K_bg]
                    pix_softmin_bg = softmin(angles_bg, alpha=alpha, dim=1)  # [P_bg]

                    # 像素聚合：mean 更稳；也可用 softmin 聚合以关注“最差贴合像素”
                    if bg_agg == "softmin":
                        bg_loss = softmin(pix_softmin_bg, alpha=alpha, dim=0)  # scalar
                    else:
                        bg_loss = pix_softmin_bg.mean()

                    total_bg_loss = total_bg_loss + bg_loss

            # 可选：简单可视化（示例）
            if viz_save_dir is not None:
                try:
                    # 选三通道伪 RGB
                    b1, b2, b3 = 0, C // 2, max(0, C - 1)
                    rgb = torch.stack([hsi_b[b1], hsi_b[b2], hsi_b[b3]], dim=0)  # [3,H,W]
                    rgb_np = rgb.detach().permute(1, 2, 0).cpu().numpy().astype('float32')
                    mn, mx = float(rgb_np.min()), float(rgb_np.max())
                    rgb_norm = (rgb_np - mn) / (mx - mn + 1e-8)

                    import matplotlib.pyplot as plt
                    import numpy as np
                    import PIL.Image as Image

                    # 保存整图与背景 mask
                    fname_img = os.path.join(viz_save_dir, f"b{b}_img.png")
                    fname_bg  = os.path.join(viz_save_dir, f"b{b}_bgmask.png")

                    plt.figure(figsize=(6,6))
                    plt.imshow(rgb_norm)
                    plt.axis('off'); plt.tight_layout()
                    plt.savefig(fname_img, dpi=300); plt.close()

                    bg_mask_u8 = (bg_mask.detach().cpu().numpy().astype('uint8') * 255)
                    Image.fromarray(bg_mask_u8).save(fname_bg)
                except Exception:
                    pass

    # ---------- 汇总 per-class ----------
    per_class_loss: Dict[int, torch.Tensor] = {}
    for cid, lst in per_class_losses.items():
        if len(lst) == 0:
            continue
        s = torch.stack(lst)
        per_class_loss[cid] = s.mean() if reduction == "mean" else s.sum()

    # 如果没有任何项，返回 0（可导）
    if len(per_class_loss) == 0 and (background_prior is None or total_bg_loss.numel() == 0):
        zero = torch.zeros((), device=device, dtype=hsi.dtype)
        return zero, {}

    # ---------- 组装 total ----------
    total = torch.zeros((), device=device, dtype=hsi.dtype)
    for cid, l in per_class_loss.items():
        w = 1.0 if (per_class_weight is None or cid not in per_class_weight) else per_class_weight[cid]
        total = total + w * l

    if background_prior is not None:
        # 背景损失按 batch 聚合后加权
        total = total + bg_weight * total_bg_loss

    return total, per_class_loss