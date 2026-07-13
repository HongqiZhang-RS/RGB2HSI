#!/usr/bin/env python
# Copyright (c) Facebook, Inc. and its affiliates.
"""
Detectron2 training script with a plain training loop.

This script reads a given config file and runs the training or evaluation.
It is an entry point that is able to train standard models in detectron2.

In order to let one script support training of many models,
this script contains logic that are specific to these built-in models and therefore
may not be suitable for your own project.
For example, your research project perhaps only needs a single "evaluator".

Therefore, we recommend you to use detectron2 as a library and take
this file as an example of how to use the library.
You may want to write your own script with your datasets and other customizations.

Compared to "train_net.py", this script supports fewer default features.
It also includes fewer abstraction, therefore is easier to add custom logic.
"""

import logging
import os
import pdb
import json
from collections import OrderedDict
import torch
from torch.nn.parallel import DistributedDataParallel

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer, PeriodicCheckpointer
from detectron2.config import get_cfg
from detectron2.data import (
    MetadataCatalog,
    build_detection_test_loader,
    build_detection_train_loader,
)
from detectron2.engine import default_argument_parser, default_setup, default_writers, launch
from detectron2.evaluation import (
    CityscapesInstanceEvaluator,
    CityscapesSemSegEvaluator,
    COCOEvaluator,
    COCOPanopticEvaluator,
    DatasetEvaluators,
    LVISEvaluator,
    PascalVOCDetectionEvaluator,
    SemSegEvaluator,
    inference_on_dataset,
    print_csv_format,
)
from detectron2.modeling import build_model
from detectron2.solver import build_lr_scheduler, build_optimizer
from detectron2.utils.events import EventStorage
from detectron2.data.datasets import register_coco_instances, register_pascal_voc
from customdatasetmapper_hsi import HSIDatasetMapper
from custom_dataloader import build_custom_loader
import detectron2.data.transforms as T
from detectron2.data import DatasetMapper
from detectron2.data import DatasetCatalog, MetadataCatalog

import random
from detectron2.data.transforms import Augmentation, ResizeShortestEdge
from datetime import datetime
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from add_cfg import *
from torch.utils.data import Sampler
from detectron2.structures import Instances, Boxes
from detectron2.layers import batched_nms
import model.gad_rcnn_Spa_Do
import torch.distributed as dist
import scipy.io as sio
from torch.cuda.amp import autocast, GradScaler
from torch import amp
import model.gad_rcnn_Spa_Do_withoutRes
import model.gad_rcnn_Spa_Do_withoutSpectralSaliency
import shutil
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import cv2, os
import torch.nn as nn
import torch.nn.functional as F

from scipy.io import savemat  # 新增

class D2CamWrapper(nn.Module):
    def __init__(self, d2_model):
        super().__init__()
        self.d2 = d2_model

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        batched = [{"image": x[i], "height": int(H), "width": int(W)} for i in range(B)]
        # ✅ 禁用 AMP，避免 half 激活
        with torch.cuda.amp.autocast(enabled=False):
            _ = self.d2.inference(batched, do_postprocess=False)
        # 返回假的 tensor（EigenCAM 不用这个值）
        return x.new_zeros((B, 1), dtype=torch.float32)

def eigen_cam_on_fpn_p234(model, batched_inputs, out_dir="./cam_fpn_easy", device="cuda", mat_name="fpn_p234_cam.mat"):
    model.eval().to(device)
    os.makedirs(out_dir, exist_ok=True)

    # 取 FPN 输出卷积层（根据你的 backbone 字段名调整）
    p2_layer = model.backbone.output_convs[0]
    p3_layer = model.backbone.output_convs[1]
    p4_layer = model.backbone.output_convs[2]
    target_layers = [p2_layer, p3_layer, p4_layer]
    names = ["P2", "P3", "P4"]

    images = model.preprocess_image(batched_inputs).tensor.to(device).float()  # ✅ float32
    wrapped = D2CamWrapper(model).to(device)

    # ✅ 用 reshape_transform 强制把“激活”转成 float32
    cam = EigenCAM(wrapped, target_layers=target_layers, reshape_transform=lambda t: t.float())

    # ✅ CAM 调用也放在禁用 AMP 的上下文里
    with torch.cuda.amp.autocast(enabled=False):
        grayscale_cams_list = cam(input_tensor=images, targets=None, eigen_smooth=True)  # list: [H,W] * 3

    # —— 保存为 .mat：把三层一起写入
    cam_dict = {}
    for gray_cam, name in zip(grayscale_cams_list, names):
        # gray_cam 已是 numpy float (H,W) in [0,1]
        cam_dict[name] = gray_cam.astype('float32', copy=False)

    out_path = os.path.join(out_dir, mat_name)
    savemat(out_path, cam_dict)
    print(f"✅ 已保存到 {out_path}（变量名：{', '.join(names)}）")


# @torch.no_grad()
# def _eigen_cam_from_feature(F_l: torch.Tensor, up_size):
#     """
#     从特征图 F_l 计算类无关的 CAM（PCA第一主成分加权），再插值到 up_size。
#     F_l: [B,C,h,w]（>=1 通道；若 C==1 等价为归一化）
#     返回: [B,1,H,W] in [0,1]
#     """
#     F_l = F_l.float()
#     B, C, h, w = F_l.shape
#     if C == 1:
#         cam = F.relu(F_l)  # 单通道：取非负并归一化
#         cam = cam - cam.amin(dim=(2,3), keepdim=True)
#         cam = cam / (cam.amax(dim=(2,3), keepdim=True) + 1e-6)
#         return F.interpolate(cam, size=up_size, mode='bilinear', align_corners=False)
#
#     cams = []
#     for b in range(B):
#         X = F_l[b].reshape(C, h*w)
#         X = X - X.mean(dim=1, keepdim=True)
#         cov = (X @ X.t()) / (X.shape[1] + 1e-6)               # [C,C]
#         v = torch.linalg.eigh(cov).eigenvectors[:, -1]        # 最大特征向量
#         v = v / (v.norm() + 1e-6)
#         cam = (v.view(1,C,1,1) * F_l[b:b+1]).sum(1, keepdim=True)  # [1,1,h,w]
#         cam = F.relu(cam)
#         cam = cam - cam.amin(dim=(2,3), keepdim=True)
#         cam = cam / (cam.amax(dim=(2,3), keepdim=True) + 1e-6)
#         cams.append(cam)
#     cam = torch.cat(cams, dim=0)  # [B,1,h,w]
#     return F.interpolate(cam, size=up_size, mode='bilinear', align_corners=False)
#
# @torch.no_grad()
# def _fpn_dict_to_cam_mat(fpn_dict: dict, up_size, keys=("p2","p3","p4")):
#     """
#     对 FPN 字典（过/不过 gate 都可）计算 CAM，返回可直接 savemat 的 dict。
#     结果形状为 [B,H,W] 的 float32。
#     """
#     out = {}
#     for k in keys:
#         if k in fpn_dict:
#             F_l = fpn_dict[k].detach().float()              # [B,C,h,w]
#             cam = _eigen_cam_from_feature(F_l, up_size)     # [B,1,H,W]
#             out[k.upper()] = cam.squeeze(1).cpu().numpy().astype('float32')
#     return out
#
# @torch.no_grad()
# def _s_map_to_cam_mat(S: torch.Tensor, up_size):
#     """
#     对 S_tgt（通常 [B,1,H,W] 或 [B,C,H,W]）做 CAM/归一化，返回 dict {"S": [B,H,W]}。
#     """
#     if S.dim() == 3:     # [B,H,W] -> [B,1,H,W]
#         S = S.unsqueeze(1)
#     if S.dim() == 4 and S.size(1) >= 1:
#         cam = _eigen_cam_from_feature(S.detach().float(), up_size)  # [B,1,H,W]
#         return {"S": cam.squeeze(1).cpu().numpy().astype('float32')}
#     raise ValueError(f"Unexpected S_tgt shape: {tuple(S.shape)}")
#
#
# @torch.no_grad()
# def save_all_cam_from_cache(model, out_dir="./cam_fpn_easy", iter_idx=None):
#     if not (hasattr(model, "_cam_cache_hw") and hasattr(model, "_cam_cache_before")
#             and hasattr(model, "_cam_cache_after") and hasattr(model, "_cam_cache_S")):
#         print("[skip] CAM cache not ready.")
#         return
#     H, W = model._cam_cache_hw
#     os.makedirs(out_dir, exist_ok=True)
#
#     # 1) gate 之前（features_Spa_target）
#     cams_before = _fpn_dict_to_cam_mat(model._cam_cache_before, (H, W))
#     if cams_before:
#         savemat(os.path.join(out_dir, f"fpn_p234_before_gate_iter{iter_idx:07d}.mat"), cams_before)
#
#     # 2) gate 之后（features_target）
#     cams_after = _fpn_dict_to_cam_mat(model._cam_cache_after, (H, W))
#     if cams_after:
#         savemat(os.path.join(out_dir, f"fpn_p234_after_gate_iter{iter_idx:07d}.mat"), cams_after)
#
#     # 3) S_tgt
#     cams_S = _s_map_to_cam_mat(model._cam_cache_S, (H, W))
#     savemat(os.path.join(out_dir, f"S_tgt_iter{iter_idx:07d}.mat"), cams_S)
#
#     print(f"✅ saved: before/after/S mats @ iter {iter_idx}")




def _dig(d, path: str):
    """从嵌套 dict 中按 'a/b/c' 取值；若某层缺失则返回 None。"""
    cur = d
    for k in path.split("/"):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur

def _coco_pred_json(output_dir_for_dataset: str):
    """COCOEvaluator 默认生成的结果文件名。"""
    return os.path.join(output_dir_for_dataset, "coco_instances_results.json")


def _compute_per_category_ap50(dataset_name: str, pred_json_path: str):
    """Compute AP50 for every category from COCO-format predictions."""
    if not os.path.isfile(pred_json_path):
        logger.warning(f"Prediction json not found, skip per-category AP50: {pred_json_path}")
        return OrderedDict()

    with open(pred_json_path, "r", encoding="utf-8") as f:
        predictions = json.load(f)
    if len(predictions) == 0:
        logger.warning(f"Prediction json is empty, skip per-category AP50: {pred_json_path}")
        return OrderedDict()

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    metadata = MetadataCatalog.get(dataset_name)
    json_file = getattr(metadata, "json_file", None)
    if json_file is None:
        logger.warning(f"Dataset {dataset_name} has no json_file metadata, skip per-category AP50.")
        return OrderedDict()

    coco_gt = COCO(json_file)
    coco_dt = coco_gt.loadRes(pred_json_path)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()

    iou_indices = np.where(np.isclose(coco_eval.params.iouThrs, 0.50))[0]
    if len(iou_indices) == 0:
        logger.warning("COCOeval has no IoU=0.50 threshold, skip per-category AP50.")
        return OrderedDict()

    area_labels = list(coco_eval.params.areaRngLbl)
    area_index = area_labels.index("all") if "all" in area_labels else 0
    max_det_index = (
        list(coco_eval.params.maxDets).index(100)
        if 100 in coco_eval.params.maxDets
        else len(coco_eval.params.maxDets) - 1
    )

    # precision: [TxRxKxAxM], T: IoU threshold, R: recall, K: category
    precision = coco_eval.eval["precision"]
    cat_ids = coco_eval.params.catIds
    cats = coco_gt.loadCats(cat_ids)

    per_category_ap50 = OrderedDict()
    for cat_index, cat in enumerate(cats):
        precision_cat = precision[iou_indices, :, cat_index, area_index, max_det_index]
        precision_cat = precision_cat[precision_cat > -1]
        ap50 = float(np.mean(precision_cat) * 100) if precision_cat.size else float("nan")
        per_category_ap50[cat["name"]] = ap50

    return per_category_ap50


def _log_and_save_per_category_ap50(per_category_ap50, output_folder: str):
    """Log and save the per-category AP50 table."""
    if not per_category_ap50:
        return

    name_width = max(len(name) for name in per_category_ap50)
    lines = ["Per-category bbox AP50:", f"{'category'.ljust(name_width)} | AP50"]
    lines.append(f"{'-' * name_width}-+-{'-' * 6}")
    for name, ap50 in per_category_ap50.items():
        ap50_text = "nan" if np.isnan(ap50) else f"{ap50:.3f}"
        lines.append(f"{name.ljust(name_width)} | {ap50_text}")
    table_text = "\n".join(lines)
    logger.info("\n" + table_text)

    os.makedirs(output_folder, exist_ok=True)
    out_path = os.path.join(output_folder, "per_category_ap50.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(table_text + "\n")
    logger.info(f"Saved per-category AP50 to {out_path}")


def merge_multi_scale_predictions(all_instances, iou_threshold=0.5):
    """
    将不同尺度/翻转下的 Instances 列表合并，并做 NMS 去重。
    """
    if not all_instances:
        return Instances((0, 0))
    boxes = torch.cat([inst.pred_boxes.tensor for inst in all_instances], dim=0)
    scores = torch.cat([inst.scores for inst in all_instances], dim=0)
    classes = torch.cat([inst.pred_classes for inst in all_instances], dim=0)
    keep = batched_nms(boxes, scores, classes, iou_threshold)
    boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
    merged = Instances(all_instances[0].image_size)
    merged.pred_boxes = Boxes(boxes)
    merged.scores = scores
    merged.pred_classes = classes
    return merged


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 对多卡也有效
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # 保证可复现



class CategoryBalancedSampler(Sampler):
    def __init__(self, dataset_dicts, ratios):
        """
        ratios: dict {category_id: oversample_ratio}
        """
        self.ratios = ratios
        self.indices = []
        # 按图构造 oversampled indices
        for idx, data in enumerate(dataset_dicts):
            cats = set([ann["category_id"] for ann in data["annotations"]])
            # 找到这张图要按照哪个类别重复（取最稀有的那个类别的 ratio）
            ratio = max(self.ratios[c] for c in cats)
            times = int(ratio)  # 向下取整或 ceil，都可实验
            self.indices += [idx] * times

    def __iter__(self):
        random.shuffle(self.indices)
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)

def save_image_show_Aug(data_source, i=0, img_key='image', save_path=None):
    """
    从数据列表中保存第 i 张图像并绘制其 bbox 和类别。

    参数:
    - data_source: list[dict]，每个 dict 表示一张图像的数据
    - i: 要保存的第 i 张图像（基于整个批次列表）
    - img_key: 图像在 dict 中的键名
    - save_path: 可选的保存路径
    """

    # 确保有效
    if not isinstance(data_source, list):
        raise TypeError(f"预期输入为 list，实际得到 {type(data_source)}")
    if i >= len(data_source):
        raise IndexError(f"数据集中只有 {len(data_source)} 张图像，无法访问索引 {i}")

    data = data_source[i]
    image = data[img_key].detach().cpu()

    # 图像归一化
    if image.min() < 0:
        image = (image + 1) / 2
    elif image.max() > 1:
        image = image.float() / 255

    # 转换为 numpy 图像
    if image.dim() == 3:
        np_img = image.permute(1, 2, 0).numpy()
    elif image.dim() == 2:
        np_img = image.numpy()
        np_img = np.stack([np_img]*3, axis=-1)
    else:
        raise ValueError(f"图像维度非法: image.dim() = {image.dim()}")

    # 创建画布
    fig, ax = plt.subplots(1)
    ax.imshow(np_img)

    # 获取 bbox 和类别
    instances = data.get("instances", None)
    if instances is not None:
        if hasattr(instances, "get_fields"):
            fields = instances.get_fields()
        else:
            fields = instances

        boxes = fields.get("gt_boxes", None)
        classes = fields.get("gt_classes", None)

        if boxes is not None:
            boxes = boxes.tensor.cpu().numpy() if hasattr(boxes, 'tensor') else boxes
            for j, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                rect = patches.Rectangle((x1, y1), w, h, linewidth=2, edgecolor='lime', facecolor='none')
                ax.add_patch(rect)

                if classes is not None:
                    cls = classes[j].item() if torch.is_tensor(classes[j]) else classes[j]
                    ax.text(x1, y1 - 5, f'cls {cls}', color='yellow', fontsize=8, backgroundcolor='black')

    # 保存图像
    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        save_path = f"./aug_vis_{timestamp}.png"

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"✅ 图像已保存至：{os.path.abspath(save_path)}")
    print(f"✅ img_id：{data['image_id']}")


class RandomChoiceResizeShortestEdge(Augmentation):
    def __init__(self, short_edge_choices, max_size):
        super().__init__()
        self.short_edge_choices = short_edge_choices
        self.max_size = max_size

    def get_transform(self, image):
        size = random.choice(self.short_edge_choices)
        return ResizeShortestEdge(size, self.max_size).get_transform(image)


logger = logging.getLogger("detectron2")
#FOR COCO ANNOTATIONS
register_coco_instances("cityscape_train", {}, "/sda/zhq/data/cityscape_coco/cityscapes_annos_coco/cocoAnnotations/cityscapes_train_cocostyle.json", "/sda/zhq/data/cityscape_coco/cityscapes/leftImg8bit/train")
register_coco_instances("cityscape_val", {}, "/sda/zhq/dfeatures_targetata/cityscape_coco/cityscapes_annos_coco/cocoAnnotations/cityscapes_val_cocostyle.json", "/sda/zhq/data/cityscape_coco/cityscapes/leftImg8bit/val")
register_coco_instances("m2sodai_rgb_train", {}, "/home/omnisky/data/ZHQ/data/m2sodai/m2sodai_rgb_coco/filtered_ship_train.json", "/home/omnisky/data/ZHQ/data/m2sodai/train")
register_coco_instances("m2sodai_rgb_val", {}, "/home/omnisky/data/ZHQ/data/m2sodai/m2sodai_rgb_coco/filtered_ship_val.json", "/home/omnisky/data/ZHQ/data/m2sodai/val")
register_coco_instances("M2SODAI_hsi_train", {}, "/sda/zhq/data/m2sodai/annotations_train_new_segmentation.json", "/sda/zhq/data/m2sodai/train")
register_coco_instances("M2SODAI_hsi_val", {}, "/sda/zhq/data/m2sodai/annotations_val_new_segmentation.json", "/sda/zhq/data/m2sodai/val")

register_coco_instances("SIMD_val", {}, "/sda/zhq/data/SIMD/coco/SIMD_annotations_val.json", "/sda/zhq/data/SIMD")
# SIMD_annotations_train_mergeLongVeh_show_4817
# SIMD_annotations_train_mergeLongVeh
register_coco_instances("SIMD_train_filterd", {}, "/sda/zhq/data/SIMD/coco/SIMD_annotations_train_mergeLongVeh.json", "/sda/zhq/data/SIMD")
register_coco_instances("SIMD_val_filterd", {}, "/sda/zhq/data/SIMD/coco/SIMD_annotations_val_mergeLongVeh.json", "/sda/zhq/data/SIMD")
# tmp_LWP2.0_train
# LWP2.0_train.json
# LWP2.0_train_216
register_coco_instances("LWP_hsi_train_v2", {}, "/sda/zhq/data/LWP2.0/LWP2.0_train.json", "/sda/zhq/data/LWP2.0/train_patch")
register_coco_instances("LWP_hsi_val_v2", {}, "/sda/zhq/data/LWP2.0/LWP2.0_val.json", "/sda/zhq/data/LWP2.0/val_patch")
# LWP2.0_val_32.json
# LWP2.0_val_28.json
# train_patch
# LWP2.0_train.json

MetadataCatalog.get("LWP_hsi_train_v2").set(filter_empty_annotations=True)
# MetadataCatalog.get("LWP_hsi_val_v2").set(filter_empty_annotations=True)

# /sda/zhq/data/SIMD/coco/SIMD_annotations_train_mergeLongVeh_0818.json
register_coco_instances("MVPOD_train", {}, "/sda/zhq/data/MVPOD/MVPOD_rgb/anno/instances_train2017_filter_jpg.json", "/sda/zhq/data/MVPOD/MVPOD_rgb/train2017")
register_coco_instances("MVPOD_val", {}, "/sda/zhq/data/MVPOD/MVPOD_rgb/anno/instances_val2017_filter.json", "/sda/zhq/data/MVPOD/MVPOD_rgb/val2017")

# MetadataCatalog.get("MVPOD_train").set(filter_empty_annotations=True)
# MetadataCatalog.get("MVPOD_val").set(filter_empty_annotations=True)

def get_evaluator(cfg, dataset_name, output_folder=None):
    """
    Create evaluator(s) for a given dataset.
    This uses the special metadata "evaluator_type" associated with each builtin dataset.
    For your own dataset, you can simply create an evaluator manually in your
    script and do not have to worry about the hacky if-else logic here.
    """
    if output_folder is None:
        output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
    evaluator_list = []
    evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
    if evaluator_type in ["sem_seg", "coco_panoptic_seg"]:
        evaluator_list.append(
            SemSegEvaluator(
                dataset_name,
                distributed=True,
                output_dir=output_folder,
            )
        )
    if evaluator_type in ["coco", "coco_panoptic_seg"]:
        evaluator_list.append(COCOEvaluator(dataset_name, output_dir=output_folder))
    if evaluator_type == "coco_panoptic_seg":
        evaluator_list.append(COCOPanopticEvaluator(dataset_name, output_folder))
    if evaluator_type == "cityscapes_instance":
        return CityscapesInstanceEvaluator(dataset_name)
    if evaluator_type == "cityscapes_sem_seg":
        return CityscapesSemSegEvaluator(dataset_name)
    if evaluator_type == "pascal_voc":
        return PascalVOCDetectionEvaluator(dataset_name)
    if evaluator_type == "lvis":
        return LVISEvaluator(dataset_name, cfg, True, output_folder)
    if len(evaluator_list) == 0:
        raise NotImplementedError(
            "no Evaluator for the dataset {} with the type {}".format(dataset_name, evaluator_type)
        )
    if len(evaluator_list) == 1:
        return evaluator_list[0]
    return DatasetEvaluators(evaluator_list)


def do_test(cfg, model, current_iter=None):
    results = OrderedDict()
    pred_json_paths = {}

    for dataset_name in cfg.DATASETS.TEST:
        # ====== 原来的 DataLoader / Mapper 逻辑不变 ======
        if cfg.TEST.AUG.ENABLED:
            test_augs = [
                T.ResizeShortestEdge(min_size, cfg.TEST.AUG.MAX_SIZE, sample_style="choice")
                for min_size in cfg.TEST.AUG.MIN_SIZES
            ]
            if cfg.TEST.AUG.FLIP:
                test_augs.append(T.RandomFlip())

            mapper = (
                HSIDatasetMapper(cfg, is_train=False, augmentations=test_augs) if "hsi" in dataset_name.lower()
                else DatasetMapper(cfg, is_train=False, augmentations=test_augs)
            )
            data_loader = build_detection_test_loader(cfg, dataset_name, mapper=mapper)
        else:
            if "hsi" in dataset_name.lower():
                data_loader = build_detection_test_loader(cfg, dataset_name, mapper=HSIDatasetMapper(cfg, is_train=False))
            else:
                data_loader = build_detection_test_loader(cfg, dataset_name)

        out_dir_ds = os.path.join(cfg.OUTPUT_DIR, "inference", dataset_name)
        evaluator = get_evaluator(cfg, dataset_name, out_dir_ds)

        results_i = inference_on_dataset(model, data_loader, evaluator)

        # ====== 只在主进程复制出 predict_{dataset}_iter*.json ======
        if comm.is_main_process():
            src_json = _coco_pred_json(out_dir_ds)
            if os.path.isfile(src_json):
                iter_tag = f"{current_iter}" if current_iter is not None else "final"
                dst_json = os.path.join(out_dir_ds, f"predict_{dataset_name}_iter{iter_tag}.json")
                try:
                    shutil.copy2(src_json, dst_json)
                    pred_json_paths[dataset_name] = dst_json
                except Exception as e:
                    logger.warning(f"Failed to copy predict json for {dataset_name}: {e}")

                per_category_ap50 = _compute_per_category_ap50(dataset_name, src_json)
                _log_and_save_per_category_ap50(per_category_ap50, out_dir_ds)
                if per_category_ap50 and isinstance(results_i, dict) and "bbox" in results_i:
                    for class_name, ap50 in per_category_ap50.items():
                        results_i["bbox"][f"AP50-{class_name}"] = ap50

            logger.info(f"Evaluation results for {dataset_name}:")
            print_csv_format(results_i)

        results[dataset_name] = results_i

    # 保持向后兼容：单数据集时返回单 dict，但这里我们统一返回 (results, pred_json_paths)
    if len(results) == 1:
        return list(results.values())[0], pred_json_paths
    return results, pred_json_paths



def do_train(cfg, model, resume=False):
    model.train()
    dev = next(model.parameters()).device
    # prior_spectrum = sio.loadmat("./mat_8736_spectrum_ship_car_long_vehicle.mat")['data'].astype(np.float32)
    # prior_spectrum= torch.from_numpy(prior_spectrum)  # 不拷贝，和 a 共享内存（CPU）
    # prior_spectrum = prior_spectrum.to(device= dev)  # 这一步会拷贝到 GPU
    optimizer = build_optimizer(cfg, model)
    scheduler = build_lr_scheduler(cfg, optimizer)

    checkpointer = DetectionCheckpointer(
        model, cfg.OUTPUT_DIR, optimizer=optimizer, scheduler=scheduler
    )
    start_iter = (
        checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=resume).get("iteration", -1) + 1
    )
    #zhq
    # model.module.backbone_ctf.load_state_dict(model.module.backbone.state_dict())
    max_iter = cfg.SOLVER.MAX_ITER

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD, max_iter=max_iter
    )

    writers = default_writers(cfg.OUTPUT_DIR, max_iter) if comm.is_main_process() else []
    best_metric = None
    best_iter = -1
    main_dataset = cfg.DATASETS.TEST[0]
    scaler = GradScaler()

    # compared to "train_net.py", we do not support accurate timing and
    # precise BN here, because they are not trivial to implement in a small training loop
    # data_loader = build_detection_train_loader(cfg) #rgb


    # 分别指定 dataset_name 和 mapper
    source_name = cfg.DATASETS.TRAIN[0]
    target_name = cfg.DATASETS.TRAIN[1]

    # 新增：任务类型检测
    is_simd2m2sodai = "SIMD" in source_name.upper() and "M2SODAI" in target_name.upper()

    # 原 prior_spectrum 加载改为条件分支
    if is_simd2m2sodai:
        mat_file = "./mat_4_spectrum_ship.mat"
    else:
        mat_file = "./mat_10304_spectrum_ship_car_long_vehicle.mat"
    prior_spectrum = sio.loadmat(mat_file)['data'].astype(np.float32)
    prior_spectrum = torch.from_numpy(prior_spectrum).to(device=dev)


        # build_custom_loader 传入 ship_only 标志
    data_loader_source = build_custom_loader(cfg, dataset_name=source_name,
                                            ship_only=is_simd2m2sodai)
    data_loader_target = build_custom_loader(cfg, dataset_name=target_name)

    #oversample
    # dataset_dicts = DatasetCatalog.get(source_name)
    # ratios = {0: 2.31, 1: 1.0, 2: 1.69}  # 假设 0:boat, 1:car, 2:long
    # sampler = CategoryBalancedSampler(dataset_dicts, ratios)
    # redefing the dataloader to adapting to the new yaml setting
    # data_loader_source = build_custom_loader(cfg, dataset_name=source_name, sampler = sampler)
    # data_loader_source = build_custom_loader(cfg, dataset_name=source_name)
    # data_loader_target = build_custom_loader(cfg, dataset_name=target_name)
    logger.info("Starting training from iteration {}".format(start_iter))
    with EventStorage(start_iter) as storage:
        for data_source, data_target, iteration in zip(data_loader_source,data_loader_target, range(start_iter, max_iter)):
            # torch.cuda.empty_cache()
            # torch.cuda.reset_peak_memory_stats()
            storage.iter = iteration
            # optimizer.zero_grad()
            optimizer.zero_grad(set_to_none=True)
            # RGB domain -> HSI domain yu zishiying
            # pdb.set_trace()
            # save_image_show_Aug(data_source, 0)
            with torch.amp.autocast('cuda'):  # 自动混合精度训练
                loss_dict = model(data_source, data_target, prior_spectrum)
            # eigen_cam_on_fpn_p234(model, data_target, out_dir="./cam_fpn_easy")
            # save_all_cam_from_cache(model, out_dir="./cam_fpn_easy", iter_idx=iteration)
            losses = sum(loss_dict.values())
            assert torch.isfinite(losses).all(), loss_dict
            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)  # <-- unscale before clipping
            # 防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # 使用 GradScaler 更新优化器
            scaler.step(optimizer)
            scaler.update()

            storage.put_scalar("lr", optimizer.param_groups[0]["lr"], smoothing_hint=False)
            scheduler.step()
            # loss_dict = model(data_source, data_target, prior_spectrum)
            # losses = sum(loss_dict.values())
            # assert torch.isfinite(losses).all(), loss_dict

            loss_dict_reduced = {k: v.item() for k, v in comm.reduce_dict(loss_dict).items()}
            losses_reduced = sum(loss for loss in loss_dict_reduced.values())
            if comm.is_main_process():
                storage.put_scalars(total_loss=losses_reduced, **loss_dict_reduced)

            # optimizer.zero_grad()
            # losses.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # optimizer.step()

            # storage.put_scalar("lr", optimizer.param_groups[0]["lr"], smoothing_hint=False)
            # scheduler.step()

            if (
                    cfg.TEST.EVAL_PERIOD > 0
                    and (iteration + 1) % cfg.TEST.EVAL_PERIOD == 0
                    and iteration != max_iter - 1
            ):
                results, pred_jsons = do_test(cfg, model, current_iter=iteration + 1)
                comm.synchronize()

                # 兼容单/多数据集两种返回结构
                if isinstance(results, dict) and main_dataset in results:
                    res_main = results[main_dataset]
                else:
                    res_main = results  # 单数据集场景

                # 优先取 COCO 的 "bbox/AP"，取不到再尝试顶层 "AP"
                cur_metric = _dig(res_main, "bbox/AP50")
                if cur_metric is None and isinstance(res_main, dict):
                    cur_metric = res_main.get("AP", None)

                if cur_metric is None:
                    if comm.is_main_process():
                        logger.warning(f"[BestTracker] metric not found in results: {res_main}")
                else:
                    if (best_metric is None) or (cur_metric > best_metric):
                        best_metric = cur_metric
                        best_iter = iteration + 1
                        if comm.is_main_process():
                            # 1) 保存最优权重（固定名 model_best.pth）
                            checkpointer.save("model_best")
                            logger.info(
                                f"[BestTracker] New best at iter {best_iter}: AP={best_metric:.4f} (bbox/AP if available)")

                            # 2) 同步对应的 predict.json
                            if main_dataset in pred_jsons:
                                src = pred_jsons[main_dataset]
                                dst = os.path.join(cfg.OUTPUT_DIR, "inference", main_dataset,
                                                   f"predict_best_{main_dataset}.json")
                                try:
                                    shutil.copy2(src, dst)
                                    logger.info(f"[BestTracker] Updated best predict json: {dst}")
                                except Exception as e:
                                    logger.warning(f"[BestTracker] Failed to copy best predict json: {e}")

            if iteration - start_iter > 5 and (
                (iteration + 1) % 20 == 0 or iteration == max_iter - 1
            ):
                for writer in writers:
                    writer.write()
            periodic_checkpointer.step(iteration)


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    add_focal_ce(cfg)
    add_loss_seg(cfg)
    add_loss_discriminator(cfg)
    add_loss_sali(cfg)
    add_loss_recon(cfg)
    add_loss_calibration(cfg)
    add_rbf_sigma_scale(cfg)
    add_rbf_k(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(
        cfg, args
    )  # if you don't like any of the default setup, write your own setup code
    return cfg


def main(args):
    set_seed(42)
    cfg = setup(args)
    model = build_model(cfg)
    logger.info("Model:\n{}".format(model))
    if args.eval_only:
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        results, _ = do_test(cfg, model, current_iter="final")
        return results

    distributed = comm.get_world_size() > 1
    if distributed:
        model = DistributedDataParallel(
            model, device_ids=[comm.get_local_rank()], broadcast_buffers=False,  find_unused_parameters=True
        )
    do_train(cfg, model, resume=args.resume)
    return do_test(cfg, model)


def invoke_main() -> None:
    args = default_argument_parser().parse_args()
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )


if __name__ == "__main__":
    invoke_main()  # pragma: no cover
