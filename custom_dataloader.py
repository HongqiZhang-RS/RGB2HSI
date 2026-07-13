from detectron2.data import (
    get_detection_dataset_dicts,
    build_batch_data_loader,
    DatasetMapper,
)
from detectron2.data.samplers import TrainingSampler
from detectron2.data.common import DatasetFromList, MapDataset
import detectron2.data.transforms as T
import albumentations as A
from customdatasetmapper_hsi import HSIDatasetMapper
from detectron2.data.samplers import TrainingSampler, RepeatFactorTrainingSampler
from detectron2.data import get_detection_dataset_dicts, DatasetFromList, MapDataset, build_batch_data_loader

import cv2

import copy

def _filter_ship_only(dataset_dicts, ship_cat_id=1):
    """只保留 ship 类 annotation，并将其 category_id 重映射为 0。"""
    filtered = []
    for d in dataset_dicts:
        annos = [a for a in d.get("annotations", []) if a["category_id"] == ship_cat_id]
        if annos:
            new_d = copy.copy(d)
            new_d["annotations"] = [{**a, "category_id": 0} for a in annos]
            filtered.append(new_d)
    return filtered


def get_mapper_for_dataset(dataset_name, cfg):
    if "hsi" in dataset_name.lower():
        return HSIDatasetMapper(cfg, is_train=True)
    else:
        return DatasetMapper(cfg, is_train=True, augmentations=
        [
            T.RandomFlip(horizontal=True, vertical=False),

            T.Albumentations(
                A.SafeRotate(limit=45, p=0.5, interpolation=cv2.INTER_LINEAR)),
            T.ResizeShortestEdge(short_edge_length=cfg.INPUT.MIN_SIZE_TRAIN,
                                 max_size=cfg.INPUT.MAX_SIZE_TRAIN, sample_style='choice'),  # 最后统一尺寸

            T.Albumentations(A.GaussianBlur(blur_limit=(3, 7), sigma_limit=0.2, p=0.5)),
            T.RandomBrightness(0.8, 1.2),
            T.RandomContrast(0.5, 1.5),
        ]
                             )
        

# def build_custom_loader(cfg, dataset_name, sampler = None):
#     dataset_dicts = get_detection_dataset_dicts([dataset_name], filter_empty=True)
#     mapper = get_mapper_for_dataset(dataset_name, cfg)
#
#     # 正确包装为 Detectron2 支持的 Dataset 类型
#     dataset = DatasetFromList(dataset_dicts, copy=False)
#     dataset = MapDataset(dataset, mapper)
#     if sampler is None:
#         sampler = TrainingSampler(len(dataset_dicts))
#
#     data_loader = build_batch_data_loader(
#         dataset=dataset,
#         sampler=sampler,
#         total_batch_size=cfg.SOLVER.IMS_PER_BATCH,
#         num_workers=cfg.DATALOADER.NUM_WORKERS,
#     )
#     return data_loader


def build_custom_loader(cfg, dataset_name, sampler=None, ship_only=False):
    # dataset_dicts = get_detection_dataset_dicts([dataset_name], filter_empty=True)
    # mapper = get_mapper_for_dataset(dataset_name, cfg)
    dataset_dicts = get_detection_dataset_dicts([dataset_name], filter_empty=True)
    # 新增：ship-only 过滤
    if ship_only and "hsi" not in dataset_name.lower():
        dataset_dicts = _filter_ship_only(dataset_dicts, ship_cat_id=1)
    mapper = get_mapper_for_dataset(dataset_name, cfg)



    dataset = DatasetFromList(dataset_dicts, copy=False)
    dataset = MapDataset(dataset, mapper)

    if sampler is None:
        if cfg.DATALOADER.SAMPLER_TRAIN == "RepeatFactorTrainingSampler":
            # 用官方工具函数计算每张图的重复因子
            repeat_factors = RepeatFactorTrainingSampler.repeat_factors_from_category_frequency(
                dataset_dicts, cfg.DATALOADER.REPEAT_THRESHOLD
            )
            sampler = RepeatFactorTrainingSampler(repeat_factors)
        else:
            from detectron2.data.samplers import TrainingSampler
            sampler = TrainingSampler(len(dataset_dicts))

    data_loader = build_batch_data_loader(
        dataset=dataset,
        sampler=sampler,
        total_batch_size=cfg.SOLVER.IMS_PER_BATCH,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
    )
    return data_loader

