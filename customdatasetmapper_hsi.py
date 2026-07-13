import copy
import torch
import numpy as np
import h5py
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.structures import BoxMode


def load_mat_auto(file_path):
    """
    自动判断并加载 MATLAB 文件（HDF5 或旧版 .mat）
    返回 dict，键值依据文件内容而定。"""
    def is_hdf5(path):
        with open(path, 'rb') as f:
            header = f.read(8)
            return header == b'\x89HDF\r\n\x1a\n'

    if is_hdf5(file_path):
        with h5py.File(file_path, 'r') as f:
            # 请根据实际变量名调整 'data'
            return {k: np.array(f[k]) for k in f.keys()}
    else:
        import scipy.io
        return scipy.io.loadmat(file_path, struct_as_record=True, squeeze_me=True)


class HSIDatasetMapper:
    """
    自定义 HSI 数据集 mapper，支持外部传入的数据增强

    Args:
        cfg: Detectron2 配置
        is_train (bool): 训练/测试模式区别，可用于控制是否应用增强
        augmentations (list[Augmentation]): Detectron2 的数据增强列表
    """
    def __init__(self, cfg, is_train=True, augmentations=None):
        # 根据 cfg 或传入值决定是否启用增强
        self.is_train = is_train
        self.augmentations = augmentations if augmentations is not None else []

    def __call__(self, dataset_dict):
        """
        将一个 dataset_dict 转换为训练/测试所需的输入格式
        """
        dataset_dict = copy.deepcopy(dataset_dict)

        # 1. 读取 HSI 文件
        mat_dict = load_mat_auto(dataset_dict['file_name'])
        # 假设高光谱数据在 'data' 键下
        hsi = mat_dict['data'].astype(np.float32)
        assert hsi.ndim == 3, f"HSI 数据应为 3D 数组，当前维度: {hsi.ndim}"
        H, W, C = hsi.shape
        assert C >= 3, "HSI 数据至少需要包含 3 个波段"

        # 2. 构造增强管道
        aug_input = T.AugInput(hsi)
        transform_list = T.AugmentationList(self.augmentations)(aug_input) if self.augmentations else []

        # 3. 图像转换为 Tensor，shape: [C, H, W]
        if self.augmentations:
            image = torch.as_tensor(aug_input.image.transpose(2, 0, 1).copy(), dtype=torch.float32)
        else:
            image = torch.as_tensor(aug_input.image.transpose(2, 0, 1), dtype=torch.float32)

        # 4. 标注处理
        annos = []
        for anno in dataset_dict.get('annotations', []):
            ann = utils.transform_instance_annotations(
                anno,
                transforms=transform_list,
                image_size=(aug_input.image.shape[0], aug_input.image.shape[1])
            )
            ann['bbox_mode'] = BoxMode.XYXY_ABS
            annos.append(ann)

        instances = utils.annotations_to_instances(annos, image.shape[1:])

        return {
            'image': image,
            'instances': instances,
            'height': H,
            'width': W,
            'image_id': dataset_dict.get('image_id', None),
        }


# Usage 示例：
# from detectron2.data import build_detection_test_loader
# from detectron2.data import transforms as T
# test_augs = [
#     T.ResizeShortestEdge(400, 1333, sample_style='choice'),
#     T.ResizeShortestEdge(600, 1333, sample_style='choice'),
#     T.ResizeShortestEdge(800, 1333, sample_style='choice'),
#     T.RandomFlip()
# ]
# mapper = HSIDatasetMapper(cfg, is_train=False, augmentations=test_augs)
# data_loader = build_detection_test_loader(cfg, 'LWP_hsi_val_v2', mapper=mapper)
