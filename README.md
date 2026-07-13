# DA Faster RGB2HSI

This repository provides the training and evaluation code for hyperspectral remote sensing object detection via cross-domain learning from visible images.

## Dataset Downloads

- [MVPOD_Released.zip](https://pan.baidu.com/s/1rL-V_46lXvidnCopUbb6LA) (Baidu Netdisk extraction code: `uq45`)
- [SIMD_Released.zip](https://pan.baidu.com/s/1SdC4EbvwnYrzCDbtV27sbQ) (Baidu Netdisk extraction code: `uq45`)
- [LWP2_Released.zip](https://pan.baidu.com/s/1GzlLXlavj8frI-rJVqd33A) (Baidu Netdisk extraction code: `uq45`)

## Checkpoint Downloads

- [Weight](https://pan.baidu.com/s/1n7cq5x5osHXNz-zgWM_57w) (Baidu Netdisk extraction code: `vt1q`)

## Installation

The released checkpoints were trained and evaluated with the following environment:

- Linux
- Python 3.9.12
- NVIDIA GPU with CUDA 12.4/12.5
- PyTorch 2.6.0+cu124
- torchvision 0.21.0+cu124
- Detectron2 0.6
- OpenCV 4.11.0, numpy 2.0.2, Pillow 9.5.0, fvcore 0.1.5.post20221221, iopath 0.1.9

A typical setup is:

```bash
conda create -n da-faster-rgb2hsi python=3.9 -y
conda activate da-faster-rgb2hsi

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install numpy==2.0.2 opencv-python scipy h5py scikit-learn albumentations matplotlib grad-cam tqdm pycocotools
```

Then install Detectron2 0.6 with a build that matches your PyTorch and CUDA versions. The code expects `detectron2.modeling.da_modules.image_level_discriminators` to be available, so use the same Detectron2/DA-Detectron2 fork used for training or add this module before running.

If your machine uses a different CUDA version, install the corresponding PyTorch/torchvision build and rebuild Detectron2 accordingly.

## Example: SIMD2LWP2.0

The example below trains with `SIMD` as the visible/RGB source domain and `LWP2.0` as the hyperspectral target domain.

Before running, check that the dataset paths registered in `train_net.py` match your local paths:

```python
register_coco_instances("SIMD_train_filterd", {}, "/path/to/SIMD_annotations_train_mergeLongVeh.json", "/path/to/SIMD")
register_coco_instances("LWP_hsi_train_v2", {}, "/path/to/LWP2.0_train.json", "/path/to/LWP2.0/train_patch")
register_coco_instances("LWP_hsi_val_v2", {}, "/path/to/LWP2.0_val.json", "/path/to/LWP2.0/val_patch")
```

HSI `.mat` files should contain a variable named `data` with shape `H x W x C`.

## Train

```bash
MPLCONFIGDIR=/tmp/matplotlib CUDA_VISIBLE_DEVICES=0 \
python ./train_net.py \
  --config-file ./config/faster_rcnn_R_101_FPN_SIMD2LWP2.yaml \
  --num-gpus 1 \
  OUTPUT_DIR ./output/SIMD2LWP2_train
```

The config uses the pretrained detector weight specified by `MODEL.WEIGHTS`. If your pretrained weight path is different, override it:

```bash
MODEL.WEIGHTS /path/to/model_final_R101_FPN_Copy_Patse.pkl
```

Training outputs, logs, and checkpoints will be saved under `OUTPUT_DIR`.

## Test a Trained Checkpoint

Example using the trained SIMD2LWP2.0 checkpoint:

```bash
MPLCONFIGDIR=/tmp/matplotlib CUDA_VISIBLE_DEVICES=0 \
python ./train_net.py \
  --config-file ./Weight/SIMD2LWP2/config.yaml \
  --eval-only \
  --num-gpus 1 \
  MODEL.WEIGHTS ./Weight/SIMD2LWP2/model_best.pth \
  OUTPUT_DIR ./output/eval_SIMD2LWP2_best_AP50
```

Main results are printed in the terminal. The prediction files are saved to:

```text
./output/eval_SIMD2LWP2_best_AP50/inference/LWP_hsi_val_v2/
```

Per-category AP50 is saved to:

```text
./output/eval_SIMD2LWP2_best_AP50/inference/LWP_hsi_val_v2/per_category_ap50.txt
```

## Required Small Files

Keep these files in the repository:

```text
pca_out/
mat_4_spectrum_ship.mat
mat_10304_spectrum_ship_car_long_vehicle.mat
mat_7680_spectrum_ship_car_long_vehicle.mat
mat_8736_spectrum_ship_car_long_vehicle.mat
```

`pca_out/` is loaded during model initialization. The `mat_*.mat` files provide spectral priors used during training.

Download the checkpoint package from the link above and extract it in the repository root. For the SIMD2LWP2.0 example, the trained checkpoint is expected at:

```text
Weight/SIMD2LWP2/model_best.pth
```

Training and evaluation may generate `output/` and temporary `.mat` files such as `tensor_*.mat`, `source_*.mat`, `target_*.mat`, or `data_source_nor_hsi*.mat`; these files are not required for setup.

## Citation

If this code is useful for your research, please cite:

- [Hyperspectral Remote Sensing Object Detection via Cross Domain Learning from Visible Images](https://ieeexplore.ieee.org/abstract/document/11481154/)
- [Spectral-spatial out-of-distribution-based unsupervised band selection method for hyperspectral anomaly detection](https://ieeexplore.ieee.org/abstract/document/10750356/)
