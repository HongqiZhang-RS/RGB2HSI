# pca_fit_target.py
import os
import glob
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import scipy.io as sio

# -------------------------
# 数据集：从文件夹读取 HSI
# 支持 .mat / .npy / .npz
# 输出 dict: {"image": torch.Tensor (C,H,W)}
# -------------------------
class FolderHSIDataset(Dataset):
    def __init__(self, root, exts=(".mat", ".npy", ".npz"), band_first=True, dtype=np.float32):
        self.root = root
        self.exts = exts
        self.dtype = dtype
        self.band_first = band_first
        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(root, f"**/*{ext}"), recursive=True))
        if not files:
            raise FileNotFoundError(f"No HSI files with extensions {exts} found under {root}")
        self.files = sorted(files)

    def __len__(self):
        return len(self.files)

    def _load_mat(self, path):
        md = sio.loadmat(path)
        # 常见键名优先
        pri_keys = ["image", "img", "data", "cube", "hsi", "I", "HSI"]
        arr = None
        for k in pri_keys:
            if k in md and isinstance(md[k], np.ndarray) and md[k].ndim == 3:
                arr = md[k]
                break
        if arr is None:
            # 自动挑第一个 3D 数组
            for k, v in md.items():
                if isinstance(v, np.ndarray) and v.ndim == 3:
                    arr = v
                    break
        if arr is None:
            raise ValueError(f"{path}: no 3D array found in .mat file.")
        return arr

    def _load_npy(self, path):
        arr = np.load(path, allow_pickle=False)
        if arr.ndim != 3:
            raise ValueError(f"{path}: expected 3D array, got shape {arr.shape}")
        return arr

    def _load_npz(self, path):
        z = np.load(path)
        arr = None
        for k in z.files:
            v = z[k]
            if isinstance(v, np.ndarray) and v.ndim == 3:
                arr = v
                break
        if arr is None:
            raise ValueError(f"{path}: no 3D array in .npz")
        return arr

    def __getitem__(self, idx):
        path = self.files[idx]
        ext = os.path.splitext(path)[1].lower()
        if ext == ".mat":
            arr = self._load_mat(path)
        elif ext == ".npy":
            arr = self._load_npy(path)
        elif ext == ".npz":
            arr = self._load_npz(path)
        else:
            raise ValueError(f"Unsupported extension: {ext}")

        arr = np.asarray(arr)
        # 统一到 (C,H,W)
        # if arr.shape[0] in (1,3) and arr.ndim == 3 and arr.shape[0] < arr.shape[-1]:
        #     # 可能已经是 (C,H,W)；不动
        #     pass
        # elif arr.shape[-1] < arr.shape[0]:
        #     # 已是 (C,H,W)
        #     pass
        # else:
        #     # 当成 (H,W,C) -> (C,H,W)
        #     arr = np.transpose(arr, (2,0,1))

        # 强制 HWC → CHW（适用于 H==W 且 C 为最后维的数据）
        if arr.ndim == 3 and arr.shape[0] == arr.shape[1]:
            arr = np.transpose(arr, (2, 0, 1))  # (H,W,C) → (C,H,W)



        arr = arr.astype(self.dtype, copy=False)
        img = torch.from_numpy(arr)  # (C,H,W), float32
        return {"image": img, "path": path}

# -------------------------
# PCA 拟合
# -------------------------
@torch.no_grad()
def fit_pca_topk_from_loader(hsi_loader, C, k=3, max_pixels=2_000_000, dtype=torch.float32, device='cpu'):
    """
    从 dataloader 里抽样像素做 PCA（对 band 维做协方差），返回 W0: (k, C) numpy 和 MU: (C,) numpy
    - 假设每个 batch 元素里有 key 'image'，形状 (C,H,W)
    """
    Xs = []
    tot = 0
    for batch in hsi_loader:
        imgs = batch["image"]  # (B?,C,H,W) 或 (C,H,W)
        if isinstance(imgs, torch.Tensor) and imgs.dim() == 3:
            imgs = imgs.unsqueeze(0)  # (1,C,H,W)
        elif isinstance(imgs, list) and isinstance(imgs[0], torch.Tensor):
            # 兼容 MapDataset 风格
            imgs = torch.stack(imgs, dim=0)
        B, Cb, H, W = imgs.shape
        assert Cb == C, f"Band mismatch: expected {C}, got {Cb}. You can pass --C to override."

        # 拉平成 (B*H*W, C)，并随机子采样
        x = imgs.permute(0,2,3,1).reshape(-1, C).to(device=device, dtype=dtype)
        n = x.shape[0]
        remaining = max(0, max_pixels - tot)
        if remaining <= 0:
            break
        take = min(n, remaining)
        if take > 0:
            idx = torch.randperm(n, device=device)[:take]
            Xs.append(x[idx].cpu())
            tot += take
        if tot >= max_pixels:
            break

    if not Xs:
        raise RuntimeError("No pixels sampled. Check your data and max_pixels setting.")
    X = torch.cat(Xs, dim=0)  # (N, C)
    mu = X.mean(dim=0, keepdim=True)            # (1, C)
    Xc = X - mu

    # SVD 做 PCA：Xc ≈ U S V^T，Vh: (C, C)
    # 用 CPU 以提升稳定性
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)  # Vh: (C, C)
    Vk = Vh[:k, :]                                        # (k, C)

    W0 = Vk.cpu().numpy().astype(np.float32)
    MU = mu.squeeze(0).cpu().numpy().astype(np.float32)   # (C,)
    return W0, MU

# -------------------------
# CLI
# -------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Fit PCA (k=3) for target HSI folder and save W0, mu")
    ap.add_argument("--data_dir", type=str, required=True, help="Folder containing HSI files (.mat/.npy/.npz)")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory to save W0 and mu")
    ap.add_argument("--C", type=int, required=True, help="Number of spectral bands (channels)")
    ap.add_argument("--k", type=int, default=3, help="Top-k principal components (default: 3)")
    ap.add_argument("--max_pixels", type=int, default=2_000_000, help="Max sampled pixels for PCA")
    ap.add_argument("--batch_size", type=int, default=1, help="Dataloader batch size (default:1)")
    ap.add_argument("--num_workers", type=int, default=0, help="Dataloader workers (default:0)")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Where to accumulate samples and run SVD")
    ap.add_argument("--exts", type=str, default=".mat,.npy,.npz", help="Comma-separated extensions to include")
    ap.add_argument("--shuffle", action="store_true", help="Shuffle files when loading")
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    exts = tuple([e.strip() for e in args.exts.split(",") if e.strip()])
    dataset = FolderHSIDataset(
        root=args.data_dir,
        exts=exts,
        dtype=np.float32
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers,
        collate_fn=lambda batch: {
            "image": torch.stack([b["image"] for b in batch], dim=0),  # (B,C,H,W)
            "path": [b["path"] for b in batch]
        }
    )

    device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    if args.device == "cuda" and device != "cuda":
        print("[Warn] CUDA requested but not available; falling back to CPU.")

    W0, MU = fit_pca_topk_from_loader(
        hsi_loader=loader,
        C=args.C,
        k=args.k,
        max_pixels=args.max_pixels,
        dtype=torch.float32,
        device=device
    )

    w_path = os.path.join(args.out_dir, f"target_W0_{args.k}x{args.C}.npy")
    m_path = os.path.join(args.out_dir, f"target_mu_{args.C}.npy")
    np.save(w_path, W0)
    np.save(m_path, MU)
    print(f"[OK] Saved W0 to: {w_path}")
    print(f"[OK] Saved mu to: {m_path}")

if __name__ == "__main__":
    main()
