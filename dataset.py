"""
PyTorch Dataset + 数据增强 + 批次/开集/少样本切分。
"""
import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder
from pathlib import Path


_SPEC_PAIR_WORKER_BLAS_LIMITER = None


class GCMSAugmentation:
    """RT × m/z 二维张量数据增强 (含 GC-MS 专用变换)。"""

    def __init__(self, cfg):
        self.intensity_lo, self.intensity_hi = cfg.aug_intensity_scale
        self.noise_std = cfg.aug_noise_std
        self.mask_ratio = cfg.aug_mask_ratio
        self.rt_shift = cfg.aug_rt_shift_max
        self.mz_shift = cfg.aug_mz_shift_max
        # GC-MS 专用
        self.baseline_amp = cfg.aug_baseline_wander_amp
        self.baseline_freq = cfg.aug_baseline_wander_freq
        self.peak_broaden_sigma = cfg.aug_peak_broaden_sigma
        self.peak_broaden_prob = float(
            min(max(getattr(cfg, "aug_peak_broaden_prob", 0.1), 0.0), 1.0)
        )
        self.fast_noise = bool(getattr(cfg, "aug_fast_noise", False))
        self.fast_mask = bool(getattr(cfg, "aug_fast_mask", False))
        self.rt_warp_strength = cfg.aug_rt_warp_strength
        self.rt_warp_prob = float(
            min(max(getattr(cfg, "aug_rt_warp_prob", 0.2), 0.0), 1.0)
        )
        self.mz_channel_drop = cfg.aug_mz_channel_drop
        self.tic_jitter = cfg.aug_tic_jitter
        self.rt_pair_enabled = bool(getattr(cfg, "rt_pair_enabled", False))
        if self.rt_pair_enabled:
            if (cfg.in_channels != 2 or getattr(cfg, "input_raw_pca_enabled", False)
                    or getattr(cfg, "input_pca_precomputed", False)):
                raise ValueError("RT 配对平移仅支持未做 PCA 的双通道输入")
            rt_range = np.asarray(cfg.rt_range, dtype=np.float64)
            if (rt_range.shape != (2,) or not np.isfinite(rt_range).all()
                    or rt_range[1] <= rt_range[0] or cfg.rt_bins < 2):
                raise ValueError("RT 配对平移要求有效的分钟范围和至少两个 RT 点")
            self.rt_pair_bins = int(cfg.rt_bins)
            # 当前物理 RT 网格由 linspace 生成，包含两个端点；配置范围单位为分钟。
            self.rt_pair_step_seconds = float(
                (rt_range[1] - rt_range[0]) * 60.0 / (self.rt_pair_bins - 1)
            )
            max_seconds = float(cfg.rt_pair_shift_seconds)
            if (not np.isfinite(max_seconds) or max_seconds <= 0
                    or max_seconds >= (rt_range[1] - rt_range[0]) * 60.0):
                raise ValueError("RT 配对平移幅度须为正数且小于整个 RT 范围")
            self.rt_pair_max_points = int(np.floor(max_seconds / self.rt_pair_step_seconds))
            if self.rt_pair_max_points < 1:
                raise ValueError("RT 配对平移幅度小于一个 RT 网格间隔")

        self.spec_pair_enabled = bool(getattr(cfg, "spec_pair_enabled", False))
        if self.spec_pair_enabled and self.rt_pair_enabled:
            raise ValueError("spec_pair_enabled 与 rt_pair_enabled 不能同时开启")
        self.spec_pair_norm_min = float(getattr(cfg, "spec_pair_norm_min", 0.6))
        self.spec_pair_norm_max = float(getattr(cfg, "spec_pair_norm_max", 1.8))
        if self.spec_pair_enabled:
            if (cfg.in_channels != 2 or getattr(cfg, "input_raw_pca_enabled", False)
                    or getattr(cfg, "input_pca_precomputed", False)):
                raise ValueError("非RT谱形配对仅支持未做 PCA 的双通道输入")
            if (not (0.0 <= self.spec_pair_norm_min <= self.spec_pair_norm_max < float("inf"))):
                raise ValueError("spec_pair 范数系数须满足 0 <= min <= max")
        self.spec_pair_basis = None
        self.spec_pair_resid_norm = 0.0

    def __call__(self, x: np.ndarray, return_background=False):
        """x: (C, H, W) float32；配对时同时跟踪无噪声背景。"""
        params = self._sample_params(*x.shape)
        return self._apply_params(x, params, return_background=return_background)

    def _sample_params(self, C, H, W):
        """按 __call__ 原有顺序一次性抽取全部随机参数（不执行张量计算）。"""
        p = {}
        # 1. 随机强度缩放
        p["scale"] = np.random.uniform(self.intensity_lo, self.intensity_hi)
        # 2. 高斯噪声（已乘 noise_std）
        if self.noise_std > 0:
            if self.fast_noise:
                p["noise_th"] = torch.randn((C, H, W), dtype=torch.float32).mul_(self.noise_std)
            else:
                p["noise_np"] = np.random.randn(C, H, W).astype(np.float32) * self.noise_std
        # 3. 随机 patch mask
        p["patches"] = None
        if self.mask_ratio > 0:
            n_patches = max(1, int(H * W * self.mask_ratio / (16 * 16)))
            if self.fast_mask:
                rhs = np.random.randint(4, 17, size=n_patches).tolist()
                rws = np.random.randint(4, 17, size=n_patches).tolist()
                y0s = (np.random.rand(n_patches)
                       * np.maximum(1, H - np.asarray(rhs))).astype(np.int64).tolist()
                x0s = (np.random.rand(n_patches)
                       * np.maximum(1, W - np.asarray(rws))).astype(np.int64).tolist()
                p["patches"] = list(zip(rhs, rws, y0s, x0s))
            else:
                patches = []
                for _ in range(n_patches):
                    rh = np.random.randint(4, 17)
                    rw = np.random.randint(4, 17)
                    y0 = np.random.randint(0, max(1, H - rh))
                    x0 = np.random.randint(0, max(1, W - rw))
                    patches.append((rh, rw, y0, x0))
                p["patches"] = patches
        # 4. 随机 RT/m/z 平移
        p["shift"] = None
        if self.rt_shift > 0 or self.mz_shift > 0:
            dy = np.random.randint(-self.rt_shift, self.rt_shift + 1)
            dx = np.random.randint(-self.mz_shift, self.mz_shift + 1)
            p["shift"] = (dy, dx)
        # 5. 基线漂移 (低频正弦叠加, 模拟色谱基线漂移)
        p["baseline"] = None
        if self.baseline_amp > 0 and np.random.rand() < 0.5:
            n_freq = np.random.randint(1, self.baseline_freq + 1)
            t = np.linspace(0, 2 * np.pi * n_freq, H, dtype=np.float32)
            phase = np.random.uniform(0, 2 * np.pi)
            amp = np.random.uniform(0, self.baseline_amp)
            p["baseline"] = amp * np.sin(t + phase)
        # 6. 峰展宽/收窄
        p["sigma"] = None
        if self.peak_broaden_sigma > 0 and np.random.rand() < self.peak_broaden_prob:
            p["sigma"] = np.random.uniform(0.5, self.peak_broaden_sigma)
        # 7. RT 非线性扭曲
        p["idx_map"] = None
        if self.rt_warp_strength > 0 and np.random.rand() < self.rt_warp_prob:
            n_ctrl = np.random.randint(3, 6)
            ctrl_x = np.linspace(0, 1, n_ctrl)
            ctrl_y = ctrl_x + np.random.randn(n_ctrl).astype(np.float32) \
                     * self.rt_warp_strength
            ctrl_y = np.sort(ctrl_y)
            ctrl_y = (ctrl_y - ctrl_y[0]) / (ctrl_y[-1] - ctrl_y[0] + 1e-8)
            warp_map = np.interp(np.linspace(0, 1, H), ctrl_x, ctrl_y)
            p["idx_map"] = np.clip(warp_map * (H - 1), 0, H - 1).astype(np.int64)
        # 8. m/z 通道随机丢弃
        p["drop_idx"] = None
        if self.mz_channel_drop > 0 and np.random.rand() < 0.3:
            n_drop = max(1, int(W * self.mz_channel_drop))
            p["drop_idx"] = np.random.choice(W, n_drop, replace=False)
        # 9. TIC 归一化抖动
        p["jitter"] = None
        if self.tic_jitter > 0 and np.random.rand() < 0.5:
            p["jitter"] = 1.0 + np.random.uniform(-self.tic_jitter, self.tic_jitter)
        return p

    def _apply_params(self, x_in, params, return_background=False):
        """按给定随机参数做确定性变换，不调用任何随机数接口。"""
        x = x_in.copy()
        C, H, _ = x.shape
        background = None
        if return_background:
            background = np.broadcast_to(
                x.min(axis=(1, 2))[:, None, None], (C, H, 1)
            ).copy()

        # 1. 随机强度缩放
        x *= params["scale"]
        if background is not None:
            background *= params["scale"]

        # 2. 高斯噪声
        if "noise_th" in params:
            torch.from_numpy(x).add_(params["noise_th"])
        elif "noise_np" in params:
            x += params["noise_np"]

        # 3. 随机 patch mask
        if params["patches"] is not None:
            for rh, rw, y0, x0 in params["patches"]:
                x[:, y0:y0+rh, x0:x0+rw] = 0.0

        # 4. 随机 RT/m/z 平移
        if params["shift"] is not None:
            dy, dx = params["shift"]
            x = np.roll(x, dy, axis=1)
            x = np.roll(x, dx, axis=2)
            if background is not None:
                background = np.roll(background, dy, axis=1)

        # 5. 基线漂移
        if params["baseline"] is not None:
            baseline = params["baseline"]
            x += baseline[np.newaxis, :, np.newaxis]
            if background is not None:
                background += baseline[np.newaxis, :, np.newaxis]

        # 6. 峰展宽/收窄
        if params["sigma"] is not None:
            from scipy.ndimage import gaussian_filter1d
            sigma = params["sigma"]
            for c in range(C):
                x[c] = gaussian_filter1d(x[c], sigma=sigma, axis=0)
                if background is not None:
                    background[c] = gaussian_filter1d(background[c], sigma=sigma, axis=0)

        # 7. RT 非线性扭曲
        if params["idx_map"] is not None:
            idx_map = params["idx_map"]
            x = x[:, idx_map, :]
            if background is not None:
                background = background[:, idx_map, :]

        # 8. m/z 通道随机丢弃
        if params["drop_idx"] is not None:
            x[:, :, params["drop_idx"]] = 0.0

        # 9. TIC 归一化抖动
        if params["jitter"] is not None:
            x *= params["jitter"]
            if background is not None:
                background *= params["jitter"]

        if return_background:
            return x, background
        return x

    @staticmethod
    def _shift_rt(x, points, background):
        """沿 RT 整数格平移；正数表示出峰变晚，空缺填目的位置的背景。"""
        if abs(points) >= x.shape[1]:
            raise ValueError("RT 平移不得移出整个时间范围")
        shifted = np.empty_like(x)
        shifted[:] = background
        if points > 0:
            shifted[:, points:, :] = x[:, :-points, :]
        elif points < 0:
            shifted[:, :points, :] = x[:, -points:, :]
        else:
            shifted[:] = x
        return shifted

    def paired(self, x):
        """一次共享增强后生成基础/平移两路，返回实际平移秒数。"""
        if not self.rt_pair_enabled:
            raise ValueError("生成 RT 配对样本前须启用 rt_pair_enabled")
        if x.ndim != 3 or x.shape[0] != 2 or x.shape[1] != self.rt_pair_bins:
            raise ValueError("RT 配对样本形状与双通道 RT 网格配置不一致")
        base, background = self(x, return_background=True)
        points = int(np.random.randint(-self.rt_pair_max_points, self.rt_pair_max_points + 1))
        shifted = self._shift_rt(base, points, background)
        return base, shifted, float(points * self.rt_pair_step_seconds)

    def set_spec_pair_basis(self, basis, resid_norm_median):
        """挂载训练集批次残差正交基（只读，便于 DataLoader 多进程写时复制共享内存）。"""
        basis = np.ascontiguousarray(basis, dtype=np.float32)
        if basis.ndim != 4 or basis.shape[0] < 1:
            raise ValueError("spec_pair 基向量须为 (K, C, H, W) 非空四维数组")
        basis.flags.writeable = False
        self.spec_pair_basis = basis
        self.spec_pair_resid_norm = float(resid_norm_median)
        if not np.isfinite(self.spec_pair_resid_norm) or self.spec_pair_resid_norm <= 0:
            raise ValueError("spec_pair 训练残差范数中位数必须为正有限数")

    def paired_spec(self, x):
        """生成共享全部增强随机参数的 (aug(x), aug(x + P)) 两路，P 为训练残差主成分随机组合。

        两路共用同一次抽取的增强随机参数，因此噪声、遮挡、平移、扭曲、丢通道与缩放完全同步；
        固定参数时基础增强为仿射变换，两路严格只差 L(P)：残差随样本一起平移/扭曲，且不会
        填进已遮挡或丢弃的位置。随机参数只抽一次，消耗与单路增强相同。
        """
        if not self.spec_pair_enabled or self.spec_pair_basis is None:
            raise RuntimeError("非RT谱形配对未就绪：须先调用 set_spec_pair_basis")
        # PyTorch DataLoader 在 worker 里只把 torch 设为单线程，np.tensordot 调用的 OpenBLAS
        # 仍会用多线程并在 worker 内自旋（实测单 worker 烧 3.8~6.9 核，8 个 worker 打爆 16 核
        # cgroup 配额导致每 100ms 全容器冻结）。在 worker 进程内把 BLAS 常驻限为单线程。
        global _SPEC_PAIR_WORKER_BLAS_LIMITER
        if (_SPEC_PAIR_WORKER_BLAS_LIMITER is None
                and multiprocessing.current_process().name != "MainProcess"):
            from threadpoolctl import threadpool_limits
            _SPEC_PAIR_WORKER_BLAS_LIMITER = threadpool_limits(limits=1, user_api="blas")

        z = np.random.randn(self.spec_pair_basis.shape[0]).astype(np.float32)
        direction = np.tensordot(z, self.spec_pair_basis, axes=(0, 0)).astype(np.float32)
        dnorm = float(np.linalg.norm(direction))
        ratio = float(np.random.uniform(self.spec_pair_norm_min, self.spec_pair_norm_max))
        if dnorm < 1e-12:
            base = self(x)
            return base, base.copy(), 0.0
        direction /= dnorm
        rho = ratio * self.spec_pair_resid_norm
        pert_input = (x + rho * direction).astype(np.float32)

        params = self._sample_params(*x.shape)
        base = self._apply_params(x, params)
        perturbed = self._apply_params(pert_input, params)
        return base, perturbed, ratio


class GCMSDataset(Dataset):
    """
    加载预处理好的 RT × m/z 张量。

    metadata_csv 必须包含列:
        tensor_path, product_fine, product_coarse, batch_idx, is_special
    """

    def __init__(self, metadata_csv, product_col="product_fine",
                 augmentation=None, exclude_blanks=True,
                 exclude_special=True, indices=None,
                 input_transform=None):
        self.metadata_csv = Path(metadata_csv)
        self.tensor_root = self.metadata_csv.parent / "tensors"
        df = pd.read_csv(metadata_csv)

        if exclude_blanks:
            df = df[df["product_fine"] != "BLANK"]
        if exclude_special:
            df = df[~df["is_special"]]

        df = df.reset_index(drop=True)
        if indices is not None:
            df = df.iloc[indices].reset_index(drop=True)

        self.df = df
        self.product_col = product_col
        self.aug = augmentation
        self.input_transform = input_transform
        self._tensor_cache = None

        # 标签编码
        self.product_enc = LabelEncoder()
        self.df["product_label"] = self.product_enc.fit_transform(
            self.df[product_col]
        )
        self.batch_enc = LabelEncoder()
        self.df["batch_label"] = self.batch_enc.fit_transform(
            self.df["batch_idx"]
        )

        self.num_products = len(self.product_enc.classes_)
        self.num_batches = len(self.batch_enc.classes_)

    def __len__(self):
        return len(self.df)

    def _resolve_tensor_path(self, tensor_path):
        path = Path(tensor_path)
        if path.exists():
            return path

        parts = path.parts
        if "tensors" in parts:
            rel = Path(*parts[parts.index("tensors") + 1:])
            relocated = self.tensor_root / rel
            if relocated.exists():
                return relocated

        return path

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self._resolve_tensor_path(row["tensor_path"])
        cached = self._tensor_cache.get(str(path)) if self._tensor_cache is not None else None
        if cached is not None:
            x = cached.copy()
        else:
            with np.load(path) as data:
                x = data["tensor"].astype(np.float32)

        if self.input_transform is not None:
            x = self.input_transform(x)

        paired = None
        spec_paired = None
        spec_ratio = 0.0
        if self.aug is not None:
            if getattr(self.aug, "spec_pair_enabled", False):
                x, spec_paired, spec_ratio = self.aug.paired_spec(x)
            elif getattr(self.aug, "rt_pair_enabled", False):
                x, paired, shift_seconds = self.aug.paired(x)
            else:
                x = self.aug(x)

        sample = {
            "input": torch.from_numpy(x),
            "product": torch.tensor(row["product_label"], dtype=torch.long),
            "batch": torch.tensor(row["batch_label"], dtype=torch.long),
            "sample_id": row["sample_id"],
        }
        if paired is not None:
            sample["input_rt_pair"] = torch.from_numpy(paired)
            sample["rt_pair_shift_seconds"] = torch.tensor(shift_seconds, dtype=torch.float32)
        if spec_paired is not None:
            sample["input_spec_pair"] = torch.from_numpy(spec_paired)
            sample["spec_pair_norm_ratio"] = torch.tensor(spec_ratio, dtype=torch.float32)
        return sample

    def get_product_names(self):
        return list(self.product_enc.classes_)

    def get_batch_names(self):
        return list(self.batch_enc.classes_)

    def get_label_name_map(self):
        """返回 {label_idx: product_name} 映射。"""
        return {i: c for i, c in enumerate(self.product_enc.classes_)}


def _uniform_shift_rt(arr, lag_bins):
    """沿 RT 轴（axis=1，输入形状 C,H,W）线性插值平移，正 lag 表示向右（更晚 RT）移动；边缘截断不循环。"""
    H = arr.shape[1]
    t_src = np.arange(H, dtype=np.float64) - float(lag_bins)
    i0 = np.floor(t_src).astype(np.int64)
    w = (t_src - i0).astype(np.float32)
    i0c = np.clip(i0, 0, H - 2)
    i1c = i0c + 1
    out = arr[:, i0c, :] * (1.0 - w)[None, :, None] + arr[:, i1c, :] * w[None, :, None]
    out[:, t_src < 0, :] = arr[:, :1, :]
    out[:, t_src > H - 1, :] = arr[:, -1:, :]
    return out


def _best_uniform_lag(src, ref, max_shift_bins=20):
    """寻找 lag 使 _uniform_shift_rt(src, lag) 最接近 ref（src 峰在 100、ref 峰在 107 时返回 +7）。"""
    a = src[1] if src.shape[0] > 1 else src[0]
    b = ref[1] if ref.shape[0] > 1 else ref[0]
    H = a.shape[0]
    nfft = 1 << int(2 * H - 1).bit_length()
    cc = np.fft.irfft(
        np.conj(np.fft.rfft(a, nfft, axis=0)) * np.fft.rfft(b, nfft, axis=0),
        nfft, axis=0,
    ).sum(axis=1)
    lags = np.arange(-max_shift_bins, max_shift_bins + 1)
    vals = cc[lags % nfft]
    best = int(np.argmax(vals))
    lag = float(lags[best])
    if 0 < best < len(vals) - 1:
        ym1, y0, yp1 = float(vals[best - 1]), float(vals[best]), float(vals[best + 1])
        denom = ym1 - 2.0 * y0 + yp1
        if abs(denom) > 1e-12:
            lag += float(np.clip(0.5 * (ym1 - yp1) / denom, -0.5, 0.5))
    return float(np.clip(lag, -max_shift_bins, max_shift_bins))


def compute_spec_pair_basis(ds_train, product_col, num_pcs=20,
                            input_transform=None, max_workers=8):
    """只用给定训练子集（ds_train 已限定为 train_idx）估计批次间谱形漂移正交基。

    步骤：
      1. 按 (batch_idx, product) 求训练组均值谱 M_{p,b}；
      2. 用每个产品样本加权均值 mu_p 作为参考，去掉每个组均值的统一 RT 平移（线性插值、边缘不循环）；
      3. 残差 V = M_{p,b,aligned} - mu_p 中心化后做 Gram 特征分解，取前 K 个正交主方向 B_k；
      4. 返回单位正交基 basis (K,C,H,W) 与训练残差范数中位数 resid_norm_median。
    """
    if num_pcs < 1:
        raise ValueError("spec_pair_num_pcs 必须为正整数")
    df = ds_train.df
    group_map = df.groupby(["batch_idx", product_col], sort=True).indices
    if len(group_map) < 2:
        raise ValueError("spec_pair 需要至少两个训练批次×产品组才能估计残差基")

    paths = [ds_train._resolve_tensor_path(tp) for tp in df["tensor_path"]]
    tensor_cache = ds_train._tensor_cache
    keys = list(group_map.keys())
    pos_lists = [list(group_map[k]) for k in keys]

    def _work(pos_list):
        acc = None
        cnt = 0
        for i in pos_list:
            p = paths[i]
            cached = tensor_cache.get(str(p)) if tensor_cache is not None else None
            if cached is not None:
                t = np.asarray(cached, dtype=np.float32)
            else:
                with np.load(p) as data:
                    t = data["tensor"].astype(np.float32)
            if input_transform is not None:
                t = input_transform(t)
            if acc is None:
                acc = np.zeros(t.shape, dtype=np.float64)
            acc += t
            cnt += 1
        return (acc / cnt).astype(np.float32), int(cnt)

    workers = max(1, min(int(max_workers), len(pos_lists)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_work, pos_lists))
    group_means = [r[0] for r in results]
    counts = np.array([r[1] for r in results], dtype=np.float64)

    # 每个产品在训练集内的样本加权均值 mu_p（与训练原型谱均值同口径）
    prod_names = sorted({k[1] for k in keys})
    mu_prod = {}
    for pname in prod_names:
        idxs = [i for i, k in enumerate(keys) if k[1] == pname]
        w = counts[idxs]
        acc = np.zeros_like(group_means[idxs[0]], dtype=np.float64)
        for i in idxs:
            acc += group_means[i].astype(np.float64) * counts[i]
        mu_prod[pname] = (acc / w.sum()).astype(np.float32)

    aligned_resids = []
    lag_abs_list = []
    for key, M in zip(keys, group_means):
        ref = mu_prod[key[1]]
        lag = _best_uniform_lag(M, ref, max_shift_bins=min(20, M.shape[1] // 4))
        M_aligned = _uniform_shift_rt(M, lag)
        aligned_resids.append(M_aligned - ref)
        lag_abs_list.append(abs(lag))

    N = len(aligned_resids)
    shape_chw = aligned_resids[0].shape
    V_flat = np.stack(aligned_resids, axis=0).reshape(N, -1).astype(np.float32)
    resid_norms = np.linalg.norm(V_flat, axis=1)
    resid_norm_median = float(np.median(resid_norms))

    Vc = V_flat - V_flat.mean(axis=0, keepdims=True)
    G = np.zeros((N, N), dtype=np.float64)
    for s in range(0, N, 16):
        e = min(N, s + 16)
        G[s:e] = Vc[s:e].astype(np.float64) @ Vc.T
    G = 0.5 * (G + G.T)
    evals, evecs = np.linalg.eigh(G)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    total_ev = max(float(evals.sum()), 1e-12)

    basis_list = []
    ev_ratio_list = []
    for k in range(min(int(num_pcs), N - 1)):
        if evals[k] <= 1e-8 * max(float(evals[0]), 1e-12):
            break
        u_k = evecs[:, k]
        b_k = (u_k @ Vc) / np.sqrt(evals[k])
        b_k = b_k / max(np.linalg.norm(b_k), 1e-12)  # 消除 float32 舍入保证单位范数
        basis_list.append(b_k.reshape(shape_chw).astype(np.float32))
        ev_ratio_list.append(float(evals[k] / total_ev))
    if not basis_list:
        raise ValueError("训练批次残差几乎为零，无法构建 spec_pair 基向量")
    basis = np.stack(basis_list, axis=0)

    return {
        "basis": basis,
        "resid_norm_median": resid_norm_median,
        "pc_explained_var_ratio": ev_ratio_list,
        "basis_total_var_share": float(sum(ev_ratio_list)),
        "num_groups": int(N),
        "num_train_samples": int(counts.sum()),
        "mean_abs_aligned_lag_bins": float(np.mean(lag_abs_list)),
    }


def _available_memory_bytes():
    """读取 Linux MemAvailable(字节)；读不到时返回 None。"""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def attach_shared_tensor_cache(datasets, max_items=4096):
    """把多个 Dataset 引用的去重张量预读进一块只读大数组。

    仅在 Linux fork 模式下使用：DataLoader worker fork 后共享同一物理内存页，
    __getitem__ 每次返回 .copy()，不会修改缓存本身，也不会因子进程写入而复制整份缓存。
    缓存总量不超过 max_items，且最多占当前 MemAvailable 的 50%，内存不足时只缓存一部分。
    """
    if multiprocessing.get_start_method() != "fork":
        print(f"  [Speed] multiprocessing 启动方式为 {multiprocessing.get_start_method()} (非 fork)，"
              "为避免子进程各自复制缓存导致内存爆掉，跳过张量内存缓存，继续其余加速项")
        return
    if not datasets:
        return

    unique_paths = []
    seen = set()
    for ds in datasets:
        for raw_path in ds.df["tensor_path"].astype(str).tolist():
            key = str(ds._resolve_tensor_path(raw_path))
            if key not in seen:
                seen.add(key)
                unique_paths.append(key)

    with np.load(unique_paths[0]) as data:
        first = data["tensor"].astype(np.float32)
    item_bytes = int(first.nbytes)
    max_items = max(int(max_items), 0)
    n_target = min(len(unique_paths), max_items)

    avail = _available_memory_bytes()
    if avail is not None:
        n_by_mem = int((avail * 0.5) // max(item_bytes, 1))
        n_target = min(n_target, n_by_mem)

    if n_target <= 0:
        if avail is not None:
            print(f"  [Speed] 可用内存不足或缓存上限为 0，跳过张量内存缓存 "
                  f"(MemAvailable={avail / 1e9:.1f} GB)")
        else:
            print("  [Speed] 缓存上限为 0，跳过张量内存缓存")
        return

    buf = np.empty((n_target, *first.shape), dtype=np.float32)
    buf[0] = first
    for i, path in enumerate(unique_paths[1:n_target], start=1):
        with np.load(path) as data:
            buf[i] = data["tensor"]
    buf.setflags(write=False)

    cache_map = {path: buf[i] for i, path in enumerate(unique_paths[:n_target])}
    for ds in datasets:
        ds._tensor_cache = cache_map

    mem_info = f", 当前 MemAvailable={avail / 1e9:.1f} GB" if avail is not None else ""
    print(f"  [Speed] 张量内存缓存: {n_target}/{len(unique_paths)} 个去重张量, "
          f"{buf.nbytes / 1e9:.2f} GB (只读共享, worker fork 不重复占内存{mem_info})")


# ─────────────────────────────────────────────────────────
#  切分策略
# ─────────────────────────────────────────────────────────
def _load_and_filter(metadata_csv, exclude_blanks=True, exclude_special=True):
    df = pd.read_csv(metadata_csv)
    if exclude_blanks:
        df = df[df["product_fine"] != "BLANK"]
    if exclude_special:
        df = df[~df["is_special"]]
    return df.reset_index(drop=True)  # 统一坐标: 过滤后位置索引 0..N-1


def leave_one_batch_out_splits(metadata_csv, product_col="product_fine",
                               exclude_blanks=True, exclude_special=True):
    """
    闭集: leave-one-batch-out 切分。
    返回 list of (train_indices, val_indices, test_batch_name)。
    """
    df = _load_and_filter(metadata_csv, exclude_blanks, exclude_special)

    batches = sorted(df["batch_idx"].unique())
    splits = []
    for test_batch in batches:
        test_idx = df[df["batch_idx"] == test_batch].index.tolist()
        train_idx = df[df["batch_idx"] != test_batch].index.tolist()
        batch_name = df[df["batch_idx"] == test_batch]["batch_name"].iloc[0]
        splits.append((train_idx, test_idx, batch_name))
    return splits


def unified_splits(metadata_csv, product_col="product_fine",
                   num_open_classes=3,
                   exclude_blanks=True, exclude_special=True, seed=42):
    """
    统一切分: 留出若干类 + leave-one-batch-out。
    训练一个模型, 三个 Setting 共用:
      Setting A (闭集跨批次): 在已知类上评估跨批次性能
      Setting B (开放集): 已知类 vs 未知类判别
      Setting C (少样本): N-shot 注册未知类

    返回 dict:
        known_classes:   list[str]
        unknown_classes: list[str]
        unknown_idx:     list[int] — 未知类样本在 df 中的索引
        folds:           list[dict] — leave-one-batch-out 各 fold
    """
    rng = np.random.RandomState(seed)
    df = _load_and_filter(metadata_csv, exclude_blanks, exclude_special)

    all_classes = sorted(df[product_col].unique())
    n_total = len(all_classes)

    if num_open_classes >= n_total:
        raise ValueError(f"类别不足: {n_total} 类, 需留出 {num_open_classes} 类")

    perm = rng.permutation(n_total)
    unknown_classes = [all_classes[i] for i in perm[:num_open_classes]]
    known_classes = [all_classes[i] for i in perm[num_open_classes:]]

    # 已知类样本
    known_mask = df[product_col].isin(known_classes)
    known_df = df[known_mask]

    # 未知类样本索引
    unknown_idx = df[~known_mask].index.tolist()

    # 已知类上 leave-one-batch-out
    batches = sorted(known_df["batch_idx"].unique())
    folds = []
    for i, test_batch in enumerate(batches):
        val_idx = known_df[known_df["batch_idx"] == test_batch].index.tolist()
        train_idx = known_df[known_df["batch_idx"] != test_batch].index.tolist()
        batch_name = known_df[
            known_df["batch_idx"] == test_batch
        ]["batch_name"].iloc[0]
        folds.append({
            "fold_idx": i,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_batch": batch_name,
        })

    return {
        "known_classes": known_classes,
        "unknown_classes": unknown_classes,
        "unknown_idx": unknown_idx,
        "folds": folds,
    }


def few_shot_from_unknown(unknown_idx, metadata_csv, product_col="product_fine",
                          n_shot_values=(1, 3, 5, 10),
                          exclude_blanks=True, exclude_special=True, seed=42):
    """
    从未知类样本中划分 N-shot 注册集和测试集。
    返回 dict[int, dict]:  n_shot -> {"ref_idx": [...], "test_idx": [...]}
    """
    rng = np.random.RandomState(seed)
    df = _load_and_filter(metadata_csv, exclude_blanks, exclude_special)
    unknown_df = df.iloc[unknown_idx]

    # 建立原始行号 → unknown_ds 内部位置的映射，
    # 因为 GCMSDataset(indices=unknown_idx) 会 reset_index 到 0..N-1
    orig_to_local = {orig: local for local, orig in enumerate(unknown_idx)}

    results = {}
    for n_shot in n_shot_values:
        ref_idx_list = []
        test_idx_list = []
        for cls in unknown_df[product_col].unique():
            cls_indices = unknown_df[
                unknown_df[product_col] == cls
            ].index.tolist()
            if len(cls_indices) <= n_shot:
                ref_idx_list.extend(
                    [orig_to_local[i] for i in cls_indices])
                continue
            perm = rng.permutation(len(cls_indices))
            ref_idx_list.extend(
                [orig_to_local[cls_indices[j]] for j in perm[:n_shot]])
            test_idx_list.extend(
                [orig_to_local[cls_indices[j]] for j in perm[n_shot:]])
        results[n_shot] = {"ref_idx": ref_idx_list, "test_idx": test_idx_list}
    return results


# ─────────────────────────────────────────────────────────
#  固定切分: 单模型训练 + 三 Setting 测试
# ─────────────────────────────────────────────────────────
def create_data_split(metadata_csv, cfg, product_col="product_fine"):
    """
    创建确定性的数据划分并保存到 JSON 文件。

    划分逻辑:
      1. 排除样本数过少的产品 (< min_samples_per_product)
      2. 留出 num_open_test_classes 个产品类型 → Setting B/C 测试
      3. 留出约 holdout_batch_ratio 比例的批次 → Setting A 测试
    4. 在 train_batches 内再留出伪 holdout 批次做验证 (训练监控用)

    结果:
      train_idx:        已知产品 × 训练批次 (实际训练)
    val_idx:          已知产品 × 伪 holdout 批次 (批次外推验证)
      test_batch_idx:   已知产品 × 留出批次 → Setting A
      test_unknown_idx: 留出产品 × 全部批次 → Setting B/C
    """
    rng = np.random.RandomState(cfg.seed)
    df = _load_and_filter(metadata_csv)

    # ── 1. 排除样本过少/批次覆盖不足的产品 ──
    product_counts = df[product_col].value_counts()
    product_batch_coverage = df.groupby(product_col)["batch_name"].nunique()
    all_products = sorted(df[product_col].unique())
    excluded_products = sorted([
        p for p in all_products
        if (product_counts[p] < cfg.min_samples_per_product)
        or (product_batch_coverage[p] < cfg.min_batches_per_product)
    ])
    viable_products = sorted(
        [p for p in all_products if p not in excluded_products]
    )

    # ── 2. 留出产品类型 (Setting B/C) ──
    # 目标: 既保证留出类可做 N-shot(1/3/5/10), 又具备跨批次覆盖。
    n_holdout = cfg.num_open_test_classes
    if n_holdout >= len(viable_products):
        raise ValueError(
            f"可用产品 {len(viable_products)} 不够留出 {n_holdout} 类"
        )

    preferred_products = [
        p for p in cfg.preferred_holdout_products
        if p in viable_products
    ]
    if len(preferred_products) >= n_holdout:
        holdout_products = sorted(preferred_products[:n_holdout])
    else:
        # 先筛掉无法支持少样本实验的类别
        candidate_products = [
            p for p in viable_products
            if (product_counts[p] >= cfg.holdout_product_min_samples)
            and (product_batch_coverage[p] >= cfg.holdout_product_min_batches)
        ]
        if len(candidate_products) < n_holdout:
            candidate_products = viable_products.copy()

        # 选低资源但覆盖足够的类别，强化少样本注册场景
        candidate_products = sorted(
            candidate_products,
            key=lambda p: (
                product_counts[p],
                -product_batch_coverage[p],
                p,
            ),
        )
        holdout_products = sorted(candidate_products[:n_holdout])

    known_products = sorted(
        [p for p in viable_products if p not in holdout_products]
    )

    # ── 3. 留出批次 (Setting A) ──
    all_batches = sorted(df["batch_name"].unique().tolist())
    all_batches = [str(b) for b in all_batches]  # 确保是 str
    n_holdout_batches = max(1, int(len(all_batches) * cfg.holdout_batch_ratio))

    preferred_batches = [
        b for b in cfg.preferred_holdout_batches
        if b in all_batches
    ]
    if len(preferred_batches) >= n_holdout_batches:
        holdout_batches = sorted(preferred_batches[:n_holdout_batches])
    else:
        # 仅在已知产品子集上计算批次难度与代表性
        known_df = df[df[product_col].isin(known_products)]
        batch_stats = []
        for b in all_batches:
            b_df = known_df[known_df["batch_name"].astype(str) == b]
            batch_stats.append({
                "batch_name": b,
                "sample_count": int(len(b_df)),
                "class_count": int(b_df[product_col].nunique()),
            })

        candidate_batches = [
            s["batch_name"] for s in batch_stats
            if (s["sample_count"] >= cfg.holdout_batch_min_samples)
            and (s["class_count"] >= cfg.holdout_batch_min_classes)
        ]
        if len(candidate_batches) < n_holdout_batches:
            candidate_batches = [s["batch_name"] for s in sorted(
                batch_stats,
                key=lambda x: (
                    -x["class_count"],
                    -x["sample_count"],
                    x["batch_name"],
                ),
            )]
        else:
            # 倾向选择时间靠后的批次，验证时序外推鲁棒性
            candidate_batches = sorted(candidate_batches, reverse=True)

        holdout_batches = sorted(candidate_batches[:n_holdout_batches])

    train_batches = sorted(
        [b for b in all_batches if b not in holdout_batches]
    )

    # ── 4. 构建索引数组 ──
    # 排除过少产品后的 DataFrame
    df_viable = df[df[product_col].isin(viable_products)]
    # 确保 batch_name 比较用 str
    df_viable = df_viable.copy()
    df_viable["batch_name"] = df_viable["batch_name"].astype(str)

    # 在 train_batches 内再留出伪 holdout 批次作为验证集，
    # 让 early-stop/model selection 更贴近 Setting A 的跨批次外推场景。
    train_known_df = df_viable[
        df_viable[product_col].isin(known_products)
        & df_viable["batch_name"].isin(train_batches)
    ]

    n_pseudo_batches = max(1, int(len(train_batches) * cfg.val_ratio))
    n_pseudo_batches = min(max(n_pseudo_batches, 1), max(len(train_batches) - 1, 1))

    preferred_pseudo = [
        b for b in getattr(cfg, "preferred_val_batches", ())
        if b in train_batches
    ]
    if len(preferred_pseudo) >= n_pseudo_batches:
        pseudo_holdout_batches = sorted(preferred_pseudo[:n_pseudo_batches])
    else:
        hard_pair_names = getattr(cfg, "hard_pair_names", ())
        hard_pair_products = sorted({
            str(p)
            for pair in hard_pair_names
            for p in pair
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        })
        avoid_val_batches = {
            str(b) for b in getattr(cfg, "avoid_val_batches", ())
        }
        max_product_frac = float(
            getattr(cfg, "val_batch_max_product_frac", 1.0) or 1.0
        )
        min_pair_samples = int(
            getattr(cfg, "val_batch_min_hard_pair_samples", 0) or 0
        )

        batch_stats = []
        for b in train_batches:
            b_df = train_known_df[train_known_df["batch_name"] == b]
            product_counts_b = b_df[product_col].value_counts()
            max_frac = (
                float(product_counts_b.max() / len(b_df))
                if len(b_df) > 0 and len(product_counts_b) > 0 else 1.0
            )
            hard_pair_min = 0
            if hard_pair_products:
                hard_pair_min = min(
                    int(product_counts_b.get(p, 0))
                    for p in hard_pair_products
                )
            batch_stats.append({
                "batch_name": b,
                "sample_count": int(len(b_df)),
                "class_count": int(b_df[product_col].nunique()),
                "max_product_frac": max_frac,
                "hard_pair_min_count": hard_pair_min,
                "avoid": b in avoid_val_batches,
            })

        min_samples = max(10, int(getattr(cfg, "holdout_batch_min_samples", 60) // 2))
        min_classes = max(3, int(getattr(cfg, "holdout_batch_min_classes", 5) // 2))
        candidate_batches = [
            s["batch_name"] for s in batch_stats
            if (s["sample_count"] >= min_samples)
            and (s["class_count"] >= min_classes)
            and (not s["avoid"])
            and (s["max_product_frac"] <= max_product_frac)
            and (
                (not hard_pair_products)
                or (s["hard_pair_min_count"] >= min_pair_samples)
            )
        ]
        if len(candidate_batches) < n_pseudo_batches:
            candidate_batches = [
                s["batch_name"] for s in sorted(
                    batch_stats,
                    key=lambda x: (
                        x["avoid"],
                        x["max_product_frac"],
                        -x["hard_pair_min_count"],
                        -x["class_count"],
                        -x["sample_count"],
                        x["batch_name"],
                    ),
                )
            ]
        else:
            # 选择靠后的、但产品分布不过度偏斜的批次做伪外推验证。
            stat_map = {s["batch_name"]: s for s in batch_stats}
            candidate_batches = sorted(
                candidate_batches,
                key=lambda b: (
                    -stat_map[b]["hard_pair_min_count"],
                    stat_map[b]["max_product_frac"],
                    b,
                ),
                reverse=False,
            )

        pseudo_holdout_batches = sorted(candidate_batches[:n_pseudo_batches])

    model_train_batches = sorted(
        [b for b in train_batches if b not in pseudo_holdout_batches]
    )

    train_mask = (
        df_viable[product_col].isin(known_products)
        & df_viable["batch_name"].isin(model_train_batches)
    )
    val_mask = (
        df_viable[product_col].isin(known_products)
        & df_viable["batch_name"].isin(pseudo_holdout_batches)
    )
    train_idx = df_viable[train_mask].index.tolist()
    val_idx = df_viable[val_mask].index.tolist()

    # 兜底：若批次法未能形成有效验证集，则回退到分层抽样。
    if (len(train_idx) == 0) or (len(val_idx) == 0):
        train_mask = (
            df_viable[product_col].isin(known_products)
            & df_viable["batch_name"].isin(train_batches)
        )
        train_all_idx = df_viable[train_mask].index.tolist()
        train_idx, val_idx = _stratified_split(
            df_viable.loc[train_all_idx], product_col,
            val_ratio=cfg.val_ratio, rng=rng
        )
        pseudo_holdout_batches = []
        model_train_batches = train_batches.copy()

    # Setting A 测试: 已知产品 × 留出批次
    test_batch_mask = (
        df_viable[product_col].isin(known_products)
        & df_viable["batch_name"].isin(holdout_batches)
    )
    test_batch_idx = df_viable[test_batch_mask].index.tolist()

    # Setting B/C 测试: 留出产品 × 全部批次
    test_unknown_mask = df_viable[product_col].isin(holdout_products)
    test_unknown_idx = df_viable[test_unknown_mask].index.tolist()

    # 确保所有索引为 Python int (JSON 序列化)
    train_idx = [int(i) for i in train_idx]
    val_idx = [int(i) for i in val_idx]
    test_batch_idx = [int(i) for i in test_batch_idx]
    test_unknown_idx = [int(i) for i in test_unknown_idx]

    # ── 5. 保存 ──
    split = {
        "known_products": known_products,
        "holdout_products": holdout_products,
        "excluded_products": excluded_products,
        "product_batch_coverage": {
            p: int(product_batch_coverage[p])
            for p in viable_products + excluded_products
            if p in product_batch_coverage
        },
        "train_batches": train_batches,
        "model_train_batches": model_train_batches,
        "model_select_holdout_batches": pseudo_holdout_batches,
        "holdout_batches": holdout_batches,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_batch_idx": test_batch_idx,
        "test_unknown_idx": test_unknown_idx,
        "seed": cfg.seed,
        "stats": {
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_test_batch": len(test_batch_idx),
            "n_test_unknown": len(test_unknown_idx),
            "n_excluded": int(
                df[df[product_col].isin(excluded_products)].shape[0]
            ),
        },
    }

    split_path = Path(cfg.prepared_dir) / "split.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)

    def _json_default(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(split_path, "w") as f:
        json.dump(split, f, indent=2, ensure_ascii=False, default=_json_default)

    _print_split_summary(split, df, product_col)
    return split


def _stratified_split(df_subset, product_col, val_ratio, rng):
    """分层抽样: 按产品类别分层划出验证集。"""
    train_idx = []
    val_idx = []
    for cls in df_subset[product_col].unique():
        cls_idx = df_subset[
            df_subset[product_col] == cls
        ].index.tolist()
        n_val = max(1, int(len(cls_idx) * val_ratio))
        perm = rng.permutation(len(cls_idx))
        val_idx.extend([cls_idx[i] for i in perm[:n_val]])
        train_idx.extend([cls_idx[i] for i in perm[n_val:]])
    return train_idx, val_idx


def _print_split_summary(split, df, product_col):
    """打印划分摘要，包含各数据集的产品和批次数量。"""
    print(f"\n{'='*60}")
    print("数据划分摘要")
    print(f"{'='*60}")
    print(f"  已知产品 ({len(split['known_products'])}): "
          f"{split['known_products']}")
    print(f"  留出产品 ({len(split['holdout_products'])}): "
          f"{split['holdout_products']}  → Setting B/C")
    print(f"  排除产品 ({len(split['excluded_products'])}): "
          f"{split['excluded_products']}  (样本不足)")
    print(f"  训练批次 ({len(split['train_batches'])}): "
          f"{split['train_batches']}")
    print(f"  伪验证批次 ({len(split.get('model_select_holdout_batches', []))}): "
          f"{split.get('model_select_holdout_batches', [])}  → 训练早停选模")
    print(f"  实训批次 ({len(split.get('model_train_batches', split['train_batches']))}): "
          f"{split.get('model_train_batches', split['train_batches'])}")
    print(f"  留出批次 ({len(split['holdout_batches'])}): "
          f"{split['holdout_batches']}  → Setting A")

    # 统计各数据集的产品和批次数量
    def _count_products_and_batches(indices, name):
        subset = df.iloc[indices]
        product_counts = subset[product_col].value_counts().to_dict()
        batch_counts = subset["batch_name"].value_counts().to_dict()
        print(f"\n  {name}:")
        print(f"    产品数量: {len(product_counts)}")
        print(f"    批次数量: {len(batch_counts)}")
        print(f"    产品分布: {product_counts}")
        print(f"    批次分布: {batch_counts}")

    _count_products_and_batches(split['train_idx'], "训练集")
    _count_products_and_batches(split['val_idx'], "验证集")
    _count_products_and_batches(split['test_batch_idx'], "Setting A 测试集")
    _count_products_and_batches(split['test_unknown_idx'], "Setting B/C 测试集")

    s = split["stats"]
    print(f"\n  训练集: {s['n_train']} 样本")
    print(f"  验证集: {s['n_val']} 样本  (训练监控)")
    print(f"  Setting A 测试: {s['n_test_batch']} 样本  "
          f"(已知产品 × 留出批次)")
    print(f"  Setting B/C 测试: {s['n_test_unknown']} 样本  "
          f"(留出产品 × 全部批次)")
    print(f"  排除样本: {s['n_excluded']} (产品样本不足)")
    total = (s['n_train'] + s['n_val'] + s['n_test_batch']
             + s['n_test_unknown'] + s['n_excluded'])
    print(f"  总计: {total}")


def load_data_split(cfg):
    """加载已保存的数据划分。"""
    split_path = Path(cfg.prepared_dir) / "split.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"未找到 {split_path}, 请先运行 python main.py prepare"
        )
    with open(split_path) as f:
        return json.load(f)
