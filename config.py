"""全局配置：路径、网格参数、模型参数、训练超参数。"""
import json
import os
import sys
import subprocess
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, List

# MPS fallback: 某些算子在 MPS 上未实现时回退到 CPU
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def apply_prepared_input_config(cfg):
    """Use the frozen preprocessing variants as saved, without refitting inputs."""
    prepared = Path(cfg.prepared_dir)
    split_path = prepared / "split.json"
    grid_path = prepared / "grid_info.json"
    if not grid_path.exists():
        if split_path.exists():
            split = json.loads(split_path.read_text(encoding="utf-8"))
            if split.get("fixed_split") and split.get("stage") == "metadata_only":
                raise ValueError("当前目录只有样本清单，请选择 representations 下已生成的输入目录")
        return None

    info = json.loads(grid_path.read_text(encoding="utf-8"))
    representation = info.get("input_representation")
    if representation not in {
        "fixed_grid_log1p", "dual_channel_no_pca", "dual_channel_pca",
    }:
        return None
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if not split.get("fixed_split") or split.get("stage") != "prepared":
        raise ValueError("预处理对照目录需要完整张量和冻结的 prepared 划分")
    fingerprint = info.get("source_manifest_fingerprint")
    if not fingerprint or fingerprint != split.get("manifest_fingerprint"):
        raise ValueError("预处理输入与冻结划分的样本指纹不一致")

    channels, height, width = (int(info[key]) for key in ("in_channels", "rt_bins", "mz_bins"))
    if min(channels, height, width) <= 0:
        raise ValueError("预处理张量尺寸必须为正数")
    precomputed = representation == "dual_channel_pca"
    if precomputed and (
        not info.get("input_pca_precomputed")
        or info.get("pca_fit_scope") != "train_idx_only"
        or int(info.get("input_pca_components", 0)) != width
        or int(info.get("input_pca_rt_bins", 0)) != height
    ):
        raise ValueError("PCA 对照输入缺少训练集拟合或预计算尺寸标识")

    cfg.in_channels, cfg.rt_bins, cfg.mz_bins = channels, height, width
    cfg.rt_range, cfg.mz_range = tuple(info["rt_range"]), tuple(info["mz_range"])
    cfg.auto_create_split_on_train = False
    # All variants are final inputs; even the no-PCA group must skip runtime PCA.
    cfg.input_raw_pca_enabled = False
    if precomputed:
        cfg.input_raw_pca_components = width
    cfg._input_pca_precomputed_active = precomputed
    cfg._input_representation = representation
    cfg._source_manifest_fingerprint = fingerprint
    return info


def get_device():
    """自动选择最佳可用设备: CUDA > MPS > CPU。
    
    MPS 上的部分算子 (ConvTranspose2d backward 等) 存在兼容问题，
    通过试运行检测实际可用性。
    """
    import torch
    if torch.version.cuda is not None and torch.cuda.is_available():
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if visible:
            return torch.device("cuda")

        try:
            cmd = [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
            candidates = []
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                idx = int(parts[0])
                mem_used = float(parts[1])
                util = float(parts[2])
                candidates.append((mem_used, util, idx))
            if candidates:
                candidates.sort(key=lambda x: (x[0], x[1], x[2]))
                best_idx = candidates[0][2]
                print(
                    f"[Device] Selected CUDA device {best_idx} "
                    f"(mem_used={candidates[0][0]:.0f} MiB, util={candidates[0][1]:.0f}%)"
                )
                return torch.device(f"cuda:{best_idx}")
        except Exception:
            pass

        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            # 快速试运行: 模拟 AxialAttention 中 permute+reshape 的前向/反向
            x = torch.randn(1, 4, 8, 8, device="mps", requires_grad=True)
            xt = x.permute(0, 3, 2, 1).contiguous().reshape(8, 8, 4)
            out = xt.sum()
            out.backward()
            # 测试 ConvTranspose2d (ReconDecoder 使用)
            ct = torch.nn.ConvTranspose2d(4, 2, 4, stride=2, padding=1).to("mps")
            y = torch.randn(1, 4, 8, 8, device="mps")
            ct(y).sum().backward()
            # 测试 MultiheadAttention
            mha = torch.nn.MultiheadAttention(4, 1, batch_first=True).to("mps")
            q = torch.randn(2, 4, 4, device="mps")
            mha(q, q, q)[0].sum().backward()
            del x, xt, out, ct, y, mha, q
            return torch.device("mps")
        except Exception:
            pass
    return torch.device("cpu")


def restore_saved_config(cfg):
    """Restore a trained run before applying explicit evaluation CLI overrides."""
    output = Path(cfg.output_dir)
    if output.name == "final_model":
        output = output.parent
    for path in (output / "final_model" / "train_meta.json", output / "run_config.json"):
        if not path.exists():
            continue
        saved = json.loads(path.read_text(encoding="utf-8")).get("config")
        if not isinstance(saved, dict):
            continue
        for key, value in saved.items():
            if not key.startswith("_") and key != "output_dir":
                setattr(cfg, key, value)
        cfg.output_dir = str(output)
        cfg._restored_config_path = str(path)
        return str(path)
    return None


@dataclass
class Config:
    experiment_preset: str = ""
    evaluation_protocol: str = "standard"  # standard / light_cnn_v1
    # ── 路径 ──────────────────────────────────────────────
    dataset_root: str = str(
        Path(__file__).resolve().parent / "dataset"
    )
    output_dir: str = str(
        Path(__file__).resolve().parent / "new_outputs"
    )
    prepared_dir: str = str(
        Path(__file__).resolve().parent
        / "new_prepared_data_preproc_v1"
        / "representations"
        / "dual_channel_no_pca"
    )

    # ── RT × m/z 网格 ────────────────────────────────────
    rt_bins: int = 2048
    mz_bins: int = 503
    rt_range: Optional[tuple] = (0.0, 40.0)
    mz_range: tuple = (30.0, 532.0)
    log_transform: bool = True
    rt_range_percentiles: tuple = (1.0, 99.5)
    mz_range_percentiles: tuple = (1.0, 99.0)

    # ── 模型 ─────────────────────────────────────────────
    in_channels: int = 2                      # 绝对 + 相对通道
    feature_dim: int = 256                    # 嵌入空间维度
    proj_dim: int = 128                       # 对比学习投影头输出维度
    encoder_channels: tuple = (32, 64, 128, 256)
    blocks_per_stage: int = 2                 # 每阶段 ResBlock 数量
    num_axial_heads: int = 4
    dropout: float = 0.3
    skip_disabled_loss_heads: bool = False    # 权重为0的辅助头不参与前向计算
    embed_normalize: bool = True              # L2 归一化嵌入
    pretrained_feature_model: str = ""        # 预训练特征提取权重路径
    pretrained_feature_arch: str = "auto"    # auto/resnet18/resnet50/wide_resnet50_2
    main_backbone: str = "gcms"              # gcms/transformer/resnet18/resnet50/wide_resnet50_2
    main_backbone_model: str = ""            # 主模型骨干本地权重路径(可空，空则回退 pretrained_feature_model)
    main_feature_layers: str = "layer4"      # 主模型特征层, 逗号分隔: layer2,layer3,layer4
    main_feature_fuse: str = "concat"        # 主模型层融合: concat/last
    transformer_patch_size: int = 16          # transformer patch 大小
    transformer_embed_dim: int = 256          # transformer token 维度
    transformer_depth: int = 6                # transformer block 层数
    transformer_num_heads: int = 8            # transformer 多头注意力头数
    transformer_mlp_ratio: float = 4.0        # transformer FFN 扩展比例

    # ── 主算法选择 (默认回到 README 主模型) ─────────────────
    primary_model: str = "deep_consistency"   # deep_consistency / raw_pca_mlp
    input_raw_pca_enabled: bool = False        # 默认直接使用 C；历史输入可显式开启运行时 PCA
    input_raw_pca_components: int = 256
    raw_pca_components: int = 128
    raw_pca_hidden: str = "128,64"
    raw_pca_max_iter: int = 300
    raw_pca_alpha: float = 1e-4
    raw_pca_lr_init: float = 1e-3
    raw_open_score_blend: float = 1.0
    raw_distance_percentile: float = 95.0
    raw_fewshot_c_3shot: float = 2.0

    # ── 训练 (单阶段) ──────────────────────────────────────
    epochs: int = 100
    lr_warmup_epochs: int = 0              # 线性学习率 warmup 轮数(0=关闭, 保持原 CosineAnnealingLR)
    stop_after_epoch: int = 0              # 诊断探针: >0 时保留完整 T_max 调度并在该轮后停止(0=不提前停)
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    eval_interval: int = 10                # 兼容开关: 未启用分阶段验证时使用
    eval_interval_search: int = 10         # 搜索阶段验证间隔
    eval_interval_final: int = 10          # 收敛阶段验证间隔
    eval_final_start_ratio: float = 0.7    # 从总训练进度该比例起切到收敛阶段
    model_select_metric: str = "open_set" # open_set / metric / acc / auroc_correct / macro_f1
    model_select_pseudo_unknown_products: str = "H88,H99,HRJ,HRY,HYZ,RJD,YJD"
    model_select_pseudo_unknown_min_samples: int = 5
    model_select_pseudo_unknown_max_products: int = 7
    model_select_save_checkpoints: bool = False
    # RJD 等训练期伪未知样本的推离损失(outlier exposure, 不进入分类头与原型库)
    lambda_aux_unknown: float = 0.0        # 0=关闭; >0 时要求 split.json 含 aux_unknown_train_idx
    aux_unknown_batch_size: int = 16       # 每次训练步额外抽取的伪未知样本数
    aux_unknown_target_radius_norm: float = 1.2  # 目标 d1/r(已知 95% 半径约为 1.0), 推出去即停
    aux_unknown_buffer_per_class: int = 64 # 各类用于估计原型与 95% 半径的滑动窗口样本数
    early_stop_patience: int = 0           # 早停耐心(验证次数), 0=关闭
    min_epochs_before_early_stop: int = 0  # 早停前最少训练 epoch, 0=按比例自动计算
    min_epoch_ratio_before_early_stop: float = 0.6  # 早停前最少训练比例
    early_stop_min_lr_ratio: float = 0.2   # 仅当 lr <= 初始lr*ratio 才允许早停
    early_stop_min_delta: float = 5e-4     # 判定“有提升”的最小 metric 增量
    proto_val_subset_ratio: float = 0.5    # 训练中期验证: 原型构建使用训练子集比例
    proto_val_subset_min_samples: int = 256
    proto_val_subset_max_samples: int = 1024
    proto_val_full_every: int = 3          # 每隔 N 次验证做一次全量原型验证
    warmup_guard_enabled: bool = False     # 前N轮与最佳方案对比淘汰
    warmup_guard_epoch: int = 10           # 对比轮次 (默认第10轮)
    warmup_guard_best_at_epoch: float = 0.0  # 最佳方案在该轮的val_acc参考
    warmup_guard_compare_best: bool = True  # True: 直接对比当前最优迭代
    warmup_guard_min_ratio: float = 1.0    # 兼容: compare_best=False 时生效

    # ── 损失权重 ─────────────────────────────────────────
    # L = L_supcon + λ₁·L_adv + λ_cls·L_focal + λ₂·L_proto + λ_hard·L_hardpair + λ_recon·L_recon
    # 无 softmax 分类损失: 类别数不写入网络权重, 支持注册即用
    lambda_supcon: float = 1.0                # 监督对比损失 (类间可分)
    lambda_adv: float = 0.25                  # λ₁ 批次对抗 (加强去批次)
    lambda_proto: float = 0.85                # λ₂ 原型紧凑 (类内紧凑)
    lambda_recon: float = 0.25                # 重建正则
    recon_batch_conditioning: bool = False    # 重建解码器拼批次条件 (批次信息走解码旁路)
    lambda_cls: float = 0.40                  # Focal 分类辅助头权重
    lambda_hard_pair: float = 0.12            # 易混产品对边界约束 (加强)
    rt_pair_enabled: bool = False             # RT 成对训练独立开关；权重为0仍生成两路
    rt_pair_shift_seconds: float = 0.0        # 配对 RT 平移最大绝对秒数；启用时显式指定
    lambda_rt_consistency: float = 0.0        # 两路归一化 z 的平方距离约束权重
    spec_pair_enabled: bool = False           # 非RT批次漂移谱形配对开关（仅用训练集批次残差主成分合成）
    lambda_spec_consistency: float = 0.0      # spec 两路归一化 z 平方距离权重；0 表示仅成对扰动增强
    spec_pair_num_pcs: int = 20               # 训练集批次残差主成分个数 K（只用训练集 train_idx 拟合）
    spec_pair_norm_min: float = 0.6           # 合成扰动范数下限系数（乘训练批次残差范数中位数）
    spec_pair_norm_max: float = 1.8           # 合成扰动范数上限系数（覆盖超出训练经验的漂移组合）
    supcon_temperature: float = 0.07          # SupCon 温度参数
    proto_margin: float = 1.5                 # 原型损失推斥间距
    hard_pair_margin: float = 0.40            # 易混对最近异类原型至少远出该距离(增大)
    focal_gamma: float = 0.0                  # Focal Loss gamma 参数
    hard_pair_names: Tuple[Tuple[str, str], ...] = (
        ("H88", "H99"),
        ("RJD", "YJD"),
    )
    # ── 开集感知训练 ───────────────────────────────────────
    lambda_open_set: float = 0.15             # 开集感知损失权重
    open_set_ema_decay: float = 0.99          # EMA 原型衰减率
    open_set_base_weight: float = 0.5         # open_score 中 base 权重

    # ── 一致性与原型 ─────────────────────────────────────
    accept_percentile: float = 95.0           # 一致性径阈值百分位
    reject_threshold_factor: float = 2.0      # 拒识: dist > factor * radius
    use_spherical_prototypes: bool = True
    open_score_base_weight: float = 0.0       # 开集分数: base score 权重 (训练-评估对齐: 仅用margin)
    open_score_margin_weight: float = 1.0     # 开集分数: 最近邻间隔权重
    open_score_auto_blend: bool = True        # 评估时自动采用当前Setting B最佳base/margin混合
    open_score_blend_objective: str = "fpr95" # fpr95 / auroc / balanced
    evaluate_readme_baselines: bool = True    # 完整评估时是否重跑 README baselines
    evaluate_open_set: bool = True            # 是否评估 Setting B；论文闭集/少样本流程可关闭
    # 评估口径: 剔除真值属于这些产品的记录(含验证集阈值) 默认空=不剔除
    evaluate_exclude_products: Tuple[str, ...] = ()
    # 评估时把 evaluate_exclude_products 对应原型也从原型库副本中移除(不改模型与磁盘原型)
    evaluate_drop_excluded_prototypes: bool = False
    # Setting B 细分诊断: 逐产品/逐批次 TPR 与未知误收率、宏平均 FPR95 等
    evaluate_setting_b_breakdown: bool = True

    # ── 增量注册微调 ─────────────────────────────────────
    finetune_epochs: int = 20                 # 微调轮数
    finetune_lr: float = 1e-4                 # 微调学习率 (低于初始 lr)
    finetune_freeze_encoder_stages: int = 3   # 冻结编码器前 N 个 stage
    finetune_replay_ratio: float = 0.3        # 旧类经验回放样本比例

    # ── 实验设置 ─────────────────────────────────────────
    # 训练一个模型, 三个 Setting 共用同一模型:
    #   A: 闭集跨批次 (已知类性能 + 批次鲁棒性)
    #   B: 开放集 (已知 vs 未知类判别)
    #   C: 少样本注册 (N-shot 新品扩展)
    num_open_test_classes: int = 2            # 留出的未知类数量
    n_shot_values: tuple = (1, 3, 5, 10)     # 少样本注册样本数列表
    holdout_batch_ratio: float = 0.1          # 留出批次比例 (Setting A)
    min_samples_per_product: int = 10         # 产品最低样本数量, 低于此排除
    min_batches_per_product: int = 3          # 产品最少覆盖批次数, 低于此排除
    holdout_product_min_samples: int = 50     # 留出产品的最少样本数
    holdout_product_min_batches: int = 8      # 留出产品的最少批次覆盖
    holdout_batch_min_samples: int = 60       # 留出批次的最少样本数(已知类)
    holdout_batch_min_classes: int = 5        # 留出批次最少覆盖的已知产品数
    preferred_holdout_products: Tuple[str, ...] = ("HMD", "XCJ")
    preferred_holdout_batches: Tuple[str, ...] = ("20250905", "20250912", "20250920")
    preferred_val_batches: Tuple[str, ...] = ("20250926", "20250828")
    avoid_val_batches: Tuple[str, ...] = ("20260306",)
    stress_test_batches: Tuple[str, ...] = ("20260306",)
    val_batch_max_product_frac: float = 0.55
    val_batch_min_hard_pair_samples: int = 2
    auto_create_split_on_train: bool = True
    val_ratio: float = 0.1                    # train_batches 内伪验证批次比例
    split_seed: int = 42                      # 数据划分随机种子
    model_select_min_epoch: int = 0           # 选模最小 epoch (0=不限制, 只在该 epoch 之后才允许更新 best checkpoint)

    # ── SWA (Stochastic Weight Averaging) ────────────────
    swa_enabled: bool = False                 # 是否启用 SWA 多 checkpoint 权重平均
    swa_start_epoch: int = 100                # SWA 平均起始 epoch (>= 该 epoch 的验证点才纳入平均)
    # ── Few-shot 重复抽样 ────────────────────────────────
    fewshot_repeats: int = 1                  # 每个 N-shot 重复抽样次数, 1=不重复
    fewshot_seed_start: int = 42              # 重复抽样起始种子

    # ── Open-set Score Calibration ──────────────────────
    open_score_calibration_enabled: bool = True   # 启用开集分数校准(Logistic Regression)
    open_score_calibration_mode: str = "logistic"  # pseudo_unknown / grid_search / logistic
    open_score_features: str = "base_score,margin_score,min_dist,radius_norm,second_dist"
    open_score_weights: str = ""              # 保存校准后权重 (JSON string)
    open_score_calibration_holdout_products: int = 1  # 留出伪未知类数量
    open_score_calibration_seed: int = 42
    # 仅用于开发期校准；最终 Setting B 的 HMD/XCJ 不参与拟合。
    open_score_calibration_products: str = "H88,H99,RJD,YJD"
    open_score_calibration_apply: bool = True

    # ── TIC Auxiliary Branch ────────────────────────────
    tic_branch_enabled: bool = False          # 启用 TIC 辅助分支
    tic_source: str = "from_tensor"           # from_tensor / raw_file
    tic_encoder: str = "cnn1d"               # cnn1d / mlp / transformer
    tic_embed_dim: int = 64                   # TIC 编码器输出维度
    tic_fusion_mode: str = "concat"           # concat / gated / sum
    tic_fusion_output_dim: int = 256          # 融合后输出维度

    # ── 数据增强 ──────────────────────────────────────────
    aug_intensity_scale: tuple = (0.8, 1.2)
    aug_noise_std: float = 0.05
    aug_mask_ratio: float = 0.15
    aug_rt_shift_max: int = 8
    aug_mz_shift_max: int = 2
    # GC-MS 专用增强
    aug_baseline_wander_amp: float = 0.03     # 基线漂移幅度
    aug_baseline_wander_freq: int = 3         # 基线漂移正弦周期数
    aug_peak_broaden_sigma: float = 1.5       # 峰展宽高斯 sigma 上限
    aug_peak_broaden_prob: float = 0.1        # 峰展宽触发概率(降负担)
    aug_rt_warp_strength: float = 0.02        # RT 非线性扭曲幅度
    aug_rt_warp_prob: float = 0.2             # RT 扭曲触发概率(降负担)
    aug_mz_channel_drop: float = 0.05         # m/z 通道随机丢弃比例
    aug_tic_jitter: float = 0.1               # TIC 归一化抖动幅度
    aug_fast_noise: bool = False              # 用 torch float32 生成噪声(更快, 随机流不同于 numpy)
    aug_fast_mask: bool = False               # patch mask 随机位置批量采样(分布相同, 更快)

    # ── DataLoader 性能 ──────────────────────────────────
    dataloader_workers: int = 4               # 建议 4~8
    dataloader_pin_memory: bool = True
    dataloader_persistent_workers: bool = True
    dataloader_prefetch_factor: int = 2
    dataset_cache_in_memory: bool = False     # 预读张量到跨数据集共享的只读内存缓存(fork COW)
    dataset_cache_max_items: int = 4096        # 内存缓存最多样本数(同时受可用内存上限约束)

    # ── 训练性能 ────────────────────────────────────────────
    amp_enabled: bool = True                   # CUDA 下使用 mixed precision
    amp_dtype: str = "float16"                 # float16 / bfloat16
    channels_last: bool = True                 # CUDA 卷积使用 NHWC memory format
    torch_compile: bool = False                # PyTorch 2 compile; 首轮较慢
    cuda_benchmark: bool = True                # 固定输入尺寸下启用 cuDNN benchmark
    cudnn_deterministic: bool = False          # 仅开启 cuDNN 确定性卷积(可与 AMP 共存)
    deterministic: bool = False                # 正式复现/消融时启用严格确定性路径
    seed_dataloaders: bool = False             # 即使 deterministic=False 也固定采样器/worker 种子(--fast_train 会开启)

    # ── 产品标签粒度 ─────────────────────────────────────
    product_granularity: str = "fine"

    # ── 排除规则 ──────────────────────────────────────────
    exclude_blanks: bool = True
    exclude_special: bool = True

    # ── 数据准备可视化 ────────────────────────────────────
    save_prepare_plots: bool = True
    evaluate_save_visualizations: bool = False
    eval_dump_embeddings: bool = False         # 评估时把 Setting A 的嵌入落盘 (离线分析用)
    prepare_plot_max_samples: Optional[int] = None
    prepare_plot_dpi: int = 120
    tag_output_with_batch_and_product: bool = True

    # ── 数据准备: 直接原始矩阵PCA(不走栅格化bins) ─────────────
    prepare_direct_raw_pca: bool = True

    # ── 数据准备表格导出 ─────────────────────────────────
    save_prepare_tables: bool = True

    seed: int = 42
    
