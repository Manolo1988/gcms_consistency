# 跨批次论文代码修改报告

## 目标与论断边界

本分支面向 **GC–MS 独立分析批次泛化**：每个日期文件夹作为一个分析批次，训练、验证和测试批次相互独立。代码和报告明确不据此声称时间漂移、仪器漂移或跨仪器泛化。

建议方法名称：**GC–MS Batch-Invariant Prototype Contrastive Network**。现有网络中的监督对比学习、批次对抗学习、原型约束和 GC–MS 专用增强共同构成适度的方法创新；论文贡献不依赖发明全新的 CNN 层。

## 已完成修改

1. **主路线改为原始 RT×m/z**
   - 默认关闭输入 PCA，CNN 直接接收对齐后的双通道 RT×m/z 张量。
   - PCA 保留为消融路线，不能再被默认主结果误用。
   - 旧 PCA 张量与新配置不匹配时，训练/评估会中止，避免将 PC 轴误当 m/z 轴。

2. **先划分批次，再拟合预处理**
   - `prepare` 先生成训练/验证/测试索引。
   - PCA 消融仅使用 `train_idx` 拟合，然后固定变换验证集和测试集。
   - PCA 缓存键包含训练索引，防止不同划分复用同一 PCA。
   - 保存 PCA 模型、loading 所需对象和真实 m/z 参考轴。

3. **批次隔离自动审计**
   - 检查训练、验证、测试是否存在批次交叉。
   - 检查索引越界和实际批次与声明批次不一致。
   - 输出 `split_audit.json`，论断范围固定为 `cross_batch_only_not_temporal_or_cross_instrument`。

4. **适应类别不均衡的评价**
   - 保留 Accuracy、Macro-F1、Balanced Accuracy。
   - 新增每类测试样本量、低样本类别标记、达到最低支持数类别的 Macro-F1。
   - 新增逐测试批次 Accuracy/Macro-F1。
   - 批次可预测性改为交叉验证结果，不再报告训练集原位准确率。

5. **化学解释修正**
   - 原始 RT×m/z 主路线可输出真实 m/z Grad-CAM。
   - 对 Grad-CAM 候选区域执行遮挡，记录到目标产品原型的分数下降。
   - PCA 消融只显示 `PCA component`，不再把 PC 编号伪装成真实 m/z。

## 当前数据审计结果

- `prepared_data` 和 `new_prepared_data` 的训练、验证、测试批次均无交叉。
- 当前测试集中 HRY=2、HYX=1，属于探索性低样本类别。
- 主要结论应以批次覆盖和测试样本量充分的产品为主，并同时报告每类召回率。

## 重新运行要求

旧 `prepared_data` 是预计算 PCA 张量，不能直接作为新主路线输入。需要重新执行：

```bash
conda activate seas
python main.py prepare
python main.py train
python main.py evaluate
python main.py interpret --sample_idx 0
```

`prepare` 会在检测到旧 PCA 张量后逐文件覆盖为新的 RT×m/z 张量，不删除原始 `.D` 文件。若需要保留旧张量用于复核，建议先复制或改用新的 `prepared_dir`。

## 论文主实验建议

- 主模型：RT×m/z + 对比学习 + 批次对抗 + 原型约束 + GC–MS增强。
- 消融：普通 CNN、去掉对比损失、去掉批次对抗、去掉原型损失、去掉专用增强、PCA输入版本。
- 主指标：Macro-F1、Balanced Accuracy、每类召回率、逐批次性能。
- 批次表征指标：产品/批次 silhouette、交叉验证批次可预测性。
- 化学解释：关键 RT×m/z 区域、区域遮挡、跨批次重要区域一致性、与诊断离子对照。

## 验证状态

- 修改文件已通过 Python 语法编译。
- `git diff --check` 通过。
- 新增的批次隔离与 PC/m/z 轴测试共 3 项，全部通过。
- 当前电脑缺少项目声明的 `seas`/PyTorch运行环境，因此未执行完整训练；完整训练属于后续长时间计算步骤。
