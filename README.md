# SigLIP 升级全面测试实操指南
## 项目简介
本项目聚焦于 SigLIP 模型的全维度测试验证，通过系统化的测试框架（性能指标、效率扩展、提示词工程），全面评估 SigLIP 模型在零样本分类、图文检索、鲁棒性等任务中的表现，并与 CLIP 模型进行量化对比，最终输出可支撑生产部署决策的详细测试报告。

## 测试目标
- 全面评估 SigLIP 模型的性能、效率与实用性；
- 与 CLIP 模型进行多维度量化对比；
- 验证 SigLIP 在实际场景中的落地价值，为生产部署提供可靠决策依据。

## 测试框架
测试体系围绕三大核心维度构建：
1. **性能指标**：零样本分类、图文检索、鲁棒性测试；
2. **效率扩展**：训练时长、硬件成本对比；
3. **提示词工程**（补充维度，聚焦模型在不同提示词策略下的表现）。

## 环境准备
### 基础依赖
```bash
# 核心依赖安装
pip install torch torchvision transformers datasets evaluate scikit-learn pandas matplotlib
# 可选：加速训练/推理依赖
pip install accelerate timm
```
### 硬件要求
- 推荐 GPU：NVIDIA A100/V100（或同等算力 TPU）；
- 显存要求：测试阶段 ≥ 16GB，训练对比阶段 ≥ 32GB；
- 存储要求：数据集 + 模型权重 ≥ 50GB。

## 核心测试任务与执行步骤
### 1. 性能指标测试
#### 1.1 零样本分类
**测试任务**：在无目标类别样本的情况下完成图像分类，验证模型泛化能力。
**核心数据集**：CIFAR-10（贴近普通物体的彩色图像数据集）。
**执行命令**：
```bash
python tests/zero_shot_classification.py \
  --model_name siglip-base-patch16-256 \  # 可选 clip-vit-base-patch32
  --dataset cifar10 \
  --batch_size 32 \
  --output_dir results/zero_shot/
```
**预期目标**：复现 SOTA 性能（如 SigLIP-B/16 在 CIFAR-10 上 Top-1 准确率达 92.40%），验证比 CLIP 更强的泛化能力。

#### 1.2 图文检索
**测试任务**：
- 图像到文本（I2T）：给定图片检索最相关文本描述；
- 文本到图像（T2I）：给定文本检索最相关图片。
**核心数据集**：MSCOCO 2017 Validation Set（5000 张图像，覆盖多场景语义对齐）。
**评估指标**：Recall@K（重点关注 R@1、R@5、R@10）。
**执行命令**：
```bash
python tests/cross_modal_retrieval.py \
  --model_name siglip-base-patch16-256 \
  --dataset mscoco2017_val \
  --retrieval_mode both \  # i2t/t2i/both
  --output_dir results/retrieval/
```
**预期目标**：验证 SigLIP 在跨模态检索（尤其多语言场景）中的优越性。

#### 1.3 鲁棒性测试
**测试目的**：评估模型在非理想、真实世界数据下的表现。
**测试维度**：
- 分布偏移：使用 ImageNet-V2 数据集，验证数据分布变化时的泛化能力；
- 数据噪声：使用 ImageNet-R 数据集，测试模型对模糊、噪声、对抗样本的抵抗能力。
**评估方法**：对比模型在“困难”数据集上的准确率下降幅度（下降越小鲁棒性越强）。
**执行命令**：
```bash
python tests/robustness.py \
  --model_name siglip-base-patch16-256 \
  --datasets imagenet-v2 imagenet-r \
  --output_dir results/robustness/
```
**预期目标**：验证 SigLIP 在鲁棒性方面相比 CLIP 的显著提升。

### 2. 效率测试：训练时长对比
**测试任务**：对比 SigLIP 与 CLIP 达到相同目标精度所需的训练时间与硬件成本。
**测试设置**：
- 控制变量：模型参数量、训练数据量、硬件配置（确保公平性）；
- 硬件环境：TPUv4/TPUv3（或同等算力 GPU 集群）。
**评估指标**：时间成本（TPU/GPU 小时）、性价比。
**执行命令**：
```bash
python tests/training_efficiency.py \
  --models siglip-base-patch16-256 clip-vit-base-patch32 \
  --target_accuracy 73.4 \
  --hardware tpu-v4 \
  --output_dir results/efficiency/
```
**核心结论**：SigLIP-B/16 达到 73.4% 精度仅需 32 TPUv4 × 5 天，而 CLIP 达到相近精度需 256 TPUv3 × 10 天，SigLIP 训练效率远超 CLIP，显著降低时间与硬件成本。

## 结果输出
### 输出目录结构
```
results/
├── zero_shot/          # 零样本分类结果（含准确率对比图表）
├── retrieval/          # 图文检索 Recall@K 指标与可视化
├── robustness/         # 鲁棒性测试准确率下降幅度对比表
├── efficiency/         # 训练时长/硬件成本对比报告
└── final_report.md     # 综合测试报告（含所有维度结论）
```
### 可视化结果
所有测试结果均生成可视化图表（柱状图/折线图），直观对比 SigLIP 与 CLIP 的表现差异，可直接用于分析报告或演示。

## 常见问题
1. **数据集下载失败**：
   - 解决方案：配置 HF 国内镜像 `export HF_ENDPOINT=https://hf-mirror.com`，或手动下载数据集至 `datasets/` 目录。
2. **显存/算力不足**：
   - 解决方案：降低 `batch_size`、启用梯度累积，或使用模型量化版本（`--quantization 8bit`）。
3. **结果复现偏差**：
   - 解决方案：严格对齐测试设置（模型版本、数据集划分、硬件配置），参考 `configs/test_config.yaml` 统一参数。

## 注意事项
1. 测试前确保数据集完整下载，且模型权重（SigLIP/CLIP）已缓存至本地；
2. 效率测试需提前申请 TPU/GPU 集群资源，建议分阶段执行；
3. 所有测试脚本支持断点续跑，中断后重新执行可自动跳过已完成步骤。

## 许可证
本项目基于 MIT 许可证开源，可自由修改、分发，用于学术/商业场景。

## 附录
- SigLIP 官方模型地址：[google/siglip-base-patch16-256](https://huggingface.co/google/siglip-base-patch16-256)
- CLIP 官方模型地址：[openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)
- 测试数据集下载链接：
  - CIFAR-10：`datasets.load_dataset("cifar10")`
  - MSCOCO 2017 Val：[COCO 官方下载](https://cocodataset.org/#download)
  - ImageNet-V2/ImageNet-R：[Hugging Face Datasets](https://huggingface.co/datasets)