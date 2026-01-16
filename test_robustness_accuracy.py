import torch
import os
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoModel, AutoProcessor
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import torch.nn.functional as F

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def load_imagenet_classes():
    """加载ImageNet 1000类标签（CLIP/SigLIP默认对齐的类别）"""
    # 从HuggingFace获取ImageNet 1000类文本描述（或本地文件）
    # 这里直接使用标准提示词格式
    with open("./datasets/imagenet_classes.txt", "r") as f:
        classes = [line.strip() for line in f.readlines()]
    return [f"a photo of a {c}" for c in classes]  # 匹配CLIP/SigLIP提示词格式


def test_robustness():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 模型配置（匹配本地路径）
    models = {
        "CLIP-Base": "/root/CLIP_SigLip/models/openai_clip-vit-base-patch32",
        "SigLIP-Base": "/root/CLIP_SigLip/models/google_siglip-base-patch16-256"
    }
    # 鲁棒性测试数据集（对应PPT的分布偏移、数据噪声）
    robust_datasets = {
        "ImageNet-V2（分布偏移）": "/root/CLIP_SigLip/datasets/imagenet_v2/imagenetv2-matched-frequency",
        "ImageNet-R（数据噪声）": "/root/CLIP_SigLip/datasets/imagenet-r"
    }
    # 加载ImageNet 1000类文本提示词
    prompts = load_imagenet_classes()
    results = []

    for model_name, model_path in models.items():
        # 加载模型和处理器
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
        
        # 预计算文本特征（零样本分类）
        with torch.no_grad():
            txt_inputs = processor(text=prompts, padding=True, truncation=True, return_tensors="pt").to(device)
            txt_feats = model.get_text_features(**txt_inputs)
            txt_feats = F.normalize(txt_feats, p=2, dim=-1)  # L2归一化

        print(f"\n=== 开始评估模型: {model_name} ===")
        for dataset_name, dataset_path in robust_datasets.items():
            if not os.path.exists(dataset_path):
                print(f"⚠️  跳过 {dataset_name}: 路径不存在")
                continue
            
            # 加载鲁棒性测试数据集
            dataset = ImageFolder(root=dataset_path)
            sample_size = min(500, len(dataset))  # 抽样500张平衡效率与准确性
            correct = 0

            print(f"\n正在测试 {dataset_name} (抽样{sample_size}张)...")
            for img, label in tqdm(dataset[:sample_size], desc=f"{model_name}@{dataset_name}"):
                # 处理图像
                img_inputs = processor(images=img, return_tensors="pt").to(device)
                with torch.no_grad():
                    img_feats = model.get_image_features(**img_inputs)
                    img_feats = F.normalize(img_feats, p=2, dim=-1)  # L2归一化
                
                # 计算图像-文本相似度，匹配类别
                logits = (img_feats @ txt_feats.T).squeeze()
                pred_label = logits.argmax().item()
                if pred_label == label:
                    correct += 1

            # 计算准确率
            accuracy = 100 * correct / sample_size
            results.append({
                "模型": model_name,
                "数据集": dataset_name,
                "准确率(%)": round(accuracy, 2)
            })
            print(f"{dataset_name} 准确率: {accuracy:.2f}%")

        # 释放显存
        del model
        torch.cuda.empty_cache()

    # 生成鲁棒性对比表格
    df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("📊 鲁棒性测试结果对比表")
    print("="*60)
    print(df.pivot(index="数据集", columns="模型", values="准确率(%)").to_markdown())
    print("="*60)
    print("说明：准确率下降幅度越小，模型鲁棒性越强")

    # 生成鲁棒性对比图
    plot_robustness_results(df)


def plot_robustness_results(results_df):
    """生成鲁棒性测试的对比柱状图（英文标注无乱码）"""
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(12, 7))
    
    # 数据整理
    datasets = results_df["数据集"].unique()
    models = results_df["模型"].unique()
    width = 0.35
    x = range(len(datasets))

    # 绘制分组柱状图
    for i, model in enumerate(models):
        model_data = results_df[results_df["模型"] == model]
        accuracies = model_data["准确率(%)"].tolist()
        plt.bar([p + i*width for p in x], accuracies, width, label=model)

    # 图表配置
    plt.title("CLIP vs SigLIP Robustness Test (Zero-Shot)", fontsize=16, pad=20)
    plt.ylabel("Zero-Shot Accuracy (%)", fontsize=14)
    plt.xlabel("Robustness Dataset", fontsize=14)
    plt.xticks([p + width/2 for p in x], datasets, rotation=15)
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.legend(fontsize=12)

    # 标注数值
    for bar in plt.gca().patches:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                 f"{height:.2f}%", ha="center", va="bottom", fontweight="bold")

    # 保存图表
    save_path = "robustness_test_result.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"\n📊 鲁棒性测试图已保存至：{save_path}")


if __name__ == "__main__":
    # 需先准备ImageNet 1000类标签文件（imagenet_classes.txt）
    # 下载地址：https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
    test_robustness()