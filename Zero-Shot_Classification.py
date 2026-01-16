import torch
from transformers import AutoModel, AutoProcessor
from torchvision.datasets import CIFAR10
from tqdm import tqdm
import os
import matplotlib.pyplot as plt

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def run_zero_shot_test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_path = "/root/CLIP_SigLip" 
    # 为每个模型配置专属提示词格式（核心修复）
    models = {
        "CLIP": {
            "path": f"{base_path}/models/openai_clip-vit-base-patch32",
            "size": 224,
            "prompt_format": "a photo of a {}"  # CLIP标准提示词
        },
        "SigLIP": {
            "path": f"{base_path}/models/google_siglip-base-patch16-256",
            "size": 256,
            "prompt_format": "{}"  # SigLIP标准提示词（更简洁）
        }
    }
    data_path = f"{base_path}/datasets"
    
    results = {}
    for name, config in models.items():
        print(f"\n>>> 正在评估 {name} ...")
        
        # 加载处理器并强制对齐输入尺寸
        processor = AutoProcessor.from_pretrained(
            config["path"], 
            local_files_only=True, 
            use_fast=True
        )
        if hasattr(processor, 'image_processor'):
            processor.image_processor.size = {"shortest_edge": config["size"]}
            processor.image_processor.crop_size = {"height": config["size"], "width": config["size"]}
        
        model = AutoModel.from_pretrained(config["path"], local_files_only=True).to(device).eval()
        
        # 加载CIFAR-10测试集
        try:
            dataset = CIFAR10(root=data_path, train=False, download=False)
        except RuntimeError:
            print(f"❌ 错误：在 {data_path} 未找到有效数据集结构。")
            print("提示：请确保目录下有 'cifar-10-batches-py' 文件夹。")
            return

        # 构造模型专属的提示词（核心修复）
        classes = dataset.classes
        prompts = [config["prompt_format"].format(c) for c in classes]
        
        with torch.no_grad():
            # 预计算文本特征（严格归一化）
            txt_inputs = processor(text=prompts, padding=True, truncation=True, return_tensors="pt").to(device)
            txt_feats = model.get_text_features(**txt_inputs)
            txt_feats = torch.nn.functional.normalize(txt_feats, p=2, dim=-1)

            correct = 0
            for img, label in tqdm(dataset, desc=f"Testing {name}"):
                # 处理图像（确保尺寸匹配）
                img_input = processor(images=img, return_tensors="pt").to(device)
                img_feat = model.get_image_features(**img_input)
                img_feat = torch.nn.functional.normalize(img_feat, p=2, dim=-1)
                
                # 计算相似度并匹配类别
                logits = (img_feat @ txt_feats.t()).squeeze()
                if logits.argmax().item() == label:
                    correct += 1
            
            # 计算Top-1准确率
            acc = 100 * correct / len(dataset)
            results[name] = acc
            print(f"✅ {name} Top-1 Accuracy: {acc:.2f}%")
            print(f"（任务目标：复现SOTA性能，如ViT-g/14可达84.5%）")
    
    # 生成优化后的柱状图
    plot_results(results)
    return results

def plot_results(results):
    """优化柱状图：匹配你提供的图表样式"""
    plt.rcParams["axes.unicode_minus"] = False  # 仅保留负号正常显示
    
    # 数据校验
    if not results:
        print("❌ 无有效评估结果，无法生成柱状图")
        return
    models = list(results.keys())
    accuracies = list(results.values())
    
    # 图表布局（匹配示例图的宽高比）
    fig, ax = plt.subplots(figsize=(8, 6))
    # 颜色与示例图一致（CLIP蓝色，SigLIP红色）
    colors = ["#2E86AB", "#F24236"]
    bars = ax.bar(models, accuracies, color=colors, width=0.8, edgecolor="black", linewidth=1)
    
    # 标题和标签（与示例图一致）
    ax.set_title("CLIP vs SigLIP Zero-Shot Classification Top-1 Accuracy (CIFAR-10)", fontsize=14, pad=20)
    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=12, labelpad=15)
    ax.set_xlabel("Model Name", fontsize=12, labelpad=15)
    
    # 固定y轴范围（与示例图一致：0-100）
    ax.set_ylim(0, 100)
    # 添加网格线（与示例图一致）
    ax.grid(axis="y", linestyle="--", alpha=0.7, color="gray")
    
    # 柱子数值标注（与示例图一致，显示在柱子上方）
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2., 
            height + 1,  # 固定偏移量，避免重叠
            f"{acc:.2f}%", 
            ha="center", 
            va="bottom", 
            fontsize=12,
            fontweight="bold"
        )
    
    # SOTA参考线（与示例图一致：红色虚线）
    sota_target = 84.5
    ax.axhline(
        y=sota_target, 
        color="#9B2226", 
        linestyle="--",  # 示例图是虚线
        linewidth=2, 
        label=f"SOTA Target ({sota_target}%)"
    )
    ax.legend(loc="upper right", fontsize=11)
    
    # 保存高清图表（与示例图风格一致）
    plt.tight_layout()
    save_path_png = "zero_shot_classification_result_en.png"
    plt.savefig(save_path_png, dpi=300, bbox_inches="tight")
    
    print(f"\n📊 结果图已保存：{save_path_png}")

if __name__ == "__main__":
    run_zero_shot_test()