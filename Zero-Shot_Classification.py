import torch
import os
import pandas as pd
import matplotlib.pyplot as plt
from transformers import CLIPModel, SiglipModel, AutoProcessor
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn.functional as F

# 环境配置
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def run_zero_shot_test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_path = "/root/CLIP_SigLip"
    batch_size = 128 

    # 模型配置：体现 Patch 大小和分辨率的架构差异
    models_config = {
        "CLIP-B/32": {
            "path": f"{base_path}/models/openai_clip-vit-base-patch32",
            "prompt_format": "a photo of a {}",
            "cls": CLIPModel
        },
        "SigLIP-B/16": {
            "path": f"{base_path}/models/google_siglip-base-patch16-256",
            "prompt_format": "{}", # SigLIP 训练通常不带特定前缀
            "cls": SiglipModel
        }
    }

    data_path = f"{base_path}/datasets"
    results = {}

    # 1. 加载数据集
    raw_dataset = CIFAR10(root=data_path, train=False, download=False)
    classes = raw_dataset.classes

    for name, config in models_config.items():
        print(f"\n>>> 正在评估 {name} (架构: {config['cls'].__name__})...")
        
        processor = AutoProcessor.from_pretrained(config["path"], local_files_only=True)
        model = config["cls"].from_pretrained(config["path"], local_files_only=True).to(device).eval()

        # 🚀 批量预处理逻辑：解决 PIL Image 无法组装的问题
        def collate_fn(batch):
            images = [item[0] for item in batch]
            labels = torch.tensor([item[1] for item in batch])
            # 将 PIL 列表转换为该模型对应的像素张量
            pixel_values = processor(images=images, return_tensors="pt").pixel_values
            return pixel_values, labels

        dataloader = DataLoader(raw_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        # 构造提示词
        prompts = [config["prompt_format"].format(c) for c in classes]
        
        with torch.no_grad():
            # 2. 文本预处理：显式 Padding 确保输出稳定的张量结构
            text_inputs = processor(
                text=prompts, 
                padding="max_length", 
                truncation=True, 
                return_tensors="pt"
            ).to(device)
            
            if config["cls"] == CLIPModel:
                # CLIP 范式：提取并归一化特征
                text_features = model.get_text_features(**text_inputs)
                text_features = F.normalize(text_features, dim=-1)
            else:
                # SigLIP 范式：预存 ID 和 Mask，供 model() 内部调用校准参数
                t_input_ids = text_inputs["input_ids"]
                t_attention_mask = text_inputs.get("attention_mask") # 解决 KeyError

            # 3. 推理循环
            correct = 0
            for pixel_values, labels in tqdm(dataloader, desc=f"Testing {name}"):
                pixel_values = pixel_values.to(device)
                labels = labels.to(device)

                if config["cls"] == CLIPModel:
                    # 🟢 CLIP: 显式计算点积相似度
                    img_features = model.get_image_features(pixel_values=pixel_values)
                    img_features = F.normalize(img_features, dim=-1)
                    logits = img_features @ text_features.T
                else:
                    # 🔴 SigLIP: 原生前向传播，利用其内置的 Scale 和 Bias
                    outputs = model(
                        pixel_values=pixel_values,
                        input_ids=t_input_ids,
                        attention_mask=t_attention_mask
                    )
                    logits = outputs.logits_per_image 

                pred = logits.argmax(dim=-1)
                correct += (pred == labels).sum().item()

        acc = 100 * correct / len(raw_dataset)
        results[name] = acc
        print(f"✅ {name} Zero-Shot Acc: {acc:.2f}%")
        
        # 清理显存避免干扰下一个模型
        del model
        torch.cuda.empty_cache()

    plot_results(results)
    return results

def plot_results(results):
    plt.rcParams["axes.unicode_minus"] = False
    models = list(results.keys())
    accuracies = list(results.values())

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2E86AB", "#F24236"] # CLIP 蓝 / SigLIP 红

    bars = ax.bar(models, accuracies, color=colors, edgecolor="black", width=0.5)

    ax.set_title("Zero-Shot Top-1 Accuracy: CLIP vs SigLIP (CIFAR-10)", fontsize=14, pad=20)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    # 标注数值
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1, f'{height:.2f}%', ha='center', fontweight='bold')

    # 添加 SOTA 参考线
    plt.axhline(y=84.5, color='gray', linestyle=':', label='Target baseline')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("zero_shot_final_result.png", dpi=300)
    print("\n📊 评估报告图已保存至：zero_shot_final_result.png")

if __name__ == "__main__":
    run_zero_shot_test()