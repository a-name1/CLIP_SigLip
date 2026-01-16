import torch
import os
import pandas as pd
import matplotlib.pyplot as plt
from transformers import CLIPModel, SiglipModel, AutoProcessor
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import torch.nn.functional as F

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


# ✅ 关键：自定义 collate_fn（解决 PIL.Image 报错）
def collate_fn(batch):
    images, labels = zip(*batch)
    return list(images), torch.tensor(labels)


def load_imagenet_classes():
    path = "/root/CLIP_SigLip/datasets/imagenet_classes.txt"
    with open(path, "r") as f:
        classes = [line.strip() for line in f.readlines()]
    return [f"a photo of a {c}" for c in classes]


def test_robustness():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 32
    base_path = "/root/CLIP_SigLip"

    models = {
        "CLIP-Base": {
            "path": f"{base_path}/models/openai_clip-vit-base-patch32",
            "cls": CLIPModel
        },
        "SigLIP-Base": {
            "path": f"{base_path}/models/google_siglip-base-patch16-256",
            "cls": SiglipModel
        }
    }

    robust_datasets = {
        "ImageNet-V2 (Shift)": f"{base_path}/datasets/imagenet_v2/imagenetv2-matched-frequency",
        "ImageNet-R (Noise)": f"{base_path}/datasets/imagenet-r"
    }

    prompts = load_imagenet_classes()
    results = []

    for model_name, cfg in models.items():
        print(f"\n=== 评估模型: {model_name} ===")
        
        processor = AutoProcessor.from_pretrained(cfg["path"], local_files_only=True)
        model = cfg["cls"].from_pretrained(cfg["path"], local_files_only=True).to(device).eval()

        # 🚀 架构分流：预处理文本输入
        with torch.no_grad():
            txt_inputs = processor(text=prompts, padding=True, return_tensors="pt").to(device)
            if cfg["cls"] == CLIPModel:
                # CLIP 需要预存归一化后的文本特征
                txt_feats = model.get_text_features(**txt_inputs)
                txt_feats = F.normalize(txt_feats, dim=-1)
            else:
                # SigLIP 记录 ID 和 Mask 用于后续 model() 调用
                t_ids = txt_inputs["input_ids"]
                t_mask = txt_inputs.get("attention_mask", None)

        for dataset_name, dataset_path in robust_datasets.items():
            if not os.path.exists(dataset_path):
                continue

            dataset = ImageFolder(dataset_path)
            subset = Subset(dataset, range(min(500, len(dataset)))) # 抽样 500 张快评
            loader = DataLoader(subset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)

            correct, total = 0, 0
            for imgs, labels in tqdm(loader, desc=f"{model_name}@{dataset_name}"):
                img_inputs = processor(images=imgs, return_tensors="pt").to(device)
                labels = labels.to(device)

                with torch.no_grad():
                    if cfg["cls"] == CLIPModel:
                        # 🟢 CLIP 范式：L2 Norm + Dot Product
                        img_feats = model.get_image_features(**img_inputs)
                        img_feats = F.normalize(img_feats, dim=-1)
                        logits = img_feats @ txt_feats.T
                    else:
                        # 🔴 SigLIP 范式：内建 Logits (含 Scale 和 Bias)
                        # 这是评估 SigLIP 鲁棒性的唯一正确姿势
                        outputs = model(
                            pixel_values=img_inputs["pixel_values"],
                            input_ids=t_ids,
                            attention_mask=t_mask
                        )
                        logits = outputs.logits_per_image

                    preds = logits.argmax(dim=-1)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)

            acc = 100 * correct / total
            results.append({"模型": model_name, "数据集": dataset_name, "准确率(%)": round(acc, 2)})

        del model
        torch.cuda.empty_cache()
        df = pd.DataFrame(results)
        print("\n📊 鲁棒性测试结果:\n", df.pivot(index="数据集", columns="模型", values="准确率(%)"))
        plot_robustness_results(df)

def plot_robustness_results(df):
    plt.figure(figsize=(12, 7))
    datasets = df["数据集"].unique()
    models = df["模型"].unique()
    width = 0.35
    x = range(len(datasets))

    for i, model in enumerate(models):
        vals = df[df["模型"] == model]["准确率(%)"].tolist()
        plt.bar([p + i * width for p in x], vals, width, label=model)

    plt.title("CLIP vs SigLIP Robustness Test (Zero-Shot)", fontsize=16)
    plt.ylabel("Accuracy (%)")
    plt.xticks([p + width / 2 for p in x], datasets, rotation=15)
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.legend()

    plt.tight_layout()
    plt.savefig("robustness_test_result.png", dpi=300)
    print("\n📊 鲁棒性测试图已保存：robustness_test_result.png")


if __name__ == "__main__":
    test_robustness()
