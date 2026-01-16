import torch
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoModel, AutoProcessor
from PIL import Image
from tqdm import tqdm
import torch.nn.functional as F

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def extract_features(model, processor, img_dir, id_to_filename, annotations, device):
    all_img_feats = []
    all_txt_feats = []
    skipped_count = 0  # 统计跳过的无效文件数量
    
    with torch.no_grad():
        for ann in tqdm(annotations, desc="提取特征", leave=False):
            try:
                # 处理图像：先校验文件是否存在
                img_filename = id_to_filename.get(ann['image_id'], None)
                if not img_filename:
                    skipped_count += 1
                    continue
                img_path = os.path.join(img_dir, img_filename)
                
                # 校验图像文件是否存在且可读取
                if not os.path.exists(img_path) or not os.path.isfile(img_path):
                    skipped_count += 1
                    continue
                
                image = Image.open(img_path).convert("RGB")
                img_inputs = processor(images=image, return_tensors="pt").to(device)
                img_feat = model.get_image_features(**img_inputs)
                all_img_feats.append(F.normalize(img_feat, p=2, dim=-1))

                # 处理文本
                txt_inputs = processor(text=[ann['caption']], padding=True, truncation=True, return_tensors="pt").to(device)
                txt_feat = model.get_text_features(**txt_inputs)
                all_txt_feats.append(F.normalize(txt_feat, p=2, dim=-1))
            except Exception as e:
                skipped_count += 1
                continue
    
    if skipped_count > 0:
        print(f"⚠️  跳过 {skipped_count} 个无效/缺失的文件")
    
    # 校验特征列表是否非空，避免拼接失败
    if not all_img_feats or not all_txt_feats:
        raise ValueError("❌ 有效特征数量为0，无法继续计算指标")
    
    return torch.cat(all_img_feats, dim=0), torch.cat(all_txt_feats, dim=0)

def compute_metrics(img_matrix, txt_matrix, device):
    # 计算相似度矩阵 [N, N]
    similarity = img_matrix @ txt_matrix.t()
    n = similarity.shape[0]
    targets = torch.arange(n).to(device)
    
    # Image-to-Text (I2T) 检索排名
    _, i2t_indices = torch.sort(similarity, descending=True, dim=-1)
    # Text-to-Image (T2I) 检索排名
    _, t2i_indices = torch.sort(similarity.t(), descending=True, dim=-1)

    def get_recall(indices, targets):
        r1 = (indices[:, :1] == targets.unsqueeze(-1)).any(dim=-1).float().mean().item()
        r5 = (indices[:, :5] == targets.unsqueeze(-1)).any(dim=-1).float().mean().item()
        r10 = (indices[:, :10] == targets.unsqueeze(-1)).any(dim=-1).float().mean().item()
        return round(r1 * 100, 2), round(r5 * 100, 2), round(r10 * 100, 2)

    i2t_r1, i2t_r5, i2t_r10 = get_recall(i2t_indices, targets)
    t2i_r1, t2i_r5, t2i_r10 = get_recall(t2i_indices, targets)
    
    return {
        "I2T_R1": i2t_r1, "I2T_R5": i2t_r5, "I2T_R10": i2t_r10,
        "T2I_R1": t2i_r1, "T2I_R5": t2i_r5, "T2I_R10": t2i_r10
    }

def plot_results(results_df):
    """生成图文检索Recall@K的对比柱状图并保存（无乱码优化版）"""
    plt.rcParams["axes.unicode_minus"] = False  # 仅保留负号正常显示
    
    models = results_df["Model"].tolist()
    metrics = ["I2T_R1", "I2T_R5", "I2T_R10", "T2I_R1", "T2I_R5", "T2I_R10"]
    metric_names = ["I2T@1", "I2T@5", "I2T@10", "T2I@1", "T2I@5", "T2I@10"]
    
    # 分组柱状图配置
    x = range(len(metric_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 自定义颜色，提升区分度
    colors = ["#2E86AB", "#F24236"]
    for i, (model, color) in enumerate(zip(models, colors)):
        values = results_df[results_df["Model"] == model][metrics].values[0]
        ax.bar([p + i*width for p in x], values, width, label=model, color=color, edgecolor="black", linewidth=0.8)
    
    # 图表配置（英文标注，无乱码）
    ax.set_title("CLIP vs SigLIP Image-Text Retrieval Performance (MSCOCO 2017 Val)", fontsize=16, pad=20)
    ax.set_ylabel("Recall@K (%)", fontsize=14, labelpad=15)
    ax.set_xlabel("Retrieval Metrics", fontsize=14, labelpad=15)
    ax.set_xticks([p + width/2 for p in x])
    ax.set_xticklabels(metric_names, rotation=15, fontsize=11)
    ax.legend(loc="upper left", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.7, color="gray")
    ax.set_ylim(0, 100)
    
    # 优化柱子数值标注
    for bar in ax.patches:
        height = bar.get_height()
        y_offset = 1 if height < 95 else 0
        ax.text(bar.get_x() + bar.get_width()/2., height + y_offset,
                f"{height:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    
    # 保存高清图表
    save_path = "image_text_retrieval_result_optimized.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"\n📊 优化后结果图已保存至：{save_path}")

def run_comparison():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_path = "/root/CLIP_SigLip"
    
    # 本地模型配置
    model_configs = {
        "CLIP-B32": f"{base_path}/models/openai_clip-vit-base-patch32",
        "SigLIP-B16": f"{base_path}/models/google_siglip-base-patch16-256"
    }
    
    # MSCOCO 2017 Val 路径配置
    img_dir = f"{base_path}/datasets/val2017"
    ann_file = f"{base_path}/datasets/annotations/captions_val2017.json"

    # 第一步：校验所有必要路径
    print("🔍 开始路径校验...")
    if not os.path.exists(img_dir):
        print(f"❌ 错误：图像目录不存在 - {img_dir}")
        print("提示：请先下载并解压MSCOCO val2017图像文件到该目录")
        return
    if not os.path.exists(ann_file):
        print(f"❌ 错误：标注文件不存在 - {ann_file}")
        print("提示：请确保MSCOCO标注文件已解压到 datasets/annotations 目录")
        return
    
    # 校验图像目录是否有有效文件
    img_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    if len(img_files) == 0:
        print(f"❌ 错误：图像目录 {img_dir} 中无有效图像文件")
        return
    print(f"✅ 路径校验通过，图像目录下找到 {len(img_files)} 个有效图像文件")

    # 第二步：加载COCO标注
    with open(ann_file, 'r') as f:
        coco_data = json.load(f)
    
    id_to_filename = {img['id']: img['file_name'] for img in coco_data['images']}
    # 抽样200组（减少计算量，避免显存溢出，后续可调整为5000）
    test_samples = coco_data['annotations'][:200]
    print(f"✅ 加载标注完成，抽样 {len(test_samples)} 组数据进行评估")

    final_results = []

    # 第三步：评估各个模型
    for name, path in model_configs.items():
        print(f"\n🚀 正在评估模型: {name}")
        try:
            model = AutoModel.from_pretrained(path, local_files_only=True).to(device).eval()
            processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        except Exception as e:
            print(f"❌ 加载模型 {name} 失败：{e}")
            continue

        try:
            img_feats, txt_feats = extract_features(model, processor, img_dir, id_to_filename, test_samples, device)
            metrics = compute_metrics(img_feats, txt_feats, device)
            metrics["Model"] = name
            final_results.append(metrics)
        except Exception as e:
            print(f"❌ 评估模型 {name} 失败：{e}")
            continue
        finally:
            # 释放显存
            del model
            torch.cuda.empty_cache()

    # 第四步：生成对比表格和图表
    if not final_results:
        print("❌ 无有效评估结果，无法生成表格和图表")
        return
    
    df = pd.DataFrame(final_results)
    print("\n" + "="*70)
    print("📊 MSCOCO 2017 Val 图文检索实测对比报告 (Recall@K)")
    print("="*70)
    print(df[["Model", "I2T_R1", "I2T_R5", "I2T_R10", "T2I_R1", "T2I_R5", "T2I_R10"]].to_markdown(index=False))
    print("="*70)
    
    plot_results(df)

if __name__ == "__main__":
    run_comparison()