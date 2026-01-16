import torch
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from transformers import CLIPModel, SiglipModel, AutoProcessor
from PIL import Image
from tqdm import tqdm
import torch.nn.functional as F

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def compute_similarity_matrix(model, processor, img_dir, id_to_filename, annotations, device):
    batch_size = 16
    n = len(annotations)
    similarity_matrix = torch.zeros((n, n)).to(device)
    
    captions = [ann['caption'] for ann in annotations]
    image_paths = [os.path.join(img_dir, id_to_filename[ann['image_id']]) for ann in annotations]
    is_siglip = isinstance(model, SiglipModel)

    with torch.no_grad():
        if not is_siglip:
            print("🚀 CLIP Mode: Cosine Similarity")
            img_feats, txt_feats = [], []
            for i in tqdm(range(0, n, batch_size), desc="CLIP Images"):
                imgs = [Image.open(p).convert("RGB") for p in image_paths[i:min(i+batch_size, n)]]
                inputs = processor(images=imgs, return_tensors="pt").to(device)
                img_feats.append(F.normalize(model.get_image_features(**inputs), p=2, dim=-1))
            
            for i in tqdm(range(0, n, batch_size), desc="CLIP Texts"):
                batch_txt = captions[i:min(i+batch_size, n)]
                inputs = processor(text=batch_txt, padding=True, truncation=True, return_tensors="pt").to(device)
                txt_feats.append(F.normalize(model.get_text_features(**inputs), p=2, dim=-1))
            
            similarity_matrix = torch.cat(img_feats) @ torch.cat(txt_feats).t()
        else:
            print("🚀 SigLIP Mode: Calibrated Logits")
            # 🚀 修复 KeyError: 显式要求 padding 并使用字典解包
            txt_inputs = processor(text=captions, padding="max_length", truncation=True, return_tensors="pt").to(device)
            
            for i in tqdm(range(0, n, batch_size), desc="SigLIP Scoring"):
                idx_end = min(i + batch_size, n)
                imgs = [Image.open(p).convert("RGB") for p in image_paths[i:idx_end]]
                img_inputs = processor(images=imgs, return_tensors="pt").to(device)
                
                # 🚀 使用 **txt_inputs 自动处理 input_ids 和 attention_mask
                outputs = model(pixel_values=img_inputs["pixel_values"], **txt_inputs)
                similarity_matrix[i:idx_end, :] = outputs.logits_per_image

    return similarity_matrix

def compute_recall(similarity, device):
    n = similarity.shape[0]
    targets = torch.arange(n).to(device)
    _, i2t = torch.sort(similarity, descending=True, dim=-1)
    _, t2i = torch.sort(similarity.t(), descending=True, dim=-1)

    def calc(indices):
        r1 = (indices[:, :1] == targets.view(-1, 1)).any(1).float().mean().item() * 100
        r5 = (indices[:, :5] == targets.view(-1, 1)).any(1).float().mean().item() * 100
        return round(r1, 2), round(r5, 2)

    i2t_r1, i2t_r5 = calc(i2t)
    t2i_r1, t2i_r5 = calc(t2i)
    return {"I2T_R1": i2t_r1, "I2T_R5": i2t_r5, "T2I_R1": t2i_r1, "T2I_R5": t2i_r5}

def plot_retrieval_results(df):
    """生成对比柱状图"""
    plt.style.use('ggplot')
    metrics = ["I2T_R1", "I2T_R5", "T2I_R1", "T2I_R5"]
    x = torch.arange(len(metrics)).numpy()
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, model_name in enumerate(df["Model"]):
        vals = df.iloc[i][metrics].values
        ax.bar(x + i*width - width/2, vals, width, label=model_name)

    ax.set_ylabel('Recall %')
    ax.set_title('MSCOCO Retrieval: CLIP vs SigLIP')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    
    for p in ax.patches:
        ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width()/2., p.get_height()),
                    ha='center', va='center', xytext=(0, 9), textcoords='offset points', fontsize=9)

    plt.tight_layout()
    plt.savefig("mscoco_retrieval_comparison.png", dpi=300)
    print("\n📈 柱状图已保存至: mscoco_retrieval_comparison.png")

def run_comparison():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = "/root/CLIP_SigLip"
    configs = {
        "CLIP-B32": f"{base}/models/openai_clip-vit-base-patch32",
        "SigLIP-B16": f"{base}/models/google_siglip-base-patch16-256"
    }
    
    with open(f"{base}/datasets/annotations/captions_val2017.json", 'r') as f:
        coco = json.load(f)
    
    id2file = {img['id']: img['file_name'] for img in coco['images']}
    samples = coco['annotations'][:200]
    img_dir = f"{base}/datasets/val2017/val2017"

    results = []
    for name, path in configs.items():
        print(f"\n🚀 Evaluating: {name}")
        m_cls = SiglipModel if "SigLIP" in name else CLIPModel
        model = m_cls.from_pretrained(path, local_files_only=True).to(device).eval()
        proc = AutoProcessor.from_pretrained(path, local_files_only=True)

        sim = compute_similarity_matrix(model, proc, img_dir, id2file, samples, device)
        res = compute_recall(sim, device)
        res["Model"] = name
        results.append(res)
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    print("\n", df.to_string(index=False))
    plot_retrieval_results(df)

if __name__ == "__main__":
    run_comparison()