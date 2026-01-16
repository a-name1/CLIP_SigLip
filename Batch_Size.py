import torch
import os
import matplotlib.pyplot as plt
from transformers import CLIPModel, SiglipModel, AutoProcessor

# 环境配置
os.environ["TRANSFORMERS_OFFLINE"] = "1"
device = "cuda" if torch.cuda.is_available() else "cpu"

# 🚀 显式定义模型配置：体现架构差异
MODELS_CONFIG = {
    "CLIP-Base-P32": {
        "path": "/root/CLIP_SigLip/models/openai_clip-vit-base-patch32",
        "model_cls": CLIPModel,
        "img_size": 224,   # CLIP 标准尺寸
        "txt_len": 77      # CLIP 最大序列长度
    },
    "SigLIP-Base-P16": {
        "path": "/root/CLIP_SigLip/models/google_siglip-base-patch16-256",
        "model_cls": SiglipModel,
        "img_size": 256,   # SigLIP 更高的分辨率
        "txt_len": 128     # SigLIP 更长的文本窗口
    }
}

def find_max_batch_size(name, cfg):
    print(f"\n>>> 正在测试模型: {name}")
    print(f"配置参数: 分辨率={cfg['img_size']}, 序列长度={cfg['txt_len']}")
    
    # 架构对齐：加载特定的模型类
    model = cfg["model_cls"].from_pretrained(cfg["path"], local_files_only=True).to(device).eval()
    
    current_bs = 32
    max_supported_bs = 0
    
    print(f"{'Batch Size':<12} | {'状态':<15}")
    print("-" * 30)
    
    while True:
        try:
            with torch.no_grad():
                # 模拟符合架构规范的张量输入
                pixel_values = torch.randn(current_bs, 3, cfg["img_size"], cfg["img_size"]).to(device)
                input_ids = torch.randint(0, 30000, (current_bs, cfg["txt_len"])).to(device)
                
                # 执行完整的前向传播（包含 Attention 矩阵计算）
                if cfg["model_cls"] == CLIPModel:
                    model(pixel_values=pixel_values, input_ids=input_ids)
                else:
                    # SigLIP 架构前向逻辑
                    model(pixel_values=pixel_values, input_ids=input_ids)
                
                # 清理临时显存
                del pixel_values, input_ids
                torch.cuda.empty_cache()
            
            print(f"{current_bs:<12} | 正常")
            max_supported_bs = current_bs
            current_bs += 32 # 线性步进，获得更准确的上限
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"{current_bs:<12} | 💥 OOM (显存溢出)")
                break
            else:
                raise e
    
    del model
    torch.cuda.empty_cache()
    return max_supported_bs

def plot_results(results):
    plt.figure(figsize=(10, 6))
    model_names = list(results.keys())
    values = list(results.values())
    
    # 颜色区分：CLIP 使用蓝色，SigLIP 使用红色
    colors = ['#2E86AB', '#F24236']
    bars = plt.bar(model_names, values, color=colors, edgecolor='black', width=0.5)
    
    plt.title("CLIP vs SigLIP: Max Batch Size (Memory Limit Test)", fontsize=14)
    plt.ylabel("Maximum Batch Size", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 2,
                 f'{int(height)}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig("max_batch_size_report.png", dpi=300)
    print(f"\n📈 结果图已保存至: max_batch_size_report.png")

def main():
    if device != "cuda":
        print("❌ 错误: 未检测到 GPU，无法进行显存压力测试。")
        return

    final_results = {}
    for name, cfg in MODELS_CONFIG.items():
        max_bs = find_max_batch_size(name, cfg)
        final_results[name] = max_bs
    
    print("\n" + "="*30)
    print("测试总结:")
    for m, bs in final_results.items():
        print(f" - {m}: {bs}")
    print("="*30)
    
    plot_results(final_results)

if __name__ == "__main__":
    main()