import os
import subprocess
import sys

# 设置国内镜像源
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def install_dependencies():
    """安装所有必要的依赖库"""
    print("正在检查并安装依赖库...")
    try:
        # 安装多个依赖库
        dependencies = [
            "sentencepiece",
            "protobuf",
            "transformers",
            "torch"
        ]
        
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *dependencies])
        print("✅ 所有依赖库安装完成")
    except Exception as e:
        print(f"❌ 依赖库安装失败: {e}")
        sys.exit(1)

# 先安装依赖
install_dependencies()

# 现在导入transformers
from transformers import AutoProcessor, AutoModel

def download_model(model_name, save_dir="./models"):
    """
    下载并保存模型和处理器
    
    Args:
        model_name (str): 模型名称
        save_dir (str): 保存目录
    """
    # 创建保存目录
    model_save_path = os.path.join(save_dir, model_name.replace("/", "_"))
    os.makedirs(model_save_path, exist_ok=True)
    
    print(f"\n正在下载模型: {model_name}")
    print(f"保存路径: {model_save_path}")
    
    try:
        # 下载处理器（指定use_fast=False避免警告）
        processor = AutoProcessor.from_pretrained(model_name, use_fast=False)
        processor.save_pretrained(model_save_path)
        
        # 下载模型
        model = AutoModel.from_pretrained(model_name)
        model.save_pretrained(model_save_path)
        
        print(f"✅ 模型 {model_name} 下载完成！")
        
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return False
    
    return True

def main():
    # 只下载base版本的模型
    models = [
        # CLIP base模型
        "openai/clip-vit-base-patch32",
        
        # SigLIP base模型
        "google/siglip-base-patch16-256"
    ]
    
    print("开始下载base版本的CLIP和SigLIP模型...")
    print(f"总计 {len(models)} 个模型")
    
    success_count = 0
    for i, model in enumerate(models, 1):
        print(f"\n[{i}/{len(models)}]")
        if download_model(model):
            success_count += 1
    
    print(f"\n🎉 下载任务结束！")
    print(f"成功下载: {success_count}/{len(models)} 个模型")
    
    if success_count > 0:
        print("\n下载的模型保存在 ./models 目录下")

if __name__ == "__main__":
    main()