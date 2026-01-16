import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torchvision
from huggingface_hub import snapshot_download
import subprocess

def download_testing_datasets(root_dir="./datasets"):
    os.makedirs(root_dir, exist_ok=True)

    # 1. CIFAR-10 (零样本分类任务) - 约 170MB
    print("正在获取 CIFAR-10...")
    torchvision.datasets.CIFAR10(root=root_dir, train=False, download=True)

    # 2. ImageNet-V2 (鲁棒性：分布偏移) - 约 1.2GB
    print("正在获取 ImageNet-V2...")
    snapshot_download(repo_id="vaishaal/ImageNetV2", repo_type="dataset", 
                      local_dir=os.path.join(root_dir, "imagenet_v2"))

    # 3. ImageNet-R (鲁棒性：数据噪声) - 约 2.2GB
    print("正在获取 ImageNet-R...")
    subprocess.run(["wget", "https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar", "-P", root_dir])

    # 4. MSCOCO 2017 Val images (图文检索) - 约 1GB
    print("正在获取 MSCOCO 2017 Val...")
    coco_val_url = "http://images.cocodataset.org/zips/val2017.zip"
    subprocess.run(["wget", "-c", coco_val_url, "-P", root_dir])
    print("数据集下载完成。")
if __name__ == "__main__":
    download_testing_datasets()