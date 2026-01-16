import os
import subprocess
import sys

def extract_file(file_path, extract_dir=None):
    """
    解压单个文件，支持自动格式检测和重试
    
    Args:
        file_path (str): 压缩文件路径
        extract_dir (str): 解压目录，默认为压缩文件所在目录
    
    Returns:
        bool: 解压是否成功
    """
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return False
    
    # 获取文件名和目录
    file_dir = os.path.dirname(file_path)
    file_name = os.path.basename(file_path)
    
    # 默认解压到同名目录（去掉扩展名）
    if extract_dir is None:
        # 智能处理各种扩展名
        if file_name.endswith('.tar.gz') or file_name.endswith('.tgz'):
            extract_dir_name = os.path.splitext(os.path.splitext(file_name)[0])[0]
        elif file_name.endswith(('.tar', '.zip')):
            extract_dir_name = os.path.splitext(file_name)[0]
        else:
            # 如果无法识别扩展名，直接使用文件名
            extract_dir_name = file_name
        
        extract_dir = os.path.join(file_dir, extract_dir_name)
    
    # 检查是否已经解压过
    if os.path.exists(extract_dir) and len(os.listdir(extract_dir)) > 0:
        print(f"⚠️  {os.path.relpath(extract_dir)} 已存在且不为空，跳过解压")
        return True
    
    # 创建解压目录
    os.makedirs(extract_dir, exist_ok=True)
    
    print(f"\n正在解压: {os.path.relpath(file_path)}")
    print(f"目标目录: {os.path.relpath(extract_dir)}")
    
    # 尝试不同的解压命令
    commands = []
    
    # 根据扩展名生成候选命令
    if file_name.endswith('.tar.gz') or file_name.endswith('.tgz'):
        # 先尝试 gzip 格式
        commands.append(['tar', 'xzf', file_path, '-C', extract_dir])
        # 如果失败，尝试普通 tar 格式（有些 .tar.gz 文件实际是 .tar）
        commands.append(['tar', 'xf', file_path, '-C', extract_dir])
    elif file_name.endswith('.tar'):
        commands.append(['tar', 'xf', file_path, '-C', extract_dir])
        # 也尝试 gzip 格式，以防扩展名错误
        commands.append(['tar', 'xzf', file_path, '-C', extract_dir])
    elif file_name.endswith('.zip'):
        commands.append(['unzip', '-q', file_path, '-d', extract_dir])
    
    # 如果没有识别的扩展名，尝试所有可能的命令
    if not commands:
        commands = [
            ['tar', 'xzf', file_path, '-C', extract_dir],
            ['tar', 'xf', file_path, '-C', extract_dir],
            ['unzip', '-q', file_path, '-d', extract_dir]
        ]
    
    # 尝试执行命令
    for i, cmd in enumerate(commands):
        try:
            if i > 0:
                print(f"🔄 尝试第 {i+1} 种解压方式: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True
            )
            
            print(f"✅ 解压成功 (使用命令: {' '.join(cmd)})")
            
            # 验证解压结果
            if len(os.listdir(extract_dir)) == 0:
                print(f"⚠️  警告: 解压目录为空，可能解压不完整")
                # 不清空目录，让用户检查
            
            return True
            
        except subprocess.CalledProcessError as e:
            error_msg = e.stderr.strip()
            if i < len(commands) - 1:
                print(f"⚠️  解压失败: {error_msg[:100]}...")
                print(f"   将尝试其他解压方式")
            else:
                print(f"❌ 所有解压方式都失败了:")
                print(f"   最后错误: {error_msg}")
                # 清理解压失败的目录
                if os.path.exists(extract_dir):
                    subprocess.run(['rm', '-rf', extract_dir], capture_output=True)
                return False
        except Exception as e:
            print(f"❌ 未知错误: {e}")
            if os.path.exists(extract_dir):
                subprocess.run(['rm', '-rf', extract_dir], capture_output=True)
            return False
    
    return False

def find_compressed_files(root_dir):
    """
    递归查找所有压缩文件
    
    Args:
        root_dir (str): 根目录
    
    Returns:
        list: 所有压缩文件的路径列表
    """
    compressed_files = []
    
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            # 检查文件扩展名
            if file.endswith(('.tar', '.tar.gz', '.tgz', '.zip')):
                # 跳过README等说明文件
                if 'README' in file or 'readme' in file or 'LICENSE' in file:
                    continue
                
                file_path = os.path.join(root, file)
                compressed_files.append(file_path)
    
    return compressed_files

def batch_extract(dataset_dir="./datasets"):
    """
    批量解压数据集目录下的所有压缩文件（包括子目录）
    
    Args:
        dataset_dir (str): 数据集目录
    """
    if not os.path.exists(dataset_dir):
        print(f"❌ 目录不存在: {dataset_dir}")
        return
    
    print(f"开始批量解压数据集...")
    print(f"目标目录: {dataset_dir}\n")
    
    # 递归查找所有压缩文件
    compressed_files = find_compressed_files(dataset_dir)
    
    if not compressed_files:
        print("✅ 没有找到需要解压的文件")
        return
    
    # 显示找到的文件
    print(f"找到 {len(compressed_files)} 个压缩文件:")
    for i, file in enumerate(compressed_files, 1):
        relative_path = os.path.relpath(file, dataset_dir)
        file_size = os.path.getsize(file) / (1024 * 1024)  # MB
        print(f"  {i:2d}. {relative_path} ({file_size:.1f}MB)")
    
    # 开始解压
    print(f"\n{'='*50}")
    success_count = 0
    
    # 先处理顶层文件，再处理子目录文件（按路径长度排序）
    compressed_files.sort(key=lambda x: len(x.split(os.sep)))
    
    for i, file_path in enumerate(compressed_files, 1):
        print(f"\n[{i}/{len(compressed_files)}]")
        if extract_file(file_path):
            success_count += 1
    
    # 显示结果
    print(f"\n{'='*50}")
    print(f"解压完成！")
    print(f"成功: {success_count}/{len(compressed_files)}")
    
    if success_count < len(compressed_files):
        print("\n❌ 部分文件解压失败。建议：")
        print("   1. 检查文件是否下载完整")
        print("   2. 尝试手动解压：tar xf 文件名.tar.gz")
        print("   3. 或：tar xzf 文件名.tar.gz")
    else:
        print("🎉 所有文件都已成功解压！")

def main():
    """主函数"""
    # 可以在这里指定数据集目录
    dataset_dir = "./datasets"
    
    # 检查是否安装了必要的工具
    required_tools = ['tar', 'unzip']
    missing_tools = []
    
    for tool in required_tools:
        result = subprocess.run(['which', tool], capture_output=True, text=True)
        if not result.returncode == 0:
            missing_tools.append(tool)
    
    if missing_tools:
        print(f"❌ 缺少必要的解压工具: {', '.join(missing_tools)}")
        print("请先安装: sudo apt-get install tar unzip")
        sys.exit(1)
    
    # 开始批量解压
    batch_extract(dataset_dir)

if __name__ == "__main__":
    main()