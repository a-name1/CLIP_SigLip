import torch
import time

def find_max_throughput(model, device, start_bs=32):
    """
    逐步增大 Batch Size 直至 OOM，记录吞吐量变化
    """
    model.to(device).eval()
    current_bs = start_bs
    
    print(f"{'Batch Size':<12} | {'FPS (Images/s)':<15} | {'状态':<10}")
    
    while True:
        try:
            # 模拟输入数据
            dummy_img = torch.randn(current_bs, 3, 224, 224).to(device)
            dummy_txt = torch.randint(0, 100, (current_bs, 77)).to(device)
            
            torch.cuda.synchronize()
            start_time = time.time()
            
            with torch.no_grad():
                _ = model(dummy_img, dummy_txt)
            
            torch.cuda.synchronize()
            fps = current_bs / (time.time() - start_time)
            
            print(f"{current_bs:<12} | {fps:<15.2f} | 正常")
            current_bs *= 2  # 指数级尝试，快速寻找瓶颈
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"{current_bs:<12} | {'-':<15} | OOM (显存溢出)")
                break
            raise e