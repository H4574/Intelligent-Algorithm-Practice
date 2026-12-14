import os
import time
import hashlib
import urllib.request
import sys
sys.stdout.reconfigure(line_buffering=True)  # 让 print 立即显示，不被缓冲

import torch
import torchvision

# ============ 第 1 步：可靠下载 CIFAR-10（断点续传 + 大小/MD5 双重校验） ============
URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
DATA_DIR = "./data"
SAVE_PATH = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
EXPECTED_SIZE = 170498071                          # 正确大小：约 163MB
EXPECTED_MD5 = "c58f30108f718f92721af3b95e74349a"  # 正确 MD5

os.makedirs(DATA_DIR, exist_ok=True)

def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def try_download():
    # 断点续传：已经有半截文件就从断点接着下
    start = os.path.getsize(SAVE_PATH) if os.path.exists(SAVE_PATH) else 0
    req = urllib.request.Request(URL)
    if start > 0:
        req.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(req, timeout=30) as resp:
        mode = "ab" if (start > 0 and resp.status == 206) else "wb"
        total = start
        milestone = 0  # 每 10MB 报一次进度
        with open(SAVE_PATH, mode) as f:
            while True:
                chunk = resp.read(1024 * 1024)  # 每次读 1MB
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
                if total // (10 * 1024 * 1024) > milestone:
                    milestone = total // (10 * 1024 * 1024)
                    print(f"  已下载 {total / 1024 / 1024:.0f} MB ...")

# 已经下好了就直接跳过，不重复下
already_ok = (os.path.exists(SAVE_PATH) and os.path.getsize(SAVE_PATH) == EXPECTED_SIZE
              and md5_of(SAVE_PATH) == EXPECTED_MD5)

if already_ok:
    print("数据已存在且完整，跳过下载。")
else:
    print("开始下载 CIFAR-10（约 163MB），断网会自动重试，可放心放着跑...")
    for attempt in range(1, 11):
        try:
            try_download()
        except Exception as e:
            print(f"第 {attempt} 次下载中断：{e}，3 秒后重试（断点续传）...")
            time.sleep(3)
            continue
        size = os.path.getsize(SAVE_PATH)
        if size == EXPECTED_SIZE and md5_of(SAVE_PATH) == EXPECTED_MD5:
            print(f"下载完成，校验通过！{size} 字节")
            break
        print(f"第 {attempt} 次文件损坏（大小 {size}），删除后重下...")
        os.remove(SAVE_PATH)
        time.sleep(2)

# 最终检查：没下好就别往下走
if not (os.path.exists(SAVE_PATH) and os.path.getsize(SAVE_PATH) == EXPECTED_SIZE
        and md5_of(SAVE_PATH) == EXPECTED_MD5):
    print("数据没下载成功，检查网络后重新运行本脚本（会断点续传）。")
    exit(1)

# ============ 第 2 步：用 torchvision 加载数据 ============
print("正在加载数据到内存...")
transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])
trainset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=transform)
testset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=transform)

print(f"训练集：{len(trainset)} 张，测试集：{len(testset)} 张")
print(f"类别：{trainset.classes}")
img, label = trainset[0]
print(f"示例：第 1 张图 shape={img.shape}，标签={label}（{trainset.classes[label]}）")