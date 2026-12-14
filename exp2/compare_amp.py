"""SimpleCNN 混合精度短程对照。默认两组各跑 4 轮，--smoke 仅检查小样本。"""
import argparse
import gc
import json
import random
import time
from datetime import datetime
from statistics import mean

import numpy as np
import torch
from torch.nn.functional import cross_entropy

import train_baseline as base


SOURCE = base.HERE / "runs" / "baseline_20261214_013658_609936" / "last.pth"
MODES = ("FP32", "AMP")


def train(model, optimizer, scaler, loader, warmup=False):
    model.train()
    total = correct = 0
    loss_sum = 0.0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for batch, (x, y) in enumerate(loader):
        x, y = x.cuda(), y.cuda()
        optimizer.zero_grad(set_to_none=True)
        # AMP 只让适合的运算使用较低精度。FP32 对照组禁用自动转换和缩放。
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = model(x)
            loss = cross_entropy(logits, y)
        # 反向传播前放大损失，避免很小的梯度在半精度下变成零。
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += len(y)
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        if warmup and batch == 4:
            break
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return dict(train_s=elapsed, images_per_s=total / elapsed,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                train_loss=loss_sum / total, train_acc=100 * correct / total)


def one_round(mode, epoch, folder, train_loader, val_loader, warmup=False):
    # 每次仅在显卡上保留一个模型，避免另一个模型影响显存统计。
    gc.collect()
    torch.cuda.empty_cache()
    path = folder / (mode + ".pth")
    state = torch.load(SOURCE if epoch == 21 else path, map_location="cpu", weights_only=True)
    if state["epoch"] != epoch - 1 or (epoch == 21 and state["config"]["smoke"]):
        raise ValueError("请核对第 20 轮基准模型及续训记录。")
    model = base.SimpleCNN().cuda()
    model.load_state_dict(state["model_state_dict"])
    optimizer = torch.optim.Adam(model.parameters(), lr=base.LR)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scaler = torch.amp.GradScaler("cuda", enabled=mode == "AMP")
    if "scaler" in state:
        scaler.load_state_dict(state["scaler"])
    # 两组每轮从相同的随机状态开始，共用数据划分、打乱顺序与增强规则。
    random.seed(base.SEED + epoch)
    np.random.seed(base.SEED + epoch)
    torch.set_rng_state(state["rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    metrics = train(model, optimizer, scaler, train_loader, warmup)
    if warmup:
        return  # 热身后的模型直接丢弃，不计时、不保存。
    # 两组统一在 FP32 下验证。验证和写盘均不计入训练耗时。
    val_loss, val_acc = base.run_epoch(model, val_loader, "cuda")
    row = dict(epoch=epoch, mode=mode, lr=optimizer.param_groups[0]["lr"],
               **metrics, val_loss=val_loss, val_acc=val_acc)
    small = len(train_loader.dataset) < 45000
    cfg = dict(state["config"], precision=mode, smoke=small, epochs=22 if small else 24)
    base.save_checkpoint(path, dict(epoch=epoch, mode=mode, config=cfg,
                                    model_state_dict=model.state_dict(),
                                    optimizer_state_dict=optimizer.state_dict(),
                                    scaler=scaler.state_dict(), rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state()))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    if not torch.cuda.is_available():
        raise SystemExit("本次对照需要 CUDA，请确认使用 pytorch 环境。")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    end = 22 if smoke else 24
    prefix = "smoke_amp_" if smoke else "amp_"
    folder = SOURCE.parent.parent / (prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir()
    print("小样本检查" if smoke else "正式精度对照", folder, flush=True)
    train_loader, val_loader = base.make_loaders(smoke, True)
    config = dict(source=SOURCE.parent.name, gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), cuda=torch.version.cuda, smoke=smoke,
                  batch_size=base.BATCH_SIZE, train_size=len(train_loader.dataset),
                  validation_size=len(val_loader.dataset), epochs=[21, end],
                  validation_precision="FP32", tf32=False)
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("两组分别热身，再重新加载第 20 轮权重。", flush=True)
    for mode in MODES:
        one_round(mode, 21, folder, train_loader, val_loader, warmup=True)
    rows = []
    # 交替先后顺序，减小温度、负载随时间变化带来的偏差。
    for epoch in range(21, end + 1):
        for mode in (MODES if epoch % 2 else MODES[::-1]):
            r = one_round(mode, epoch, folder, train_loader, val_loader)
            rows.append(r)
            base.save_history(folder, rows)
            print(f"{mode:4} 第 {epoch} 轮  {r['train_s']:.2f}s  {r['images_per_s']:.0f} 张/秒  "
                  f"峰值 {r['peak_MiB']:.1f} MiB  验证 {r['val_acc']:.2f}%", flush=True)
    summary = {}
    for mode in MODES:
        data = [r for r in rows if r["mode"] == mode]
        summary[mode] = dict(mean_s=mean(r["train_s"] for r in data),
                             peak_MiB=max(r["peak_MiB"] for r in data),
                             final_val_acc=data[-1]["val_acc"])
    a, b = (summary[m] for m in MODES)
    summary["speedup"] = a["mean_s"] / b["mean_s"]
    summary["memory_saved_pct"] = 100 * (1 - b["peak_MiB"] / a["peak_MiB"])
    summary["accuracy_delta_pp"] = b["final_val_acc"] - a["final_val_acc"]
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"AMP 加速比 {summary['speedup']:.3f}×，峰值显存节省 {summary['memory_saved_pct']:.2f}%，"
          f"末轮验证准确率变化 {summary['accuracy_delta_pp']:+.2f} 个百分点")
    print("结果目录", folder)


if __name__ == "__main__":
    main()
