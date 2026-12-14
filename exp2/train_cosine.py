"""从同一份第 20 轮模型继续，比较固定学习率与余弦退火。中断后再次运行即可。"""
import csv
import json
import random
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

import train_baseline as base


RUNS = Path(__file__).resolve().parent / "runs"
SOURCE = RUNS / "baseline_20261214_013658_609936"
CONTROL = RUNS / "epoch40_from_20261214_013658_609936"
OUTPUT = RUNS / "cosine40_from_20261214_013658_609936"
START, END = 20, 40
MIN_LR = 0.00001
# 第 21 轮用原学习率，第 40 轮用最低学习率，两者之间有 19 次调整。
STEPS = END - START - 1


def compare(rows, control):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 4), layout="constrained")
    axes = fig.subplots(1, 3)
    for name, data in [("Fixed", control), ("Cosine", rows)]:
        tail = data[START:]
        best = max(tail, key=lambda r: r["val_acc"])
        print(f"{name}  最佳 {best['val_acc']:.2f}%（第 {int(best['epoch'])} 轮）"
              f"  末轮 {tail[-1]['val_acc']:.2f}%  末五轮均值 {mean(r['val_acc'] for r in tail[-5:]):.2f}%")
        for ax, key, title in zip(axes, ["lr", "val_acc", "val_loss"],
                                  ["Learning rate", "Validation accuracy (%)", "Validation loss"]):
            ax.plot([r["epoch"] for r in tail], [r[key] for r in tail], ".-", label=name)
            ax.set(xlabel="Epoch", ylabel=title, xticks=[21, 25, 30, 35, 40])
            ax.grid(alpha=.2)
            ax.legend()
    fig.savefig(OUTPUT / "comparison.png", dpi=160)


def main():
    random.seed(base.SEED)
    np.random.seed(base.SEED)
    torch.manual_seed(base.SEED)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    with (CONTROL / "history.csv").open(encoding="utf-8-sig") as f:
        control = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    config = json.loads((CONTROL / "config.json").read_text(encoding="utf-8"))
    if (len(control) != END or config["epochs"] != END or config["smoke"]
            or config["seed"] != base.SEED or config["batch_size"] != base.BATCH_SIZE
            or any(r["lr"] != base.LR for r in control)):
        raise ValueError("请检查固定学习率对照组的配置和记录。")
    if config["gpu"] != (torch.cuda.get_device_name() if cuda else "CPU"):
        raise RuntimeError("请切换至原 pytorch 环境，使用与对照组相同的设备。")
    resume = (OUTPUT / "last.pth").exists()
    state = torch.load((OUTPUT if resume else SOURCE) / "last.pth",
                       map_location="cpu", weights_only=True)
    expected = dict(config, epochs=START)
    config.update(scheduler="CosineAnnealingLR", eta_min=MIN_LR, T_max=STEPS,
                  source=SOURCE.name, control=CONTROL.name, start_epoch=START + 1)
    rows = state["history"]
    if (state["config"] != (config if resume else expected)
            or state["epoch"] != len(rows) or rows[:START] != control[:START]
            or (not resume and (len(rows) != START or state["best_epoch"] != START))):
        raise ValueError("断点与实验配置或前 20 轮记录不一致。")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("输出目录", OUTPUT, flush=True)
    train, val = base.make_loaders(False, cuda)
    model = base.SimpleCNN().to(device)
    model.load_state_dict(state["model_state_dict"])
    optimizer = torch.optim.Adam(model.parameters(), lr=base.LR)
    scheduler = CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=MIN_LR)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    if resume:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    best_acc, best_epoch = state["best_acc"], state["best_epoch"]
    torch.set_rng_state(state["rng"])
    if cuda:
        torch.cuda.set_rng_state(state["cuda_rng"])
    if best_epoch == len(rows):
        base.save_checkpoint(OUTPUT / "best.pth", state)
    base.save_history(OUTPUT, rows)
    writer = base.open_tb(OUTPUT, rows)
    try:
        for epoch in range(len(rows) + 1, END + 1):
            lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch}/{END}  学习率 {lr:.8f}", flush=True)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            start = time.perf_counter()
            train_loss, train_acc = base.run_epoch(model, train, device, optimizer)
            if cuda:
                torch.cuda.synchronize()
            train_s = time.perf_counter() - start
            val_loss, val_acc = base.run_epoch(model, val, device)
            if cuda:
                torch.cuda.synchronize()
            row = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                       val_loss=val_loss, val_acc=val_acc, lr=lr, train_s=train_s,
                       epoch_s=time.perf_counter() - start,
                       peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else 0)
            rows.append(row)
            improved = val_acc > best_acc
            if improved:
                best_acc, best_epoch = val_acc, epoch
            # 先记录本轮实际用的学习率，再设置下一轮的学习率并保存断点。
            if epoch < END:
                scheduler.step()
            state = dict(epoch=epoch, config=config, model_state_dict=model.state_dict(),
                         optimizer_state_dict=optimizer.state_dict(), history=rows,
                         scheduler_state_dict=scheduler.state_dict(),
                         best_epoch=best_epoch, best_acc=best_acc, rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state() if cuda else None)
            base.save_checkpoint(OUTPUT / "last.pth", state)
            if improved:
                base.save_checkpoint(OUTPUT / "best.pth", state)
            base.save_history(OUTPUT, rows)
            if writer:
                base.write_tb(writer, row)
            print(f"训练 {train_loss:.4f} / {train_acc:.2f}%  验证 {val_loss:.4f} / {val_acc:.2f}%"
                  f"  {row['epoch_s']:.1f}s", "★ 最佳" if improved else "", flush=True)
    finally:
        if writer:
            writer.close()
    base.draw(OUTPUT, rows)
    compare(rows, control)


if __name__ == "__main__":
    main()
