"""CIFAR-10 迁移学习。直接运行，未完成时再次运行可从最近一轮恢复。"""
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models, transforms

import train_baseline as base


OUT = base.HERE / "runs" / "resnet18_96px_seed42"
WEIGHTS = models.ResNet18_Weights.IMAGENET1K_V1
WEIGHT_FILE = Path(WEIGHTS.url).name
SIZE, EPOCHS = 96, 10
BODY_LR, HEAD_LR = 1e-4, 1e-3


def pretrained_state():
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    paths = [base.DATA / WEIGHT_FILE, cache / WEIGHT_FILE]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        path = paths[0]
        path.parent.mkdir(exist_ok=True)
        print("正在下载 ImageNet 权重", WEIGHTS.url, flush=True)
        try:
            torch.hub.download_url_to_file(WEIGHTS.url, str(path), hash_prefix="f37072fd")
        except (OSError, RuntimeError) as exc:
            raise SystemExit(f"未能下载或校验权重，请将 {WEIGHTS.url} 保存到 {path} 后重试。\n{exc}")
    if not hashlib.sha256(path.read_bytes()).hexdigest().startswith("f37072fd"):
        raise SystemExit(f"预训练权重校验失败，请检查 {path}")
    print("已校验预训练权重", path)
    return torch.load(path, map_location="cpu", weights_only=True)


def make_model(weights):
    model = models.resnet18(weights=None)
    if weights is not None:
        model.load_state_dict(weights, strict=True)
    # 保留预训练特征提取层，将 ImageNet 的 1000 类输出换成 CIFAR-10 的 10 类。
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model


def make_loaders():
    train, val = base.make_loaders(False, True)
    # 复用原来的 45000 / 5000 划分，在原分辨率增强，再放大并使用 ImageNet 归一化。
    for loader, augment in [(train, True), (val, False)]:
        ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if augment else []
        loader.dataset.dataset.transform = transforms.Compose(ops + [
            transforms.Resize((SIZE, SIZE), antialias=True), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    return train, val


def main():
    if not torch.cuda.is_available():
        raise SystemExit("请使用项目的 pytorch 环境，检查 CUDA 是否可用。")
    random.seed(base.SEED)
    np.random.seed(base.SEED)
    torch.manual_seed(base.SEED)
    cfg = dict(model="ResNet18", weights=WEIGHTS.url, image_size=SIZE, precision="FP32",
               gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
               epochs=EPOCHS, seed=base.SEED, batch_size=base.BATCH_SIZE, optimizer="Adam",
               body_lr=BODY_LR, head_lr=HEAD_LR, scheduler="CosineAnnealingLR", T_max=EPOCHS)
    last = OUT / "last.pth"
    state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    if state and state["config"] != cfg:
        raise SystemExit("配置已改变，请为新实验指定其他输出目录。")
    model = make_model(None if state else pretrained_state()).cuda()
    # 预训练层小步微调，随机初始化的分类头使用较大学习率。
    optimizer = torch.optim.Adam([
        {"params": [p for name, p in model.named_parameters() if not name.startswith("fc.")], "lr": BODY_LR},
        {"params": model.fc.parameters(), "lr": HEAD_LR}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    train, val = make_loaders()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    rows, best, best_epoch = [], -1, 0
    if state:
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        rows, best, best_epoch = state["history"], state["best_acc"], state["best_epoch"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        if best_epoch == len(rows):
            base.save_checkpoint(OUT / "best.pth", state)
        base.save_history(OUT, rows)
        del state
    print(f"ResNet18 | 已完成 {len(rows)}/{EPOCHS} 轮 | 输出 {OUT}", flush=True)
    writer = base.open_tb(OUT, rows)
    try:
        for epoch in range(len(rows)+1, EPOCHS+1):
            body, head = [g["lr"] for g in optimizer.param_groups]
            print(f"第 {epoch} 轮  主干学习率 {body:.7f}  分类头学习率 {head:.7f}", flush=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            loss, acc = base.run_epoch(model, train, "cuda", optimizer)
            torch.cuda.synchronize()
            train_s = time.perf_counter() - start
            vloss, vacc = base.run_epoch(model, val, "cuda")
            torch.cuda.synchronize()
            row = dict(epoch=epoch, train_loss=loss, train_acc=acc, val_loss=vloss, val_acc=vacc,
                       lr=body, head_lr=head, train_s=train_s, epoch_s=time.perf_counter()-start,
                       peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
            rows.append(row)
            scheduler.step()
            if vacc > best:
                best, best_epoch = vacc, epoch
            snapshot = dict(config=cfg, epoch=epoch, history=rows, best_acc=best, best_epoch=best_epoch,
                            model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                            scheduler_state_dict=scheduler.state_dict(), rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state())
            base.save_checkpoint(last, snapshot)
            if best_epoch == epoch:
                base.save_checkpoint(OUT / "best.pth", snapshot)
            base.save_history(OUT, rows)
            if writer:
                base.write_tb(writer, row)
                writer.add_scalar("head_lr", head, epoch)
            print(f"训练 {acc:.2f}%  验证 {vacc:.2f}%  验证损失 {vloss:.4f}  "
                  f"{row['epoch_s']:.1f}s  {row['peak_allocated_MiB']:.0f} MiB", flush=True)
    finally:
        if writer:
            writer.close()
    base.draw(OUT, rows)
    print(f"最佳验证准确率 {best:.2f}%（第 {best_epoch} 轮），含验证共 {sum(r['epoch_s'] for r in rows):.1f} 秒")


if __name__ == "__main__":
    main()
