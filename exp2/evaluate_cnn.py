"""评估由验证集选定的 SimpleCNN。直接运行即可，不更新权重。"""
import csv
import hashlib
import json
from datetime import datetime

import matplotlib
import numpy as np
import torch
from matplotlib.figure import Figure
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train_baseline import DATA, HERE, SimpleCNN


RUN = HERE / "runs" / "cosine40_from_20261214_013658_609936"
WEIGHTS = RUN / "best.pth"
SHA256 = "1813052b94bab1cfad3f092ac95fe97d11d776bbe98355b28248acd16c1dc72b"
NAMES = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
matplotlib.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]


def load_model(device):
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
        raise ValueError("最佳模型文件已变化，请先核实所选权重。")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = SimpleCNN()
    model.load_state_dict(state["model_state_dict"], strict=True)
    # 关闭 Dropout，批归一化使用训练时保存的统计量。
    model.eval()
    return model.to(device), state["epoch"], state["best_acc"]


@torch.inference_mode()
def predict(model, dataset, device):
    # 保持原始顺序，让预测结果与图片索引一一对应。
    predictions, scores, labels = [], [], []
    loss_sum = 0.0
    for images, targets in DataLoader(dataset, batch_size=128, shuffle=False):
        outputs = model(images.to(device))
        loss_sum += torch.nn.functional.cross_entropy(
            outputs, targets.to(device), reduction="sum").item()
        score, pred = outputs.softmax(dim=1).max(dim=1)
        predictions.append(pred.cpu().numpy())
        scores.append(score.cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(labels), np.concatenate(predictions), np.concatenate(scores), loss_sum / len(dataset)


def table(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def report(out, images, y, pred, scores):
    # 行为真实类别，列为预测类别。对角线之和就是正确总数。
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y, pred), 1)
    total = cm.sum(axis=1)
    correct = cm.diagonal()
    acc = 100 * correct / total
    overall = 100 * np.mean(y == pred)
    assert cm.sum() == len(y) and cm.trace() == (y == pred).sum()
    table(out / "confusion.csv", ["真实类别 / 预测类别", *NAMES],
          ([name, *row] for name, row in zip(NAMES, cm)))
    table(out / "per_class.csv", ["真实类别", "图片数", "正确数", "类别召回率(%)"],
          zip(NAMES, total, correct, acc))
    table(out / "predictions.csv", ["原始索引", "真实类别", "预测类别", "预测概率(%)", "正确"],
          ((i, NAMES[a], NAMES[b], round(float(s)*100, 4), int(a == b))
           for i, (a, b, s) in enumerate(zip(y, pred, scores))))

    fig = Figure(figsize=(8.2, 7.2), layout="constrained")
    ax = fig.subplots()
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=total.max())
    ax.set(xticks=range(10), yticks=range(10), xticklabels=NAMES, yticklabels=NAMES,
           xlabel="预测类别", ylabel="真实类别")
    ax.set_title("CIFAR-10  混淆矩阵（单位：张）", pad=14, fontsize=15)
    for (i, j), n in np.ndenumerate(cm):
        ax.text(j, i, str(n), ha="center", va="center",
                color="white" if n > 0.58 * total.max() else "#132840")
    fig.savefig(out / "confusion.png", dpi=180)

    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    order = np.argsort(acc)
    bars = ax.barh([NAMES[i] for i in order], acc[order], height=.66,
                   color=["#196b85" if a >= overall else "#bb552a" for a in acc[order]])
    ax.bar_label(bars, fmt="%.1f%%", padding=5)
    ax.set(xlim=(0, 110), xticks=range(0, 101, 20), xlabel="类别召回率（%）")
    ax.set_title(f"各类别识别准确率     全部图片平均 {overall:.2f}%", pad=12, fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "per_class.png", dpi=180)

    # 在正确与错误样本中分别随机抽取，固定种子方便复查。
    rng = np.random.default_rng(42)
    fig = Figure(figsize=(11, 5.6), layout="constrained")
    axes = fig.subplots(2, 5)
    for row, mask in enumerate([y == pred, y != pred]):
        pool = np.flatnonzero(mask)
        ids = rng.choice(pool, size=min(5, len(pool)), replace=False)
        for ax in axes[row]:
            ax.axis("off")
        for ax, i in zip(axes[row], ids):
            ax.imshow(images[i], interpolation="nearest")
            ax.set_title(f"#{i}  真实：{NAMES[y[i]]}\n预测：{NAMES[pred[i]]}  {scores[i]:.1%}",
                         fontsize=11, color=["#116279", "#ad4120"][row])
    fig.suptitle("随机预测样本    上排为正确案例，下排为错误案例", fontsize=15)
    fig.savefig(out / "examples.png", dpi=180)
    return cm


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, epoch, val = load_model(device)
    print(f"第 {epoch} 轮模型，验证准确率 {val:.2f}%，设备 {device}", flush=True)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
        (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
    test = datasets.CIFAR10(DATA, train=False, transform=transform, download=False)
    if len(test) != 10000 or not np.all(np.bincount(test.targets) == 1000):
        raise ValueError("测试集数量或类别分布异常。")
    y, pred, scores, loss = predict(model, test, device)
    out = RUN / datetime.now().strftime("test_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    cm = report(out, test.data, y, pred, scores)
    accuracy = 100 * int(cm.trace()) / len(y)
    result = dict(checkpoint=WEIGHTS.name, sha256=SHA256, epoch=epoch,
                  validation_accuracy_pct=val, test_accuracy_pct=accuracy,
                  test_loss=loss, correct=int(cm.trace()), total=len(y))
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"测试准确率 {accuracy:.2f}%（{cm.trace()}/{len(y)}），测试损失 {loss:.4f}")
    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    for i in np.argsort(cm.diagonal())[:3]:
        j = errors[i].argmax()
        print(f"{NAMES[i]} 正确率 {cm[i,i]/cm[i].sum():.2%}，其中 {cm[i,j]} 张误判为{NAMES[j]}")
    print("结果目录", out)


if __name__ == "__main__":
    main()
