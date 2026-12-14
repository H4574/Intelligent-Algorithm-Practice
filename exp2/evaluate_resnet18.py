"""评估固定的第 10 轮 ResNet18，并与 SimpleCNN 已有预测逐张对齐。"""
import csv
import hashlib
import json
from datetime import datetime

import numpy as np
import torch
from matplotlib.figure import Figure
from torchvision import datasets, transforms

import evaluate_cnn as cnn
import train_resnet18 as res

WEIGHTS = res.OUT / "best.pth"
EXPECTED = "68662d3ec19062c3826b7cebbba55b5b3a33a250f7407b5de0c5b29b2c15d0ee"
REFERENCE = cnn.RUN / "test_20261214_024509_636900" / "predictions.csv"


def load_model(device):
    with WEIGHTS.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != EXPECTED:
            raise ValueError("权重文件已变化，请先核实本次验证集选择的模型。")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = res.make_model(None)
    model.load_state_dict(state["model_state_dict"], strict=True)
    if state["epoch"] != state["best_epoch"] or state["config"]["image_size"] != 96:
        raise ValueError("请核对最佳轮次与输入尺寸。")
    return model.to(device).eval(), state["epoch"], state["best_acc"]


def test_transform():
    # 与 ResNet18 的验证流程一致，保留原始图片用于案例展示。
    return transforms.Compose([
        transforms.Resize((96, 96), antialias=True), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def read_reference():
    with REFERENCE.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    if len(rows) != 10000 or any(int(row[0]) != i for i, row in enumerate(rows)):
        raise ValueError("SimpleCNN 原始索引不完整。")
    y, p = [np.array([cnn.NAMES.index(r[j]) for r in rows]) for j in (1, 2)]
    if (p == y).sum() != 8260:
        raise ValueError("SimpleCNN 测试结果与原记录不一致。")
    return y, p


def compare(out, y, old, new):
    def metrics(p):
        return dict(correct=int((p == y).sum()), accuracy_pct=100 * int((p == y).sum()) / len(y),
                    cat_to_dog=int(((y == 3) & (p == 5)).sum()),
                    dog_to_cat=int(((y == 5) & (p == 3)).sum()))

    a, b = metrics(old), metrics(new)
    fixed = int(((old != y) & (new == y)).sum())
    lost = int(((old == y) & (new != y)).sum())
    assert fixed - lost == b["correct"] - a["correct"]
    rates = np.array([[100 * (p[y == i] == i).mean() for i in range(10)] for p in (old, new)])
    cnn.table(out / "comparison.csv", ["类别", "SimpleCNN召回率(%)", "ResNet18召回率(%)", "变化(百分点)"],
              zip(cnn.NAMES, rates[0], rates[1], (rates[1] - rates[0]).round(3)))
    fig = Figure(figsize=(10, 5), layout="constrained")
    ax = fig.subplots()
    x = np.arange(10)
    for i, (name, color) in enumerate([("SimpleCNN", "#536a80"), ("ResNet18", "#00796b")]):
        bars = ax.bar(x + (i - .5) * .4, rates[i], .39, label=name, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set(xticks=x, xticklabels=cnn.NAMES, ylim=(0, 114), yticks=range(0, 101, 20),
           ylabel="类别召回率（%）", title="CIFAR-10 测试集   每类 1,000 张")
    ax.legend(loc="upper center", ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "comparison.png", dpi=180)
    for name, m in [("SimpleCNN", a), ("ResNet18", b)]:
        print(f"{name}  测试准确率 {m['accuracy_pct']:.2f}%  猫判为狗 {m['cat_to_dog']} 张，狗判为猫 {m['dog_to_cat']} 张")
    print(f"原来错、现在对 {fixed} 张，原来对、现在错 {lost} 张，净变化 {fixed-lost:+d} 张")
    return dict(SimpleCNN=a, ResNet18=b, wrong_to_right=fixed, right_to_wrong=lost)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, epoch, val = load_model(device)
    print(f"ResNet18 第 {epoch} 轮，验证准确率 {val:.2f}%，设备 {device}", flush=True)
    reference_y, old = read_reference()
    test = datasets.CIFAR10(cnn.DATA, train=False, transform=test_transform(), download=False)
    if not np.array_equal(reference_y, test.targets):
        raise ValueError("测试集标签或顺序不同，无法逐张比较。")
    y, pred, scores, loss = cnn.predict(model, test, device)
    assert np.array_equal(reference_y, y)
    out = res.OUT / datetime.now().strftime("test_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    cnn.report(out, test.data, y, pred, scores)
    result = compare(out, y, old, pred)
    result.update(epoch=epoch, validation_accuracy_pct=val, test_loss=loss, total=len(y),
                  test_accuracy_pct=result["ResNet18"]["accuracy_pct"], sha256=EXPECTED)
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("结果目录", out)


if __name__ == "__main__":
    main()
