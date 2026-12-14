"""直接运行，从基准实验第 20 轮续训到第 40 轮。中断后再运行即可。"""
import sys
from pathlib import Path

import torch
import train_baseline as baseline


RUNS = Path(__file__).resolve().parent / "runs"
SOURCE = RUNS / "baseline_20261214_013658_609936"
OUTPUT = RUNS / "epoch40_from_20261214_013658_609936"
TARGET = 40


def main():
    # 只在副本上修改总轮数，保留 Adam 状态、随机数状态和前 20 轮记录。
    checkpoint = OUTPUT / "last.pth"
    if not checkpoint.exists():
        state = torch.load(SOURCE / "last.pth", map_location="cpu", weights_only=True)
        if (state["config"]["smoke"] or state["epoch"] != 20
                or len(state["history"]) != 20 or state["best_epoch"] != 20):
            raise SystemExit("源模型与预期的第 20 轮基准实验不符，请核对来源。")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        state["config"]["epochs"] = TARGET
        baseline.save_checkpoint(OUTPUT / "best.pth", state)
        baseline.save_checkpoint(checkpoint, state)
        (OUTPUT / "source.txt").write_text(SOURCE.name, encoding="utf-8")
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)

    epoch = state["epoch"]
    if epoch < TARGET:
        print(f"已恢复第 {epoch} 轮，将从第 {epoch + 1} 轮继续，目标共 {TARGET} 轮。", flush=True)
    else:
        print("已完成 40 轮，仅重新整理结果。")
    baseline.EPOCHS = TARGET
    sys.argv = [sys.argv[0], "--resume", str(OUTPUT)]
    baseline.main()


if __name__ == "__main__":
    main()
