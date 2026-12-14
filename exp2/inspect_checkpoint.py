from pathlib import Path
import torch

checkpoint_path = Path(__file__).resolve().parent / "simple_cnn_tune_checkpoint.pth"

checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, )

print(checkpoint.keys())
print("训练轮数：", checkpoint["epoch"])
print("测试准确率：", checkpoint["test_accuracy"])