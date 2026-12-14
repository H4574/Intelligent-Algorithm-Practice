# 智能算法设计与实践

| 实验 | 研究内容 | 已有结果 |
| --- | --- | --- |
| [实验二](exp2) | CIFAR-10 图像分类，比较 SimpleCNN 和 ResNet18 | [独立测试集](exp2/runs/resnet18_96px_seed42/test_20261214_190021_206005/summary.json) 共 10,000 张，准确率分别为 82.60% 和 94.60% |

## 从项目根目录运行

建议使用 Python 3.12 的独立环境。使用 GPU 时请先安装与本机 CUDA 环境匹配的 PyTorch 和 torchvision。TensorBoard 为可选依赖。

~~~powershell
python -m pip install -r requirements.txt
python exp2/download_data.py
python exp2/train_baseline.py --smoke
~~~


实验二首次运行会下载 CIFAR-10。去掉 `--smoke` 可正式训练基线。模型权重和数据集仅保存在本地，克隆后可直接查看已有结果，重新评估前需准备对应权重。重新训练 ResNet18 前请备份已有同名运行目录，避免覆盖结果。

## 小组协作

在 [Issues](https://github.com/H4574/Intelligent-Algorithm-Practice/issues) 认领任务，写清实验编号、负责人和预期输出。每个任务单独开分支，例如修改实验二评估脚本时可用以下命令。

~~~powershell
git switch master
git pull --ff-only
git switch -c exp2/evaluation
# 修改并验证后
git add exp2/evaluate_resnet18.py
git commit -m "实验二：完善评估结果输出"
git push -u origin HEAD
~~~

在 GitHub 发起 Pull Request，关联 Issue，附运行命令、环境、随机种子和结果文件路径，邀请组员复核后合并。新实验保留独立目录，便于核对原始数据。

