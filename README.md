# 图像识别（YOLO）项目结构

该仓库提供了一个基于 Ultralytics YOLO 技术的图像识别任务模板，涵盖数据准备、训练、推理与评估等常见流程。你可以在此基础上补充与业务相关的逻辑。

## 目录结构

```
.
├── data
│   ├── annotations
│   ├── processed
│   └── raw
├── models
│   ├── checkpoints
│   └── yolo
│       └── default.yaml
├── notebooks
├── requirements.txt
├── scripts
│   ├── evaluate.py
│   └── prepare_dataset.py
└── src
    ├── inference
    │   └── detect.py
    ├── training
    │   └── train.py
    └── utils
        └── dataset.py
```

## 环境准备

1. 创建虚拟环境（推荐）：
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows 使用 .venv\\Scripts\\activate
   ```
2. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```

## 数据集准备

使用 `scripts/prepare_dataset.py` 可快速生成 YOLO 所需的 YAML 配置文件：

```bash
python scripts/prepare_dataset.py \
    data/processed/dataset.yaml \
    data/processed/images/train data/processed/labels/train \
    data/processed/images/val data/processed/labels/val \
    --test-images data/processed/images/test \
    --test-labels data/processed/labels/test \
    --names-file data/annotations/classes.txt
```

上述命令会检查图像/标签目录是否存在并写出 `dataset.yaml`。

## 训练模型

`src/training/train.py` 对 Ultralytics 的训练接口做了轻量封装。一个最小示例如下：

```python
from pathlib import Path
from src.training.train import TrainingConfig, YOLOTrainer

config = TrainingConfig(data_yaml=Path("models/yolo/default.yaml"))
trainer = YOLOTrainer(config)
trainer.train()
```

你可以通过传入 `overrides` 参数覆盖 batch size、学习率等超参数，或在 `models/yolo/default.yaml` 中修改默认配置。

## 模型推理

`src/inference/detect.py` 演示了如何加载训练好的权重并对单张或多张图像执行检测：

```python
from pathlib import Path
from src.inference.detect import YOLODetector

detector = YOLODetector(model_path=Path("models/checkpoints/best.pt"))
results = detector.predict(Path("sample.jpg"))
results[0].save(filename="sample_with_boxes.jpg")
```

输出的 `results` 与 Ultralytics API 保持一致，可直接用于可视化或后处理；传入可迭代对象时会依次推理所有图像。

## 模型评估

`scripts/evaluate.py` 提供了命令行入口，封装了 `model.val` 流程。示例：

```bash
python scripts/evaluate.py models/checkpoints/best.pt models/yolo/default.yaml
```

## 上传到 GitHub

1. 在 GitHub 上创建一个新的空仓库，例如 `username/yolo-project`。
2. 在本地初始化 Git 并连接远端：
   ```bash
   git init
   git remote add origin git@github.com:username/yolo-project.git
   ```
3. 提交项目文件：
   ```bash
   git add .
   git commit -m "Initial commit"
   git push -u origin main  # 如果远端默认分支为 master，请相应调整
   ```
4. 后续开发时遵循常规 Git 流程（新建分支、提交 PR 等）。

## 其他建议

- 将原始数据与训练产物保存在 `data/` 与 `models/checkpoints/` 下，并根据需要使用 Git LFS 或手动排除在版本控制外。
- 若需要 Notebook 演示，可把相关文件放在 `notebooks/` 目录。
- 可在 `scripts/` 中添加更多自动化脚本，如批量评估、可视化等。

