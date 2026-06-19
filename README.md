# YOLO-World Indoor Object Detection Reproduction

本项目是基于 [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World) 的复现与工程化整理，重点围绕开放词汇目标检测在室内物品场景中的推理、可视化、批量处理和单卡微调流程展开。

> 上游原始说明已保留在 [README_UPSTREAM.md](README_UPSTREAM.md)，许可证沿用原项目 GPL-3.0。

## 项目亮点

- 复现 YOLO-World 的开放词汇检测与实例分割推理流程，支持自定义英文类别 prompt。
- 新增室内物品检测脚本，内置常见室内物品类别与英文到中文标签映射。
- 新增批量推理脚本，支持按序号选择连续图片、中文标注可视化和 Grounding 短语模式。
- 新增实例分割推理脚本，输出半透明 mask、检测框和中文类别标签。
- 整理单 GPU COCO 微调配置，适配 RTX 4060 8GB 显存环境，保留训练启动脚本和数据检查逻辑。
- 修复复现过程中遇到的文本 mask / segmentation predict 参数兼容问题，保证检测和分割推理链路可运行。

## 我完成的工作

1. 环境与代码复现：搭建 YOLO-World 依赖环境，验证预训练检测、Grounding 检测和实例分割推理流程。
2. 推理工程化：编写 `inference.py`、`batch_inference.py`、`seg_inference.py`，补充中文标签、批量处理、中文路径保存和结果可视化。
3. 训练配置整理：新增 `configs/finetune_coco/yolo_world_v2_l_vlpan_bn_2e-4_80e_1gpu_finetune_coco.py`，面向单卡 8GB 显存调整 batch size、学习率、保存间隔和 COCO 数据路径。
4. 启动脚本：新增 `train.sh`，封装 conda 环境、离线 HuggingFace 设置、数据集检查和 AMP 训练命令。
5. 兼容性修复：调整 YOLO-World head / detector 中的参数传递，修复复现环境下训练和分割推理的接口不匹配问题。
6. 仓库整理：剥离数据集、权重和训练输出等大文件，保留代码、配置、轻量类别文本和文档，便于 GitHub 展示。

## 目录结构

```text
.
├── configs/                    # YOLO-World 配置文件
│   └── finetune_coco/          # 单 GPU COCO 微调配置
├── data/
│   └── texts/                  # 类别文本文件，保留在仓库中
├── demo/                       # 上游 demo 与示例图片
├── docs/                       # 上游文档
├── requirements/               # 依赖说明
├── third_party/                # mmyolo 子模块/第三方代码
├── tools/                      # 训练与测试入口
├── yolo_world/                 # 核心模型代码
├── inference.py                # 单图开放词汇检测，中文可视化
├── batch_inference.py          # 批量图片检测
├── seg_inference.py            # 实例分割推理
└── train.sh                    # 单卡训练启动脚本
```

## 不上传的大文件

为避免 GitHub 仓库过大，以下内容不提交到 Git：

- `data/coco/`：COCO 2017 数据集。
- `data/room_images/`：本地室内场景图片。
- `weights/`：预训练权重和分割权重。
- `work_dirs/`：训练日志、checkpoint 和实验输出。

需要复现时按下面结构放置：

```text
data/
├── coco/
│   ├── annotations/
│   ├── train2017/
│   └── val2017/
└── texts/

weights/
├── yolo_world_v2_l_pretrain.pth
├── yolo_world_v2_x_pretrain.pth
└── yolo_world_seg_l.pth
```

## 环境安装

推荐使用 conda 新建环境，Python 版本以原项目要求为准。

```bash
conda create -n yoloworld python=3.10 -y
conda activate yoloworld
pip install torch wheel
pip install -e .
```

如需详细依赖说明，请参考 [docs/installation.md](docs/installation.md) 和 [README_UPSTREAM.md](README_UPSTREAM.md)。

## 权重准备

从 YOLO-World 官方 HuggingFace / GitHub Release 下载需要的 `.pth` 权重，放入 `weights/` 目录。仓库默认脚本使用：

- `weights/yolo_world_v2_l_pretrain.pth`
- `weights/yolo_world_v2_x_pretrain.pth`
- `weights/yolo_world_seg_l.pth`

如使用其他权重，可通过 `--checkpoint` 指定路径。

## 推理示例

单图检测：

```bash
python inference.py \
  --image demo/sample_images/bus.jpg \
  --texts "person,bus,car" \
  --checkpoint weights/yolo_world_v2_l_pretrain.pth \
  --device cuda:0
```

室内 Grounding 短语检测：

```bash
python inference.py \
  --image path/to/image.jpg \
  --grounding \
  --score-thr 0.1
```

批量检测：

```bash
python batch_inference.py \
  --image-dir path/to/images \
  --result-dir outputs/batch \
  --start 1 \
  --count 10
```

实例分割：

```bash
python seg_inference.py \
  --image path/to/image.jpg \
  --checkpoint weights/yolo_world_seg_l.pth
```

## 训练示例

下载 COCO 2017 后放到 `data/coco/`：

```bash
mkdir -p data/coco
# train2017、val2017、annotations 解压到 data/coco/ 下
```

启动单卡微调：

```bash
bash train.sh
```

对应配置文件：

```text
configs/finetune_coco/yolo_world_v2_l_vlpan_bn_2e-4_80e_1gpu_finetune_coco.py
```

## 复现记录

本地复现时使用 COCO 2017 与 YOLO-World 官方预训练权重，在单 GPU 环境完成了训练流程调通、推理可视化和室内图片批量检测验证。由于数据集、权重和训练 checkpoint 体积较大，未直接放入 GitHub 仓库。

## 致谢

本项目基于 YOLO-World 官方实现进行复现和整理：

- Paper: YOLO-World: Real-Time Open-Vocabulary Object Detection
- Code: https://github.com/AILab-CVC/YOLO-World

