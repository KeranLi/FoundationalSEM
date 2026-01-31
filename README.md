# FoundationalSEM

FoundationalSEM是一个基于自监督学习的SEM（扫描电子显微镜）图像分析基础模型框架。该项目采用掩码自编码器策略对SEM图像进行预训练，从而学习矿物和材料的特征表示，然后可以在下游任务中微调这些预训练模型。

## 项目特点

- **自监督预训练**：使用掩码重建策略无需标注数据即可学习丰富的图像特征
- **灵活的掩码策略**：支持块状掩码、随机像素掩码和网格掩码等多种掩码方式
- **UNet架构**：采用经典的UNet架构，支持编码器解码器结构
- **可重用编码器**：预训练后的编码器可以迁移到各种下游任务
- **可视化功能**：内置重建结果可视化功能

## 项目结构

```
FoundationalSEM/
├── configs/                # 配置文件
│   └── pretrain_unet.yaml  # 预训练配置
├── data/                   # 数据处理模块
│   └── sem.py              # SEM数据集定义
├── engines/                # 训练引擎
│   ├── pretrain.py         # 预训练引擎
│   └── downstream.py       # 下游任务引擎
├── models/                 # 模型定义
│   └── unet.py             # UNet模型定义
├── utils/                  # 工具函数
│   ├── masking.py          # 掩码生成器
│   └── visualization.py    # 可视化工具
├── pretrain.py             # 预训练主脚本
├── finetune.py             # 微调主脚本
└── README.md               # 项目说明文档
```

## 环境依赖

- Python 3.7+
- PyTorch >= 1.8
- torchvision
- Pillow
- tqdm
- matplotlib
- PyYAML

安装依赖：
```bash
pip install torch torchvision pillow tqdm matplotlib pyyaml
```

## 快速开始

### 1. 准备数据

将SEM图像按以下结构组织：

```
data/
├── sem_images/
    ├── train/
    │   ├── sample1.png
    │   ├── sample2.tif
    │   └── ...
    └── val/
        ├── sample1.png
        ├── sample2.tif
        └── ...
```

### 2. 预训练模型

使用以下命令开始预训练：

```bash
python pretrain.py --config configs/pretrain_unet.yaml
```

如果要从检查点恢复训练：

```bash
python pretrain.py --config configs/pretrain_unet.yaml --resume outputs/checkpoint_epoch_50.pth
```

### 3. 微调模型

使用预训练模型进行下游任务微调：

```bash
python finetune.py --pretrained outputs/best_model.pth --config configs/pretrain_unet.yaml
```

## 配置说明

### 数据配置 (`configs/pretrain_unet.yaml`)

- `data.train_dir`: 训练数据目录
- `data.val_dir`: 验证数据目录
- `data.img_size`: 图像尺寸（默认256x256）
- `data.batch_size`: 批次大小
- `data.mean/std`: 归一化参数

### 掩码配置

- `masking.strategy`: 掩码策略（block/random/grid）
- `masking.ratio`: 掩码比例（默认0.75）
- `masking.block_size`: 块大小（仅对block策略有效）

### 模型配置

- `model.base_channels`: 基础通道数（默认64）
- `model.bilinear`: 是否使用双线性插值上采样
- `model.in_channels`: 输入通道数（SEM一般为1）
- `model.out_channels`: 输出通道数（重建任务通常为1）

### 训练配置

- `training.epochs`: 训练轮数
- `training.lr`: 学习率
- `training.weight_decay`: 权重衰减
- `training.warmup_epochs`: 预热轮数
- `training.save_freq`: 检查点保存频率

## 模型架构

本项目采用UNet架构作为骨干网络，包含：

- **编码器**：逐步下采样提取特征
- **解码器**：逐步上采样重建图像
- **跳跃连接**：连接编码器和解码器的特征
- **掩码token**：可学习的掩码表示

## 自监督预训练策略

我们采用掩码重建策略进行自监督预训练：

1. 随机掩码输入图像的一定比例（默认75%）
2. 模型尝试重建原始未掩码的图像
3. 在掩码和非掩码区域使用不同的损失权重

这种方法使得模型能够学习到SEM图像的内在结构和纹理特征。

## 下游任务

预训练完成后，可以将编码器部分用于各种下游任务：

- 语义分割
- 分类
- 目标检测
- 特征提取

## 可视化

训练过程中会自动保存重建结果的可视化图像，包含：
- 原始图像
- 掩码
- 掩码后的输入
- 重建结果
- 重建误差

## 贡献

欢迎提交PR和报告问题。对于重大更改，请先开issue讨论您想要改变的内容。

## 许可证

请参阅LICENSE文件获取更多信息。