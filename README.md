# Warehouse2 Refactored

这是整理后的变化检测项目代码。当前版本已经完成以下结构调整：

- 主网络从 `DPCD` 改名为 `net1`，入口为 `models/net1.py`。
- `DPFA` 已从 `models/attention.py` 单独提取到 `models/dpfa.py`。
- `visualization.py` 已从 `models/` 移动到 `utils/visualization.py`。
- `models/Models.py` 已合并并移除，模型统一从 `models/__init__.py` 导出。
- `models/net1_parts.py` 保留常用模块的聚合导出，方便旧 block/attention 风格导入。

## 目录结构

```text
Warehouse2/
├── train.py
├── inference.py
├── test_inference.py
├── requirements.txt
├── models/
│   ├── net1.py                 # 主网络：class net1(nn.Module)
│   ├── dpfa.py                 # DPFA 双时相特征融合模块
│   ├── blocks.py               # 基础卷积块、编码器、解码器
│   ├── attention.py            # ECA、CBAM、GAM、TimeAttention2、ChannelExchange 等
│   ├── ppa.py                  # PPA 模块
│   ├── net1_parts.py           # 常用模型组件聚合导出
│   └── __init__.py             # 公共导出：from models import net1, DPFA, PPA
└── utils/
    ├── visualization.py        # 特征图保存/可视化工具
    ├── config.py
    ├── data_loading.py
    ├── dataset_process.py
    ├── image_ops.py
    ├── losses.py
    ├── metrics.py
    ├── path_hyperparameter.py
    └── training.py
```

## 推荐导入方式

```python
from models import net1, DPFA, PPA
from models.attention import TimeAttention2, ChannelExchange
from utils.visualization import log_feature

model = net1()
```

也可以从聚合模块中导入常用组件：

```python
from models.net1_parts import DPFA, Encoder_Block, Decoder_Block, Changer_channel_exchange
```

## 快速检查

```bash
python -m py_compile train.py inference.py test_inference.py models/*.py utils/*.py
python test_inference.py
```

期望输出形状类似：

```text
change: (1, 1, 64, 64)
seg1: (1, 1, 32, 32)
seg2: (1, 1, 32, 32)
```

## 训练

```bash
python train.py --dataset LEVIRRRR --dataset-root ./LEVIRRRR --layout levir
```

## 推理

```bash
python inference.py   --dataset LEVIRRRR   --dataset-root ./LEVIRRRR   --layout levir   --checkpoint ./checkpoints/best.pth   --save-masks
```
