# ReProMVC

**Reconstruction-guided Probabilistic Multi-View Clustering**

方法简称：`ReProMVC`（读作 "repro-MVC"）。

全称展开：Reconstruction-guided Multi-View Clustering with Probabilistic Fusion，
灵感来自 BONE 的跨视图概率一致性融合思路（在论文里写 "inspired by BONE-style
probability fusion"，不要挂 BONE 的名字）。

## 定位

这是一个从零开始、先用 MLP 搭起来的欧氏空间多视图聚类基线。目标不是复现 BONE，
而是把一条可复现、可审计的链路先跑通：

```text
逐视图预处理(标准化, 统一顺序)
  -> 每视图编码器 -> 统一维度隐变量
  -> 每视图解码器(重建损失)
  -> 共享聚类头 -> 每视图概率
  -> 均匀概率融合 + 跨视图一致性/熵正则
  -> 端到端联合训练(损失权重 warm-up)
  -> 评估阶段才做 argmax
```

Transformer、双曲几何、可学习视图权重、锚点初始化都是后续 ablation，
等这个欧氏 MLP 基线稳定后再逐个加入。

## 依赖

见 `requirements.txt`。第一版只依赖 `torch / numpy / scipy / scikit-learn`，
指标(ACC/NMI/Purity)先用 scikit-learn 对齐 BONE 的口径。

## 目录说明

```text
repromvc/
├── README.md              # 本文件
├── requirements.txt
├── .gitignore
├── configs/
│   └── default.py         # 超参与数据集配置(纯 Python, 不引入 yaml 依赖)
├── repromvc/              # 可导入的包
│   ├── __init__.py
│   ├── data.py            # 加载、逐视图标准化、torch Dataset
│   ├── models.py          # 编码器/解码器/共享聚类头/概率融合
│   ├── losses.py          # 重建/跨视图一致性/熵与平衡正则
│   ├── metrics.py         # ACC / NMI / Purity
│   ├── trainer.py         # 训练循环、loss warm-up、逐项记录
│   └── utils.py           # 随机种子、日志
├── scripts/
│   ├── run_train.py       # 训练入口
│   └── smoke_test.py      # 单 batch 梯度审计(不通梯度不许进入正式训练)
└── tests/
    └── test_smoke.py      # pytest 版本的冒烟检查
```

## 第一阶段的验收标准(单 seed 即可)

- loss 为有限值；
- `loss.requires_grad` 为 True；
- 各参数梯度非零且有限；
- 做一步 optimizer.step 后参数确实变化；
- 重建损失能下降；
- 没有 NaN 与空簇。

全部通过后再上 3 个 seed 谈"稳健性"。

## 实现约定

- 核心算法由你自己写；本仓库只提供目录骨架、接口签名和 TODO 注释。
- 标签只在 `确定簇数` 与 `评估指标` 时使用，绝不进入损失函数。
- 逐视图重建损失要按特征维度/尺度做归一化，避免被大维度视图主导。
- 先做均匀概率融合，可学习视图权重放到后面。
- 不要从 epoch 1 就全量开启所有损失，用权重 warm-up。
