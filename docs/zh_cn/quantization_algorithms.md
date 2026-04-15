# MindSpore Golden Stick 量化算法实现与原理总览

[![查看源文件](https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/website-images/master/resource/_static/logo_source.svg)](https://gitee.com/mindspore/golden-stick/blob/master/docs/zh_cn/quantization_algorithms.md)

[English](../en/quantization_algorithms.md)

本文档系统梳理 MindSpore Golden Stick 仓库中所有量化算法的分类、原理、实现结构和配置方式，帮助开发者快速理解各算法的适用场景与技术要点。

---

## 目录

- [1. 概述与分类](#1-概述与分类)
- [2. 训练后量化（PTQ）算法](#2-训练后量化ptq算法)
  - [2.1 RoundToNearest (RTN)](#21-roundtonearest-rtn)
  - [2.2 SmoothQuant](#22-smoothquant)
  - [2.3 OutlierSuppressionLite (OSL)](#23-outliersuppressionlite-osl)
  - [2.4 OutlierSuppressionPlus (OSP+)](#24-outliersuppressionplus-osp)
  - [2.5 AWQ](#25-awq)
  - [2.6 GPTQ](#26-gptq)
  - [2.7 动态量化 (Dynamic Quantization)](#27-动态量化-dynamic-quantization)
  - [2.8 KVCache INT8 量化](#28-kvcache-int8-量化)
  - [2.9 组合量化 A8W4](#29-组合量化-a8w4)
  - [2.10 FAQuant / FA3（Demo）](#210-faquant--fa3demo)
- [3. 量化感知训练（QAT）算法](#3-量化感知训练qat算法)
  - [3.1 SimQAT](#31-simqat)
  - [3.2 SLB](#32-slb)
  - [3.3 LSQ](#33-lsq)
- [4. 实验性算法](#4-实验性算法)
  - [4.1 OmniQuant](#41-omniquant)
- [5. 算法对比总结](#5-算法对比总结)
- [6. 代码结构总览](#6-代码结构总览)

---

## 1. 概述与分类

MindSpore Golden Stick 的量化算法按**量化时机**可分为三大类：

| 类别 | 说明 | 典型算法 |
|------|------|----------|
| **训练后量化 (PTQ)** | 在预训练模型上直接进行量化校准，无需重新训练 | RTN、SmoothQuant、OSL、AWQ、GPTQ、动态量化等 |
| **量化感知训练 (QAT)** | 在训练过程中插入伪量化节点，使模型适应量化带来的精度损失 | SimQAT、SLB、LSQ |
| **实验性算法** | 研究阶段的先进算法 | OmniQuant |

按**量化对象**可进一步划分：

- **仅权重量化 (Weight-Only)**：RTN (A16W8)、AWQ (A16W4)、GPTQ (A16W4)
- **权重+激活量化 (Weight-Activation)**：SmoothQuant (A8W8)、OSL (A8W8)、动态量化 (A8dynW8)
- **组合量化**：A8W4（层级混合精度）、权重量化 + KVCache 量化
- **KVCache 量化**：静态 per-channel / 动态 per-token

统一 PTQ 入口类为 `PTQ`（位于 `mindspore_gs/ptq/ptq/quant.py`），通过 `PTQConfig` 配置不同算法的组合与参数。

---

## 2. 训练后量化（PTQ）算法

### 2.1 RoundToNearest (RTN)

**原理：** RTN 是最基础的训练后量化方法，采用"四舍五入到最近整数"策略直接量化权重。

核心计算公式：

$$scale = \frac{X_{float_{max}} - X_{float_{min}}}{X_{int_{max}} - X_{int_{min}}}$$

$$offset = round(X_{int_{max}} - \frac{X_{float_{max}}}{scale})$$

$$x_{int} = clamp(round(x_{float} \div scale) + offset;\ 0,\ 2^b-1)$$

部署时执行反量化恢复浮点：

$$X_{float} = (X_{int} - offset) \times scale$$

**特点：**
- 不需要校准数据集
- 实现简单，量化速度快
- 适用于对精度要求不高或权重分布均匀的场景
- 仅支持权重量化（A16W8）

**实现位置：**
- 统一入口：`mindspore_gs/ptq/ptq/quant.py` → `PTQ` 类
- 独立旧版实现：`mindspore_gs/ptq/round_to_nearest/round_to_nearest.py` → `RoundToNearest` 类（已停止演进）
- 量化参数计算：`mindspore_gs/ptq/basic_functions/basic_quant_func.py` → `cal_quantization_params`

**配置示例：**

```python
from mindspore import dtype as msdtype
from mindspore_gs.ptq import PTQConfig, OutliersSuppressionType

ptq_config = PTQConfig(
    weight_quant_dtype=msdtype.int8,
    act_quant_dtype=None,
    kvcache_quant_dtype=None,
    outliers_suppression=OutliersSuppressionType.NONE
)
```

---

### 2.2 SmoothQuant

**原理：** 研究发现，当大语言模型参数量超过 6.8B 时，激活中会出现"系统性大幅度异常值"，导致激活难以量化。SmoothQuant 通过一个数学等价变换，将激活上的异常值部分转移到权重上：

$$Y = (X \cdot diag(s)^{-1}) \cdot (diag(s) \cdot W) = \hat{X} \cdot \hat{W}$$

其中 $s$ 是 per-channel 的平滑缩放因子，由超参 $\alpha$ 控制迁移强度：

$$s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$$

$\alpha=0.5$ 时激活与权重的量化难度达到平衡点。变换后激活和权重均变得"容易量化"，从而实现高精度的 A8W8 量化。

**特点：**
- 需要校准数据集来收集激活统计信息
- 适用于 A8W8 静态量化场景
- 全局使用统一的 $\alpha$ 值，简单但可能对不同层不够精细

**实现位置：**
- 配置枚举：`mindspore_gs/ptq/ptq_config.py` → `OutliersSuppressionType.SMOOTH`
- 算法模块：`mindspore_gs/ptq/algo_modules/` → `LinearSmoothQuant`
- 量化 Cell：`mindspore_gs/ptq/quant_cells/mindformers/` → `SmoothQuantLinearCell`
- SmoothQuant 配置：`mindspore_gs/ptq/ptq_config.py` → `SmoothQuantConfig`（含 `alpha` 参数）

**配置示例：**

```python
from mindspore import dtype as msdtype
from mindspore_gs.ptq import PTQConfig, OutliersSuppressionType

ptq_config = PTQConfig(
    weight_quant_dtype=msdtype.int8,
    act_quant_dtype=msdtype.int8,
    outliers_suppression=OutliersSuppressionType.SMOOTH
)
```

---

### 2.3 OutlierSuppressionLite (OSL)

**原理：** OSL 是华为 Taylor Lab 与 MindSpore 团队联合开发的算法，是 OutlierSuppression+ 的轻量化变体。OSL 在 SmoothQuant 基础上做了关键改进：

SmoothQuant 通过整体模型实验发现 $\alpha = 0.5$ 对大多数模型表现最优。但实际上，不同的网络结构、不同的 Decoder 层位置、Decoder 层内不同矩阵的激活值和权重分布各不相同，因此最优的 $\alpha$ 也不同。

OSL 对网络中**每一个矩阵**独立执行网格搜索，找到该矩阵的最优 $\alpha$ 值，从而更精细地抑制激活异常值，提升量化模型精度。

**特点：**
- 精度高于全局 $\alpha$ 的 SmoothQuant
- 校准时间相比 SmoothQuant 略长（需要对每个矩阵搜索）
- 适用于对精度要求较高的 A8W8 场景

**实现位置：**
- 配置枚举：`mindspore_gs/ptq/ptq_config.py` → `OutliersSuppressionType.OUTLIER_SUPPRESSION_LITE`
- 量化 Cell：`mindspore_gs/ptq/quant_cells/mindformers/` → `SearchOutlierSuppressionLiteLinearCell`
- MindOne 后端：`mindspore_gs/ptq/quant_cells/mindone/` → `OSLSmoothQuantLinearCell`

**配置示例：**

```python
from mindspore import dtype as msdtype
from mindspore_gs.ptq import PTQConfig, OutliersSuppressionType

ptq_config = PTQConfig(
    weight_quant_dtype=msdtype.int8,
    act_quant_dtype=msdtype.int8,
    outliers_suppression=OutliersSuppressionType.OUTLIER_SUPPRESSION_LITE
)
```

---

### 2.4 OutlierSuppressionPlus (OSP+)

**原理：** OSP+ 是更强的异常值抑制方法，源自论文 [Outlier Suppression+](https://arxiv.org/abs/2304.09145)。相比 SmoothQuant 仅使用 channel-wise scaling，OSP+ 同时使用 channel-wise scaling 和 channel-wise shifting 来操纵激活分布，提供了对异常值问题更有效的解决方案。

**特点：**
- 目前为 Demo 状态
- 精度潜力高于 SmoothQuant

**实现位置：**
- 配置枚举：`mindspore_gs/ptq/ptq_config.py` → `OutliersSuppressionType.OUTLIER_SUPPRESSION_PLUS`
- 量化 Cell：`mindspore_gs/ptq/quant_cells/mindformers/` → `OutlierSuppressionPlusLinearCell`、`OutlierSuppressionPlusSmoothLinearCell`
- 硬件适配层：`mindspore_gs/ptq/ptq/hal.py` → `QuantWithOutlierSuppressionPlus*`

---

### 2.5 AWQ

**原理：** AWQ（Activation-Aware Weight Quantization）的核心发现是：LLM 中权重的重要性并不均等，存在一小部分（0.1%~1%）对模型性能至关重要的"显著权重"（salient weights）。

AWQ 通过**激活值的分布**来识别显著权重（激活值大的通道对应的权重更重要），然后通过**缩放**（而非跳过量化）来保护这些显著权重，避免同一权重张量使用不同数据类型存储，从而保持硬件友好性。

此外，AWQ 还引入**动态权重截断（weight clipping）** 技术，通过离线网格搜索找到最优的截断比例和缩放因子，进一步提高量化精度。

搜索参数空间由 `AWQConfig` 控制：
- `duo_scaling`：是否同时使用激活和权重计算缩放因子
- `smooth_alpha`：平滑搜索的候选 $\alpha$ 值列表
- `weight_clip_ratio`：权重截断的候选比例列表

**特点：**
- 适用于低比特权重量化（A16W4）
- 支持 per-channel 和 per-group 量化
- 需要校准数据集
- 硬件友好，不引入混合精度存储

**实现位置：**
- 配置枚举：`mindspore_gs/ptq/ptq_config.py` → `OutliersSuppressionType.AWQ`
- AWQ 配置：`mindspore_gs/ptq/ptq_config.py` → `AWQConfig`
- 算法模块：`mindspore_gs/ptq/algo_modules/` → `LinearAWQ`
- 量化 Cell：`mindspore_gs/ptq/quant_cells/mindformers/` → `AWQSmoothLinearCell`

**配置示例（per-group）：**

```python
from mindspore import dtype as msdtype
from mindspore_gs.ptq import PTQConfig, OutliersSuppressionType, QuantGranularity, AWQConfig

awq_config = AWQConfig(
    duo_scaling=False,
    smooth_alpha=[0.5, 0.7, 0.9],
    weight_clip_ratio=[0.90, 0.95, 0.99]
)
ptq_config = PTQConfig(
    weight_quant_dtype=msdtype.qint4x2,
    act_quant_dtype=None,
    kvcache_quant_dtype=None,
    outliers_suppression=OutliersSuppressionType.AWQ,
    weight_quant_granularity=QuantGranularity.PER_GROUP,
    group_size=128,
    algo_args=awq_config
)
```

---

### 2.6 GPTQ

**原理：** GPTQ（Gradient-based Post-Training Quantization）是 OBD → OBS → OBC (OBQ) 演化路径的加速版本。核心思想：

1. 在一个 block 内逐列量化权重
2. 每量化一个权重后，利用 Hessian 矩阵信息调整该 block 内其他未量化的权重，以补偿量化带来的精度损失
3. 通过 `block_size` 分块处理提升计算效率

关键参数（`GPTQQuantConfig`）：
- `block_size`：分块大小，默认 128
- `desc_act`：是否对 Hessian 矩阵进行重要性排序
- `damp_percent`：Hessian 矩阵对角元素的阻尼百分比，用于数值稳定
- `static_groups`：是否在精度恢复前进行 per-group 计算

**特点：**
- 支持 8-bit 和 4-bit 权重量化
- 在 PTQ 框架中作为"精度恢复"算法使用，可与其他异常值抑制方法组合
- 量化精度高，但校准时间较长
- 支持 per-channel 和 per-group 两种粒度

**实现位置：**
- 配置枚举：`mindspore_gs/ptq/ptq_config.py` → `PrecisionRecovery.GPTQ`
- GPTQ 配置：`mindspore_gs/ptq/ptq_config.py` → `GPTQQuantConfig`
- 量化 Cell：`mindspore_gs/ptq/quant_cells/mindformers/` → `GptqWeightQuantLinearCell`（含 `_apply_gptq`、`_gptq_precision_recovery`）
- 动态 GPTQ Cell：`mindspore_gs/ptq/quant_cells/mindformers/` → `GptqDynamicQuantLinearCell`

**配置示例（per-group W4）：**

```python
from mindspore import dtype as msdtype
from mindspore_gs.ptq import PTQConfig, OutliersSuppressionType, PrecisionRecovery, QuantGranularity
from mindspore_gs.ptq.ptq_config import GPTQQuantConfig

algorithm_config = GPTQQuantConfig(
    desc_act=False,
    static_groups=False,
    damp_percent=0.1,
    block_size=128
)
ptq_config = PTQConfig(
    weight_quant_dtype=msdtype.qint4x2,
    act_quant_dtype=None,
    kvcache_quant_dtype=None,
    outliers_suppression=OutliersSuppressionType.NONE,
    algo_args=algorithm_config,
    weight_quant_granularity=QuantGranularity.PER_GROUP,
    group_size=128,
    precision_recovery=PrecisionRecovery.GPTQ
)
```

---

### 2.7 动态量化 (Dynamic Quantization)

**原理：** 动态量化在推理阶段实时计算量化参数（scale 和 zero-point），无需离线校准。当前支持 per-token 动态量化：

$$scale = \frac{row\_max(|X_{float}|)}{127}$$

$$x_{int} = round(x_{float} \div scale)$$

每个 token 分配独立的量化参数，最大程度降低误差。

**特点：**
- 不需要校准数据集（仅需权重预量化）
- 精度优于静态量化
- 可与 SmoothQuant 的平滑参数组合使用
- 支持激活和 KVCache 的动态量化

**实现位置：**
- 配置：`mindspore_gs/ptq/ptq_config.py` → `QuantGranularity.PER_TOKEN`
- 量化 Cell：`mindspore_gs/ptq/quant_cells/mindformers/` → 动态量化相关 wrapper（`linear_dynamic_quant_wrappers.py`）
- 硬件适配：`mindspore_gs/ptq/ptq/hal.py` → 动态量化路径

**配置示例（带 Smooth 的动态量化）：**

```python
from mindspore import dtype as msdtype
from mindspore_gs.ptq.ptq_config import PTQConfig, OutliersSuppressionType, QuantGranularity

ptq_config = PTQConfig(
    weight_quant_dtype=msdtype.int8,
    act_quant_dtype=msdtype.int8,
    act_quant_granularity=QuantGranularity.PER_TOKEN,
    outliers_suppression=OutliersSuppressionType.SMOOTH
)
```

---

### 2.8 KVCache INT8 量化

**原理：** 对 KVCache 进行 INT8 量化，减少推理时的显存占用。支持两种模式：

- **静态 per-channel**：离线校准，计算每个通道的量化参数
- **动态 per-token**：推理时在线计算每个 token 的量化参数，无需离线校准

**实现位置：**
- 配置：`mindspore_gs/ptq/ptq_config.py` → `kvcache_quant_dtype`、`kvcache_quant_granularity`
- 量化 Cell：`mindspore_gs/ptq/quant_cells/mindformers/` → KVCache 相关 wrapper（`kvcache_quant_wrappers.py`）

**配置示例（per-token 动态 KVCache 量化）：**

```python
from mindspore import dtype as msdtype
from mindspore_gs.ptq.ptq_config import PTQConfig, QuantGranularity

ptq_config = PTQConfig(
    weight_quant_dtype=None,
    act_quant_dtype=None,
    kvcache_quant_dtype=msdtype.int8,
    kvcache_quant_granularity=QuantGranularity.PER_TOKEN
)
```

---

### 2.9 组合量化 A8W4

**原理：** Golden Stick 支持逐层混合精度量化，A8W4 是其中一种组合方案。以 DeepSeek-V3/R1 为例：

- Attention 模块：使用 OSL 进行 A8W8 量化
- Dense FFN 模块：使用动态 A8W8 量化
- MoE 模块：激活使用动态 8-bit per-token 量化，权重使用 4-bit per-group GPTQ 压缩

该方案在 DeepSeek-R1 上实现约 70% 的权重体积缩减，在单服务器上即可部署，且评估集上精度损失控制在 1% 以内。

**实现方式：**
通过 `PTQConfig` 结合 `layer_policies`（`OrderedDict`）为不同层指定不同的量化策略，由 `PTQ` 类统一编排执行。

**配置示例：**

```python
from mindspore import dtype as msdtype
from mindspore_gs.ptq import (PTQConfig, PTQMode, BackendTarget,
                              QuantGranularity, PrecisionRecovery,
                              GPTQQuantConfig)

gptq_config = GPTQQuantConfig(static_groups=True, desc_act=True)
ptq_config = PTQConfig(
    mode=PTQMode.QUANTIZE,
    backend=BackendTarget.ASCEND,
    weight_quant_dtype=msdtype.qint4x2,
    act_quant_dtype=msdtype.int8,
    weight_quant_granularity=QuantGranularity.PER_GROUP,
    group_size=64,
    algo_args=gptq_config,
    act_quant_granularity=QuantGranularity.PER_TOKEN,
    precision_recovery=PrecisionRecovery.GPTQ
)
```

---

### 2.10 FAQuant / FA3（Demo）

**原理：** Flash Attention 3 校准算法的演示实现。专为 DeepSeek V3 的 MLA（Multi-Latent Attention）结构设计，对注意力计算中的 Q 和 KV 进行 per-head 量化参数校准。

核心流程：
1. Hook MLA 结构中的 PagedAttention 和 InferAttention 模块，捕获中间激活值
2. 对 K_nope 和经过 absorb 变换后的 Q_nope 分别计算 per-head 的 scale 和 offset
3. 支持对称和非对称两种量化方式
4. 通过 AllGather 在分布式场景下汇聚量化参数

**实现位置：**
- `mindspore_gs/ptq/faquant/faquant.py` → `FA3` 类、`FA3Config`
- `apply()` 方法当前为占位实现，主要逻辑在 `observe()` 方法中

---

## 3. 量化感知训练（QAT）算法

> 注意：QAT 算法在 Golden Stick 中已标记为 End of Life（生命周期结束），不再积极演进，但代码仍可使用。

### 3.1 SimQAT

**原理：** SimQAT（Simulated Quantization Aware Training）基于伪量化节点的量化感知训练算法，原理来自 Google 论文 [Quantizing deep convolutional networks for efficient inference](https://arxiv.org/pdf/1806.08342.pdf)。

核心机制：

1. **伪量化节点**：在训练过程中插入网络，功能包括：
   - 搜索网络数据分布（找到待量化参数的最大/最小值）
   - 模拟低比特量化的精度损失，将损失传递到损失函数，使优化器在训练中优化该损失

2. **BatchNorm 折叠**：训练阶段使用两组卷积计算当前 BN 参数，并用该参数归一化权重；MindSpore Golden Stick 进一步将权重校准和权重数据规范化整合，提升训练性能

3. **训练过程**：使用浮点数进行前向计算，伪量化节点模拟量化误差，通过反向传播更新网络参数

**特点：**
- 支持非对称/对称、逐层/逐通道量化
- 8-bit 量化方案
- 支持 GPU 平台
- 适用于 LeNet、ResNet-50 等网络

**实现位置：**
- 入口：`mindspore_gs/quantization/simulated_quantization/simulated_quantization_aware_training.py` → `SimulatedQuantizationAwareTraining`
- 配置：`simulated_quantization_config.py` → `SimulatedQuantizationConfig`
- 网络策略：`simulated_quantization_net_policy.py` → `SimulatedNetPolicy`
- 伪量化器：`mindspore_gs/quantization/ops/` 下的各类 FakeQuantizer

**使用示例：**

```python
from mindspore_gs import SimulatedQuantizationAwareTraining as SimQAT

algo = SimQAT()
quant_network = algo.apply(network)
```

---

### 3.2 SLB

**原理：** SLB（Searching for Low-Bit weights）由华为 Noah's Ark Lab 开发，提出了一种基于权重搜索的低比特量化方法，避免了传统量化算法中因量化函数不可微导致的梯度估计不准确问题。

核心思想：

1. **权重搜索代替梯度估计**：对于低比特量化网络，有效的权重取值是有限的（如 1-bit 只有 {-1, +1}）。SLB 预设一组量化权重，定义概率矩阵表示不同量化权重被保留的概率
2. **连续松弛策略**：使用 Softmax 分布计算权重被量化到各候选值的概率，在训练中优化该概率矩阵，最终选择概率最高的值作为量化结果
3. **温度因子**：通过逐步调整温度因子 $T$，使 Softmax 分布从平滑逐渐变为陡峭（趋近 one-hot 分布），提高量化结果的置信度：

$$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

**特点：**
- 支持极低比特量化：1-bit、2-bit、4-bit 权重量化
- 支持 8-bit 激活量化
- 在极低比特场景下相比传统量化算法优势明显
- 训练时间较长

**实现位置：**
- 入口：`mindspore_gs/quantization/slb/slb_quant_aware_training.py` → `SlbQuantAwareTraining`
- 伪量化器：`slb_fake_quantizer.py` → `SlbFakeQuantizerPerLayer`
- 网络策略：`slb_net_policy.py` → `SlbNetPolicy`

**使用示例：**

```python
from mindspore_gs import SlbQuantAwareTraining as SlbQAT
from mindspore import QuantDtype

algo = SlbQAT()
algo.set_weight_quant_dtype(QuantDtype.INT1)
algo.set_act_quant_dtype(QuantDtype.INT8)
algo.set_enable_act_quant(True)
algo.set_enable_bn_calibration(True)
algo.set_epoch_size(100)
algo.set_t_start_val(1.0)
algo.set_t_start_time(0.2)
algo.set_t_end_time(0.6)
algo.set_t_factor(1.2)
quant_net = algo.apply(net)
```

---

### 3.3 LSQ

**原理：** LSQ（Learned Step Size Quantization）在 SimQAT 基础上，通过学习量化步长（step size）来提高量化精度。与 SimQAT 固定统计量化参数不同，LSQ 将量化步长也作为可学习参数，在训练中通过反向传播优化。

**特点：**
- 继承自 SimQAT，是其扩展
- 量化步长可学习，精度更高
- 要求对称量化（`symmetric=True`）、窄范围（`narrow_range=True`）
- 未在包级别导出（内部实现，未对外公开 API）

**实现位置：**
- 入口：`mindspore_gs/quantization/learned_step_size_quantization/learned_step_size_quantization_aware_training.py` → `LearnedStepSizeQuantizationAwareTraining`（继承自 `SimQAT`）
- 伪量化器：`learned_step_size_fake_quantizers.py` → `LearnedStepSizeFakeQuantizerPerLayer`、`LearnedStepSizeFakeQuantizePerChannel`

---

## 4. 实验性算法

### 4.1 OmniQuant

**原理：** OmniQuant 是来自香港大学论文 [OmniQuant](https://arxiv.org/abs/2308.13137) 的 PTQ 算法，通过可微分量化实现块间量化误差最小化。

核心组件：

1. **可学习等效变换 (LET)**：受 SmoothQuant 和 OutlierSuppression+ 启发，使用 channel-wise scaling 和 channel-wise shifting 操纵激活分布。与 SmoothQuant 人工设定参数不同，LET 的参数是可学习的，通过梯度优化找到最优变换参数

2. **可学习权重裁剪 (LWC)**：通过优化 clipping strength（两个参数分别控制最大值和最小值的变化），实现权重动态范围的自适应调整

3. **块级量化误差最小化**：逐块训练量化参数，损失函数包含两部分：
   - 反量化结果与全精度输入输出的对比
   - 反量化结果与上一层量化后输出（作为当前层输入）的对比
   
   这种设计有效减少块级误差并避免误差累积

**实现位置：**
- 入口：`mindspore_gs/experimental/omniquant/omniquant.py`
- 量化 Cell：`mindspore_gs/experimental/omniquant/oq_linear_wrappers.py` → `OqLinearWrapper`（包含 `smoothscale`、`lowbound`、`upbound` 可训练参数）
- 配置示例：`mindspore_gs/experimental/omniquant/run_llama2_7b_910b.yaml`

---

## 5. 算法对比总结

| 算法 | 类别 | 量化规格 | 需要校准 | 需要训练 | 精度 | 适用场景 |
|------|------|---------|---------|---------|------|---------|
| **RTN** | PTQ | A16W8 | 否 | 否 | ★★ | 快速部署，精度要求不高 |
| **SmoothQuant** | PTQ | A8W8 | 是 | 否 | ★★★ | A8W8 标准方案 |
| **OSL** | PTQ | A8W8 | 是 | 否 | ★★★★ | A8W8 高精度方案 |
| **OSP+** | PTQ | A8W8 | 是 | 否 | ★★★★ | Demo 阶段 |
| **AWQ** | PTQ | A16W4 | 是 | 否 | ★★★★ | 4-bit 权重量化 |
| **GPTQ** | PTQ | A16W4/W8 | 是 | 否 | ★★★★★ | 高精度权重量化（可作精度恢复） |
| **动态量化** | PTQ | A8dynW8 | 部分 | 否 | ★★★★ | 在线推理，精度要求较高 |
| **KVCache INT8** | PTQ | KV8 | 可选 | 否 | ★★★ | 减少推理显存 |
| **A8W4 组合** | PTQ | A8W4 | 是 | 否 | ★★★★ | 大模型极致压缩 |
| **SimQAT** | QAT | W8A8 | 否 | 是 | ★★★★ | CNN/小模型 |
| **SLB** | QAT | W1/W2/W4+A8 | 否 | 是 | ★★★★★ | 极低比特量化 |
| **LSQ** | QAT | W8A8 | 否 | 是 | ★★★★★ | 可学习步长的高精度 QAT |
| **OmniQuant** | 实验 | W8A8/A16 | 是 | 是(参数) | ★★★★★ | 研究用途 |

---

## 6. 代码结构总览

```
mindspore_gs/
├── ptq/                                    # 训练后量化（主要活跃开发方向）
│   ├── ptq/
│   │   ├── quant.py                        # PTQ 类：统一入口，编排所有 PTQ 算法
│   │   ├── hal.py                          # 硬件适配层（Ascend 量化算子封装）
│   │   └── README.md                       # PTQ 算法详细文档
│   ├── ptq_config.py                       # PTQConfig, OutliersSuppressionType, GPTQQuantConfig 等
│   ├── context.py                          # InnerPTQConfig, PTQApproach 内部上下文
│   ├── basic_functions/
│   │   └── basic_quant_func.py             # 基础量化函数（MinMax 参数计算、INT4 打包等）
│   ├── algo_modules/                       # 算法流水线模块（LinearSmoothQuant, LinearAWQ 等）
│   ├── quant_cells/
│   │   ├── mindformers/                    # MindFormers 后端的各类量化 Cell
│   │   └── mindone/                        # MindOne 后端的各类量化 Cell
│   ├── round_to_nearest/                   # 独立 RTN 实现（已停止演进）
│   ├── faquant/
│   │   └── faquant.py                      # FA3 Demo 实现
│   ├── network_helpers/                    # 网络辅助工具
│   ├── models/                             # AutoQuantForCausalLM, BaseQuantForCausalLM
│   └── plugins/                            # 插件化加载 MindFormers/MindOne 量化 Cell
│
├── quantization/                           # 量化感知训练（End of Life）
│   ├── simulated_quantization/             # SimQAT 实现
│   ├── slb/                                # SLB 实现
│   ├── learned_step_size_quantization/     # LSQ 实现
│   ├── ops/                                # 伪量化算子
│   └── rewrite/                            # AST 级网络改写
│
├── experimental/
│   └── omniquant/                          # OmniQuant 实验性实现
│
├── comp_algo.py                            # CompAlgo 基类
├── common/                                 # 公共工具（日志、校验、枚举等）
└── datasets/                               # 数据集工具
```

---

## 参考文献

1. **SmoothQuant**: Xiao et al., "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models", ICML 2023. [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
2. **GPTQ**: Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", ICLR 2023. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
3. **AWQ**: Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", MLSys 2024. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
4. **OutlierSuppression+**: Wei et al., "Outlier Suppression+: Accurate Quantization of Large Language Models by Equivalent and Optimal Shifting and Scaling", 2023. [arXiv:2304.09145](https://arxiv.org/abs/2304.09145)
5. **SimQAT**: Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018.
6. **SLB**: Yang et al., "Searching for Low-Bit Weights in Quantized Neural Networks", NeurIPS 2020. [arXiv:2009.08695](https://arxiv.org/abs/2009.08695)
7. **LSQ**: Esser et al., "Learned Step Size Quantization", ICLR 2020. [arXiv:1902.08153](https://arxiv.org/abs/1902.08153)
8. **OmniQuant**: Shao et al., "OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models", 2023. [arXiv:2308.13137](https://arxiv.org/abs/2308.13137)
9. **White Paper**: Nagel et al., "A White Paper on Neural Network Quantization", 2021. [arXiv:2106.08295](https://arxiv.org/abs/2106.08295)
