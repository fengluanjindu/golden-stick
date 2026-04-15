# MindSpore Golden Stick — Quantization Algorithms: Implementation & Principles

[![View Source On Gitee](https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/website-images/master/resource/_static/logo_source_en.svg)](https://gitee.com/mindspore/golden-stick/blob/master/docs/en/quantization_algorithms.md)

[中文](../zh_cn/quantization_algorithms.md)

This document provides a systematic overview of every quantization algorithm implemented in the MindSpore Golden Stick repository — covering classification, principles, implementation structure, and configuration — so that developers can quickly identify the right algorithm for their use case.

---

## Table of Contents

- [1. Overview & Classification](#1-overview--classification)
- [2. Post-Training Quantization (PTQ) Algorithms](#2-post-training-quantization-ptq-algorithms)
  - [2.1 RoundToNearest (RTN)](#21-roundtonearest-rtn)
  - [2.2 SmoothQuant](#22-smoothquant)
  - [2.3 OutlierSuppressionLite (OSL)](#23-outliersuppressionlite-osl)
  - [2.4 OutlierSuppressionPlus (OSP+)](#24-outliersuppressionplus-osp)
  - [2.5 AWQ](#25-awq)
  - [2.6 GPTQ](#26-gptq)
  - [2.7 Dynamic Quantization](#27-dynamic-quantization)
  - [2.8 KVCache INT8](#28-kvcache-int8)
  - [2.9 Combination Quantization — A8W4](#29-combination-quantization--a8w4)
  - [2.10 FAQuant / FA3 (Demo)](#210-faquant--fa3-demo)
- [3. Quantization-Aware Training (QAT) Algorithms](#3-quantization-aware-training-qat-algorithms)
  - [3.1 SimQAT](#31-simqat)
  - [3.2 SLB](#32-slb)
  - [3.3 LSQ](#33-lsq)
- [4. Experimental Algorithms](#4-experimental-algorithms)
  - [4.1 OmniQuant](#41-omniquant)
- [5. Comparison Summary](#5-comparison-summary)
- [6. Source Code Layout](#6-source-code-layout)

---

## 1. Overview & Classification

Golden Stick's quantization algorithms fall into three major categories by **quantization timing**:

| Category | Description | Representative Algorithms |
|----------|-------------|--------------------------|
| **Post-Training Quantization (PTQ)** | Quantize a pretrained model through calibration — no retraining required | RTN, SmoothQuant, OSL, AWQ, GPTQ, Dynamic Quant, etc. |
| **Quantization-Aware Training (QAT)** | Insert fake-quantization nodes during training so the model adapts to quantization loss | SimQAT, SLB, LSQ |
| **Experimental** | Research-stage advanced algorithms | OmniQuant |

By **quantization target**:

- **Weight-Only**: RTN (A16W8), AWQ (A16W4), GPTQ (A16W4)
- **Weight + Activation**: SmoothQuant (A8W8), OSL (A8W8), Dynamic Quant (A8dynW8)
- **Combination / Mixed-Precision**: A8W4 (layer-wise policies)
- **KVCache**: Static per-channel / Dynamic per-token INT8

The unified PTQ entry class is `PTQ` (in `mindspore_gs/ptq/ptq/quant.py`), configured via `PTQConfig` to compose and parameterize different algorithms.

---

## 2. Post-Training Quantization (PTQ) Algorithms

### 2.1 RoundToNearest (RTN)

**Principle:** The simplest PTQ method — round each floating-point weight to the nearest representable integer.

Core formulas:

$$scale = \frac{X_{float_{max}} - X_{float_{min}}}{X_{int_{max}} - X_{int_{min}}}$$

$$offset = round(X_{int_{max}} - \frac{X_{float_{max}}}{scale})$$

$$x_{int} = clamp(round(x_{float} \div scale) + offset;\ 0,\ 2^b-1)$$

At deployment, weights are dequantized back to floating-point:

$$X_{float} = (X_{int} - offset) \times scale$$

**Characteristics:**
- No calibration dataset required
- Fast and simple
- Only supports weight quantization (A16W8)
- Best for scenarios where moderate accuracy loss is acceptable

**Implementation:**
- Unified entry: `mindspore_gs/ptq/ptq/quant.py` → `PTQ`
- Legacy standalone: `mindspore_gs/ptq/round_to_nearest/round_to_nearest.py` → `RoundToNearest` (no longer evolving)
- Quant-parameter math: `mindspore_gs/ptq/basic_functions/basic_quant_func.py` → `cal_quantization_params`

**Configuration:**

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

**Principle:** LLMs with >6.8B parameters exhibit "systematic outliers with large magnitude" in activations, making activations hard to quantize. SmoothQuant applies a mathematically equivalent per-channel transformation that migrates part of the outliers from activations to weights:

$$Y = (X \cdot diag(s)^{-1}) \cdot (diag(s) \cdot W) = \hat{X} \cdot \hat{W}$$

where $s$ is a per-channel smooth scaling factor controlled by hyper-parameter $\alpha$:

$$s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$$

At $\alpha = 0.5$, quantization difficulty is balanced between activations and weights, enabling accurate A8W8 quantization.

**Characteristics:**
- Requires calibration dataset for activation statistics
- Suitable for A8W8 static quantization
- Uses a single global $\alpha$ — simple but may not be optimal per-layer

**Implementation:**
- Config enum: `mindspore_gs/ptq/ptq_config.py` → `OutliersSuppressionType.SMOOTH`
- Algo module: `mindspore_gs/ptq/algo_modules/` → `LinearSmoothQuant`
- Quant cell: `mindspore_gs/ptq/quant_cells/mindformers/` → `SmoothQuantLinearCell`
- Config dataclass: `mindspore_gs/ptq/ptq_config.py` → `SmoothQuantConfig` (with `alpha`)

**Configuration:**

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

**Principle:** Co-developed by Huawei Taylor Lab and the MindSpore team, OSL is a streamlined variant of OutlierSuppression+.

While SmoothQuant uses a single $\alpha = 0.5$ for the entire model, OSL performs a **grid search over $\alpha$ for every single matrix** in the network. Different network structures, decoder-layer positions, and matrix positions have different optimal $\alpha$ values. By finding the per-matrix optimum, OSL better suppresses activation outliers and boosts quantized-model accuracy.

**Characteristics:**
- Higher accuracy than global-$\alpha$ SmoothQuant
- Slightly longer calibration time due to per-matrix search
- Ideal for high-accuracy A8W8 scenarios

**Implementation:**
- Config enum: `mindspore_gs/ptq/ptq_config.py` → `OutliersSuppressionType.OUTLIER_SUPPRESSION_LITE`
- Quant cell: `mindspore_gs/ptq/quant_cells/mindformers/` → `SearchOutlierSuppressionLiteLinearCell`
- MindOne backend: `mindspore_gs/ptq/quant_cells/mindone/` → `OSLSmoothQuantLinearCell`

**Configuration:**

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

**Principle:** A more powerful outlier-handling method from the paper [Outlier Suppression+](https://arxiv.org/abs/2304.09145). Unlike SmoothQuant which only uses channel-wise scaling, OSP+ employs both channel-wise **scaling** and channel-wise **shifting** to manipulate activation distributions, providing a more effective solution for outlier suppression.

**Status:** Demo — not yet fully productionized.

**Implementation:**
- Config enum: `mindspore_gs/ptq/ptq_config.py` → `OutliersSuppressionType.OUTLIER_SUPPRESSION_PLUS`
- Quant cells: `mindspore_gs/ptq/quant_cells/mindformers/` → `OutlierSuppressionPlusLinearCell`, `OutlierSuppressionPlusSmoothLinearCell`
- HAL: `mindspore_gs/ptq/ptq/hal.py` → `QuantWithOutlierSuppressionPlus*`

---

### 2.5 AWQ

**Principle:** AWQ (Activation-Aware Weight Quantization) discovers that weights are not equally important — a small fraction (0.1%–1%) of "salient weights" critically impact LLM performance.

AWQ identifies salient weights via **activation magnitude** (channels with large activations indicate important weights), then **protects** them through scaling rather than skipping quantization. This avoids mixed data-type storage, preserving hardware efficiency.

Additionally, AWQ introduces **dynamic weight clipping**: an offline grid search finds optimal clipping ratios and scaling factors to further improve quantization accuracy.

Search space is controlled by `AWQConfig`:
- `duo_scaling`: whether to use both activation and weight to compute scale
- `smooth_alpha`: candidate $\alpha$ values for smooth search
- `weight_clip_ratio`: candidate clipping ratios

**Characteristics:**
- Suited for low-bit weight quantization (A16W4)
- Supports per-channel and per-group quantization
- Requires calibration dataset
- Hardware-friendly — no mixed-precision storage

**Implementation:**
- Config enum: `mindspore_gs/ptq/ptq_config.py` → `OutliersSuppressionType.AWQ`
- AWQ config: `mindspore_gs/ptq/ptq_config.py` → `AWQConfig`
- Algo module: `mindspore_gs/ptq/algo_modules/` → `LinearAWQ`
- Quant cell: `mindspore_gs/ptq/quant_cells/mindformers/` → `AWQSmoothLinearCell`

**Configuration (per-group):**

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

**Principle:** GPTQ (Gradient-based Post-Training Quantization) is an accelerated evolution of the OBD → OBS → OBC (OBQ) lineage.

Core idea:
1. Quantize weights column-by-column within each block
2. After each weight column is quantized, adjust remaining un-quantized weights using Hessian information to compensate for quantization-induced accuracy loss
3. Use `block_size` chunking for computational efficiency

Key parameters (`GPTQQuantConfig`):
- `block_size`: compensation block size (default 128)
- `desc_act`: whether to sort by Hessian-diagonal importance
- `damp_percent`: damping ratio for numerical stability
- `static_groups`: whether to pre-compute per-group quantization before recovery

**Characteristics:**
- Supports 8-bit and 4-bit weight quantization
- Used as "precision recovery" in the PTQ framework — combinable with outlier suppression methods
- High accuracy, but longer calibration time
- Supports per-channel and per-group granularity

**Implementation:**
- Config enum: `mindspore_gs/ptq/ptq_config.py` → `PrecisionRecovery.GPTQ`
- GPTQ config: `mindspore_gs/ptq/ptq_config.py` → `GPTQQuantConfig`
- Quant cell: `mindspore_gs/ptq/quant_cells/mindformers/` → `GptqWeightQuantLinearCell` (with `_apply_gptq`, `_gptq_precision_recovery`)
- Dynamic variant: `GptqDynamicQuantLinearCell`

**Configuration (per-group W4):**

```python
from mindspore import dtype as msdtype
from mindspore_gs.ptq import PTQConfig, PrecisionRecovery, QuantGranularity
from mindspore_gs.ptq.ptq_config import GPTQQuantConfig

algorithm_config = GPTQQuantConfig(
    desc_act=False, static_groups=False, damp_percent=0.1, block_size=128
)
ptq_config = PTQConfig(
    weight_quant_dtype=msdtype.qint4x2,
    act_quant_dtype=None,
    weight_quant_granularity=QuantGranularity.PER_GROUP,
    group_size=128,
    algo_args=algorithm_config,
    precision_recovery=PrecisionRecovery.GPTQ
)
```

---

### 2.7 Dynamic Quantization

**Principle:** Quantization parameters (scale, zero-point) are computed in real time during inference, requiring no offline calibration. Currently supports per-token dynamic quantization:

$$scale = \frac{row\_max(|X_{float}|)}{127}$$

$$x_{int} = round(x_{float} \div scale)$$

Each token gets its own quantization parameters, minimizing error.

**Characteristics:**
- No calibration dataset needed (only weight pre-quantization)
- Higher accuracy than static quantization
- Can be combined with SmoothQuant smooth parameters
- Supports both activation and KVCache dynamic quantization

**Implementation:**
- Config: `mindspore_gs/ptq/ptq_config.py` → `QuantGranularity.PER_TOKEN`
- Quant cells: `mindspore_gs/ptq/quant_cells/mindformers/` → dynamic quant wrappers (`linear_dynamic_quant_wrappers.py`)
- HAL: `mindspore_gs/ptq/ptq/hal.py` → dynamic quant paths

**Configuration (with Smooth):**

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

### 2.8 KVCache INT8

**Principle:** Quantize the KVCache to INT8 to reduce inference memory. Two modes:

- **Static per-channel**: Offline calibration computes per-channel quant parameters
- **Dynamic per-token**: Online per-token computation at inference time — no offline calibration needed

**Implementation:**
- Config: `mindspore_gs/ptq/ptq_config.py` → `kvcache_quant_dtype`, `kvcache_quant_granularity`
- Quant cells: `mindspore_gs/ptq/quant_cells/mindformers/` → KVCache wrappers (`kvcache_quant_wrappers.py`)

**Configuration (per-token dynamic KVCache):**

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

### 2.9 Combination Quantization — A8W4

**Principle:** Golden Stick supports layer-wise mixed-precision quantization. A8W4 is one such composite recipe. Example for DeepSeek-V3/R1:

- **Attention blocks**: OSL A8W8 quantization
- **Dense FFN blocks**: Dynamic A8W8 quantization
- **MoE blocks**: Activations with dynamic 8-bit per-token, weights compressed to 4-bit via per-group GPTQ

This recipe achieves ~70% weight-size reduction on DeepSeek-R1, fitting the model on a single server with accuracy drop within 1% on evaluation sets.

**Implementation:** Configure via `PTQConfig` combined with `layer_policies` (`OrderedDict`), where regex patterns map different layers to different `PTQConfig` instances. The `PTQ` class orchestrates execution.

**Configuration:**

```python
from mindspore import dtype as msdtype
from mindspore_gs.ptq import (PTQConfig, PTQMode, BackendTarget,
                              QuantGranularity, PrecisionRecovery,
                              GPTQQuantConfig)

gptq_config = GPTQQuantConfig(static_groups=True, desc_act=True)
ptq_config = PTQConfig(
    mode=PTQMode.QUANTIZE, backend=BackendTarget.ASCEND,
    weight_quant_dtype=msdtype.qint4x2, act_quant_dtype=msdtype.int8,
    weight_quant_granularity=QuantGranularity.PER_GROUP, group_size=64,
    algo_args=gptq_config,
    act_quant_granularity=QuantGranularity.PER_TOKEN,
    precision_recovery=PrecisionRecovery.GPTQ
)
```

---

### 2.10 FAQuant / FA3 (Demo)

**Principle:** A demo implementation of Flash Attention 3 calibration, designed for DeepSeek V3's MLA (Multi-Latent Attention) structure. It calibrates per-head quantization parameters for Q and KV in attention computation.

Core workflow:
1. Hook MLA's PagedAttention and InferAttention modules to capture intermediate activations
2. Compute per-head scale and offset for K_nope and absorbed Q_nope
3. Support both symmetric and asymmetric quantization
4. AllGather quant parameters across distributed ranks

**Implementation:**
- `mindspore_gs/ptq/faquant/faquant.py` → `FA3`, `FA3Config`
- `apply()` is a placeholder; main logic is in `observe()`

---

## 3. Quantization-Aware Training (QAT) Algorithms

> Note: QAT algorithms are marked as End of Life in Golden Stick — no longer actively evolving, but the code remains usable.

### 3.1 SimQAT

**Principle:** SimQAT (Simulated Quantization Aware Training) inserts fake quantization nodes into the network during training, based on Google's paper [Quantizing deep convolutional networks for efficient inference](https://arxiv.org/pdf/1806.08342.pdf).

Core mechanisms:
1. **Fake quantization nodes**: Find data distribution (min/max of parameters), simulate low-bit accuracy loss, and feed the loss to the optimizer via backpropagation
2. **BatchNorm folding**: Integrates BN parameters into weights during training, with weight calibration and normalization fused for better performance
3. **Training process**: Uses floating-point arithmetic with fake-quant nodes simulating quantization error

**Characteristics:**
- Supports asymmetric/symmetric, per-layer/per-channel
- 8-bit quantization
- GPU platform
- Suitable for LeNet, ResNet-50, etc.

**Implementation:**
- Entry: `mindspore_gs/quantization/simulated_quantization/simulated_quantization_aware_training.py` → `SimulatedQuantizationAwareTraining`
- Config: `simulated_quantization_config.py` → `SimulatedQuantizationConfig`
- Fake quantizers: `mindspore_gs/quantization/ops/`

**Usage:**

```python
from mindspore_gs import SimulatedQuantizationAwareTraining as SimQAT

algo = SimQAT()
quant_network = algo.apply(network)
```

---

### 3.2 SLB

**Principle:** SLB (Searching for Low-Bit Weights), developed by Huawei Noah's Ark Lab, proposes a weight-search approach that avoids inaccurate gradient estimation caused by non-differentiable quantization functions.

Core idea:
1. **Weight search**: For low-bit networks the set of valid weight values is small (e.g., {-1, +1} for 1-bit). SLB presets candidate quantized weights and defines a probability matrix over them
2. **Continuous relaxation**: Softmax distribution computes the probability of each candidate weight; training optimizes the probability matrix; the highest-probability value is selected as the quantized weight
3. **Temperature factor**: Gradually adjusting temperature $T$ steepens the Softmax distribution toward one-hot, maximizing confidence:

$$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

**Characteristics:**
- Supports ultra-low-bit quantization: 1-bit, 2-bit, 4-bit weights
- 8-bit activation quantization
- Significant advantage over traditional methods at very low bits
- Longer training time

**Implementation:**
- Entry: `mindspore_gs/quantization/slb/slb_quant_aware_training.py` → `SlbQuantAwareTraining`
- Fake quantizer: `slb_fake_quantizer.py` → `SlbFakeQuantizerPerLayer`
- Net policy: `slb_net_policy.py` → `SlbNetPolicy`

**Usage:**

```python
from mindspore_gs import SlbQuantAwareTraining as SlbQAT
from mindspore import QuantDtype

algo = SlbQAT()
algo.set_weight_quant_dtype(QuantDtype.INT1)
algo.set_act_quant_dtype(QuantDtype.INT8)
algo.set_enable_act_quant(True)
algo.set_epoch_size(100)
algo.set_t_start_val(1.0)
algo.set_t_start_time(0.2)
algo.set_t_end_time(0.6)
algo.set_t_factor(1.2)
quant_net = algo.apply(net)
```

---

### 3.3 LSQ

**Principle:** LSQ (Learned Step Size Quantization) extends SimQAT by making the quantization step size a learnable parameter optimized via backpropagation. Unlike SimQAT's fixed statistical quant parameters, LSQ jointly learns step sizes with network weights for higher accuracy.

**Characteristics:**
- Extends SimQAT
- Learnable step sizes for higher accuracy
- Requires symmetric quantization and narrow range
- Internal implementation — not exported in the public API

**Implementation:**
- Entry: `mindspore_gs/quantization/learned_step_size_quantization/learned_step_size_quantization_aware_training.py` → `LearnedStepSizeQuantizationAwareTraining` (subclass of SimQAT)
- Fake quantizers: `learned_step_size_fake_quantizers.py` → `LearnedStepSizeFakeQuantizerPerLayer`, `LearnedStepSizeFakeQuantizePerChannel`

---

## 4. Experimental Algorithms

### 4.1 OmniQuant

**Principle:** From the paper [OmniQuant](https://arxiv.org/abs/2308.13137) (University of Hong Kong), OmniQuant is a PTQ algorithm that minimizes block-wise quantization error via differentiable quantization.

Core components:

1. **Learnable Equivalent Transformation (LET)**: Inspired by SmoothQuant and OSP+, LET uses channel-wise scaling and shifting to manipulate activation distributions. Unlike SmoothQuant's hand-tuned parameters, LET's parameters are **learned** via gradient optimization

2. **Learnable Weight Clipping (LWC)**: Optimizes a clipping strength (two parameters controlling max/min value changes) to determine the optimal dynamic range for weights

3. **Block-wise quantization error minimization**: Trains quantization parameters block-by-block, with a two-part loss:
   - Comparison of dequantized output vs. full-precision I/O
   - Comparison of dequantized output vs. output from quantized previous layer
   
   This design effectively reduces block-level error and prevents error accumulation

**Implementation:**
- Entry: `mindspore_gs/experimental/omniquant/omniquant.py`
- Quant cell: `mindspore_gs/experimental/omniquant/oq_linear_wrappers.py` → `OqLinearWrapper` (with learnable `smoothscale`, `lowbound`, `upbound`)
- Config: `mindspore_gs/experimental/omniquant/run_llama2_7b_910b.yaml`

---

## 5. Comparison Summary

| Algorithm | Category | Quant Spec | Calibration | Training | Accuracy | Best For |
|-----------|----------|-----------|-------------|----------|----------|----------|
| **RTN** | PTQ | A16W8 | No | No | ★★ | Fast deployment, moderate accuracy |
| **SmoothQuant** | PTQ | A8W8 | Yes | No | ★★★ | Standard A8W8 |
| **OSL** | PTQ | A8W8 | Yes | No | ★★★★ | High-accuracy A8W8 |
| **OSP+** | PTQ | A8W8 | Yes | No | ★★★★ | Demo stage |
| **AWQ** | PTQ | A16W4 | Yes | No | ★★★★ | 4-bit weight quantization |
| **GPTQ** | PTQ | A16W4/W8 | Yes | No | ★★★★★ | High-accuracy weight quant / precision recovery |
| **Dynamic** | PTQ | A8dynW8 | Partial | No | ★★★★ | Online inference, higher accuracy |
| **KVCache INT8** | PTQ | KV8 | Optional | No | ★★★ | Reduce inference memory |
| **A8W4 Combo** | PTQ | A8W4 | Yes | No | ★★★★ | Maximum LLM compression |
| **SimQAT** | QAT | W8A8 | No | Yes | ★★★★ | CNNs / small models |
| **SLB** | QAT | W1/2/4+A8 | No | Yes | ★★★★★ | Ultra-low-bit quantization |
| **LSQ** | QAT | W8A8 | No | Yes | ★★★★★ | High-accuracy QAT with learnable steps |
| **OmniQuant** | Exp. | W8A8/A16 | Yes | Yes (params) | ★★★★★ | Research |

---

## 6. Source Code Layout

```
mindspore_gs/
├── ptq/                                    # Post-training quantization (actively developed)
│   ├── ptq/
│   │   ├── quant.py                        # PTQ class: unified entry, orchestrates all PTQ algos
│   │   ├── hal.py                          # Hardware adaptation layer (Ascend quant-op wrappers)
│   │   └── README.md                       # Detailed PTQ algorithm documentation
│   ├── ptq_config.py                       # PTQConfig, OutliersSuppressionType, GPTQQuantConfig, etc.
│   ├── context.py                          # InnerPTQConfig, PTQApproach internal context
│   ├── basic_functions/
│   │   └── basic_quant_func.py             # Core quant math (MinMax param calc, INT4 packing, etc.)
│   ├── algo_modules/                       # Pipeline modules (LinearSmoothQuant, LinearAWQ, etc.)
│   ├── quant_cells/
│   │   ├── mindformers/                    # MindFormers backend quant cells
│   │   └── mindone/                        # MindOne backend quant cells
│   ├── round_to_nearest/                   # Standalone RTN (no longer evolving)
│   ├── faquant/
│   │   └── faquant.py                      # FA3 demo
│   ├── network_helpers/                    # Network utility helpers
│   ├── models/                             # AutoQuantForCausalLM, BaseQuantForCausalLM
│   └── plugins/                            # Plugin loading for MindFormers/MindOne quant cells
│
├── quantization/                           # Quantization-aware training (End of Life)
│   ├── simulated_quantization/             # SimQAT
│   ├── slb/                                # SLB
│   ├── learned_step_size_quantization/     # LSQ
│   ├── ops/                                # Fake-quant operators
│   └── rewrite/                            # AST-level network rewriting
│
├── experimental/
│   └── omniquant/                          # OmniQuant experimental implementation
│
├── comp_algo.py                            # CompAlgo base class
├── common/                                 # Shared utilities (logging, validation, enums, etc.)
└── datasets/                               # Dataset utilities
```

---

## References

1. **SmoothQuant**: Xiao et al., "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models", ICML 2023. [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
2. **GPTQ**: Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", ICLR 2023. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
3. **AWQ**: Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", MLSys 2024. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
4. **OutlierSuppression+**: Wei et al., "Outlier Suppression+: Accurate Quantization of Large Language Models by Equivalent and Optimal Shifting and Scaling", 2023. [arXiv:2304.09145](https://arxiv.org/abs/2304.09145)
5. **SimQAT**: Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018.
6. **SLB**: Yang et al., "Searching for Low-Bit Weights in Quantized Neural Networks", NeurIPS 2020. [arXiv:2009.08695](https://arxiv.org/abs/2009.08695)
7. **LSQ**: Esser et al., "Learned Step Size Quantization", ICLR 2020. [arXiv:1902.08153](https://arxiv.org/abs/1902.08153)
8. **OmniQuant**: Shao et al., "OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models", 2023. [arXiv:2308.13137](https://arxiv.org/abs/2308.13137)
9. **White Paper**: Nagel et al., "A White Paper on Neural Network Quantization", 2021. [arXiv:2106.08295](https://arxiv.org/abs/2106.08295)
