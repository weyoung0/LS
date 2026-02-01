# LightStereo Horizon 版本实现

基于地平线 (Horizon Robotics) `horizon_plugin_pytorch` 框架的 LightStereo 量化友好实现。

## 与标准 PyTorch 版本的主要区别

### 1. 量化感知算子

| 标准 PyTorch | Horizon 版本 | 说明 |
|-------------|-------------|------|
| `torch.add` | `hpp.nn.quantized.FloatFunctional().add()` | 支持量化的加法 |
| `torch.mul` | `hpp.nn.quantized.FloatFunctional().mul()` | 支持量化的乘法 |
| `torch.mean` | `hpp.nn.quantized.FloatFunctional().mean()` | 支持量化的均值 |
| `torch.cat` | `hpp.nn.quantized.FloatFunctional().cat()` | 支持量化的拼接 |

### 2. 卷积模块

| 标准 PyTorch | Horizon 版本 | 说明 |
|-------------|-------------|------|
| `nn.Conv2d + nn.BatchNorm2d + nn.ReLU` | `ConvModule2d` | 融合卷积+BN+激活 |
| `nn.ConvTranspose2d` | `ConvTransposeModule2d` | 转置卷积模块 |
| `F.interpolate` | `hpp.nn.Interpolate` | 量化友好的插值 |

### 3. 关键模块实现对比

#### Cost Volume (成本体积)

**标准 PyTorch:**
```python
# 直接乘法 + 均值
cost_volume[:, i, :, i:] = (left * right).mean(dim=1)
```

**Horizon 版本:**
```python
# 使用 FloatFunctional 包装量化的乘法和均值
cost = self.gc_mul[i].mul(left, right)
tmp = self.gc_mean[i].mean(cost, dim=1, keepdim=True)
```

#### Inverted Residual Block

**标准 PyTorch:**
```python
feat = self.pwconv(x)   # Expand
feat = self.dwconv(feat)  # Depthwise
feat = self.pwliner(feat) # Project
if self.use_res_connect:
    return x + feat  # 普通加法
```

**Horizon 版本:**
```python
feat = self.pwconv(x)   # ConvModule2d
feat = self.dwconv(feat)  # ConvModule2d
feat = self.pwliner(feat) # ConvModule2d
if self.use_res_connect:
    feat = self.skip_add.add(feat, identity)  # 量化加法
```

#### Disparity Regression

**标准 PyTorch:**
```python
prob = F.softmax(cost, dim=1)
disp = torch.sum(prob * disp_values, dim=1, keepdim=True)
```

**Horizon 版本:**
```python
prob = self.softmax(cost)  # 带 min_sub_out 的 softmax
weighted = self.disp_mul_op.mul(prob, disp_values)
disp = self.disp_sum_op.sum(weighted, dim=1, keepdim=True)
```

### 4. 量化配置

每个模块都实现了 `set_qconfig()` 方法：

```python
def set_qconfig(self) -> None:
    from hat.utils import qconfig_manager
    from horizon_plugin_pytorch.dtype import qint16
    
    # 默认配置
    self.qconfig = qconfig_manager.get_default_qat_qconfig()
    
    # 高精度配置 (qint16)
    self.gc_mul.qconfig = qconfig_manager.get_qconfig(
        activation_qat_qkwargs={"dtype": qint16},
        activation_calibration_qkwargs={"dtype": qint16},
        activation_calibration_observer="mix",
    )
```

### 5. 模型注册

所有模块都使用 `@OBJECT_REGISTRY.register` 装饰器注册：

```python
from hat.registry import OBJECT_REGISTRY

@OBJECT_REGISTRY.register
class LightStereo(nn.Module):
    ...
```

这使得模块可以在 Horizon 的训练配置中通过名称引用。

### 6. FX 包装器

对于动态操作（如条件判断、循环内的索引等），使用 `@fx_wrap()` 装饰器：

```python
from hat.utils.model_helpers import fx_wrap

@fx_wrap()
def _aggregate_attention(self, attn: Tensor) -> Tensor:
    # 包含多个量化操作的逻辑
    attn_sum = self.add_ops[0].add(attn, attn_0)
    ...
    return attn_out
```

## 文件结构

```
stereo_horizon/
├── __init__.py          # 模块初始化与导出
├── cost_volume.py       # 成本体积构建 (CorrelationVolume)
├── aggregation.py       # 成本聚合模块 (MobileV2Residual, AttentionModule, Aggregation)
└── lightstereo.py       # 主网络架构 (LightStereo, DisparityRegression, ContextUpsample)
```

## 使用方法

### 基本用法

```python
from stereo_horizon import LightStereo_M

# 创建模型 (会自动注册到 Horizon 对象注册表)
model = LightStereo_M(bn_kwargs={'eps': 1e-5, 'momentum': 0.1})

# 设置量化配置 (用于 QAT)
model.set_qconfig()

# 前向传播
disp_pred = model(left_image, right_image, features_left)
```

### 在 Horizon 训练框架中使用

```python
# 在 YAML 配置文件中
model:
  type: LightStereo_M
  kwargs:
    bn_kwargs:
      eps: 1e-5
      momentum: 0.1
```

## 测试

```bash
python test_horizon.py
```

输出：
```
✓ CorrelationVolume test passed!
✓ MobileV2Residual test passed!
✓ AttentionModule test passed!
✓ Aggregation test passed!
✓ DisparityRegression test passed!
✓ ContextUpsample test passed!
✓ Full pipeline integration test passed!
```

## 量化特性

1. **QAT (Quantization Aware Training)**: 支持量化感知训练
2. **Calibration**: 支持后训练量化校准
3. **高精度模式**: 关键操作使用 qint16 保持精度
4. **算子融合**: Conv+BN+ReLU 自动融合

## 参考

- 参考文件: `/usr/local/lib/python3.10/dist-packages/hat/models/task_modules/stereonet/headplus.py`
- Horizon Plugin PyTorch 文档
- LightStereo 论文: "LightStereo: Channel Boost Is All You Need for Efficient 2D Cost Aggregation" (ICRA 2025)
