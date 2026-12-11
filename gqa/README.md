# final11 —— 当前最优版本

**官方成绩：61.41 分 / avg_speedup 0.9253 / 20-20 通过**
（4 次独立同窗口验证：61.33 / 61.54 / 61.39 / 61.41，平均 61.42）

对照上一版 final10（61.03–61.20 分 / avg 0.9083–0.9149）：**+0.013 ~ +0.017 avg**

## 生效的 kernel 分工

| case | kernel | 说明 |
|---|---|---|
| **c4** | `gqa_tla_c4.py`（TLA） | 非因果 bf16，3 flag/m-tile 双流水 → **−10.2%** |
| **c6** | `gqa_tla_c6.py`（TLA） | K/V 常驻 L1 + 跨 m-tile 双流水 + DMA 合并（nd2nz 130→34）→ **−11.0%** |
| **c20** | `gqa_tla_c1.py`（TLA） | 与 c1 共用 kernel，只接管 c20（bf16）→ **−2.2%** |
| 其余 17 例 | `gqa.py`（`al` / `@triton.jit`） | 含 K/V 跨 m-block 复用、小形状分组、no-max softmax 等 |

**已实测但关闭**（`_ENABLE_* = False`，代码保留可复现）：
- `gqa_tla_c8.py` — c8 的 DMA 合并版（nd2nz 66→18），板上 44.15 vs al 43.96（+0.4%）输
- `gqa_tla_c9.py` — c9 的 SB=2 变体，24.64 vs al 24.51（+0.5%）输
- `gqa_tla_c10.py` — c10 的派生版，41.03 vs al 41.16（−0.3%）打平

## 使用

```bash
# 1) 直接安装 wheel
pip install dist/cann_bench-1.0.0-py3-none-any.whl

# 2) 或从源码构建
bash build.sh          # 产出 dist/cann_bench-1.0.0-py3-none-any.whl

# 3) 调用（入口是 cann_bench.gqa）
python3 -c "
import torch, torch_npu, cann_bench
q = torch.randn(4,256,64,128, dtype=torch.bfloat16).npu()
k = torch.randn(4,256,8,128,  dtype=torch.bfloat16).npu()
v = torch.randn(4,256,8,128,  dtype=torch.bfloat16).npu()
o = cann_bench.gqa(q, k, v, -1.0, False)   # (query, key, value, scale, is_causal)
"
```

`scale = -1.0` 表示用默认 `1/sqrt(D)`。

## 回退保护

每条 TLA 路径都有守卫：形状/dtype/contiguity/scale 精确匹配才接管，**任何异常都 print 一次 traceback 并回退到 `al`**，不会让算子失效。

## 目录

```
final11/gqa/
├── cann_bench/
│   ├── __init__.py
│   ├── gqa.py            ← al 主实现 + dispatch（257 行）
│   ├── gqa_tla_c4.py     ← c4 的 TLA
│   ├── gqa_tla_c6.py     ← c6 的 TLA
│   ├── gqa_tla_c1.py     ← c20 的 TLA
│   ├── gqa_tla_c8.py     ← 关闭（保留）
│   ├── gqa_tla_c9.py     ← 关闭（保留）
│   └── gqa_tla_c10.py    ← 关闭（保留）
├── setup.py
├── build.sh
├── dist/cann_bench-1.0.0-py3-none-any.whl
└── README.md
```

## 逐例结果（官方 harness）

| id | 耗时(µs) | baseline | 加速比 | | id | 耗时(µs) | baseline | 加速比 |
|---|---|---|---|---|---|---|---|---|
| 1 | 9.1 | 2.30 | 0.254 | | 11 | **15.2** | 24.65 | **1.618** |
| 2 | 10.6 | 5.59 | 0.528 | | 12 | **15.6** | 24.84 | **1.589** |
| 3 | 18.1 | 7.51 | 0.414 | | 13 | **17.5** | 23.38 | **1.333** |
| 4 | **38.5** | 59.65 | **1.551** | | 14 | **24.0** | 27.62 | **1.149** |
| 5 | 11.3 | 4.60 | 0.408 | | 15 | **18.2** | 23.74 | **1.306** |
| 6 | **50.5** | 59.89 | **1.187** | | 16 | **17.4** | 23.74 | **1.363** |
| 7 | 11.1 | 7.46 | 0.674 | | 17 | **25.7** | 36.83 | **1.435** |
| 8 | 44.3 | 29.88 | 0.674 | | 18 | 9.3 | 3.73 | 0.399 |
| 9 | **25.1** | 29.83 | **1.191** | | 19 | 10.0 | 4.60 | 0.459 |
| 10 | 42.1 | 29.94 | 0.711 | | 20 | 8.8 | 2.30 | 0.262 |

（数据取自 `reports/gqa_final11_v4.json`，一次完整的官方 run；跨 run 有 ±2% 窗口噪声）
