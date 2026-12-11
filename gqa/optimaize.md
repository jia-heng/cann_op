# GQA 算子优化进度与总结

## 总体进展对照

| # | 初始优化想法 | 状态 | 实测结果 / 说明 |
|---|---|---|---|
| 1 | **TLA pipeline 28 核利用率优化（c4 / c6）** | **已完成** | `c4` `57.65 → 36.58 µs` (**1.58x**，vs `al` **1.87x**)；`c6` `90.49 → 47.94 µs` (**1.89x**，vs `al` **2.23x**) |
| 2 | **c6 因果上三角裁剪与核间均衡** | **已完成** | `balanced` 将 `sb=0` 裁至 `SKV=128` 且 `sb=1` 跳过 `kv<128` 掩码；新增 4 分位裁剪 `q4`（28 核 23.0 vs 23.0 精确配平），按 `D` 自动分派（`D=256 bf16` 走 `balanced`，`D=128` 走 `q4`） |
| 3 | **TLA pipeline 内部指令与 DMA 细节** | **已完成 / 已验证取舍** | Stage 3 输出合并为单次 `(VM_, DD)` `store_ub_to_gm`（已生效）；`PipeUtilization` 瓶颈分析已建 `bench_local/prof_one.py`；2-row 展开收益在噪声内；`tla.simd` 无 `vrec`；`subview` L1 复用因分形布局/覆盖破坏精度已回滚 |
| 4 | **推广 `tla.pipeline` 到 c10 / c9 / c8（含 c1 / c20 & 守卫泛化）** | **已完成（超额）** | `c9` `36.18 → 22.36 µs` (**1.62x**)，`c10` `67.74 → 29.96 µs` (**2.26x**)，`c8` `44.43 → 31.81 µs` (**1.40x**)，额外完成 `c1` `8.95 → 7.12 µs` (**1.26x**) 与 `c20` `8.16 → 7.13 µs` (**1.14x**)；4 个模块守卫均已泛化支持 `bf16/fp16` 与同家族形状 |
| 5 | **`al` 路径（`gqa.py`）小形状与循环路径微调** | **待做** | 剥离 `n0 == 0`、`EVEN_S` 去 `tl.where(l_i > 0, ...)`、小形状 `SINGLE_KV` 分块/调度；建议拿到官方 20 例 `cases.csv`（尤其是弱项 id 2/3/5/7/18/19）后定向做 A/B |

---

## 最终验证汇总（`log/final_verify.log`）

- **7 个已知用例 Device 时间**：

| 用例 | 形状 / dtype / causal | 优化前 (µs) | 优化后 (µs) | 加速比 | 生效 Kernel | 精度 (`cos` / `nonfinite`) |
|---|---|---|---|---|---|---|
| **c1** | `B2 S128 Nq32 Nkv8 D128 fp16 causal` | 8.95 (`al`) | **7.12** | **1.26x** | `gqa_c20_pipe_balanced` (BM=32) | `0.99999994` / `0` |
| **c4** | `B4 S256 Nq64 Nkv8 D128 bf16 non-causal` | 57.65 (旧 pipe) / 68.4 (`al`) | **36.58** | **1.58x** (1.87x vs `al`) | `gqa_c4_pipe_balanced` | `0.99999726` / `0` |
| **c6** | `B2 S256 Nq128 Nkv8 D256 bf16 causal` | 90.49 (旧 pipe) / 106.7 (`al`) | **47.94** | **1.89x** (2.23x vs `al`) | `gqa_c6_pipe_balanced` | `0.99999756` / `0` |
| **c8** | `B2 S512 Nq32 Nkv8 D128 fp16 causal` | 44.43 (`al`) | **31.81** | **1.40x** | `gqa_c8_pipe_q4` (BM=32) | `0.99999988` / `0` |
| **c9** | `B2 S256 Nq64 Nkv8 D128 bf16 non-causal` | 36.18 (`al`) | **22.36** | **1.62x** | `gqa_c4_pipe_balanced` (SB=2) | `0.99999726` / `0` |
| **c10** | `B2 S256 Nq128 Nkv8 D128 bf16 causal` | 67.74 (`al`) | **29.96** | **2.26x** | `gqa_c6_pipe_q4` | `0.99999762` / `0` |
| **c20** | `B2 S128 Nq32 Nkv8 D128 bf16 causal` | 8.16 (`al`) / 9.67 (旧 pipe) | **7.13** | **1.14x** (1.36x vs 旧 pipe) | `gqa_c20_pipe_balanced` (BM=32) | `0.99999779` / `0` |

- **精度与边界回归**：10 用例精度（含 fp16 `104/109/110`）2 轮逐位稳定、`nonfinite=0`；18 个边界形状（`bench_local/edge_fp16.py`）全部通过。

---

## 逐项详细记录

### 1. TLA pipeline 28 核利用率优化（已完成）
- **原问题**：`_tla_env.py` 中 `split_programs(32)` 要求整除，导致 32 个逻辑 program 在 28 核上拆成 `grid=16, jobs=2`，12 核空转。
- **改动**：
  - `gqa_tla_c4_pipe.py` 新增 `gqa_c4_pipe_balanced`：Round 1 由 28 核各处理 1 个完整 program，Round 2 将剩余 4 个 program 按 7 路均分给 28 核（tile 级切分、流水线内零分支），单核负载由 64 m-tile 降至 37 m-tile。
  - `gqa_tla_c6_pipe.py` / `gqa_tla_c8_pipe.py` / `gqa_tla_c20_pipe.py` 全部采用 28 核满载调度。

### 2. 因果上三角裁剪与核间均衡（已完成）
- **2 段裁剪（`balanced`）**：0..15 核处理 `sb=1`（全宽 KV，跳过前半段恒有效 `vcmp/vsel`），16..27 核分摊 16 个 `sb=0`（裁半到 `SKV_H = SKV/2`）。在 `c6 (D=256)` 和 `c1/c20 (S=128)` 上为最优方案。
- **4 分位裁剪（`q4`）**：按 `SKV = 1/4, 2/4, 3/4, 4/4` 四段裁剪并配平 28 核（23.0 vs 23.0 单位，99.4% 均衡度）。在 `c10 (S=256, D=128)` 和 `c8 (S=512, D=128)` 上实测最优。

### 3. TLA pipeline 内部指令与 DMA 细节（已完成 / 已记录踩坑）
- **已合入有效优化**：Stage 3 在 `GROUPM_ == 1` 下将两次 `(16, DD)` 的 `store_ub_to_gm` 合并为单次 `(VM_, DD)`；`c20` 实测 `BM=32`（7.14 µs）优于 `BM=64`（7.39 µs）。
- **已实测无收益 / 踩坑项**：
  - `c4/c9` Softmax & Out 2-row 展开实测 `36.80 vs 36.73 µs`、`22.28 vs 22.39 µs`，无显著收益；
  - `tla.simd` 不提供 `vrec`，保持 `vdiv`；
  - **踩坑（已回滚）**：在 `q4` 中对循环外 L1 buffer（`(DKB, NKB, 16, 16)`）沿 `NKB` 维做 `tla.subview` 复用导致 `cos` 掉到 `0.16~0.20`（~56% 元素错，证据保留在 `log/q4_subview_bm64.log`），已全部回滚为独立 `tla.alloc`。

### 4. `tla.pipeline` 推广与守卫泛化（已完成）
- `gqa_tla_c4_pipe.py`：非因果 `SKV=256`、`D∈{128,256}`、`S%64==0`、`bf16/fp16`，自动选择 `sb∈{1,2,4}`。
- `gqa_tla_c6_pipe.py`：因果 `S=SKV=256`、`D∈{128,256}`、`bf16/fp16`（`D>=256 bf16` 走 `balanced`，其余走 `q4`）。
- `gqa_tla_c8_pipe.py`：因果 `S=SKV=512`、`D=128`、`bf16/fp16`（`q4`）。
- `gqa_tla_c20_pipe.py`：因果 `S=SKV=128`、`D=128`、`bf16/fp16`（`balanced`, `BM=32`），已在 `gqa.py` 中默认开启（`_ENABLE_C20_PIPE = True`）。

### 5. 后续待做：`al` 路径（`gqa.py`）与未知形状优化
- [ ] `gqa.py` 循环路径剥离 `n0 == 0` 消除每轮分支与冗余初始化；
- [ ] `EVEN_S` 时省掉 `tl.where(l_i > 0, ...)`；
- [ ] 获取官方 `cases.csv` 后，针对弱项（原榜单 id 2 / 3 / 5 / 7 / 18 / 19，加速比 0.40~0.67）分析是 `al` 路径 `SINGLE_KV` 分块调优还是新增对应形状的 `tla.pipeline` kernel。
