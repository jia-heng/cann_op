# final11 —— 当前最优版本

**官方成绩：61.41 分 / avg_speedup 0.9253 / 20-20 通过**
（4 次独立同窗口验证：61.33 / 61.54 / 61.39 / 61.41，平均 61.42）

对照上一版 final10（61.03–61.20 分 / avg 0.9083–0.9149）：**+0.013 ~ +0.017 avg**

> **2026-12-08/09 的改动尚未跑官方 harness**（本机没有 harness 和 cases.csv），下面的
> 数字都是 `bench_local/devtime.py` / `bench_local/prof_one.py` 的 profiler device 时间，
> 与官方口径对得上（c8：本地 44.2 µs vs 官方 44.3；c4：57.7 vs 57.8；c6：91.0 vs 90.7）。
>
> **12-08**：1. 修 fp16 在动态 task 循环里被编译错（c1 等 fp16 用例原本输出是垃圾，见下）；
> 2. 移除 m-block 分组 —— 单块 KV 的形状快 10~22%。
>
> **12-09**：把 TLA kernel 的 grid 从「`split_programs` 拆成 16 核跑两轮」改成摊满 28 核
> （`*_balanced`），因果形状再叠 n-block 剪枝；新增 `gqa_tla_c8_pipe.py`；c20 的 pipeline
> 版用 `BM=32` 重新打开。7 个已知形状全部由 TLA kernel 接管，对 `al` 的加速 1.12x ~ 2.26x。
>
> 已知形状的 device 时间（对 `al`）：
>
> | 用例 | al | 现在 | 加速 |
> |---|---|---|---|
> | c1 | 8.84 | **7.12** | 1.24x |
> | c20 | 8.00 | **7.13** | 1.12x |
> | c9 | 36.18 | **22.36** | 1.62x |
> | c10 | 67.74 | **29.96** | 2.26x |
> | c8 | 44.43 | **31.81** | 1.40x |
> | c4 | 68.46 | **36.58** | 1.87x |
> | c6 | 106.7 | **47.94** | 2.23x |
>
> 这是对 `al` 的加速，**不是**分数；官方算的是对 baseline 的逐例加速比再平均，而 `cN`
> 和官方 case id 对不上（见末节）。验证：10 个用例 × 2 次精度全过且逐次确定性一致
> （`bench_local/accuracy.py 2`），边界形状 18/18 过（`bench_local/edge_fp16.py`）。

## 生效的 kernel 分工

> **2026-12-06 适配 triton-ascend `3.6.0+dev20261202`**：三个生效 kernel 已改写到
> `tla.pipeline`，手写 flag 版全部停用（原因见下节）。
>
> **2026-12-08 修订**：下表的 µs 是 profiler 的 **device 时间**（device 6）。此前这一列是
> wall-clock，而本机 wall-clock 有 ~45 µs 的 Python 下发地板（case 20 的同一个 kernel：
> wall 45.3 µs vs device 9.6 µs），两个 kernel 的 wall 之差并不等于 device 之差，所以旧的
> 倍数不可用。
>
> **2026-12-09 修订**：四个 pipeline kernel 各覆盖多个形状，c20 的 pipeline 版重新启用。

| 用例 | kernel 实例 | device µs | 对 al | 说明 |
|---|---|---|---|---|
| **c4** | `gqa_c4_pipe_balanced` | 36.58 | 1.87x | 非因果 bf16，`C4_SHAPES` 含 c4/c9 |
| **c9** | `gqa_c4_pipe_balanced` | 22.36 | 1.62x | 同一个 kernel，`B=2` |
| **c6** | `gqa_c6_pipe_balanced` | 47.94 | 2.23x | 因果 bf16 `D=256`，K/V 常驻 L1 + DMA 合并（nd2nz 130→34） |
| **c10** | `gqa_c6_pipe_q4` | 29.96 | 2.26x | 因果 bf16 `D=128`，n 方向四分 |
| **c8** | `gqa_c8_pipe_q4` | 31.81 | 1.40x | 因果 fp16 `S=512` |
| **c1** | `gqa_c20_pipe_balanced` `BM=32` | 7.12 | 1.24x | 因果 fp16 `S=128` |
| **c20** | `gqa_c20_pipe_balanced` `BM=32` | 7.13 | 1.12x | 同一个 kernel 的 bf16 分支 |
| 其余 13 例 | `gqa.py`（`al` / `@triton.jit`） | — | — | no-max softmax、单块 KV、行方向因果 shift；m-block 分组已移除 |

`gqa_tla_c6_pipe.py` 里 `q4` 和 `balanced` 两条路都保留，默认按 `D` 选：

```python
mode = _os.environ.get("GQA_C6_MODE") or ("balanced" if D >= 256 else "q4")
```

q4 把 n 方向切成 4 份，`aic_mte2_ratio` 从 0.283 升到 0.37，搬运变多，只有带宽有余量时才划算。
实测（各 3 次，抖动 ±0.05 µs）：`D=256` q4 48.28/48.26/48.28 vs balanced 47.51/47.56/47.50；
`D=128` q4 29.92/30.02/29.97 vs balanced 31.81/31.85/31.72。即 q4 在 `D=256` 输 1.6%、在
`D=128` 赢 5.7%。`GQA_C6_MODE=q4|balanced|old` 可覆盖。

c20 的 `BM`：32 → 7.14 µs，64 → 7.39 µs，取 32（`GQA_C20_BM` 可覆盖）。

手写 flag 版（`gqa_tla_c4.py` / `gqa_tla_c6.py` / `gqa_tla_c1.py` / `gqa_tla_c8.py` /
`gqa_tla_c9.py` / `gqa_tla_c10.py`）**代码保留**，但在新版 wheel 上由
`cann_bench/_tla_env.py` 自动判定不可用，不会被 launch。

## 为什么必须改写（不是调参能解决的）

triton-ascend `531e954c8`（"[TLA](feat) Infer sync options"，2026-11-19）新增
`triton/language/extra/tla/_options.py`。此前 `disable-hivm-auto-inject-sync` 这个开关
在仓里根本不存在（在 base `f1997518`，2026-11-18 上 grep 不到），即 intra-core 同步**无
条件由编译器注入**。改动之后，kernel 里只要出现**一个** `SetFlagOp`/`WaitFlagOp`，
`infer_sync_options` 就会追加 `--disable-hivm-auto-inject-sync=true`，把自动注入整体关
掉，并且显式禁止混用：

```python
if manual_intra and intra is False:
    raise ValueError("TLA cannot combine handwritten and automatic intra-core synchronization")
```

这几个 kernel 只手写了热路径上的 flag，其余 intra-core 依赖一直靠编译器补，所以在新版上
会死锁（`aicore timeout`）。最小复现（同一 kernel，只差那四行手写 flag）：

| 变体 | 手写 intra-core flag | 结果 |
|---|---|---|
| `cube_gm` | 有 | HANG (rc=124) |
| `cube_gm_autosync` | 无（其余完全相同） | PASS, 1.399e-07 |
| `rowsplit`（= c4 的用法） | 有 | HANG |
| `rowsplit_autosync` | 无 | PASS, 1.399e-07 |

`tla.pipeline` 正是官方替代品，`infer_sync_options` 里写着它 "owns synchronization and
buffer rotation"：手写的 `t`/`t-1`/`t-2` 相位错位恰好就是文档里的
"Stage s executes logical iteration n-s at tick n"，even/odd 双缓冲则由编译器对**循环体
内** `tla.alloc` 的自动多版本替代。

## 一个新版的 grid 限制（改写时踩到的）

`@tla.jit` 的 mix kernel 在新版上**最多只跑 `cube_core_num` 个 block，且不会生成
AutoBlockify 的 block 循环**：同一张 28 核卡上，`@triton.jit` 的 grid=40 全部覆盖，而
TLA kernel 只执行 block 0..27，尾部 block 静默丢弃（c4 的 grid 本来是 `B*NKV=32`，
于是最后 4 个 program 的输出整块没写）。launcher 侧的来源是
`launcher_args.h` 的 `physicalBlocks = min(logicalBlocks, physical_blocks)`（AutoBlockify
现在是固定策略，`_is_auto_map_parallel_blocks_enabled()` 直接 `return True`）。

对策：`cann_bench/_tla_env.py` 的 `split_programs()` 把逻辑 program 数拆成
`(grid, jobs)`，`grid <= cube_core_num`，kernel 内自己用 `tl.static_range(JOBS_)` 走完
自己那几个 program。c4 是 32 → `(16, 2)`。

> **2026-12-09 更正**：这里原先写着「注意这不损失性能：32 个 block 落在 28 核上本来也要
> 跑两轮」——**错了，而且是这一版最大的单项损失**。`(16, 2)` 让 28 核里只有 16 个在干活，
> 另外 12 个全程空闲；正确的做法是把 32 个逻辑 task 摊到 28 核上（尾部核少做一点）。
> 实测（`GQA_C4_OLD_GRID=1` / `GQA_C6_OLD_GRID=1` 可复现旧形态）：
>
> | kernel | 16 核两轮 | 摊满 28 核 | 加速 |
> |---|---|---|---|
> | c4 | 57.65 | **36.73** | 1.57x |
> | c6 | 90.49 | **47.52** | 1.90x |
>
> c6 超过 28/16=1.75 的部分来自同时加上的 n-block 因果剪枝。精度不变（c4 off-by 都是
> 3591/8388608，c6 都是 165409/16777216）。

**已实测但关闭**（`_ENABLE_* = False`，代码保留可复现）：
- `gqa_tla_c8.py` — c8 的 DMA 合并版（nd2nz 66→18），板上 44.15 vs al 43.96（+0.4%）输
- `gqa_tla_c9.py` — c9 的 SB=2 变体，24.64 vs al 24.51（+0.5%）输
- `gqa_tla_c10.py` — c10 的派生版，41.03 vs al 41.16（−0.3%）打平

这三个都是手写 flag 版，现在已被 `gqa_tla_c8_pipe.py` / `gqa_tla_c4_pipe.py`（c9）/
`gqa_tla_c6_pipe.py`（c10）取代，新版分别是 31.81 / 22.36 / 29.96 µs。

## 两个会让测量静默作废的坑（2026-12-09）

**1. `source /data/jianheng/export.sh` 会让 TLA kernel 编译失败。** 它把
`/data/jianheng/.flagtree/ascend/llvm-*/bin` 插到 PATH 最前面，那套上游 LLVM 的 `ld.lld`
不认识 `aicorelinux` emulation：

```
ld.lld: error: unknown emulation: aicorelinux
error: Failed to compile BiShengLIR for device
[gqa_tla_c4_pipe] TLA path failed, falling back to al: MLIRCompilationError
```

守卫于是回退到 `al`，而脚本照样打印一个看着正常的数字——第一次 c4 A/B 两边都是 68.5 µs，
就是因为两边测的都是 `al`。那套 LLVM 是**构建** flagtree/triton 用的（`LLVM_SYSPATH`、
`CC`/`CXX`），不该出现在跑 kernel 的 PATH 上。逐条命令的修法：

```bash
source /data/jianheng/export.sh
export PATH=/data/jianheng/Ascend/921/cann-9.2.1/bin:$PATH   # 把 CANN 的 ld.lld 顶回来
```

判别方法：看 profiler 里的 kernel 名。出现 `_gqa_kernel` 就是回退了，TLA 路径根本没跑。

**2. 循环体外 alloc 上切出来的 subview 不能跨 tick 复用。** 为省一次 K/V 加载而复用
subview 的那一版，三个 q4 kernel 同时出错，且错得一模一样（~56% 元素超差，`nonfinite=0`）：

| kernel | 复用版 cos | 回滚后 cos |
|---|---|---|
| c6 q4 | 0.160 | 0.99999756 |
| c10 q4 | 0.202 | 0.99999762 |
| c8 q4 | 0.195 | 0.99999988 |

原因就是上一节那句话的反面：`tla.pipeline` 的 even/odd 多版本只对**循环体内**的
`tla.alloc` 生效，从循环体外的 alloc 切出来的 subview 编译器不会做轮转，于是下一 tick 的
写覆盖了上一 tick 还没消费完的数据。换来的只有 0.2 µs（c10 29.86 vs 30.06），已回滚。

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

## 已修：`al` 路径的 fp16 在动态 task 循环里被编译错（2026-12-08）

原来记成「fp16 非因果出少量 NaN，疑似输出有元素没被写」。实际问题要严重得多：**在
`3.6.0+dev20261202` 上，fp16 的 `tl.dot` 链只要位于一个动态 trip count 的
`range()` 循环体内，结果就是垃圾**，对 fp32 参考的 cos 只有 0.002~0.26，且每次运行都
不同。之所以之前只看到「少量 NaN」，是因为 `torch.empty_like` 的残留里只有一部分恰好是
NaN；把输出预填 0 再和参考比，才看出 60% 以上的元素超差。

| 用例 | 修前 cos（3 次） | 修后 cos |
|---|---|---|
| c1 B2 S128 Nq32 Nkv8 D128 fp16 因果 | 0.0017 / 0.211 / 0.237 | 0.99999994 |
| B4 S256 Nq64 Nkv8 D128 fp16 非因果 | 0.889 / 0.890 / 0.892 | 0.99999988 |
| B2 S256 Nq64 Nkv8 D128 fp16 非因果 | 0.877 / 0.873 / 0.878 | 1.0000000 |
| B2 S256 Nq128 Nkv8 D128 fp16 因果 | 0.684 / 0.660 / 0.681 | 1.0000000 |
| 以上形状的 bf16 | 0.999997（正常） | 不变 |

定位过程（`bench_local/bisect_single.py`，逐步剥离）：

| 变体 | fp16 | bf16 |
|---|---|---|
| 完整 SINGLE_KV 体，**无** task 循环 | cos 1.000000 | 0.999998 |
| 同一个体，外面套 `for task in range(pid, TT, NC)` | **cos ~0** | 0.999998 |
| 同上，但 `grid == TT`（循环体只执行一次） | **cos ~0** | 0.999998 |
| `tl.trans` 位置、是否预归一化、`tl.dot` 是否带 accumulator | 都无关 | — |

也就是说：和 trip count 无关，循环**存在**就错；三张卡（4/5/6）都复现；`num_stages`
/ `num_warps` 都挡不住；`tl.static_range` 展开会因 UB 分配过大而编译失败。

**修法**：`_gqa_kernel` 把循环体抽成 `@triton.jit` 设备函数 `_gqa_task`，再用 constexpr
`TASK_LOOP` 选形态——bf16 保持原来的持久化循环（codegen 不变，已验证 bf16 误差计数逐个
相同），fp16 走 `grid == total_tasks`、每个 program 只做一个 task 的无循环形态，由硬件
block 循环负责分发。c1 顺带从 9.69 µs 快到 8.95 µs。

边界形状已验证（`bench_local/edge_fp16.py`，fp16/bf16 各 9 个）：2048 个 block 的大
grid、`S=1` decode、`G=12`/`G=5` 非 2 幂、`S=100` 非整除、`D=64`/`D=256` 全部 cos ≥ 0.999。

## 已移除：m-block 分组（K/V 跨 m-block 复用）

把同一个 `(b, kh)` 的连续 m-block 收进一个 task、让 K/V 只搬一次，在旧环境上是收益；在
这个 wheel 上**是 10~22% 的负优化**，而对没走到分组的形状完全中性。profiler device 时间
（bf16，分组 → `M_PER=1`）：

| shape | 分组 | M_PER=1 |
|---|---|---|
| B2 S128 Nq32 D128 Skv128 因果 | 10.44 | **8.19** |
| B2 S128 Nq32 D128 Skv128 非因果 | 9.94 | **8.08** |
| B1 S128 Nq32 D128 Skv128 因果 | 7.91 | **6.61** |
| B2 S256 Nq64 D128 Skv256 | 40.49 | **36.78** |
| B2 S256 Nq128 D128 Skv256 | 75.65 | **67.31** |
| B4 S256 Nq64 D128 Skv256 | 75.69 | **72.24** |
| S≥512 / D=256（本来就 M_PER=1） | — | ±0.5% |

细粒度 task 在核间摊得更平，收益超过省下的 K/V DMA。kernel 里 `M_PER > 1` 的分支保留，
`GQA_M_PER=<n>` 可以重新打开复测（`bench_local/sweep_modes.py` 把 `M_PER` 和 grid 形态
分开测，两者的影响是独立的：grid 形态本身只值 ±2%）。

## 目录

```
final11/gqa/
├── cann_bench/
│   ├── __init__.py
│   ├── gqa.py                ← al 主实现 + dispatch
│   ├── _tla_env.py           ← 同步模型探测 + grid 拆分（split_programs）
│   ├── gqa_tla_c4_pipe.py    ← c4 + c9，生效（tla.pipeline）
│   ├── gqa_tla_c6_pipe.py    ← c6 + c10，生效（balanced / q4 两条路，按 D 选）
│   ├── gqa_tla_c8_pipe.py    ← c8，生效（q4）
│   ├── gqa_tla_c20_pipe.py   ← c1 + c20，生效（BM=32）
│   ├── gqa_tla_c4.py         ← c4 手写 flag 版，新版 wheel 上自动停用（保留）
│   ├── gqa_tla_c6.py         ← c6 手写 flag 版，同上
│   ├── gqa_tla_c1.py         ← c1/c20 手写 flag 版，同上
│   ├── gqa_tla_c8.py         ← 关闭（保留）
│   ├── gqa_tla_c9.py         ← 关闭（保留）
│   └── gqa_tla_c10.py        ← 关闭（保留）
├── bench_local/              ← 本地测量与定位脚本（不打进 wheel）
│   ├── devtime.py            ← profiler device 时间，和官方口径一致
│   ├── accuracy.py           ← 逐例对 fp32 参考比对（输出预填 0）
│   ├── edge_fp16.py          ← 边界形状回归（大 grid / decode / 非 2 幂 G / 非整除 S）
│   ├── bisect_single.py      ← fp16 动态循环误编译的最小复现
│   ├── prof_one.py           ← 单用例 profile：精度 + device 时间 + 流水利用率
│   ├── sweep_modes.py        ← M_PER 与 grid 形态分开 A/B
│   └── sweep_config.py       ← 单形状的分块扫描（覆盖 _pick_config）
├── log/                      ← A/B 与验证日志（c4_ab_fixpath / c6_ab / final_verify 等）
├── setup.py
├── build.sh
├── dist/cann_bench-1.0.0-py3-none-any.whl
└── README.md
```

本地测量的两个坑：
- **wall-clock 不可用**：本机每次调用有 ~45 µs 的 Python + 下发地板，c20 的 kernel
  wall 45.3 µs / device 9.6 µs。要比 kernel 就用 `devtime.py`。
- **不要用 device 侧 `fill_` 预填输出来数「没被写的元素」**：`out.fill_(nan)` 和 kernel
  的写入会互相干扰，会报出 ~10% 的假丢写（host 侧 `torch.full(...).npu()` 则是 0）。
  判断正确性直接和参考比对。

## 逐例结果（官方 harness，2026-12-08 改动**之前**）

> 这张表是 61.41 分那次 run，**不含**上面三项改动。改动后的已知形状（c1/c20 及两个
> B2 S256 形状）device 时间降了 8~11%，c1 还从「输出是垃圾」变成正确，所以第 1、20 行
> 和若干未知 id 的行会变好；其余行应当不变。要更新这张表需要官方 harness 和
> `cases.csv`，本机都没有。
>
> 另外 **`cN` 文件名不等于这里的 id**：按文件名假设的 c9/c10 形状本地测出 40.4 / 75.9 µs，
> 而第 9/10 行是 25.1 / 42.1 µs，对不上。下次要定向优化弱行（2/3/5/7/18/19，加速比
> 0.40~0.67）必须先拿到真实的 20 个形状。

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
