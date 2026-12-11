# GQA 算子优化经验总结

记录 2026-12-08/09 两天在 Ascend950DT（28 cube 核）上优化这个 GQA/flash-attention 算子
得到的结论。所有 µs 都是 profiler 的 **device 时间**（`bench_local/prof_one.py`，device 6），
不是 wall-clock —— 原因见「测量方法」一节。

`optimaize.md` 是动工前的提案清单，这份是事后的复盘：哪些猜对了、哪些是负优化、哪些坑
会让测量本身失效。

---

## 1. 收益从哪来

7 个已知形状，从通用 `al` 路径（`@triton.jit`）换到 `tla.pipeline` 专用 kernel：

| 用例 | 形状 | al | 现在 | 加速 |
|---|---|---|---|---|
| c1 | B2 S128 Nq32 Nkv8 D128 fp16 因果 | 8.84 | 7.12 | 1.24x |
| c20 | 同上但 bf16 | 8.00 | 7.13 | 1.12x |
| c9 | B2 S256 Nq64 Nkv8 D128 bf16 非因果 | 36.18 | 22.36 | 1.62x |
| c10 | B2 S256 Nq128 Nkv8 D128 bf16 因果 | 67.74 | 29.96 | 2.26x |
| c8 | B2 S512 Nq32 Nkv8 D128 fp16 因果 | 44.43 | 31.81 | 1.40x |
| c4 | B4 S256 Nq64 Nkv8 D128 bf16 非因果 | 68.46 | 36.58 | 1.87x |
| c6 | B2 S256 Nq128 Nkv8 D256 bf16 因果 | 106.7 | 47.94 | 2.23x |

形状越大收益越大，最小的两例只有 1.1~1.2x —— 它们已经撞到下发地板（见第 6 节）。

---

## 2. 真正有效的优化（按收益排序）

### 2.1 核利用率 ≫ 单核效率

**这一项的收益超过其余所有项之和。** c4 1.57x、c6 1.90x，仅来自换 grid 形态。

`_tla_env.py` 的 `split_programs(32)` 要求整除，把 32 个逻辑 program 拆成
`grid=16, jobs=2`，于是 28 核里 12 个（43%）全程空闲，16 个工作核各跑 2 轮。原 README 写
着「这不损失性能：32 个 block 落在 28 核上本来也要跑两轮」——**这句话是错的**。两轮的代价
不是「28 核各跑 2 轮」而是「16 核各跑 2 轮」，差了 1.75 倍的并行度。

改法是放弃「一个 `(b, kh)` 或 `sb` 是不可拆原子 job」的前提，把 m-tile 级的任务摊到 28 核
（尾部核少做一点），即各 kernel 的 `*_balanced` 形态。`GQA_C4_OLD_GRID=1` /
`GQA_C6_OLD_GRID=1` 可以复现旧形态做 A/B：

| kernel | 16 核两轮 | 摊满 28 核 |
|---|---|---|
| c4 | 57.65 | **36.73** |
| c6 | 90.49 | **47.52** |

代价是多出一点 K/V 重复加载，但远不足以抵消并行度。**教训：先看有多少核在干活，再去
抠单核的指令和流水。** profiler 的 `aic_mac_ratio` 是「工作核上 Cube 的占空比」，空闲核不
在分母里，所以利用率高不代表机器没闲着——这个指标会骗人。

### 2.2 因果形状跳过被 mask 的 n-block

c6 的 1.90x 里超过 28/16=1.75 的那部分来自这个。`SB=2` 切分 S=256 时，`sb=0`（s=0..127）
的后半段 K/V（128..255）全被 mask 掉，但旧版仍完整加载 256 行、完整做 QK/PV matmul、并在
softmax 里对后两个 quarter 跑全套 `vcmp`/`vsel`/`vexp`/`vmul`/`vcvt`。跳掉之后 Cube 和
Vector 的计算量同时下降。

对称地，`sb=1`（s=128..255）的前两个 quarter 恒为有效，不需要 `vcmp`/`vsel`。

### 2.3 一个 kernel 覆盖多个形状

c4 的 kernel 直接接住了 c9（只差 `B=4` vs `B=2`），c6 的接住了 c10（只差 `D=256` vs
`D=128`）。只要把守卫里的单形状常量换成形状元组、让 `D`/`B` 走 constexpr，一次改动覆盖两
例。c9/c10 分别拿到 1.62x / 2.26x，没有新写 kernel。

### 2.4 分块参数按形状选，不要用全局常量

`gqa_tla_c6_pipe.py` 里 `q4`（n 方向四分）和 `balanced` 两条路，哪个赢取决于 `D`：

| | q4（3 次） | balanced（3 次） |
|---|---|---|
| `D=256`（c6） | 48.28 / 48.26 / 48.28 | **47.51 / 47.56 / 47.50** |
| `D=128`（c10） | **29.92 / 30.02 / 29.97** | 31.81 / 31.85 / 31.72 |

q4 把 `aic_mte2_ratio` 从 0.283 推到 0.37，搬运变多，只有带宽有余量时才划算；`D=256` 本来
就是搬运重的形状，多切一刀就亏 1.6%，`D=128` 还有余量所以赢 5.7%。默认改成：

```python
mode = _os.environ.get("GQA_C6_MODE") or ("balanced" if D >= 256 else "q4")
```

c20 的 `BM` 同理：32 → 7.14 µs，64 → 7.39 µs。

### 2.5 移除 m-block 分组（K/V 跨 m-block 复用）

在旧环境上是收益，在这个 wheel 上是 **10~22% 的负优化**：

| shape | 分组 | `M_PER=1` |
|---|---|---|
| B2 S128 Nq32 D128 因果 | 10.44 | **8.19** |
| B2 S256 Nq64 D128 | 40.49 | **36.78** |
| B2 S256 Nq128 D128 | 75.65 | **67.31** |

同一个主题的另一面：细粒度 task 在核间摊得更平，收益超过省下的 K/V DMA。

---

## 3. 测不出收益或负收益的

记下来是为了别再试一遍。

| 改动 | 结果 |
|---|---|
| c4/c9 的 2-row unroll | 36.80 vs 36.73、22.28 vs 22.39 —— **0 收益**。重复测的抖动只有 ±0.05 µs，所以不是「噪声掩盖了小收益」，是真的没有。c4 的瓶颈不在 m 方向循环开销上 |
| q4 用在 `D=256` | 输 1.6%（见 2.4） |
| subview 跨 tick 复用省一次 K/V 加载 | 换来 0.2 µs，但**输出错误**（见 4.2） |
| 手写 flag 版 `gqa_tla_c8/c9/c10.py` | 分别 +0.4% / +0.5% / −0.3%，基本打平，且在新 wheel 上会死锁，已停用 |
| 单形状分块扫描（`sweep_config.py`） | 最差形状的默认分块已在最优的 2% 以内，没有可捡的 |

---

## 4. 正确性教训

**correctness 失败是 0 分，比任何性能问题都贵。** 这两天最值钱的两个发现都在这里。

### 4.1 fp16 的 `tl.dot` 链在动态 trip count 循环里会被编译错

triton-ascend `3.6.0+dev20261202`：fp16 的 `tl.dot` 链只要位于动态 `range()` 循环体内，
结果就是垃圾（对 fp32 参考 cos 0.002~0.26，每次运行还不一样）。bf16 不受影响。

- **和 trip count 无关**：令 `grid == total_tasks` 让循环体只执行一次，照样错；
- 三张卡（4/5/6）都复现；`num_stages` / `num_warps` 都挡不住；
- `tl.static_range` 展开不是出路：UB 分配过大，直接编译失败。

修法：把循环体抽成 `@triton.jit` 设备函数，用 constexpr `TASK_LOOP` 选形态——bf16 保持
持久化循环（codegen 不变，已逐个核对误差计数相同），fp16 走无循环形态由硬件 block 循环
分发。最小复现在 `bench_local/bisect_single.py`。

**这个 bug 之前被记成「fp16 偶发少量 NaN」**，因为 `torch.empty_like` 的残留里只有一部分
恰好是 NaN。把输出预填 0 再和 fp32 参考比，才看出 60% 以上元素超差。

### 4.2 循环体外 alloc 上切出的 subview 不能跨 tick 复用

`tla.pipeline` 的 even/odd 多版本只对**循环体内**的 `tla.alloc` 生效。从循环体外的 alloc
切出来的 subview，编译器不会做轮转，下一 tick 的写会覆盖上一 tick 还没消费完的数据。

症状很有辨识度：三个 q4 kernel 同时出错，而且错得一模一样 —— 约 56% 元素超差、
`max_abs ≈ 1.98`、`nonfinite=0`（不是 NaN，是结构性错误）：

| kernel | 复用版 cos | 回滚后 |
|---|---|---|
| c6 q4 | 0.160 | 0.99999756 |
| c10 q4 | 0.202 | 0.99999762 |
| c8 q4 | 0.195 | 0.99999988 |

### 4.3 别用 device 侧 `fill_` 预填输出来数「没被写的元素」

`out.fill_(nan)` 和 kernel 的写入会互相干扰，会报出 ~10% 的假丢写（同样的检查用 host 侧
`torch.full(...).npu()` 则是 0）。判断正确性就老老实实和 fp32 参考比 cos + 超差计数。

### 4.4 精度验收的两个要求

- **跑两次，比较逐次结果**。确定性一致（off-by 计数完全相同）才说明不是碰巧过。
- **边界形状单独回归**：大 grid（S=1024）、`S=1` decode、非 2 幂 `G`（12/5）、非整除
  `S=100`、`D=64`/`D=256`。`bench_local/edge_fp16.py` 是 9 形状 × fp16/bf16 共 18 个。

---

## 5. 测量方法：三个会让结论完全作废的坑

### 5.1 wall-clock 不可用

本机每次调用有 ~45 µs 的 Python + 下发地板，而 kernel 是 7~90 µs。同一个 c20 kernel：
wall 45.3 µs vs device 9.6 µs。两个 kernel 的 wall 之差**不等于** device 之差，按 wall 算
出来的倍数全是错的（旧 README 的 1.19x / 1.17x 就是这么来的）。用
`bench_local/devtime.py` / `prof_one.py` 取 profiler 的 device 时间，和官方口径对得上
（c8 本地 44.2 vs 官方 44.3、c4 57.7 vs 57.8、c6 91.0 vs 90.7）。

### 5.2 `source /data/jianheng/export.sh` 会让 TLA kernel 静默回退

它把 `/data/jianheng/.flagtree/ascend/llvm-*/bin` 插到 PATH 最前面，那套上游 LLVM 的
`ld.lld` 不认识 `aicorelinux` emulation：

```
ld.lld: error: unknown emulation: aicorelinux
error: Failed to compile BiShengLIR for device
[gqa_tla_c4_pipe] TLA path failed, falling back to al: MLIRCompilationError
```

守卫回退到 `al`，脚本照样打印一个看着正常的数字。第一次 c4 A/B 两边都是 68.5 µs，就是因为
两边测的都是 `al`。那套 LLVM 是**构建** flagtree/triton 用的（`LLVM_SYSPATH`、`CC`/`CXX`），
不该出现在跑 kernel 的 PATH 上。逐条命令的修法：

```bash
source /data/jianheng/export.sh
export PATH=/data/jianheng/Ascend/921/cann-9.2.1/bin:$PATH   # 把 CANN 的 ld.lld 顶回来
```

**判别方法：看 profiler 里的 kernel 名。** 出现 `_gqa_kernel` 就是回退了。这类「回退伪装成
测量结果」的失败模式，比直接报错危险得多——建议在 profile 脚本里加断言：kernel 名不是
预期的那个就直接退出。

### 5.3 先确定噪声带，再解读差值

同一配置重复 3 次，这套测量的抖动是 **±0.05 µs**。知道这个之后：1.6% 的差（c6 的 q4 vs
balanced）是真的，而 0.2% 的差（2-row unroll）是真的没有。不先量噪声带，这两种情况看起来
一模一样。

### 5.4 profiler 利用率怎么读

`prof_one.py` 会打出各条流水的占空比，判瓶颈很直接：

- `aic_mte2_ratio` 高（0.93~0.95）→ 被 K/V 搬运压住（`al` 在 c9/c10 上就是这样）；
- `aiv_scalar_ratio` 高（0.90）→ 标量开销压住向量单元，同上；
- `aic_mac_ratio` 升而总时间降 → 真的在干活；
- `aic_mac_ratio` 降但总时间也降 → 收益来自并行度而非单核效率（2.1 的情形）。

注意 5.4 的所有比值都只统计**工作核**，空闲核不进分母。

---

## 6. 还没解决的

- **没有官方 harness 和 `cases.csv`**，所以 20 例里 13 例的形状未知，分数无法重测。
- **`cN` 文件名不等于 harness 的 case id**：按文件名假设的 c9/c10 形状，`al` 实测 36.2 /
  67.7 µs，而 README 官方表第 9/10 行是 25.1 / 42.1 µs，对不上。c4/c6 能对上（57.7 vs
  57.8、91.0 vs 90.7），那两个编号大概是对的。这件事不定下来，弱例（官方表第
  2/3/5/7/18/19 行，加速比 0.40~0.67）就没法定向优化。
- **小形状撞到下发地板**：单次 launch 的 device 地板实测约 3.6 µs（B2 S1 形状），而 c1/c20
  的 baseline 是 2.30 µs。这是工具链属性，改算子源码翻不过来。
- **`setup.py` 的依赖名**写的是 `triton-ascend>=3.2.2`，本机装的包名是 `triton`（3.6.0），
  所以 `pip install` 这个 wheel 必须带 `--no-deps`，否则直接报
  `No matching distribution found`。
