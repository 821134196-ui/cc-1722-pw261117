# advecdiff — 一维平流–扩散三段流速翻转求解器

C++17 有限体积求解器：在**同一次运行**内完成 **前进（u>0）→ 零流速（u=0）→ 回流（u<0）**
三个阶段。流速翻转后，原来的入口（x=0）自动变为出口，新的入口染料浓度只施加在
**相反的一端（x=L）**。

验收标准（对应任务要求，`tests/verify.py` 全自动判定）：

| 要求 | 阈值 | 本仓库实测（`configs/reversal.conf`） |
|---|---|---|
| 入口切换附近探针曲线 vs 独立细步/细网格参考 | 绝对浓度差 ≤ 0.002 | 全局最大 **3.3e-5**（参考：N=4000、二阶中心、RK4 细步）；同网格 dt/64 细步参考 **2.3e-6** |
| 总量变化 vs 累计边界通量 | 相对偏差 ≤ 0.1% | CN 离散恒等对账，`rel_err ≈ 2e-12`（`summary.json`） |
| 256k 点峰值内存 | ≤ 128 MiB | N=262144 实测 wait4 `ru_maxrss` = **32084 KiB ≈ 31.3 MiB**（N=256000 同为 32084 KiB；ASan 下 262k 冒烟 37772 KiB ≈ 36.9 MiB） |
| 翻转恰好在输出采样时刻 | ASan/UBSan 干净 | `configs/flip_at_sample.conf`（t=4 既是翻盘点又是采样点）ASan+UBSan 退出 0、无任何报告；全套 C++ 测试也在 ASan 下通过 |

一键复现全部检查：

```bash
./tests/run_all.sh          # 构建 release+ASan、C++ 测试、端到端验收（约 2–4 分钟）
```

仅跑端到端验收（二进制已构建时）：`python3 tests/verify.py`
（加 `ADVEC_SKIP_BUILD=1` 跳过自动构建）。

---

## 1. 物理模型与翻转语义

求解一维平流–扩散方程

\[
\frac{\partial c}{\partial t}+u(t)\frac{\partial c}{\partial x}
= D\,\frac{\partial^2 c}{\partial x^2},\qquad x\in[0,L],
\]

其中 `c` 为染料浓度，`u(t)` 为分段常数速度调度。通量取 +x 方向：

\[
J = u\,c_{\rm up} - D\,\frac{\partial c}{\partial x},
\qquad
\frac{dc_i}{dt}=\frac{J_{i-1/2}-J_{i+1/2}}{\Delta x}.
\]

总质量 `M = Δx·Σ c_i`，由通量望远镜求和有 `dM/dt = J_L − J_R`
（`J_L` 为左边界 +x 通量，`J_R` 为右边界 +x 通量），这是质量对账的基础。

**入口端由速度符号唯一决定，而不是写死在某一端：**

| 阶段 | 速度 | x=0（左端） | x=L（右端） |
|---|---|---|---|
| 前进 | `u > 0` | **入口**：平流施加 `c_in`，扩散为 Dirichlet 水库 `c(0)=c_in`（边界面距中心 Δx/2，电导 `2D/Δx`） | 出口：平流取上风胞元 `c_{N-1}`，扩散零梯度（Neumann） |
| 静止 | `u = 0` | 无平流；扩散边界由 `zero_bc` 决定（默认 `noflux` 两端绝流；可选 `left/right/both` 固定 `c_in`） | 同左 |
| 回流 | `u < 0` | **旧入口变出口**：平流取上风胞元 `c_0`，扩散零梯度 | **新入口**：只在右端施加新阶段的 `c_in`（如 0.5），平流常量为 `u·c_in<0` |

因此把回流浓度误加到左端、或两端同时强加 Dirichlet 这类典型错误，都会被
`tests/test_solver.cpp` 中的算子系数检查与端到端探针断言捕获。

## 2. 数值方法

- **网格**：胞元中心有限体积，N 个胞元，`Δx=L/N`；所有数组一次性分配、全程复用，
  无历史快照存储，内存 O(N) 且常数因子很小（262144 点时约 12 个 double 数组 ≈ 25 MB）。
- **扩散**：内面中心差分（二阶）；Dirichlet 边界面用半胞距一致格式
  （通量 `2D(c_bc−c_cell)/Δx`），Neumann 边界面扩散通量为 0。
- **平流**：`advection=auto`（默认）按胞元 Peclet 数 `Pe=|u|Δx/D` 选择：
  `Pe ≤ pe_limit(=2)` 用**二阶中心**（无数值扩散、仍为三对角），否则退回单调
  **一阶上风**（粗网格/高速度下保证稳定无振荡）。也可强制 `central` 或 `upwind`。
- **时间积分**：默认 **Crank–Nicolson**（二阶、无条件稳定），可选 `be` 向后欧拉；
  每步组装三对角矩阵并 Thomas 追赶求解，O(N)/步。
- **事件对齐调度（翻转==采样的关键）**：把所有相位边界、探针采样时刻、剖面时刻
  合并为有序事件网格；每个事件区间内取等长子步 `h = 区间长度 / ceil(区间长度/dt目标)`，
  **每个子步都不越过事件点，区间末端恰好落在事件时刻**。在事件点先写出该时刻的
  探针/质量行，下一区间才按新相位（新的入口端与浓度）组装算子。翻盘点与采样点
  重合时走同一条路径，没有特殊分支、没有动态重分配、没有指针，因此 ASan 下安全。
- **守恒记账与更新严格同源**：CN 步累计 `Q += h·½(J_net^n + J_net^{n+1})`，
  BE 步累计 `Q += h·J_net^{n+1}`，其中 `J_net=J_L−J_R` 就是进入离散方程的边界
  通量；故 `M(T)−M(0) ≡ Q` 到浮点/求解器舍入（实测相对偏差 ~1e-12）。
- **探针插值**：在胞元中心间线性插值；探针落在最外侧半个胞元内时，用最近两个
  胞元线性外推（对线性剖面恰好恢复边界值），支持任意 `x∈[0,L]`。

## 3. 目录结构

```
/workspace
├── advecdiff                 # 根目录便捷启动脚本（首次自动 build）
├── build.sh                  # 主构建脚本：release|asan|test|all|clean（仅需 g++）
├── Makefile / CMakeLists.txt # 可选的 make / cmake 构建
├── configs/
│   ├── reversal.conf         #  canonical 三段场景（翻转 t=35 恰为采样时刻，N=1000）
│   ├── reversal.json         # 同一方案的 JSON 配置（解析器对等支持）
│   ├── flip_at_sample.conf   # 翻转 t=4 恰好等于采样点的 ASan 用例
│   └── memory_256k.conf      # N=262144 内存压力用例（短调度）
├── src/
│   ├── config.h/.cpp         # Config 结构 + key=value / 迷你 JSON 解析 + 内置默认场景
│   ├── solver.h/.cpp         # PhaseOp 组装、Thomas、事件调度、CSV/JSON 输出、RSS
│   └── main.cpp              # CLI
└── tests/
    ├── test_solver.cpp       # 75 项 C++ 检查：算子语义/解析解/守恒/翻转/256k 冒烟
    ├── reference.py          # 独立 numpy 参考：面通量 FV + RK4 + 细网格/细步
    ├── verify.py             # 四条验收标准的端到端判定（含 RSS 与 ASan）
    └── run_all.sh            # 一键全部门禁
```

构建产物与运行输出在 `build/`、`runs/`、`run_output/`（已被 `.gitignore` 忽略）。

## 4. 构建

环境已具备 g++ 12（C++17）；无需 cmake/make：

```bash
./build.sh release     # -> build/advecdiff            （-O2）
./build.sh test        # -> build/test_solver          （C++ 测试）
./build.sh asan        # -> build/advecdiff_asan + build/test_solver_asan
./build.sh all         # 以上全部
```

或 `make`（`make test` 运行 C++ 测试，`make asan` 构建并运行 ASan 测试），
或 `cmake -S . -B build && cmake --build build && ctest --test-dir build`。

> 提示：在某些沙箱化执行环境中 ASan 运行时会被 seccomp 干扰（表现为
> `AddressSanitizer:DEADLYSIGNAL` 循环）；在正常容器/主机环境或关闭沙箱后运行即可，
> 本仓库的 ASan 结果即在此类环境取得。

## 5. 运行与配置

```bash
./build/advecdiff configs/reversal.conf                 # 指定配置
./advecdiff configs/reversal.conf --out-dir /tmp/out   # 根脚本 + 输出目录覆盖
./build/advecdiff                                        # 无参数 = 内置 canonical 场景
./build/advecdiff configs/flip_at_sample.conf           # ASan 用例
./build/advecdiff_asan configs/flip_at_sample.conf      # ASan 构建
```

CLI 覆盖项：`-c/--config`、`-o/--out-dir`、`--N`、`--dt`、`--scheme cn|be`、
`--advection auto|central|upwind`、`--probe x`（可重复）、`--sample-time t`
（可重复）、`--profile`（输出全剖面）、`--quiet`、`-h/--help`。

配置为 `key = value`（`#`/`;`/`//` 注释，支持行内注释）或 JSON（顶层字段同名，
`phases` 为对象数组）。主要键：

| 键 | 含义 | 默认 |
|---|---|---|
| `L` | 域长 | 1.0 |
| `N` | 胞元数（网格点数） | 800（内置默认）；配置文件显式给出 |
| `D` | 扩散系数 | 2e-4 |
| `c_initial` | 均匀初始浓度 | 0 |
| `dt` | 子步目标；`0` 为按 CFL 自动 | 0.02 |
| `cfl` / `dt_max` | 自动 dt 的 Courant 目标 / 上限 | 0.25 / 0.05 |
| `scheme` | `cn` 或 `be` | `cn` |
| `advection` / `pe_limit` | `auto|central|upwind` 与 Peclet 阈值 | `auto` / 2 |
| `phase = t0,t1,u,c_in[,name[,zero_bc]]` | 重复行定义三段调度 | — |
| `probes = x1,x2,...` | 探针位置 | 必填 |
| `sample_times = ...` 或 `sample_dt` | 采样时刻（可包含翻盘点） | `sample_dt=5` |
| `out_dir` / `probes_file` / `mass_file` / `summary_file` | 输出位置 | `run_output/...` |
| `write_profile` / `profile_dt` | 可选全剖面长表 `profile.csv` | false |
| `csv_precision` / `verbose` | CSV 小数位 / 日志级别 | 10 / 1 |

**输出**（写入 `out_dir`）：

- `probes.csv`：表头 `time,probe_0,probe_1,...`，列顺序与 `probes` 一致；
  探针 `i` 的物理位置记录在 `summary.json` 的 `probes` 数组与运行日志中。
- `mass.csv`：`time,total_mass,mass_change,cum_boundary_flux,
  balance_abs_residual,balance_rel_residual`，每个采样时刻一行。
- `summary.json`：参数、相位、事件/步数、墙钟、`peak_rss_kb`（`getrusage`
  峰值 RSS）、质量与通量对账、探针位置/末值、输出路径。
- 可选 `profile.csv`：长表 `time,x,concentration`（仅在 `write_profile=true` 时）。

## 6. 独立参考与验收脚本

`tests/reference.py` 用与 C++ **相互独立**的面通量组装和 RK4 积分实现同一方程，
支持 `--N-mult`（细网格）、`--dt-factor`（细步）、`--adv central|upwind`，
并自带 RK4 稳定性步长上限。`tests/verify.py` 依次执行：

1. 构建 release/ASan（除非 `ADVEC_SKIP_BUILD=1`）；
2. 运行 `configs/reversal.conf`，与 N=4×、二阶中心、细步 RK4 参考逐点比较
   （阈值 0.002），并与同网格 dt/64 细步参考比较时间离散误差；
3. 校验 `mass.csv`/`summary.json` 的质量–通量对账 ≤ 0.1%，并与参考终态质量互查；
4. 用 `os.wait4` 测量 N=262144 与 N=256000 两次运行的子进程峰值 RSS ≤ 128 MiB；
5. 以 `ASAN_OPTIONS=detect_leaks=1:abort_on_error=1` 运行
   `advecdiff_asan configs/flip_at_sample.conf` 与 canonical 方案，检查退出码、
   消毒器报告与翻转采样行；
6. 运行 JSON 配置并与 `.conf` 结果逐列比对（要求完全一致）。

C++ 层另有 75 项检查（`./build/test_solver`，ASan 版同）：翻转算子的边界系数
语义（新浓度只出现在反向后的入口端）、均匀水库态不变、与解析 Dirichlet 扩散
级数解吻合（~1e-4）、端到端探针方向、CN 守恒到 1e-9、翻转==采样、262144 冒烟。

## 7. 已验证的典型曲线（canonical 场景，N=1000）

`probes.csv` 中三个探针 `x=0.02`（旧入口/新出口）、`x=0.5`（中部）、
`x=0.98`（新入口端）的关键值：

| t | 事件 | c(0.02) | c(0.5) | c(0.98) |
|---|---|---|---|---|
| 25 | 前进结束，前锋约到 x=0.5 | 1.00000 | 0.53947 | 1.1e-6 |
| 35 | **零流速段结束=翻转时刻（采样点）** | 0.99999 | 0.53346 | 3.9e-5 |
| 40 | 回流 5 t，新染料 0.5 抵达右端探针 | 0.99911 | 0.23619 | 0.49506 |
| 45 | 右端建立新入口浓度 | 0.98536 | 0.07680 | 0.49983 |
| 50 | 旧染料锋面继续向左端退去 | 0.91127 | 0.02267 | 0.49999 |
| 55 | 左端（旧入口）开始排出高浓度 | 0.72686 | 0.08050 | 0.50000 |
| 60 | 回流结束，旧染料从左端排出、新前锋到中部 | 0.47049 | 0.27048 | 0.50000 |

曲线清晰呈现“翻转后旧入口变出口、对端施加新浓度”的物理过程：右端探针
（新入口）在翻转后 5 个时间单位内即达到 `c_in=0.5`，而左端探针（旧入口/
新出口）在整个回流段从 ~1.0 单调降到 0.47。与独立参考在全部 13 个采样时刻、
3 个探针上的最大绝对偏差仅 3.3e-5。
