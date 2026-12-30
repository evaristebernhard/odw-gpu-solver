# GPU 快速上手

本页使用 Linux 或 WSL2 的 Bash 环境。需要 NVIDIA 显卡及可用驱动、CUDA Toolkit 的 `nvcc`、支持 C++17 的主机编译器、GNU Make 和 Python 3。求解器可直接读取支持的网格文件，无需安装 OpenFOAM。JSON 算例和离线报告只用 Python 标准库。

## 1. 编译三个 CUDA 程序

在仓库根目录执行以下命令。后续命令都在这个目录运行。

```bash
make -j2 gpu BUILD_DIR=build/cuda
bin=build/cuda
"$bin/odw0d_gpu" --help
"$bin/odw2d_gpu" --help
"$bin/odw3d_gpu" --help
"$bin/odw2d_gpu" --list_gpus
```

默认 `CUDA_ARCH=-arch=native`。如果构建机与运行机使用不同型号的显卡，编译时显式指定目标架构，例如 `CUDA_ARCH=-arch=sm_120`。显存预检和初始化需要可用的 GPU。内存有限时用 `-j1` 串行编译。

## 2. 零步检查

`--list_gpus` 列出当前进程可见的 CUDA 设备。编号从 0 开始，遵循 `CUDA_VISIBLE_DEVICES`。单个程序加 `--device 0` 选卡。批量算例可用 `--devices 0`，或在多卡机器上用 `--devices 0,1` 轮流分配独立的参数组合，每张卡同时最多跑一个算例。单个流场仍在一张卡上推进。

以下命令都不会进入流场时间循环。`plan` 只列出命令，写代码时没有显卡也能用。`check` 会调用 CUDA 程序检查参数、网格、输入文件和预计显存。`init` 会额外生成初场和请求的诊断文件。

```bash
python3 tools/odw_case.py plan examples/h2_sweep.json --bin-dir "$bin"
python3 tools/odw_case.py check examples/h2_sweep.json --devices 0 --bin-dir "$bin"
python3 tools/hfoam_bench.py --suite quick --bin-dir "$bin" --preflight
```

下面使用独立结果目录。批量工具不会覆盖已有算例目录。新开终端后需重新设置 `bin` 和 `out`。

```bash
mkdir -p runs
out=$(mktemp -d runs/preview-XXXXXXXX)
echo "$out"
```

### 零维反应器

```bash
"$bin/odw0d_gpu" --mode eq --conditions_csv examples/rates_gpu.csv \
    --rates 1 --rate_pairs 1 --init_only 1 --out "$out/rates.csv" \
    --chem_preview_dt 5e-8 --perf_json "$out/rates-perf.json"
python3 tools/odw_report.py "$out/rates.csv" -o "$out/rates.html" \
    --reactor-perf "$out/rates-perf.json" --view reactors --field omega_OH_kmol_m3_s
"$bin/odw0d_gpu" --export_yaml "$out/h2_builtin.yaml"
```

[示例配比](examples/rates_gpu.csv)是用于测试的合成状态。报告中 `omega_OH_kmol_m3_s` 是 OH 净生成率，`rop_1_kmol_m3_s` 是第一个反应的净进度速率。导出的单温 YAML 不包含双温速率修正。双温初场示例见 [reactors_gpu.csv](examples/reactors_gpu.csv)。

点开“化学子步”。以 50 ns 为试探步长时，四组中有三组需要拆分。最小建议子步约 268 ps，位于 `sample_4`，限制组分为 H2O2。这里没有推进时间。这个结果只检查起始状态的子步限制，不能直接换算成整个时间步的子步数。

### 二维局部初场与测点

```bash
python3 tools/odw_case.py init examples/initial_regions.json --bin-dir "$bin" --out-dir "$out/field"
python3 tools/odw_report.py "$out/field" -o "$out/field.html"
```

打开 `field.html` 查看温度、压力、组分等初始分布和测点位置。用 ParaView 打开算例目录内的 `*_init.vtk` 查看原始数据。初始预览没有计算输运系数，湍流黏度显示为零。

### 二维圆形和圆环初场

[圆环示例](examples/radial_gpu.json)关闭化学反应，按单元中心分区。查看速度分量 `u`，中心圆应为 90 m/s，圆环为 −60 m/s，外围为零。切换到 `Y_H2` 可以核对圆环内侧的组分边界。

```bash
python3 tools/odw_case.py init examples/radial_gpu.json --bin-dir "$bin" --out-dir "$out/radial"
python3 tools/odw_report.py "$out/radial" -o "$out/radial.html" --view zones --field u
```

### 零步定位限制 CFL 的单元

```bash
python3 tools/odw_case.py init examples/cfl_gpu.json --bin-dir "$bin" --out-dir "$out/cfl"
python3 tools/odw_report.py "$out/cfl" -o "$out/cfl.html" --view cfl_preview
python3 tools/odw_case.py init examples/h2_sweep.json --bin-dir "$bin" --out-dir "$out/cfl-batch" \
    --set cfl_preview=1
python3 tools/odw_report.py "$out/cfl-batch" -o "$out/cfl-batch.html" --view cases --field cfl_dt_limit_s
```

在 `cfl.html` 中点击前景单元 620，温度应为 1500 K。背景单独估计允许约 14.16 ns，前景每个子步约 3.17 ns，两个子步合计约 6.33 ns，决定公共时钟的上限。三维算例的前景子步数会随状态调整，只用背景限制公共时钟。`cfl-batch.html` 对比四组氢气和空气初态，步长单位为秒。

二维可用 `--cfl_every 1` 每步重算，默认间隔 10 步，谐振时固定为 1。两种维度都可以用 `--cfl_preview 1 --init_only 1 --restart_load 文件` 预览断点。实际推进还会受回放、输出时刻和终止时刻影响。

### 三维壁面换热

```bash
python3 tools/odw_case.py init examples/wall_gpu.json --bin-dir "$bin" --out-dir "$out/wall"
python3 tools/odw_report.py "$out/wall" -o "$out/wall.html" --view surfaces --field wall_heat_W
```

[双壁示例](examples/wall_gpu.json)的气体初温为 800 K。底壁 400 K、顶壁 1000 K。底壁的 `wall_heat_W` 应为正，顶壁为负。该量只计导热。默认壁面绝热。二维对应的[底壁示例](examples/wedge_wall_gpu.json)按 1 m 展宽统计。

### 三维展向周期边界

[四层示例](examples/periodic_gpu.json)只有 72 个单元，关闭化学反应。零步预览时应当有 18 对周期面，只有 `first` 测点含氢。

```bash
python3 tools/odw_case.py init examples/periodic_gpu.json --bin-dir "$bin" --out-dir "$out/periodic"
python3 tools/odw_report.py "$out/periodic" -o "$out/periodic.html" --view points --field Y_H2
```

需要验证跨端传输时，把 `init` 换成 `run` 并使用新目录。示例设为三步。检查 `next` 和 `last` 测点的氢气质量分数，两者应相等，`far` 应更小。详见[周期面的匹配要求](README_CN.md#三维-gpu-展向周期边界)。

### 三维变组分入口

[入口示例](examples/species_inlet_gpu.json)的初始流场为氧气和氮气，入口摩尔比随高度和时间改变。预检在高度 1 mm 查询 0、1、2 ns 的氢气质量分数，预期约为 0.00769、0.01214、0.01708。零步报告的入口值是整个面的面积平均值，内部测点此时仍为零。

```bash
python3 tools/odw_case.py init examples/species_inlet_gpu.json --bin-dir "$bin" --out-dir "$out/species-inlet"
python3 tools/odw_report.py "$out/species-inlet" -o "$out/species-inlet.html" --view surfaces --field Y_H2
```

### 三维重叠网格测点速率

```bash
python3 tools/odw_case.py init examples/probe_rates_gpu.json --bin-dir "$bin" --out-dir "$out/probes"
python3 tools/odw_report.py "$out/probes" -o "$out/probes.html" --view points --field omega_H2_kmol_m3_s
```

`core` 位于前景网格，`outer` 和 `cold` 位于背景网格。`points.csv` 按测点记录组分和反应净速率。内置机理在低于 450 K 时关闭反应，所以 300 K 的 `cold` 行速率为零。二维使用相同的 `point_rates` 选项。

在 `rates.html` 或 `probes.html` 中点击“正逆速率”，可以判断某条反应的净速率接近零是因为两个方向都慢，还是因为两者几乎相消。绿色和紫色分别表示该反应的正向和逆向占比。这个视图需要额外启用 `--rate_pairs 1`，上述两个示例已开启。CSV 列名与数值约定见[正逆反应速率](README_CN.md#分开记录正逆反应速率)。

在 `rates.html` 或 `probes.html` 点击“查看放热率”。`heat_release_W_m3` 是总化学放热率，单位 W/m³。选择反应器或测点可查看末次采样时各反应的贡献。橙色表示放热，蓝色表示吸热。反应序号与导出机理中的顺序一致，从 1 开始。

### 分网格查看功率和逐单元放热率

三维示例同时输出 `heat.csv`。同一时刻的 `bg` 和 `fg` 分别记录背景和前景的活动体积、净功率、放热率极值位置和 19 条反应各自的功率。该示例起始状态中存在吸热反应，净值可以是负数。重叠网格两行应分别查看。

可用另一份目录额外导出快照。ParaView 中打开 `*_init.vtk`，按 `iblank=1` 筛选，再显示 `heat_release_W_m3`。CSV 的功率单位是 W，空间场单位是 W/m³。详见[定义和统计范围](README_CN.md#gpu-放热功率和放热率场)。

```bash
python3 tools/odw_case.py init examples/probe_rates_gpu.json --bin-dir "$bin" \
  --out-dir "$out/heat" --set heat_field=1 --set out_fmt=both
head -n 3 "$out/heat/case-0001/heat.csv"
python3 tools/odw_report.py "$out/heat" -o "$out/heat.html" --view heat
```

### 在一个初场里区分放热与吸热

[二维示例](examples/heat_regions_gpu.json)先以摩尔比设置冷空气，再按质量比叠加两个不同的区域。配比来自[人工构造的测试状态](examples/rates_gpu.csv)，仅用于核对组分、区域覆盖和放热率符号。

```bash
python3 tools/odw_case.py init examples/heat_regions_gpu.json --bin-dir "$bin" \
  --out-dir "$out/regions-heat"
python3 tools/odw_report.py "$out/regions-heat" --view zones --field heat_release_W_m3 \
  -o "$out/regions-heat.html"
```

在 `heat.csv` 中应看到 1800 个活动单元，其中 160 个放热、800 个吸热、840 个放热率为零。可在测点页对照 `release`、`absorb`、`air` 三处的温度、质量分数和逐反应贡献。所有结果都在初始时刻取得，区域设置不会改变后续入口。

在“放热功率”页点击极值表里带箭头的单元编号，可以定位到二维场中的对应单元。下方的反应条形图按各反应对功率的贡献绝对值排序，默认显示前五项。

### 零步查看化学子步

上面的三维示例把 `chem_preview_dt` 设为 1 ns。打开 `probes.html` 的“化学子步”页，可查看背景和前景中各自的最小建议子步、限制组分和坐标。背景网格有 756 个活动单元，其中 180 个低于温度阈值。前景网格有 754 个活动单元。这个诊断扫描所有活动单元，和测点数量无关。

要换试探步长，保留原结果，再做一次零步初始化即可。

```bash
python3 tools/odw_case.py init examples/probe_rates_gpu.json --bin-dir "$bin" \
  --out-dir "$out/preview" --set chem_preview_dt=2e-9
python3 tools/odw_report.py "$out/preview" -o "$out/preview.html" --view chem_preview
```

### 预检化学子步设置

```bash
python3 tools/odw_case.py check examples/probe_rates_gpu.json --bin-dir "$bin" \
  --set chem_max_substeps=32 --set chem_strict=1
```

这条命令只检查配置。正式推进时，三个 GPU 程序默认每次反应源项更新最多用 16 个子步。如果最后一个子步需强制走完剩余时间，程序会在结束时告警。上例把上限改为 32，并要求遇到这种情况时停止。两个参数都要在续算时保持一致。

先看 `perf.json` 或批量 `summary.csv` 的 `chem_forced`。非零时，离线报告会标出首次发生的步号、网格和单元。可用更小的外层时间步做对照。详见[计数与回放规则](README_CN.md#gpu-化学子步上限)。

## 3. 按需选择检查范围

| 命令 | 做什么 |
| --- | --- |
| `make -j2 BUILD_DIR=build/cuda check-gpu-build` | CUDA 核函数检查、算例预检和零步初场 |
| `make -j2 BUILD_DIR=build/guards check-guards-gpu` | 用内置氢气机理单独构建零维、二维、三维测试版，检查显存边界、初场一致性和异常退出清理。流场步数为零 |
| `make BUILD_DIR=build/cuda check-rates-gpu` | 对照 4 个单温和 48 个双温初态的速率与放热率。单温基准用 Cantera，双温修正另用双精度公式。需 Cantera 和 NumPy，不推进时间 |
| `make BUILD_DIR=build/cuda check-custom-rates-gpu` | 在临时目录编译零维 GPU 测试机理，核对可逆、不可逆、第三体与 Troe 反应。需 Cantera、NumPy 和 PyYAML，不推进时间 |
| `make -j2 BUILD_DIR=build/cuda check-quick-gpu` | 含上面的构建检查，每次最多 12 步，关闭化学反应，含独立 V-T 弛豫 |
| `make BUILD_DIR=build/cuda check-sources-gpu` | GPU 化学源项单步对照，以及强制完成、严格模式、重叠网格和断点回放测试。触发子步上限的高压状态只用于检查代码路径 |
| `make -j2 check-sod-gpu` | 在独立目录构建单组分空气机理，用解析解检查二维和三维无反应激波管。需 PyYAML |

这些检查用于找出代码回归。短步、低分辨率数据不能判定点火、爆轰稳定性、网格收敛性或实际性能。

**旧双温反应算例需重新初始化。** `deff406` 及更早版本的内置机理在温差跨过 1 K 时可能出现速率跳变。修复版会拒绝这些双温反应断点。未装 Cantera 时，`check-gpu-build` 也会核对 3 个反应的双温速率比。详见[模型与检查范围](README_CN.md#双温反应速率与断点兼容性)。

### 排查 CUDA 显存问题

`check-guards-gpu` 在每块被测显存两端各留 256 字节，释放时检查是否被改写。它用 `0x00` 和 `0xff` 分别预填数据区，比较两次的诊断量、采样文件和流场断点。测试还会模拟显存分配、计算图实例化和写文件失败，检查是否遗留显存、流、计算图或可执行图。正式程序不包含这些测试代码。

上面的测试版编译好后，可在项目根目录按需追加检查。

```bash
# 在五组初场中逐个模拟分配失败，不推进时间
ODW_BIN_DIR="$PWD/build/guards" python3 tests/guard_gpu_checks.py --all-allocations
# 每个算例只走一步，另查化学严格模式中止后的清理
ODW_BIN_DIR="$PWD/build/guards" python3 tests/guard_gpu_checks.py --advance
```

保护区检测有局限。越界读取、远离边界的写入、写后恢复和线程竞争都可能漏检。需要逐条定位内存访问时，请在支持调试的环境另用 NVIDIA Compute Sanitizer。

## 4. 需要推进时

以下命令才会推进示例。它在三维封闭小网格上关闭化学反应并开启组分扩散，最多 11 步。可对照空气侧测点的氢气质量分数与全域氢气质量。

```bash
python3 tools/odw_case.py run examples/species_gpu.json --bin-dir "$bin" --out-dir "$out/mixing"
python3 tools/odw_report.py "$out/mixing" -o "$out/mixing.html" --view points --field Y_H2
```

- 求解器选项写在 `options` 里，算例工具自动管理输出路径。`--set max_steps=5` 可临时覆盖单个选项。每组参数对应一个 `case-0001` 形式的目录。
- 长算例可在配置里设置 `restart_every`，并查看 `summary.csv` 与每个子目录的 `solver.log`。中断后用 `--recover-from` 恢复未完成任务，延长全部算例用 `--resume-from`。先用 `plan` 检查操作，输出到新目录。
- 旧版 v1 检查点及部分旧版 v2 检查点无法直接续算。机理、网格、入口或壁面、时间推进和输运模型必须兼容。可先用 `--restart_load 文件 --dry_run 1` 检查。
- 加入前景 CFL 限制前的二维重叠网格断点需要重新初始化。旧的二维非重叠网格若使用时变入口，续算时加 `--inflow_stages 1`。新算例默认用两阶段入口采样。续算时保持相同的有效 CFL 重算间隔。
- 二维 Plot3D 与重叠网格不能同时启用。重叠网格插值不保证两套网格的合计守恒。三维边界和截面只统计一次背景网格表示。

完整参数见[中文说明](README_CN.md)、[入口和输出](INFLOW_OUTPUT.md)、[三维网格和模型](ODW3D.md)。
