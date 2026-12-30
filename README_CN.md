# 氢气/空气反应流 GPU 求解器

从[GPU 快速上手](GPU_QUICKSTART_CN.md)开始。可以先检查显存、导出初场、查看零步反应速率，全程无需推进流场。

在本目录用 Bash 执行 `make -j2` 或 `make -j2 gpu`，默认只构建 `odw0d_gpu`、`odw2d_gpu` 和 `odw3d_gpu`。使用 CUDA Toolkit 的 `nvcc` 和兼容的 C++17 主机编译器，无需 OpenFOAM。默认 `CUDA_ARCH=-arch=native`，可通过 `make CUDA_ARCH=-arch=sm_89` 指定架构，也可用 `NVCC=/path/to/nvcc` 指定编译器。示例文件默认选 GPU。保留显式 `make all` 用于同时构建二维、三维的 CUDA 和 OpenMP 版本。各程序都支持 `--help` 和 `-h`。

## 来流倾角与二维斜坡

二维和三维求解器均可用 `--theta DEG` 指定来流倾角，默认 `33.0`°。角度从 +x 向 −y 为正，`--theta 0` 表示水平来流。若已在 Plot3D 网格中画出 33° 斜坡，水平入射时应取 `--theta 0`。

以下两项仅用于二维笛卡尔和 Plot3D 网格。

- `--wedge_x X` 指定底壁起点（m）。沿底边从第一个面中点满足 `x >= X` 的单元开始执行 `--noslip` 设置。此前为无黏对称边界，保留法向速度反射，跳过壁面黏性通量、热通量和 SST 壁面 ω 赋值。默认 `-1e30`，取值 ≤ `-1e20` 时整段为壁面，若没有面满足条件则整段对称。
- `--top_outflow 0|1` 默认为 `0`，顶边指定来流。设为 `1` 时，顶部虚单元取最后一行的状态，SST 仅在左边界固定入口湍流量。

例如，已有斜坡从 x = 2 mm 开始的 `ramp.xyz` 时，可用以下命令预检。

```bash
./odw2d_gpu --grid ramp.xyz --theta 0 --wedge_x 0.002 --top_outflow 1 \
    --turb 2 --noslip 1 --pasr 1 --out_fmt tecplot --mesh_quality 1 --dry_run 1
```

## 编译和分级检查

单温模式由能量方程求共同温度，包含各振动模态的简并度，缓存温度只作初值。平衡声速和热容计入振动贡献，双温模式用冻结振动能的声速。`check-build` 和 `check-gpu-build` 会检查 390 组不同配比、温度和反演初值，包括 100 K 和 30000 K 两个边界。数值边界不代表机理和输运模型在整个区间都适用。

默认在源码目录生成可执行文件。可以给不同机理或编译参数指定独立目录。例如，`make -j2 BUILD_DIR=build/h2 check-gpu-build` 会把 CUDA 程序和测试放在 `build/h2/`，使用算例工具时传入 `--bin-dir build/h2`。运行 `make BUILD_DIR=build/h2 clean` 只清理该目录的程序和生成文件。目录名中不要带空格，并发编译时请为每套配置使用不同目录。

| 命令 | 内置氢气机理的检查范围 |
| --- | --- |
| `make check-tools` | 算例工具、离线报告、编译规则和 Sod 参考解的 Python 单元测试 |
| `make check-build` | 编译 CPU 程序、检查 C++ 核心函数、预检算例，不进入流场时间循环 |
| `make check-gpu-build` | 只构建 CUDA 程序，运行 GPU 单元检查、预检和零步初场 |
| `make check-guards-gpu` | 单独构建三个 CUDA 测试程序，核对显存保护区和初场输出，检查分配、计算图和写文件失败时的资源释放。[用法与局限](GPU_QUICKSTART_CN.md#3-按需选择检查范围) |
| `make check-quick` | CPU 编译和预检，加上每次最多 12 步、关闭反应的短回归 |
| `make check-quick-gpu` | GPU 预检，加上每次最多 12 步的无反应短回归，含 V-T 弛豫 |
| `make check-rates-gpu` | 用 Cantera 和 NumPy 静态核对 4 个单温和 48 个双温状态的正逆速率、净生成率及放热率 |
| `make check-custom-rates-gpu` | 在独立临时目录编译零维 GPU 测试机理，核对可逆、不可逆、第三体和 Troe 反应。需 Cantera、NumPy 和 PyYAML |
| `make check-sources-gpu` | GPU 零维反应器检查，零维、二维、三维相同初态下的静止源项对照，以及化学子步上限的单步测试，包含重叠网格和断点回放 |
| `make check` | 追加小规模 CPU 反应器、续算和历史记录测试 |
| `make check-gpu` | 仅 CUDA，追加有反应的断点和历史记录测试 |
| `make check-gpu-inspect` | 单独编译离线检查工具并读取 CUDA 零步断点 |
| `make check-reference` | 可选的零维对照，需要 Cantera、NumPy、SciPy 和 PyYAML |

只编译 GPU 程序可执行 `make -j2`。加上 `check-gpu-build` 可验证代码和初场，流场步数为零。可用 `PYTHON` 指定解释器。大型回归算例和性能基准仍需单独调用。

## 选择显卡和批量调度

三个 CUDA 程序均可单独使用 `--list_gpus` 输出可见设备的 JSON 列表，包含编号、名称、计算能力、SM 数和总显存。可用 `--device N` 指定设备。编号是当前进程按 `CUDA_VISIBLE_DEVICES` 映射后的序号，0 表示第一张可见卡。预检和 `perf.json` 会写入实际设备信息。

```bash
./odw2d_gpu --list_gpus
./odw3d_gpu --device 0 --nx 12 --ny 6 --nz 2 --dry_run 1
python3 tools/odw_case.py plan examples/h2_sweep.json --devices 0,1
```

- 批量工具的 `--devices` 接受一组互不重复的可见设备号。四个任务在上例中依次分配到卡 0、1、0、1。把 `plan` 换为 `check`、`init` 或 `run` 时，需有对应的设备。若已指定 `--devices`，不要再传算例选项 `device`。
- 所有待执行任务先逐一预检，预检通过后每张卡最多运行一个进程。并行单位为独立算例，单个流场仍使用一张卡。省略 `--devices` 时维持串行执行。
- 多卡汇总表按完成顺序写入，请用 `id` 关联参数。报告按清单顺序显示，包含实际设备号。默认遇错或暂停后不再派发新任务，已启动的进程正常收尾。`--keep-going` 可在失败后继续，遇到暂停时仍停止派发。恢复任务时允许重新分配设备，复用结果保留原设备信息。

## 先检查算例，再按需计算

```bash
python3 tools/odw_case.py plan examples/h2_sweep.json
python3 tools/odw_case.py check examples/h2_sweep.json --backend gpu
python3 tools/odw_case.py check examples/thermal_inlet.yaml
```

[`h2_sweep.json`](examples/h2_sweep.json) 组合了两种温度模式和两个当量比。[`thermal_inlet.yaml`](examples/thermal_inlet.yaml) 演示三维入口剖面和两个截面探针。JSON 仅需 Python 3，YAML 还需 PyYAML。`plan` 只展开命令，不调用求解器。`check` 对所有组合执行 `--dry_run 1`，检查参数、网格及内存需求。可用 `--bin-dir` 指定求解器目录。输入文件路径相对于算例文件解析。

`solver` 指定可执行文件名，`options` 填固定参数，键名不带前导短横线。`bc`、`bc_file` 和 `plane_probe` 支持列表。`sweep` 下每个列表作为一个扫描维度，取笛卡尔积。扫描参数不能同时出现在 `options` 或 `--set` 中。工具统一管理输出路径、性能报告、预检和检查点。设置 `history_every` 和 `restart_every` 即可分别启用过程记录和检查点。

```bash
python3 tools/odw_case.py run examples/h2_sweep.json --out-dir runs/first
python3 tools/odw_case.py run examples/h2_sweep.json --resume-from runs/first \
    --set max_steps=80 --out-dir runs/continued
```

只有 `run` 会推进流场。全部预检通过后，工具新建输出目录，默认按顺序逐个运行。`manifest.json` 保存命令和预检结果，`summary.csv` 每完成一个算例就刷新一次。子目录中保存 `solver.log`、`perf.json`，以及按需生成的 `history.csv`、`state.odwrst` 和 `flow` 系列文件。已存在的目录不会被覆盖。续算要求扫描值和顺序一致，求解器还会检查物理配置。默认遇错停止，`--keep-going` 允许其余算例继续，任何失败都会使批次返回非零状态。

批次中断后，可用同一算例和新输出目录恢复。先用 `plan` 查看哪些任务会被复用、续算或重新启动。

```bash
python3 tools/odw_case.py plan examples/h2_sweep.json --recover-from runs/first
python3 tools/odw_case.py run examples/h2_sweep.json --recover-from runs/first --out-dir runs/recovered
```

- `--resume-from` 用于给**所有任务**延长计算，每个任务都需要检查点。`--recover-from` 会复用已完成的结果，有检查点的未完成任务从检查点继续，其余从初场开始。恢复前请先移走停止标志文件。
- 恢复时核对原命令、扫描顺序，以及程序和输入文件的路径、字节数和 SHA-256 摘要。保持同一套编译结果和算例设置，可调整停止条件和检查点频率。旧清单没有文件摘要时仍可用 `--resume-from`。待执行的任务会先预检，包括检查点兼容性检查。
- 汇总表 `summary.csv` 的 `result_dir` 指向实际结果目录。`reused` 行沿用原文件，避免复制大体积流场。再次恢复或延长计算时请保留前几批的目录。

两套基准只调用 CUDA 求解器。`--plan` 列出命令，无需显卡或已编译的程序。`--preflight` 让每个 CUDA 程序报告网格数和显存估计，全程零步。若使用独立构建目录，加 `--bin-dir build/h2`。

```bash
python3 tools/hfoam_bench.py --suite quick --plan
python3 tools/hfoam_bench.py --suite standard --preflight --out memory.json
```

省略这两个选项会实际计时。可用 `--warmup 1 --repeat 3 --out times.json --md-out times.md` 在每个配置预热一次后，汇总三次独立进程的中位数。JSON 保留每次正式测量。网格数、步数、循环耗时和 MCUPS 来自求解器，进程总耗时另计。显卡遥测在进程退出后采集，不能代表峰值显存。多卡时省略无法对应到当前设备的遥测。

## 网格质量预检

```bash
python3 gen_plot3d_sample.py channel.xyz --nx 60 --ny 30
./odw2d_gpu --grid channel.xyz --mesh_quality 1 --dry_run 1
./odw3d_gpu --msh tests/odw3d_mixed.msh --max_cell_ratio 3 --max_nonorth_deg 15 --dry_run 1
python3 tools/odw_case.py init examples/overset_preview.json --out-dir runs/grid
python3 tools/odw_report.py runs/grid -o grid.html --view quality
```

四个求解器均支持 `--mesh_quality 1`。预检只输出每个网格块的 `mesh_quality={...}`。初始化或求解时，若指定了 `--perf_json`，文件里还会有 `mesh_quality` 数组。批次工具将同样的结构保存在各任务的清单内。重叠网格分开统计背景和前景，含洞区。两块的总面积或总体积不能相加当作物理域大小。

| 可选阈值 | 定义 |
|---|---|
| `--min_cell_h` | 最小允许尺度，单位 m。二维用面积除以最长边，三维用体积除以最大面面积 |
| `--max_nonorth_deg` | 内面法向与从 owner 到 neighbour 的单元中心连线之间的最大允许夹角，范围 0 到 180 度 |
| `--max_cell_ratio` | 共用内面的两单元中较大的面积或体积除以较小值，允许上限至少为 1 |

默认不设额外阈值。指定任一阈值会自动开启报告，超限时在输出场文件前退出并给出单元编号。长度与比值的判断允许约 `1e-12` 相对舍入误差，角度允许 `1e-10` 度。闭合误差为各单元外向面矢量之和的模除以周长或表面积。各块编号从 0 开始，二维按 `j*nx+i` 编号，三维用读入后的内部编号。无内面时单元对记为 `-1`，角度与比值的占位值分别为 0 和 1。上述示例的阈值仅用于演示。

## 零步预览与局部初场

```bash
python3 tools/odw_case.py check examples/initial_regions.json
python3 tools/odw_case.py init examples/initial_regions.json --out-dir runs/preview
# 在 ParaView 打开 runs/preview/case-0001/flow_neq_init.vtk
./odw3d_gpu --nx 20 --ny 10 --nz 4 --init_only 1 --mode neq --Ma1 0 \
    --init_box 'x=0:0.002,z=0:0.0002,T=900,Tv=600,p=110000' --out preview3d
```

- 批量工具的 `init` 在预检后调用 `--init_only 1`，输出带 `_init` 后缀的初场。与 `--restart_load` 合用可查看检查点保存时的流场。输出的性能报告显示 0 步，历史记录只写一行。可另存零步检查点。输运系数尚未计算，湍流黏度显示为 0，PaSR 系数保持默认值。
- 反复传入 `--init_box`，或在算例文件中用 `init_box` 列表。按初始时刻单元中心的物理坐标选取区域，单位为米，含下界、不含上界。未给坐标的方向覆盖全域。三维可指定 z。
- 可指定 `p`（Pa）、`T`、`Tv`（K）、`Mach`、`theta`（度）和内置机理的 `phi`。每个区域从均匀基准状态独立取默认值，入口剖面保持不变。重叠处最后一个区域生效。默认 Tv 跟随区域 T，显式设置 `--Tv1` 时继承该值。独立 Tv 要求双温机理和 `--mode neq`。
- GPU 支持带正负号的物理坐标速度分量，单位 m/s。例如 `--init_box 'x=0:0.002,u=120,v=-30'`。三维还可指定 `w`，例如 `--init_box 'w=-250'`。只要给出一个分量，其余未写的分量都取零。旋转前景网格也使用全局坐标系。同一区域不能同时指定分量和 `Mach` 或 `theta`。
- GPU 还可以按半径选择单元。二维用 `cx,cy,r` 指定圆，三维给两个中心坐标得到沿省略轴延伸的圆柱，给全 `cx,cy,cz` 得到球。可选内半径 `rmin` 默认为 0，选取 `rmin ≤ 距离 < r`。坐标和半径都以米为单位。也可以叠加 `x,y,z` 范围截取部分区域。几何选择只用单元的原始中心，周期边界不复制初场。见[圆心与圆环反向流动的初场](examples/radial_gpu.json)。
- 二维和三维 GPU 可按机理中的组分名指定配比，例如 `--init_box 'X_O2=1,X_N2=3.76'` 表示摩尔比，`--init_box 'x=0:0.002,T=900,Y_H2O=1,Y_N2=3'` 表示质量比。组分名区分大小写，支持自定义机理。数值非负且总和为有限正数，程序自动归一化。指定配比后，未列出的组分为零。同一区域不能混用 `X_`、`Y_` 和 `phi`。可参考[同时含放热区和吸热区的示例](examples/heat_regions_gpu.json)。
- GPU 在初始化时按单元匹配区域并写入状态。规则二维网格直接计算中心，二维曲线和三维网格复用完整快照的中心坐标。关闭快照或只写基本场时，每批最多传入 16384 个中心坐标，初始化后释放临时缓存。
- 预检分别统计背景、前景网格最终选中的单元数，包含重叠区的几何单元。区域未命中或完全被遮盖会报错。[示例](examples/initial_regions.json) 两个区域分别选中 800 和 200 个单元。续算时保持区域设置及顺序一致，已载入的场值不会再次被区域初始化。

## 离线查看初场与运行结果

```bash
python3 tools/odw_case.py init examples/initial_regions.json --out-dir runs/regions
python3 tools/odw_report.py runs/regions -o regions.html --title "二维分区初场"
python3 tools/odw_report.py runs/regions/case-0001 -o points.json --max-cells 0
```

用浏览器直接打开 HTML，支持中英文切换、点选单元、测点曲线、三维截面数据及批次对比。生成工具只需 Python 标准库，离线页面无需服务器。可传批次目录或单个任务目录。输出文件必须是新文件，后缀为 `.html` 或 `.json`。复用结果默认仅列摘要，提供 `--reused-root` 后还会读取该目录内对应的旧记录。

- 默认读取 `history.csv`、`points.csv`、`surfaces.csv`、`heat.csv`、`perf.json` 及最新的二维 `flow_*_snapN.dat` 或 `flow_*_init.dat`。用 `--view points --field p_Pa` 指定打开时查看的曲线。
- 用 `--view heat` 查看分网格功率、末次采样的逐反应贡献和放热率极值。也可直接传入单个功率 CSV 文件。报告在抽样前记录全部采样时刻中的极值、位置和温度。极值单元有箭头时可跳到同一时刻的二维场。用 `--view zones --field heat_release_W_m3` 直接打开有符号放热率场。
- 多个算例有功率日志时，可用 `--view cases --field heat_bg_W` 比较背景网格末次采样的功率，用 `heat_bg_max_W_m3` 和 `heat_bg_min_W_m3` 比较所有采样时刻中的极值。将 `bg` 改为 `fg` 查看前景。
- 每条序列默认最多 512 个点，保留首尾和分段极值。每个二维区域最多显示 24000 个单元，较大网格按固定步幅抽样，场值保留 9 位有效数字。用 `--max-points` 和 `--max-cells` 调整。后者设为 0 跳过场文件。曲线网格按单元索引排列。三维体场请用 `tools/hfoam_viz.py` 查看 VTK。
- 可选的 `examples/pressure_pulse.json` 是 11 步无反应压力脉冲回归，用于检查峰值和采样。将首行的 `init` 换成 `run` 并使用此配置和新的输出目录即可推进。零步报告不代表求解性能。

## v0.3 断点续算、探针与性能统计

二维和三维求解器均支持断点续算。续算时保持网格、机理、模型、边界条件及时间推进参数一致。`--tend` 和 `--max_steps` 分别指定累计时间和步数上限。更换 `--out` 前缀可保留之前的快照与探针记录。

检查点格式 v2 在恢复流场前核对组分和反应数据、入口剖面实际内容、网格连接关系、边界条件及数值设置。早期开发版 v1 未保存这些信息，无法直接读取。三维程序会按快照时刻截短时间步，续算时须保持 `--snap` 不变。逐字节复现请使用相同的程序和计算后端。

```bash
./odw3d_gpu --dry_run 1 --restart_save flow.bin
./odw3d_gpu --tend 2e-7 --restart_save flow.bin --out first
./odw3d_gpu --restart_load flow.bin --tend 5e-7 --out second --check_conservation 1 \
  --wall_forces 1 --plane_probe throat:x=0.003 --plane_probe span:z=0.0002 --perf_json run.json
```

- 二进制检查点含版本、校验值、终态和受截止时间影响的最后一段 CFL 步长区间的起始状态。续算时重算该区间，消除末步截短引入的误差。
- 长算例可用 `--restart_save flow.odwrst --restart_every 500`。每到 500 个累计背景步的整数倍，以及正常结束时，程序先写同目录临时文件，再原子替换同一检查点。未设置间隔时仅在正常结束时保存。续算时如需继续更新原文件，同时传入 `--restart_load flow.odwrst --restart_save flow.odwrst`。替换时需预留两份文件的空间。
- 入口表、网格和边界文件不能与输出重名。预检会检查同一文件的硬链接及所选输出前缀对应的 VTK 和 Tecplot 编号序列。保留旧结果时请更换前缀。
- `--dry_run 1` 校验配置并统计常驻数组大小（十进制 MB）。CPU 版统计主机数组，GPU 版统计设备缓冲区，均不含分配器开销、CUDA 上下文及临时输出空间。预计用量超过空闲显存的 95% 时预检失败。`--perf_json` 记录本次实际执行的步数（含重算）、循环耗时、MCUPS 和内存用量。
- `--check_conservation 1` 输出初态和终态的背景域守恒量积分（二维按单位厚度），并对三维边界统计净流出量占流入量的百分比。
- 三维 `--wall_forces 1` 按壁面分区输出流体作用力（N），采用邻近单元压力和无滑移壁切向速度的单侧梯度。`--plane_probe name:x=坐标` 可重复指定 x、y、z 截面（m）。按单元与平面的相交面积计算沿正轴的质量流率（kg/s）、平均静压和总压（Pa）、平均马赫数及速度均匀度。

编译四个默认目标后，运行 `python3 tests/v03_reliability_probes_checks.py` 验证。

### 在完整时间步后暂停

GPU 续算时，历史、测点、壁面、截面和化学功率文件先记录读入状态，再跳过回放中较早或完全重复的状态。如果上次运行末步被 \`--tend\` 截短，延长时可能先补完同一个步号。在这种情况下，文件开头的两个样本步号相同，物理时间严格递增。请以时间和步号共同识别样本。若原步数上限已经达到，也要调高 \`--max_steps\` 才会继续推进。

运行流场程序时可加 `--stop_file STOP --wall_limit_s 3600 --restart_save state.odwrst --perf_json perf.json`。两种停止条件可以单独使用。在工作目录创建名为 `STOP` 的普通文件即可请求暂停。程序不会删除标志文件，续算前要先移走标志，再加 `--restart_load state.odwrst`。

- 若启动时已有标志文件，直接保留初场或读入的检查点，不重算。运行中，CPU 每步检查一次，二维 GPU 每批最多 10 步，三维 GPU 按 `--sync_batch` 检查。续算重放时先越过载入步，确保检查点不会回退。保存时已完成该步的化学更新和重叠网格交换。
- `--wall_limit_s` 为时间循环的软时限，单位为秒，必须大于零。使用队列系统时需为当前批次和末次输出预留时间。可同时开启 `--restart_every`，降低进程被强制终止时的进度损失。
- `perf.json` 新增载入步 `loaded_step`、累计末步 `final_step` 和结束原因 `stop_reason`。原因取 `init_only`、`tend`、`max_steps`、`stop_file` 或 `wall_limit_s`。程序完成正常收尾后返回 0。
- 算例工具把 `stop_file` 解析为相对算例文件的路径。启用任一停止条件就会为各任务保存 `state.odwrst`。暂停时汇总表记为 `paused`，即使传了 `--keep-going` 也会停止后续任务。此时工具返回 3，若已有任务失败则返回 1。

场文件的 `p_max_smokefoil` 及断点中的峰值压力覆盖初场和每个已接受全局时间步的终态（包括最后一个缩短步），不取 RK 中间状态。测点输出间隔不影响峰值。二维前景按全局步采样，不含前景内部子步。旧文件中未记录的历史峰值无法通过续算补回。

### 离线检查和比较断点

```bash
make odw_inspect
./odw_inspect state.odwrst --header-only
./odw_inspect state.odwrst --json > state.json
./odw_inspect full.odwrst --compare resumed.odwrst --atol 1e-9 --rtol 1e-7
make check-inspect
```

`odw_inspect` 只需要 C++17，读取本机字节序的 v2 文件，支持自定义机理，无需网格和 GPU。默认分块读取当前帧和回放帧，核对文件长度、时间顺序、有限值和校验和，并列出当前帧的场量范围。仅看文件头时跳过场数据，`verified=false`。校验通过只表示文件结构和完整性正常。具体算例能否续算，仍由求解器结合输入文件预检。

比较要求两份文件的布局和输入指纹一致。两份文件都做完整性检查，只对当前帧逐值比较。步数必须相同，时间差容限用 `--time-atol` 指定（秒）。场量和二维壁面位移满足 `|a-b| ≤ atol + rtol × max(|a|, |b|)` 时通过，默认所有容限为 0。输出包含最大绝对差及所在网格的单元号（从 0 开始）。退出码 0 表示通过，1 表示参数错误、文件损坏或不兼容，2 表示有效文件之间存在超差。

组分按机理序号列为 `rhoY[i]`。二维 SST 存储 k 和 ω，三维存储 ρk 和 ρω。`temperature_hint_K` 是温度迭代缓存，查看恢复后的物理温度请使用 `--restart_load ... --init_only 1`。

## 指定坐标的测点时间序列

在二维或三维 GPU 程序上加 `--point_rates 1`，可把选中单元的瞬时组分净生成率和各反应净进度速率写入同一份测点 CSV。字段顺序、单位与零维 `--rates 1` 一致。可对[重叠网格示例](examples/probe_rates_gpu.json)执行 `init`，也可在兼容的检查点上用 `--restart_load ... --init_only 1` 补采新测点。

速率由采样时的守恒量和振动温度计算，保留双温修正，不乘 PaSR 混合因子，不包括输运和子步限制。内置机理的化学核在低于 450 K 时返回零。需打开化学反应，不能同时使用 `--vt_only 1`。关闭此选项时不分配速率缓冲区。开启后每个测点新增 `8 × (组分数 + 2 × 反应数 + 1)` 字节设备内存，启用 `--rate_pairs 1` 再增加 `16 × 反应数` 字节。内置机理两种配置分别为 384 和 688 字节。

```bash
./odw2d_gpu --dx 1e-4 --init_only 1 --point_csv points.csv \
    --point_probe left:0.00105,0.00155 --point_probe right:0.00505,0.00155 \
    --point_max_dist 8e-5 --point_every 10
```

- 三维使用 `名称:x,y,z`。名称以英文字母开头，可包含数字、点、下划线及短横线。坐标和可选的最大允许偏移量单位均为米。
- 预检会打印最近的有效单元中心、单元编号和距离，跳过重叠网格的洞区和插值接收区。等距时先选背景，再按存储先后选取。网格刚体平移时，测点随网格移动。CSV 记录实际单元中心、初始偏移距离、密度、压力、T、Tv、三向速度、马赫数及全部组分质量分数。
- 起始状态、每个采样步和末步都会输出。默认间隔为 100 个累计背景步，和全场历史、断点保存的间隔互相独立。续算时跳过内部重算的旧步。CUDA 只复制选中单元的采样结果。
- 算例文件用 `point_probe` 列表，批量工具自动生成 `points.csv` 并在预检清单里保留测点映射。见[二维示例](examples/initial_regions.json)和[三维示例](examples/thermal_inlet.yaml)。

### 移动网格与壁面

`--move_vy V --move_amp A --move_freq f` 指定整套网格在 y 方向的刚体平移，速度为 `V + A sin(2π f t)`。V 和 A 的单位是 m/s，f 的单位是 Hz。频率为 0 时只保留恒速项。前景与背景一起平移，测点跟随选定单元。二维和三维的测点、场文件坐标均按实际时刻的解析位移输出。

二维通量使用每个已接受时间步的平均网格速度。谐振时每步重算 CFL，速度上界包含振幅，停用 CUDA Graph。固定速度仍可用图加速。无滑移壁面的剪切和法向应力取决于相对速度，能量方程计入壁面做功。可用 `--dt_max` 限制每步相位变化。局部时间步用于加快定常收敛，研究非定常响应时请用全局时间步。旧版二维谐振检查点与新时间推进方式不兼容。

### 二维 GPU 的步长和重叠网格

`--cfl_every N` 控制每隔几个背景步重算 CFL，范围 1 到 10，默认 10。流场变化快时可用 `--cfl_every 1` 逐步检查两套网格，代价是增加归约次数。谐振时固定为 1。偶数间隔支持 CUDA Graph，奇数间隔直接启动各个内核以跟踪交替使用的场数组。续算时保持相同的实际间隔。`--dt_max` 仍限制最大步长。

CUDA 在每次重新估计步长时同时检查背景和前景。若前景每个背景步分成 N 个等长子步，全局步长取背景上限、N 倍前景子步上限和 `--dt_max` 中的最小值。前景使用旋转坐标系下相对网格的速度，包含声速和可选 Fick 扩散限制，跳过只接收插值的外圈。N 为背景间距与前景间距之比向上取整，最小为 1。

局部时间步模式下，背景各单元保留自己的伪时间步，公共时钟和前景子步使用上述限制。关闭局部时间步可少用每个背景单元 8 字节的显存。引入前景限制之前保存的二维重叠网格断点需要重新初始化。前景子步之间不会重算 CFL，重叠网格插值也不保证两套网格的总量守恒。

### 二维和三维 GPU 零步预览 CFL

```bash
./odw2d_gpu --dx 1e-4 --overset 1 --ov_dx 5e-5 --ov_alpha 0 \
  --mode neq --Ma1 0 --T1 300 --theta 0 --inflow_mix Y_N2=1 --chem 0 --diff 0 --cfl 0.1 \
  --init_box cx=.002025,cy=.000825,r=2e-6,T=1500 --cfl_preview 1 \
  --init_only 1 --out_fmt none --perf_json perf.json
```

加上 `--cfl_preview 1` 后，终端和 `perf.json` 会给出初始场或已加载断点上各网格的步长限制。检查在回放之前进行，不更新温度反解初值和历史压力峰值。`--dry_run 1` 仅估算显存，用 `--init_only 1` 才会读取 GPU 上的实际状态且不推进时间。

- `dt_cfl_s` 是该网格局部步长，已乘 CFL 系数。`cell` 从 0 开始，并列时取最小编号。坐标包括竖直网格位移。`flow` 表示对流和声速限制，三维还包括启用的黏性、等温壁和 SST 项。`fick` 表示显式组分扩散限制。
- 二维取各网格 `dt_limit_s` 的最小值，每个值已考虑固定子步数和 `--dt_max`。本例背景约 14.16 纳秒，前景两个子步合计约 6.33 纳秒。按实际步长算法，背景检查全部单元，前景排除插值外圈。三维只检查活动单元，背景和前景各自报告单步上限。三维前景用自适应子步，没有固定的 `substeps`，不能用它直接约束背景。
- `checked_cells` 为 0 时省略最小值和单元位置。预览假定现在重算 CFL，实际步长还会受到断点回放、终止时刻、三维输出时刻、前景子循环和重试缩步影响。若还想检查化学子步，可以在开启反应后同时指定 `--chem_preview_dt`。

用下面两条命令生成离线报告。如有对应网格、时刻和分辨率的二维快照，可在「CFL 步长」里点击单元编号，直接定位到温度场。

```bash
python3 tools/odw_case.py init examples/cfl_gpu.json --out-dir runs/cfl
python3 tools/odw_report.py runs/cfl --view cfl_preview --out runs/cfl.html
```

多工况比较可使用 `--view cases --field cfl_dt_limit_s`。该列给出公共时钟的预计步长上限，三维不将前景子步计入。`cfl_bg_dt_limit_s` 和 `cfl_fg_dt_limit_s` 各自保留一套网格的上限，完整记录以 JSON 形式写入 `summary.csv`。

## 二维 GPU 底壁换热和载荷

```bash
./odw2d_gpu --dx 1e-4 --noslip 1 --wedge_x 0.002 --wall_T 400 \
  --T1 800 --Tv1 1500 --mode neq --chem 0 --Ma1 0 --init_only 1 \
  --surface_csv wall.csv --out_fmt none
python3 tools/odw_case.py init examples/wedge_wall_gpu.json --out-dir runs/wedge-wall
python3 tools/odw_report.py runs/wedge-wall -o wall.html --view surfaces --field wall_heat_W
```

- 默认绝热。加 `--noslip 1 --wall_T K` 后，从 `--wedge_x` 对应的第一个壁面起指定固定温度，范围为 100 至 30000 K。笛卡尔和 Plot3D 网格均可使用。壁温改变时需要重新初始化。
- 黏性更新后，贴壁单元在 GPU 上独立做一次隐式导热更新。导热系数取更新前的分子黏度乘以定压比热再除以 0.72。单温反演包含振动能变化，双温保持振动能不变。这个边界不交换质量，不含壁面反应和辐射。该分步为时间一阶，瞬态计算应验证时间步敏感性。
- `--surface_csv 文件 --surface_every N` 对实体底壁按 **1 m 展宽** 积分。每行记录长度对应的面积、压力载荷、切向黏性力估计和邻壁气温。恒温时另有壁温、向外导热功率、平均及最小和最大热流密度。正值代表气体向壁面放热。采样值根据已接受状态计算。每次只回传一行，未指定间隔时每 100 步采一次，另含首末状态。
- [示例](examples/wedge_wall_gpu.json)的底边总长 6 mm，前 2 mm 对称，后 4 mm 与 400 K 壁面换热。重叠网格的前景可位于域内。若它遮挡待采样底壁或形成第二段重合的活动壁面，预检会拒绝该配置。

## 三维边界和截面时间序列

```bash
./odw3d_gpu --nx 12 --ny 6 --nz 4 --init_only 1 --out_fmt none \
  --surface_csv surfaces.csv --surface_every 5 --wall_forces 1 \
  --plane_probe throat:x=0.003 --plane_probe span:z=0.0002
python3 tools/odw_case.py init examples/thermal_inlet.yaml --out-dir runs/inlet-preview
```

三维 CPU 和 GPU 程序在初始或读入状态、每 N 个累计背景步（默认 100）和结束时采样。每个边界分区、每个命名截面各占一行。算例文件中设置 `surface_every` 会自动生成 `surfaces.csv`。截面名需唯一。`--dry_run 1` 检查截面是否与网格相交并报告所需单元数，不写文件。

- `kind` 区分截面 `plane` 和边界 `patch`。每行包含时刻、面积、有符号质量流率，以及按面积平均的静压、总压、马赫数、平动温度和各组分质量分数。`mdot_<组分>_kg_s` 对局部质量分数与有符号质量通量的乘积积分，不含分子扩散。总压按当地声速和当地比热比近似计算。
- 截面固定在实验室坐标系，沿坐标轴正向为正，另给速度均匀度 `U_unif`。边界按相对网格的向外流量计正。启用 `--wall_forces 1` 后，壁面行还会输出压力载荷 `Fx_N` 至 `Fz_N` 和切向黏性力估计 `Fvx_N` 至 `Fvz_N`。不适用的列留空。
- 重叠网格统计使用包含插值单元的背景场。GPU 从已接受的状态求面值、积分和速度方差，每次采样只向主机回传每个边界和截面的一条汇总记录。几何数据每批最多 16,384 项，单批且静止时常驻显存。运动网格上的固定 y 截面须一直与网格相交。即使只输出终端摘要也使用同一套 GPU 统计。严格的时间积分守恒检查还需要各阶段的数值通量。

## 运行历史与统一来流参数

二维和三维 CPU、GPU 程序均支持 `--Ma1`（非负马赫数）、`--p1`（静压，Pa）、`--T1` 和 `--theta`。长算例可减少全场快照，另存一份可实时读取的 CSV。

```bash
./odw2d_gpu --dx 64e-6 --Ma1 7 --p1 101325 --T1 300 --mode neq \
  --tend 5e-6 --snap 0 --out first --history_csv first.csv --history_every 50 \
  --restart_save flow.odwrst --restart_every 250 --perf_json first.json
```

- 首行对应初始状态，此后每到 `--history_every` 的整数倍（默认 100 步）和末步各写一行，立即刷新。续算从载入状态开始记录，跳过内部重算的旧步。每次运行使用新的文件名，以免覆盖原记录。
- 历史记录包含背景域质量、动量、总能量、温压极值、最大马赫数、最大绝对温差 |T−Tv|。二维取 1 m 厚度。重叠网格只统计整个背景域，包含重叠区，不叠加前景。LTS 的时间为伪时间。
- `rho_rel_l2` 和 `p_rel_l2` 分别表示密度和压力相邻两次采样的体积加权相对变化。计算式为 `sqrt(Σ V (q−q_old)² / Σ V q_old²)`，首行取 0。数值取决于采样间隔，不能当作离散方程残差。
- CUDA 在显卡上完成分块统计，每个背景单元保留上次的密度和压力。未启用 `--history_csv` 时不分配这些数组。
- `--check_conservation 1` 在 GPU 上直接归约原始守恒量，初末时刻各回传一条汇总记录。三维写断点时在独立显存中补齐末步压力峰值。载入或回放前，GPU 在两套网格上检查实际使用的状态。预检只读取断点并检查文件布局、配置、校验和及有限值。
- 二维、三维 GPU 可加 `--history_species 1`。每个组分各有五列，例如 `mass_H2_kg`、`Y_H2_min`、`Y_H2_max`、`Y_H2_min_cell`、`Y_H2_max_cell`。极值相同时优先取最小的背景单元号，从 0 开始。设备端完成两次归约，每次采样只额外回传每种组分的一条记录。算例工具用 `--set history_species=1` 即可生成 `history.csv`。
- 组分质量直接积分保存的组分密度，质量分数用该密度除以求解器解码的混合物密度，保留负值以便定位异常。`species_mass_rel_error` 表示 `(Σ组分质量−混合物质量)/混合物质量`。内置九组分机理另给出 `element_H_kg`、`element_O_kg` 和 `element_N_kg`。这些是采样时刻的域内总量。判断跨时刻的守恒还要考虑边界通量与重叠网格交换。
- 二维 CUDA 重叠网格在前景追上背景时间时统一回填接收区与洞区。写快照不再改动后续时间步的输入。新版本拒绝旧版二维 CUDA 重叠网格断点。插值交换本身不保证跨网格的通量严格守恒。
- `--dt_max S` 用秒指定时间步上限，仍受 CFL、终止时刻等约束。`--out_fmt none` 停写全场文件，继续保留探针、历史、性能统计和检查点。三维的 `--snap` 仍影响步长。

### 按组分名设置 GPU 来流

用 `--inflow_mix 'X_H2=2,X_O2=1,X_N2=3.76,X_H2O=0.1'` 可在零维、二维和三维 GPU 程序中指定基准混合气。也可按质量比输入，如 `--inflow_mix 'Y_N2=77,Y_O2=23'`。支持内置和自定义机理，组分名区分大小写。程序按机理顺序归一化，未列出的组分为零。一个配比只能使用一种基准。该选项与全局 `--phi`、当量比剖面及 `--inflow_Y` 互斥。

- 二维和三维的均匀初场与公共入口共用基准配比。局部区域可用自己的 `X_`、`Y_` 或内置机理的 `phi` 覆盖，只改变温度或速度时会继承基准配比。用 `--inflow_at 0.001,0 --dry_run 1` 查看归一化后的各组分质量分数。更改入口配比需要重新初始化。
- 零维可单独使用，也可配合表头为 `id,p_Pa,T_K[,Tv_K]` 的 `--conditions_csv`，让各行共用配比。需要逐行改变组分时，直接使用表内组分列。

## 独立振动温度

GPU 双温和自定义机理直接遍历有效单元。二维重叠网格仍按掩码筛选，内置单温机理仍预筛低温单元。两种维度都按线程束合并刚性单元的入队请求。三维仅在启用 PaSR 混合时间时分配对应数组。`check-gpu-build` 包含稀疏和不满一个线程束的清单检查。

二维和三维 CUDA 求解器支持 `--mode neq --chem 1 --vt_only 1`。该模式只做振动与平动转动能量交换，关闭化学反应和 PaSR 源项。源项保持组分、动量和总能量不变。输运、扩散和边界通量仍可改变单元状态。若也要关闭弛豫，请用 `--chem 0` 并去掉 `--vt_only 1`。必须使用含振动模态的机理。

GPU 双温模式按更新后的状态判断是否发生弛豫。即使入口处 `T=Tv`，输运后的低温单元也可能需要弛豫。内置机理原有的 `T < 350 K` 且 `|T-Tv| < 1 K` 弛豫跳过条件和低于 450 K 的化学反应截断仍保留。二维终端的 `maxT` 与有符号的 `max(T-Tv)` 来自已接受的背景场。历史文件另存最大绝对温差。使用新筛选方式的内置机理双温 CUDA 断点与旧版默认同温入口的反应断点不兼容。仅弛豫和完整化学模式的断点也不可互换。

双温模式可用 `--mode neq --T1 1200 --Tv1 800` 分别设置平动转动温度和振动温度。未指定 Tv 时，默认跟随入口当地的 T。`--inflow_Tv_y0` 和 `--inflow_Tv_y1` 成对设置空间剖面，`--inflow_Tv_amp` 给出相对扰动幅值。入口 CSV 可在最后增加一列 `Tv_K`。三维总压和流量入口还可指定 `tv=800`。详见 [入口约定](INFLOW_OUTPUT.md)。

### 来流同时随高度和时间变化

二维 GPU 默认用 `--inflow_stages 2`，预测时读取步初来流，校正时读取步末来流。末步截短时使用截短后的步长。静态入口只需读取一次。旧版二维非定常入口使用步初值完成两个阶段，继续此类断点时需指定 `--inflow_stages 1`。重叠网格另受前景 CFL 改动的兼容性限制。使用局部伪时间步时，入口按公共时钟采样。

```bash
python3 tools/odw_case.py check examples/time_height.json
./odw2d_gpu --dx 1e-4 --mode neq --inflow_csv examples/time_height.csv \
  --inflow_at 0.001,1e-8 --inflow_at 0.002,3e-8 --dry_run 1
```

[示例表](examples/time_height.csv) 的列为 `t_s,y_m,p_Pa,T_K,Mach,phi[,Tv_K]`。按时刻分组并递增排列，每组内高度严格递增。不同组可用不同数量和位置的测点。先对两组分别按高度插值，再按时间插值。超出范围时保持最近端点值。旧的单坐标表继续可用。

`--inflow_at 高度,时间` 可重复使用，单位为米和秒。输出包含剖面覆盖、波形和边界层修正后的公共入口值，尚未应用三维分区边界条件。预检不会改变初场。例中第一个查询应得到 125000 Pa、900 K、Tv 650 K、Mach 3 和当量比 1.5。批次运行时，结果写入清单的 `inflow_samples`。

GPU 的[变组分示例](examples/species_inlet_gpu.json)读取[高度与时间表](examples/species_inlet_gpu.csv)。坐标列后是 `p_Pa,T_K,Mach`，再写可选的 `Tv_K`，最后列出 `X_组分名` 或 `Y_组分名`。每行独立归一化，允许省略零组分。摩尔比表先插值摩尔分数再按分子量换算，质量比表直接插值质量分数。两者对同一组端点通常会给出不同的中间值。查询统一输出质量分数。

- 组分表只覆盖公共入口。均匀初场和三维指定总压或质量流量的入口采用基准配比。固定配比配合温压变化时，可在 `Mach` 或 `Tv_K` 列结束，内置机理须指定 `--inflow_mix`。自定义机理也可用 `--inflow_Y` 或机理默认值。
- 表内不能混用 `X_`、`Y_` 和 `phi`，组分列不能和当量比剖面或扰动同时使用。显存额外增加 `8 × 行数 × 机理组分数` 字节。续算时允许调换组分列顺序，修改插值基准或归一化后的配比需要重新初始化。

## GPU 零维批量反应器

每个 CUDA 线程推进一个独立、均匀、绝热、定容的状态，复用流场程序的机理、热力学、V-T 和化学子步。没有网格、边界或输运。先看 [五组初态](examples/reactors_gpu.csv) 的预检和零步报告。

```bash
make odw0d_gpu
./odw0d_gpu --conditions_csv examples/reactors_gpu.csv --mode neq --dry_run 1
./odw0d_gpu --conditions_csv examples/reactors_gpu.csv --mode neq --init_only 1 --out initial.csv
python3 tools/odw_report.py initial.csv -o initial.html --view reactors --field Tv_K
```

单个状态可以直接指定 `--T1`、`--p1`、`--Tv1`、`--phi`。批量模式用 `--conditions_csv` 替代这些参数。内置机理的表头为 `id,p_Pa,T_K,phi[,Tv_K]`。自定义机理去掉 `phi`，整批使用同一组 `--inflow_Y` 或机理自带组分。编号须唯一，用字母、数字、点、下划线或连字符，不以连字符开头。带 `Tv_K` 的输入要求双温和含振动模态的机理。缺省时振动温度跟随各行初温。

需要对照纯弛豫时，可单独运行以下短例。去掉 `--vt_only 1` 后使用机理默认的反应开关。用 `--chem 0` 同时关闭反应和弛豫。

```bash
./odw0d_gpu --mode neq --vt_only 1 --conditions_csv examples/reactors_gpu.csv \
  --dt 1e-8 --max_steps 11 --sample_every 1 --out relax.csv --perf_json relax.json
python3 tools/odw_report.py relax.csv -o relax.html --view reactors --field T_minus_Tv_K \
  --reactor-id relax --reactor-id reverse
```

* 默认 `--mode eq --T1 1500 --p1 101325 --dt 1e-9 --tend 2.5e-5`，温度单位 K，压力 Pa，时间 s。末步按终止时间截短。`--batch_steps 64` 限制单次内核调用的步数，无需为每一步传回完整状态。
* 默认写入 `reactor_gpu.csv`，每 `--sample_every 10` 步记录各编号，包含首末态。加 `--summary_only 1` 只保存各自末态。每组保留初始条件、温度、压力、密度、总能和振动能密度、各组分质量分数、相对质量变化以及触及化学子步上限的次数。完整 CSV 在成功后才替换目标文件。自定义输出名需保留 `.csv` 扩展名才能直接传给报告工具。
* `ignition_s` 用每个完整步的温度线性插值，记录第一次超过初温加 `--ignition_dT` 的时刻，默认温升 400 K。未达到或关闭反应时留空。双温体系的 V-T 交换也可引起温升。这个数只表示温升判据，不能单独证明化学点火。报告可重复使用 `--reactor-id` 筛选编号。

### 零步检查反应速率

```bash
./odw0d_gpu --export_yaml h2_builtin.yaml
./odw0d_gpu --mode eq --conditions_csv examples/rates_gpu.csv \
  --rates 1 --init_only 1 --out rates.csv
python3 tools/odw_report.py rates.csv -o rates.html --view reactors --field omega_OH_kmol_m3_s
```

- [零步示例](examples/rates_gpu.csv)包含 4 组人为指定的混合气，便于同时检查正逆反应。每行以 `id,p_Pa,T_K` 开始，双温可紧接 `Tv_K`，随后按机理顺序列出全部 `Y_组分名`。此格式替代当量比列或自定义机理的 `--inflow_Y`。质量分数必须非负、总和为有限正数，读取后按行归一化。`Y0_*` 保留初始配比。
- 也可把组分列全部改为 `X_组分名` 输入摩尔比。默认 `--species_columns ordered` 要求写全并按机理顺序排列。指定 `--species_columns named` 后可只写非零组分，列顺序任意，未写的组分取零。两种格式都不能混用质量比和摩尔比。CUDA 将摩尔比换算为质量分数，`Y0_*` 仍输出初始质量分数。用 `./odw0d_gpu --mode neq --conditions_csv examples/moles_gpu.csv --species_columns named --init_only 1 --out moles.csv` 可预览[三列摩尔比示例](examples/moles_gpu.csv)。
- `--rates 1` 在选中的输出时刻调用 GPU 化学源项计算。`omega_组分名_kmol_m3_s` 是组分净生成率，负号表示消耗。`rop_序号_kmol_m3_s` 是正向减逆向的反应进度速率，按机理中的反应顺序从 1 编号。两者单位均为 kmol/(m³·s)，未经过隐式时间积分。内置机理按求解器规则在 T < 450 K 时关闭化学源项。
- `heat_release_W_m3` 是总化学放热率，`heat_release_序号_W_m3` 是各条反应的贡献，单位 W/m³，正值放热，负值吸热。零维与二维、三维测点使用相同定义。选择报告中的“查看放热率”，可以按绝对值排列某个反应器或测点在末次采样时的反应贡献。
- 逐反应贡献为负的反应焓乘以净进度速率。反应焓按净计量数求和，组分摩尔焓为 `W × [(cv_tr + R) T + hf0 + ev(Tv)]`。单温时取 `Tv = T`。焓采用与能量通量一致的热力学模型，在 298.15 K 与 NASA7 对齐。它只用于诊断，不会再次加入包含生成能的总能量。该量不包含 V-T 弛豫、壁面换热或输运，也不能直接当作定容温升率。
- `--export_yaml` 单独使用，导出内置平衡反应和 NASA7 数据。文件附带振动温度与简并度，没有双温速率修正或 V-T 源项。

### 分开记录正逆反应速率

零维 GPU 使用 `--rates 1 --rate_pairs 1`，二维和三维 GPU 测点使用 `--point_rates 1 --rate_pairs 1`。[三维测点示例](examples/probe_rates_gpu.json)已开启此选项。默认关闭，打开后在 CSV 末尾按机理顺序为每个反应追加 `rop_fwd_序号_kmol_m3_s` 和 `rop_rev_序号_kmol_m3_s`。每个反应器或测点的每条反应额外占用 16 字节显存和 16 字节主机缓冲区。

两个方向都计入相应的浓度、第三体、压力相关和温度修正，未乘 PaSR 混合因子。不可逆反应的逆向值为零。正逆速率都很大时，净值也可能接近零。请用求解器直接输出的 `rop_序号_kmol_m3_s` 读取净值，手动相减可能受浮点舍入影响。离线报告中的“正逆速率”展示末次采样，按两个方向之和排序，每行色条表示该反应内部的正逆占比。

### GPU 放热功率和放热率场

二维与三维 CUDA 程序可以对每个网格的活动单元做体积积分。只读取已接受的状态，沿用 `--point_rates` 的瞬时机理速率与焓定义。该量没有乘 PaSR 混合系数，不含壁面导热或 V-T 弛豫，也不再加到已经包含生成焓的总能量里。

| 选项 | 用途 |
| --- | --- |
| `--heat_csv heat.csv` | 输出初始或载入状态、每次采样和终态。默认每 100 步采样 |
| `--heat_every N` | 指定正整数步数间隔。算例工具会自动管理文件路径 |
| `--heat_reactions 1` | 在每行追加按机理顺序编号的 `heat_release_1_W` 等列，编号从 1 开始 |
| `--heat_field 1` | VTK 和 Tecplot 快照追加 `heat_release_W_m3`。基本场和完整场均可，独立于 CSV |

每个时刻按 `grid` 分行。二维按 1 m 展宽计，曲线网格用单元实际面积，三维用单元体积。`volume_m3` 是活动单元总体积。`heat_release_W` 是带符号的净功率，等于放热单元的 `heat_positive_W` 加上吸热单元的 `heat_negative_W`。后者为负值或零。分类依据是单元净放热率，同一单元内不同反应可能互相抵消。

`heat_release_max_W_m3` 和 `heat_release_min_W_m3` 是带符号的局部极值。并列时取本网格编号最小的活动单元。`max_cell` 和 `min_cell` 从 0 开始，坐标随网格平移，附带当地 T 和 Tv。没有活动单元时极值列留空。重叠网格的洞区与插值接收区在快照中写零，统计时跳过，可用 `iblank=1` 筛选。前景与背景的活动体积可能存在重叠或缺口，请分别读取两行，直接相加不能保证全域守恒。

常规采样只传回汇总值。导出逐单元字段时，两套网格复用一块最多 512 KiB 的显存。所有选项默认关闭，开关这些诊断无需重建断点。

### GPU 化学子步预览

在零维、二维或三维 CUDA 程序上加 `--chem_preview_dt 秒`，给定一个大于 1e-18 秒的有限试探步长。可以在开始时或读入兼容断点后运行一次预览。配合 `--init_only 1` 只看当前状态。`--dry_run 1` 仅检查参数和显存预算。省略预览选项不分配预览缓冲区。该选项要求启用反应，不能与 `--vt_only 1` 合用，不改变计算步长或断点指纹。

```bash
python3 tools/odw_case.py init examples/probe_rates_gpu.json --out-dir runs/chem-preview
python3 tools/odw_report.py runs/chem-preview -o runs/chem-preview.html --view chem_preview
```

GPU 在当前守恒量和温度初值上直接复用源项积分器的浓度限制公式。建议子步等于最小组分时间尺度的四分之一，保留原有浓度与速率下限。预览不执行输运、V-T 弛豫、PaSR 修正或隐式更新。若建议子步结束后按试探步长仍会剩余超过 1e-18 秒，就计入 `split_cells`。双温源项实际推进时可能先经过弛豫，后续子步会重新估计速率。这里的数值只描述采样状态。

终端和 `perf.json` 中的 `chem_preview` 对每块网格给出一条记录，重叠网格跳过洞区和插值接收区。两块网格使用同一个试探步长，分别统计活动单元。前景子循环次数和局部时间步不参与预览。

- `active_cells` 包含低于内置温度阈值的 `cold_cells` 和其他组分净生成率全为零的 `zero_rate_cells`。这两类单元都不参与最小值比较。
- `min_substep_s` 是当前最小建议子步。记录包含网格内从 0 开始的 `cell`、坐标（米）和限制组分 `species`。只有时间尺度自身封顶时省略组分。零维用 `reactor_id` 标识输入行。并列时取编号最小者。整块没有非零反应源项时省略最小值与位置。
- 批量汇总保留完整记录，可用 `--view cases --field chem_preview_split` 比较各网格合计需拆分的活动单元数，用 `--field chem_preview_min_dt_s` 比较最小建议子步。详见[零步示例](GPU_QUICKSTART_CN.md#零步查看化学子步)。
- 以零维 CSV 生成报告时，显式传入同一次调用的 `--reactor-perf 文件`。即使筛选了 `--reactor-id`，预览和告警仍针对整批。工具会核对数量、末步和时间，以及预览给出的反应器编号。这些检查无法区分所有恰好同名且同一时刻结束的批次。

### GPU 化学子步上限

三个 CUDA 程序默认采用 `--chem_max_substeps 16 --chem_strict 0`。每次更新反应源项时，每个反应器或单元独立使用这一上限。更改策略要求启用化学反应。二维和三维把非默认策略写入断点指纹，续算时需保持相同设置。默认策略保留原有断点兼容性。

到达最后一个允许的子步时，若按当前建议步长执行后仍会剩余超过 1e-18 秒，默认用这一个子步走完剩余时间，并在结束时告警。启用 `--chem_strict 1` 后，程序会在执行过大的子步之前报错，指出步号和位置，以非零状态退出。可以减小零维的 `--dt` 或流场的 `--dt_max`，也可以提高子步上限（正整数），再检查时间步敏感性。告警数为零也不能证明时间精度达标。

- 加 `--perf_json perf.json` 会写入策略和 `chem_forced`，统计**本次调用**中强制完成的源项更新次数。前景子循环和内部回放的每次实际更新都计数。二维、三维的 `chem_forced_fg` 已包含在总数内。计数不随采样间隔变化，不从断点继承。
- 如果总数大于零，`chem_first_forced_step` 表示最早的外层步号，从 1 开始。同一步内优先选背景，再取最小编号。网格名见 `chem_first_forced_grid`（`bg`、`fg` 或 `reactor`），网格内单元编号或反应器行号见 `chem_first_forced_cell`，从 0 开始。零维 CSV 的 `substep_cap_hits` 还包括恰好在最后一次调用正常完成的步。
- GPU 批量算例在 `summary.csv` 中保留这些指标，复用已完成算例时沿用原记录。[离线报告](tools/odw_report.py)可用 `--view cases --field chem_forced` 比较各算例。空白表示无该项数据。

### 双温反应速率与断点兼容性

内置机理的 CVCV 修正采用 [Shi 等人论文的式（5）](https://ira.lib.polyu.edu.hk/bitstream/10397/106528/1/Zhang_Assessment_Vibrational_Non-Equilibrium.pdf#page=5) 中各配分函数的温度参数。保留仓库原有的正逆反应分配、控制分子的第一个振动模态、α = 0.5、U = 50000 K、E_d/R = 55000 K 及修正因子限幅 [0.05, 5]。活化温度非正时保持因子为 1。倒温度为零时用解析极限。当 Tv 趋近 T 时，修正因子连续趋近 1。

**从 `deff406` 或更早版本升级时，内置机理的双温反应算例需重新初始化。** 旧公式在温差跨过 1 K 时可能跳到 5 倍上限。二维和三维 CUDA 程序会拒绝旧的双温反应断点。这次修正不改变单温、关闭化学或仅 V-T 弛豫时的断点兼容性。

`make check-gpu-build` 用零维 GPU 反应器与 Python 标准库核对 R5、R10、R18 相对同温状态的速率比。可选的 `make check-rates-gpu` 需要 Cantera 和 NumPy，按 4 个单温和 48 个双温状态核对全部 19 个反应、组分净生成率及放热率。[测试](tests/rate_gpu_checks.py)在 Cantera 给出的单温正逆速率上，用独立的双精度公式施加 QCT-Park 与 CVCV 修正。净反应速率误差按正逆速率之和归一化，减少相消影响。测试不推进时间，也不验证模型参数的实验精度。

## 可选的旧版零维对照

旧版 `make odw0d_cpu` 仍可单独调用。上面的 GPU 反应器和速率检查不依赖这个程序。

```bash
make odw0d_cpu
./odw0d_cpu --mode eq --T1 1500 --p1 101325 --phi 1 --dt 1e-9 --tend 25e-6 --out eq.csv
./odw0d_cpu --mode neq --T1 1800 --Tv1 700 --vt_only 1 --out relaxation.csv
./odw0d_cpu --export_yaml h2_builtin.yaml
```

CSV 输出时间、T、Tv、静压、密度、总能量密度、振动能量密度和各组分质量分数。`--sample_every` 只改变输出频率。`ignition_s` 是首次达到初温加 `--ignition_dT`（默认 400 K）的线性插值时刻，未达到显示 `none`。`substep_cap_hits` 统计用到第 16 个化学子步的外层步数，可配合步长加密检查。

仅内置机理可导出单温 Cantera YAML。`python3 tests/cantera_checks.py` 使用 Cantera、SciPy、NumPy、PyYAML 独立积分两组单温点火算例。此项对照共享机理参数，采用求解器的平动、转动与谐振子能量关系，不验证双温速率模型或实验精度。求解器运行无需这些库。

## 三维 GPU 展向周期边界

`--periodic_z 1` 把 z 方向两端配成内部面。每对面只计算一次通量，相邻单元以相反符号更新。重构、黏性通量、组分扩散、网格质量和纹影量使用跨端的实际距离。默认仍为原边界条件。

- 内置六面体允许单层。内置四面体需偶数层，保证两端的三角形剖分相同。导入网格要求两端分别位于恒定的最小、最大 z 平面，均为对称面，且沿 z 平移后顶点坐标和面剖分一一对应。两端不能再用 `--bc` 覆盖。
- 重叠网格要求两套网格覆盖相同的展向范围，层数可以不同。背景到前景的供体按最短周期距离选择，前景到背景的三线性插值跨越首尾两层。两套网格间的插值仍有守恒误差。
- 预检输出 `periodic_z grid=bg pairs=...`，批量工具把记录写入清单。周期面不计入外边界载荷和质量流量。用 `--plane_probe` 分别查看两个端面内侧的状态。更改周期设置需要重新初始化。
- [四层示例](examples/periodic_gpu.json)关闭反应，只在第一层放入氢气。预览和检查方法见[快速上手](GPU_QUICKSTART_CN.md#三维展向周期边界)。

## 三维 GPU 组分扩散

三维 CUDA 用 `--diff 1` 开启内面组分扩散，默认关闭。以下命令只导出[封闭域混合示例](examples/species_gpu.json)的初场。

```bash
python3 tools/odw_case.py init examples/species_gpu.json --out-dir runs/mixing-init
python3 tools/odw_report.py runs/mixing-init -o mixing-init.html --view points --field Y_H2
```

若要做短回归，将 `init` 改成 `run` 并另选新目录和报告文件。示例关闭化学和 V-T 源项，最多推进 11 步。测点位于初始分界面的空气侧。可对照测点的 `Y_H2` 和全域的 `mass_H2_kg`、`E_tot_J`。

- 两个 Heun 阶段都计算组分扩散。Lewis 数沿用二维表格，`--le 1` 可指定统一值。开启 `--diff 1 --turb 2` 后还会加入 SST 湍流扩散，`--sct` 默认 0.70。关闭三维 `--diff` 后两种组分扩散均关闭。
- 内部面按实际面积和中心法向间距计算通量，加入切向梯度修正。组分、焓和双温下的振动能共用供体限幅。物理边界采用零组分扩散通量。背景与前景各自受扩散步长约束，网格间插值仍会引入守恒误差。
- 每面额外存 16 字节几何量，预检会计算所需显存并检查法向间距。改变扩散开关或生效的 Lewis、Schmidt 数时须从初场重算。该模型未包含 Soret 效应、Dufour 效应和完整多组分扩散矩阵。

## 二维组分扩散

```bash
python3 gen_plot3d_sample.py channel.xyz --nx 40 --ny 20
./odw2d_gpu --grid channel.xyz --diff 1 --mode neq --T1 700 --Tv1 500 \
  --init_box x=0:0.002,phi=1.8 --dry_run 1
```

- 二维程序的 `--diff 1` 启用独立的显式 Fick 扩散步，输运组分和焓，双温模式下同时输运振动能。可用 `--le 1` 统一指定 Lewis 数。默认内置氢气机理按组分查表，自定义机理取 1。域外边界的扩散通量为零。
- 笛卡尔、单块 Plot3D 和带旋转前景的笛卡尔背景共用一套 CPU/CUDA 面通量算法。Plot3D 使用实际面矢量，在非正交网格上加入横向修正。预检会拒绝退化的扩散几何。Plot3D 背景与 `--overset 1` 无法同时使用。
- 校正速度使各组分净扩散质量通量之和为零。局部时间步模式下，相邻单元共用较小时间步计算扩散。各组分和能量使用同一面限幅系数，防止流出量超过供体中可用的组分和振动能。前景使用自己的网格间距和子步长。重叠网格之间的插值仍可能改变合并域的总量。
- 旧版扩散检查点采用不同的面通量更新方式，并可能跳过曲线或前景网格的扩散。模型校验会拒绝读取旧扩散检查点，切换算法后请从初场开始。

### 湍流、热量与能量输运

二维 CPU、GPU 都支持 `--turb 2 --sst_kin 100 --sst_win 1e5`。这两个值分别指定初始场和入口的湍动能（m²/s²）与比耗散率（1/s），前景和背景共用。也可以使用 `--turb 1` 代数模型，或用 `--turb 0 --noslip 1` 打开层流黏性与热传导。仅指定 `--turb 0` 时不启用黏性步。

湍流扩散通过 `--sct` 控制，独立分子扩散通过 `--diff` 控制。湍流组分通量携带焓，双温模式中扩散的振动能同时计入总能量。相邻单元按同一个面系数交换黏性动量、热量和组分，局部时间步取两侧较小值。重叠网格的前景也执行已启用的输运模型。旧版二维黏性和湍流检查点会被模型校验拒绝。

## 自定义气相反应机理

任选一种输入格式。Cantera 的 `.yaml` 和 `.yml` 文件需要 PyYAML。CHEMKIN 仅依赖 Python 标准库，若已内嵌热力学数据，可省略 `--therm`。

```bash
python3 tools/mech_gen.py gas.yaml -o gas.cuh --inflow "CH4:1,O2:2,N2:7.52"
make gpu MECH=gas.cuh

python3 tools/mech_gen.py gas.inp --therm therm.dat -o gas.cuh --inflow "NH3:1,H2:1,O2:1.25,N2:4.7"
make gpu MECH=gas.cuh
```

支持 NASA7、基元反应、三体反应及 Lindemann 和 Troe 压降反应。除碰撞体外，每侧最多三种组分。未知振动谱的组分按零振动模态处理。全耦合隐式求解所需内存与组分数的平方成正比。

默认按物质的量配比，加 `--inflow-mass` 改用质量配比。省略 `--inflow` 时默认为第一种组分的纯气体。二维和三维求解器均可用 `--inflow_Y` 按头文件顺序传入逗号分隔的质量分数，用 `--T1` 指定初始和来流温度（K）。自定义机理的组分配比不随入口剖面变化。运行不带 `MECH` 的 `make gpu` 即可恢复内置氢气/空气机理及当量比控制。

## 可压缩冷流

干空气机理只有一个组分（28.9647 g/mol，γ = 1.4），无反应。二维和三维求解器均可用 `--chem 0` 跳过化学反应和 V–T 弛豫。有反应时默认取 `1`，无反应时默认取 `0`。

```bash
make MECH=mechanisms/air_1sp.yaml
./odw2d_gpu --chem 0 --mode eq --dx 64e-6 --max_steps 20
./odw3d_gpu --chem 0 --mode eq --mesh_type gmsh --mesh_file duct.msh \
  --bc 'inlet:total_inlet:pt=110000,tt=300,dir=1;0;0' \
  --bc 'outlet:pressure_outlet:p=101325' \
  --bc wall:noslip_wall --bc sym:symmetry --tend 5e-4 --snap 0
```

三维 CPU 和 GPU 版均可读取 Gmsh 4.1 ASCII 网格，坐标单位为米。导出一阶体单元，每个外部三角形或四边形面须属于一个命名物理组。Gmsh 2.2 仍用 `--msh`。可重复使用 `--bc`，也可用 `--bc_file patches.txt` 每行写一条，支持 `#` 注释。

- 指定质量流量时将入口改为 `--bc 'inlet:massflow_inlet:mdot=6e-5,tt=300'`。两种入口方向均默认为面内法向。流量、压力和温度分别用 kg/s、Pa 和 K。SST 入口湍流强度取 1%。
- 使用上述入口或压力出口时初场默认静止，可用 `--Ma1` 指定初始马赫数，用 `--p1` 指定初始静压（默认 101325 Pa）。超声速入口外推马赫数，超声速出口忽略背压。
- `noslip_wall` 默认绝热。三维 GPU 可用 `--bc wall:noslip_wall:tw=400` 指定 400 K 恒温壁。末步和 `--surface_csv` 记录壁温、导热功率和平均热流密度，正值表示气体向壁面放热。`T_K` 仍为邻壁气温。见[双壁示例](examples/wall_gpu.json)和[导热模型](ODW3D.md#cuda-isothermal-walls)。
- `slip_wall` 和 `symmetry` 为法向相对速度为零的无剪切边界。命名边界在末步输出面积、向外质量流量（流入为负）、平均静压、平均总压和平均马赫数。内置网格可用 `--patch_stats 1` 开启统计。

建议使用单独的 `BUILD_DIR` 编译空气机理。若在源码目录切换了机理，调用不带 `MECH` 的 `make gpu` 可恢复内置氢气/空气机理。

### Sod 激波管

[Sod 算例](https://doi.org/10.1016/0021-9991(78)90023-2)用于在关闭化学反应时检查无黏通量和时间推进。参考解采用 γ = 1.4 的[理想气体 Euler 波曲线](https://www.clawpack.org/riemann_book/html/Euler.html)。比较时先按波前位置切分单元，再对密度、动量和总能量求单元平均，最后还原速度和压力。

```bash
# 单独编译空气版，机理生成需要 PyYAML。以下操作均不推进流场。
make -j2 BUILD_DIR=build/air MECH=mechanisms/air_1sp.yaml odw2d_gpu
python3 tools/sod_check.py case --solver odw2d_gpu --nx 80 --tau 0.2 --out sod.json
python3 tools/odw_case.py check sod.json --bin-dir build/air
python3 tools/sod_check.py reference --nx 80 --tau 0.2 --out exact.csv

# 需要实际计算和比对时再运行
python3 tools/odw_case.py run sod.json --bin-dir build/air --out-dir runs/sod
python3 tools/sod_check.py compare runs/sod/case-0001/points.csv --tau 0.2 --out comparison.csv
```

四个流场程序均可选，`--nx` 取偶数。左右无量纲状态 (ρ,u,p) 分别为 (1,0,1) 和 (0.125,0,0.1)。密度、速度、压力和长度尺度分别取左侧密度、√(pₗ/ρₗ)、左侧压力和 6 mm。无量纲时间 τ = t√(pₗ/ρₗ)/L 必须早于激波抵达出口的时刻。剖面 CSV 使用国际单位，JSON 给出测点线上三个无量纲变量各自的平均绝对误差。给 `compare` 指定 `--tau` 可以防止误用提前停止的结果，设置 `--max-l1` 后任一误差超限会返回状态码 1。

`make -j2 check-sod-gpu` 在 `build/air` 下只编译空气版 CUDA 程序，用 32 列网格、最多 12 步分别将二维和三维结果与精确解比较。要研究收敛性，需要固定 τ 逐次加密网格。

## 八组短算例

以下命令在同一个 Bash 终端运行。先建临时输出目录，避免覆盖已有结果。示例用于检查配置和输出，步数不足以判断流场是否收敛。

```bash
out=$(mktemp -d)
echo "$out"

# 1. Stage 1 层流滑移壁，对比 EQ 单温与 NEQ 双温
for mode in eq neq; do
    ./odw2d_gpu --dx 32e-6 --mode "$mode" --max_steps 20 --out "$out/stage1"
done

# 2. Stage 2 固定网格，启用 SST、无滑移壁和 PaSR
./odw2d_gpu --dx 32e-6 --mode neq --turb 2 --noslip 1 \
    --pasr 1 --max_steps 20 --out "$out/stage2"

# 3. Stage 3 网格沿 y 方向正弦平移，速度幅值 3.14 m/s，频率 100 kHz
./odw2d_gpu --dx 32e-6 --mode neq --turb 2 --noslip 1 --move_amp 3.14 \
    --move_freq 1e5 --max_steps 100 --out "$out/stage3"

# 4. 二维 Overset，入口当量比沿高度变化，叠加 10% 的正弦压力扰动
./odw2d_gpu --dx 64e-6 --overset 1 --ov_dx 50e-6 --ov_alpha 15 \
    --inflow_phi_y0 1.2 --inflow_phi_y1 0.6 --inflow_unsteady sin \
    --inflow_freq 2e5 --inflow_p_amp 0.1 --max_steps 40 --out_fmt both --out "$out/ov2"

# 5. 三维 Hex 背景加旋转前景，输出 Tecplot 双区域文件
./odw3d_gpu --mesh_type hex --nx 30 --ny 15 --nz 2 --overset 1 \
    --ov_dx 80e-6 --ov_alpha 15 --max_steps 20 --out_fmt tecplot --out "$out/ov3"

# 6. 三维 Tet，每个六面体分块剖成 5 个四面体，共 2000 个单元
./odw3d_gpu --mesh_type tet --nx 20 --ny 10 --nz 2 --max_steps 20 --out "$out/tet"

# 7. 导入随附的 Gmsh 2.2 ASCII 混合单元网格
./odw3d_gpu --msh tests/odw3d_mixed.msh --tend 1e-8 --out "$out/gmsh"

# 8. 用上级 HFOAM 仓库的 Stage 2 模板生成网格，导入串行 ASCII polyMesh
mkdir -p "$out/foam/constant" &&
    cp -r ../stage2/system "$out/foam/" &&
    (source ../env.sh && blockMesh -case "$out/foam") &&
    ./odw3d_gpu --polymesh "$out/foam/constant/polyMesh" --max_steps 20 --out "$out/foam3"
```

- 只有第 8 组的建网步骤依赖上级仓库。已有 OpenFOAM 网格时，直接把 `--polymesh` 指向含 `points`、`faces`、`owner`、`neighbour` 和 `boundary` 的目录。导入坐标按米读取。
- 长度用 m，时间用 s。`--max_steps` 为正时，二维和三维均在步数或 `--tend` 先到时停止。按时间运行可省略步数，指定 `--tend 5e-6 --snap 1e-6`。二维 GPU 在批次结束时检查输出时刻。
- 二维 `--grid 文件.xyz` 读取单块 Plot3D 曲线网格，支持 Fick 扩散。二维重叠网格要求笛卡尔背景。
- `--out` 指定文件名前缀，父目录需已存在。默认写完整 VTK，`--full_out 0` 只写基本场。Overset 的前景 VTK 文件名含 `_fg`，Tecplot 将两套网格写入同一份 `.dat`。
- GPU 快照在设备上恢复温度、压力、组分、速度和湍流诊断量。完整场的纹影量也在 GPU 计算，二维采用物理坐标差分，三维采用双精度加权最小二乘。只写二维 VTK 时，GPU 直接准备大端单精度字段和整数掩码。放热率场始终保留双精度。
- `--perf_json` 的 `snapshot_transfers` 记录本次运行写出的网格区域数、单元数、常规字段分块数和实际传回主机的字节数。两种格式同时写时共用一次取数。只统计快照载荷及其状态字，不含断点、采样记录、网格上传和文件格式开销。没有快照时省略该项。
- 来流表格式和输出字段见 [INFLOW_OUTPUT.md](INFLOW_OUTPUT.md)，三维网格与边界约定见 [ODW3D.md](ODW3D.md)。

## 文件索引

### 公共模型、来流和输出

| 文件 | 用途 |
|---|---|
| `Makefile` | 定义四个可执行程序的编译参数和依赖。 |
| `odw2d_common.hpp` | 定义工况、公共参数解析、中文帮助和 ALE 网格速度。 |
| `mech_data.cuh` | 保存 9 组分、19 反应机理及振动弛豫参数。 |
| `thermo_vt.cuh` | 恢复温度、压力和声速，建立并查询 V-T 弛豫表。 |
| `chem_step_v4.cuh` | 积分振动弛豫和有限速率化学源项，求解六阶增量方程。 |
| `pasr_tci.cuh` | 估算二维湍流混合时间，计算各维度共用的 PaSR 反应分数。 |
| `inflow_profile.cuh` | 读取 CSV、叠加空间剖面和时间扰动，构造入口状态。 |
| `tecplot_writer.hpp` | 统一字段顺序和有限值检查，写 Tecplot 文本文件。 |

### 二维结构网格

| 文件 | 用途 |
|---|---|
| `main_gpu_v4.cu` | 解析二维 GPU 参数，调度 CUDA 核、计算图、探针和快照。 |
| `main_cpu_v4.cpp` | 组织 OpenMP 分块推进、湍流、化学和重叠网格交换。 |
| `flux_hllc_fast.cuh` | 计算受限斜率和 ALE HLLC/HLL 混合通量。 |
| `diffusion_fick.cuh` | 计算组分扩散及其携带的焓和振动能。 |
| `turbulence_pysr_gpu.cuh` | 定义代数湍流模型、PySR 修正和黏性通量。 |
| `k_omega_sst_gpu.cuh` | 实现 SST 单元更新，管理设备端湍流数组。 |
| `turb_tiled_fast.cuh` | 在笛卡尔网格上分块计算黏性输运和 SST。 |
| `curvilinear_grid.cuh` | 读 Plot3D、计算网格几何，提供曲线网格输运核。 |
| `curvilinear_tiled_fast.cuh` | 在曲线网格上分块计算对流、黏性项和 SST。 |
| `overset_2d.cuh` | 在 GPU 上标记覆盖区、双向插值并推进前景网格。 |
| `snapshot_2d.hpp` | 恢复二维场量、计算纹影并写 VTK 和 Tecplot 区域。 |
| `cuda_snapshot.cuh` | 分块组织 CUDA 快照，按格式生成双精度行或大端二进制列。 |
| `cuda_initial.cuh` | 按物理坐标选择初始区域，在设备端写入守恒量并统计命中数。 |
| `gen_plot3d_sample.py` | 生成并回读校验近壁加密的 Plot3D 示例网格。 |

### 三维非结构网格

| 文件 | 用途 |
|---|---|
| `main_3d_unstruct_gpu.cu` | 三维 CUDA 入口，调用公共驱动。 |
| `main_3d_unstruct_cpu.cpp` | 三维 OpenMP 入口，调用公共驱动。 |
| `solver_3d_unstruct.hpp` | 解析三维参数，初始化网格，执行 CPU 推进并管理两端快照。 |
| `solver_3d_gpu.cuh` | 调度 GPU 计算图、RK2 重试、化学子步和前景同步。 |
| `unstruct_mesh_3d.hpp` | 生成 Hex/Tet 或导入网格，建立面邻接表、求壁距并写 VTK。 |
| `periodic_3d.hpp` | 检查展向端面，建立共享通量的周期邻接关系。 |
| `flux_hllc_3d_unstruct.cuh` | 定义三维状态、边界镜像、受限重构和 ALE HLLC 通量。 |
| `flux_3d_gpu.cuh` | 在设备上恢复原始变量、计算梯度、稳定步长和面通量。 |
| `turb_sst_3d_unstruct.cuh` | 计算三维 SST 源项、非正交面黏性通量和 PaSR 混合时间。 |
| `overset_3d.cuh` | 构造旋转前景，搜索供体并执行双向插值。 |
| `tecplot_mesh_3d.hpp` | 将混合单元和一般多面体转换为 Tecplot 连接表。 |

### 验证与样例

| 文件 | 用途 |
|---|---|
| `tests/inflow_output_checks.py` | 对照四个程序的入口剖面、VTK 和 Tecplot 数据。 |
| `tests/odw3d_checks.cpp` | 检查网格几何、插值、ALE 通量与化学更新。 |
| `tests/odw3d_gpu_checks.py` | 检查三维场量、连接关系、重叠区标记和批量输出。 |
| `tests/odw3d_mixed.msh` | 提供含四面体、六面体、棱柱和棱锥的 Gmsh 测试网格。 |

## 许可协议与商业授权

本项目采用 **[PolyForm Noncommercial License 1.0.0](LICENSE)** 协议，仅供**非商业、学术研究、教学及个人学习**免费使用，**禁止未经授权的商业使用**。如需商业授权、企业级多卡/机理定制或工程技术合作，请通过 GitHub 联系作者。
