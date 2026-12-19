# 复现浅湖和 Susquehanna 水库的多目标优化

从仓库或解压目录的根目录运行下列命令。根目录下应能看到 `experiments/` 和 `src/`。代码从初始种群开始搜索，并将最终 ε 存档中的每条策略放到独立检验条件下重算目标值。无需下载作者的优化结果。目录中没有制图、显著性检验或论文事后分析脚本。

## 先跑通一个案例

建议新建 Python 3.11 的 64 位环境。Windows 使用 Intel oneAPI Fortran 编译器 ifx 和 Visual Studio 2022 的 C++ 构建工具。Linux 使用带 OpenMP 的 gfortran。已配置环境时可直接从安装依赖开始。

~~~sh
conda create -n dps-paper python=3.11 -y
conda activate dps-paper
python -m pip install -r experiments/requirements.txt
python experiments/build.py
python experiments/susquehanna/prepare_data.py
python experiments/lake_problem/main_lake.py --smoke
python experiments/susquehanna/main_susquehanna.py --smoke
~~~

两个独立入口不带参数时也会试跑。浅湖默认用 1 个输入、种子 10，水库默认用 2 个输入、种子 110，均使用改进高斯 RBF。只需要一个模型时，可给编译命令加 --case lake 或 --case reservoir。浅湖不需要水库数据。

试跑执行 500 次搜索评价，并对整个最终 ε 存档执行论文规定的独立检验。试跑硬门控在第 100、200、300 次评价处提前切换，正式实验保留原有安排。试跑结果写到 experiments/results/smoke/，请勿用于论文比较。

## 正式复现

下列单次运行命令会直接使用论文预算。

~~~sh
python experiments/lake_problem/main_lake.py --inputs 5 --family Sparse_SGPWA_hard --seed 10
python experiments/susquehanna/main_susquehanna.py --inputs 12 --family Trend_Wendland_C2 --seed 110
~~~

| 案例 | 输入数 B | 动作数 | 每次搜索评价预算 | 种子 | 主实验 | 半径对照 |
|---|---|---|---|---|---|---|
| 浅湖 | 1、5 | 1 | 1,000,000 | 10 至 100，间隔 10 | 120 | 20 |
| 水库 | 2、6、12 | 4 | 2,000,000 | 110 至 200，间隔 10 | 180 | 30 |

| 方法 | --family 参数 |
|---|---|
| 改进高斯 RBF | Gaussian_RBF |
| Wendland C² | Wendland_C2 |
| Trend-Wendland C² | Trend_Wendland_C2 |
| 加性三次 B 样条 | Cubic_BSpline |
| 软门控 Sparse SG-PWA | Sparse_SGPWA_soft |
| 硬门控 Sparse SG-PWA | Sparse_SGPWA_hard |
| 高斯半径对照 | Gaussian_RBF_r01 |

主实验中的核半径按对数尺度编码，范围为 0.02 至 3√B。对照只更改高斯半径的范围、编码和初始化，直接在 [0.02, 1] 内均匀初始化并优化。存档保留物理半径，进入模拟器前才转换编码。对照与主实验中的高斯策略按种子配对。

先列任务，再根据需要选一条运行命令。--list 只打印任务。--suite all 包含 main 和 radius，三条命令不需要重复执行。

~~~sh
python experiments/run.py --suite all --list
python experiments/run.py --suite main --resume
python experiments/run.py --suite radius --resume
python experiments/run.py --suite all --resume
~~~

整个实验包含 350 次搜索，合计 5.6 亿次预算内评价，另有门控切换重评与独立检验。默认依次运行，每次模拟使用两个 OpenMP 线程。可以按案例、输入数和种子拆分，例如只运行水库 B = 6、种子 120 下的六种策略。

~~~sh
python experiments/run.py --case reservoir --inputs 6 --seed 120 --suite main --resume
~~~

同一输出目录中不要同时启动相同任务。可用 --output 指定其他根目录。按一次 Ctrl+C 后程序在代际边界保存断点并暂停。使用原命令加 --resume 可继续并核验已完成的存档和 CSV。只加载自己生成的可信检查点。继续同一任务时保留原代码、编译产物、输入、软件环境和线程数。重新编译或修改代码后请使用新的输出目录。

## 从输入到目标

- **浅湖**。每个种子使用 100 条各 100 年的天然入流序列，生成种子为 1000 加搜索种子。相同种子的各方法使用相同的生成规则。代码读取 lake_problem/data/inflows.npz 中已固定的训练入流，并按 inflows.json 匹配每次正式运行的原始校验值。原始 Windows 和 Linux 训练数组的逐元素最大绝对差约为 1.04×10⁻¹⁷。独立检验统一使用种子 99999 生成并保存的 1,000 条各 100 年的序列。B = 1 使用最近观测的磷浓度。B = 5 使用最近四次观测及最近三次的均值。原模拟器初始浓度为 0，第一期排放量为 0.10，此后将策略输出映射并截断至 [0.01, 0.10]。保留原程序对超出名义归一化范围的浓度的处理。最小化跨情景年均磷浓度的最大值，最大化效用、惯性与可靠性。
- **水库**。水库目录已包含论文用到的 17 组输入数组。使用 1932 年水文条件优化，用之后 66 年连续模拟检验。每 4 小时决定三处取水量和一个目标下泄量。初始水位分别为 108.5 ft 和 505 ft。B = 2 包含年内时间和 Conowingo 水位。B = 6 增加 Muddy Run 水位、前一日与近七日入流信息和电价。B = 12 另含蒸发、侧向入流、Muddy Run 入流和近期入流均值等六项。年均水电收入、三处供水可靠性和游憩可靠性取最大，环境缺水指数取最小。游憩计算按同一单位比较实际水位和目标水位。
- **优化**。使用 Platypus 1.1.0 的 ε-NSGAII，初始种群 100。浅湖四个目标的 ε 均为 0.05。水库按输出顺序取 0.5、0.05、0.05、0.05、0.001、0.05。软门控全程 τ = 0.04。硬门控从 τ = 0.08 开始，两次降至 0.04 和 0.015，最后切换为硬阈值。浅湖三次切换在 17 万、33 万、40 万次评价，水库在 25 万、50 万、60 万次评价。原种群和存档在切换时重评，重评次数单列。每代结束时检查预算，实际次数可能略高于目标。
- **复现精度**。原实验在多台 Windows 和 Linux 主机上运行。即使固定了输入，编译器和浮点运算的差异仍可能改变迭代搜索路径。任务日志记录软件版本、输入和模拟器校验值。跨平台复现不能保证整个存档逐字节一致。

## 读结果

正式输出位于 experiments/results/paper/lake/ 和 experiments/results/paper/reservoir/。例如浅湖 B = 1、种子 10 的高斯结果位于 csv/B01/Gaussian_RBF/。

| 文件 | 内容 |
|---|---|
| 10_variables.csv | 每条 ε 存档策略的参数，参数顺序由 Policy.layout 给出 |
| 10_solution.csv | 同一批策略的训练目标值 |
| 10_test.csv | 同一批策略的独立检验目标值，按原顺序保留全部策略 |
| archives/*_final.npz | epsilon_x、epsilon_f、unbounded_x、unbounded_f 和检验目标。浅湖用 oos_objs，水库用 oos_hist66_objs |
| runs/*.json | 运行配置、实际评价次数、门控切换、优化进度和文件校验值 |
| checkpoints/ | 用于恢复搜索的优化器和随机数状态 |

三张 CSV 用同一运行内的 policy_id 对应。第 i 个编号对应 NPZ 中第 i−1 行。不同案例、输入、函数或种子下的相同编号没有对应关系。

## 校验与来源

本次在 Windows 上按相同输入运行了原程序和整理版的 35 组小预算任务，逐项比较了 ε 存档和无界存档中的参数与训练目标。35 组均一致。共检验 3,170 条最终 ε 存档策略，105 张 CSV 与 NPZ 对齐。未重跑全部 350 次正式预算。

跨平台核对发现，水库 B = 2、Gaussian_RBF、种子 110 在 1,000 次评价时，原 Linux 记录有 170 条 ε 存档策略，原程序和整理版在 Windows 上均为 174 条。这个检查说明跨平台搜索结果会有差异，无法单独确定差异来源。浅湖 B = 1、Gaussian_RBF、种子 20 的前 10 个进度记录与原 Windows 实验逐项一致。

可用下列命令自行检查本地编译版本。

~~~sh
python experiments/test_experiments.py -v
python experiments/run.py --suite all --smoke --resume
~~~

第一条命令检查任务数量、数据分配、所有策略接口、门控切换、断点恢复和 CSV 对齐。第二条在每种输入和函数组合下各跑一个种子，一共 35 次。水库数据可按需从 [MUSEH2O](https://github.com/JazminZatarain/MUSEH2O) 根目录重新构建。详情见[英文说明](README.md#provenance)。
