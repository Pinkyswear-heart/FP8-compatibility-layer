# tests/ — 测试、基准与验证（与核心代码分离）

> 性能数据来自 RTX 2080 Ti。GTX 10/16、RTX 20/30 系列的执行路径和安装方式见[项目说明](../README.md)。

本目录集中存放原来散落在仓库根目录、`tfp8/tests/`、`train/` 里的测试、基准、构建与独立校验代码。
核心实现仍在原处：C++ 核心 `fp8.h` / `fp8_gemm_kernel.cu` 在仓库根目录，Python 运行库在 `tfp8/`
（含 `examples/`），训练模拟在 `train/`，演示在 `demos/`。核心代码不依赖本目录。

所有命令都在**仓库根目录**运行（基准把 JSON 写入 `.verify/bench/...`）。

## 显卡兼容性

- `python -I tests/test_gpu_compat.py` 检查当前显卡、兼容路径、量化编码和分块结果。缺少第二张显卡时跳过跨卡测试。
- `python -I tests/check_cuda_archs.py 75 86` 使用 NVRTC 交叉编译 FP8、NVFP4 和 W4 内核。此命令需要带编译接口的 PyTorch，只生成二进制，不验证目标显卡运行结果。GTX 10/16 运行兼容路径无需此步骤。

## 内容与分类

| 文件 | 类别 | 说明 |
|---|---|---|
| `test_tfp8.py` | 数值门禁 | 覆盖 GEMV、GEMM、分块 cuBLAS、工作区预算和异常回退（pytest 兼容） |
| `test_fp8_sim.py` | 数值自检 | `train/fp8_sim.py` 的量化原语检查（编码器逐位一致、block 缩放、反向公式） |
| `verify_lut.py` | 独立校验 | 把 C++ demo 导出的 `lut_*.bin` 与 `torch.float8_e4m3fn/e5m2` 逐位对比 |
| `bench_transcode.py` | GPU 基准 | FP8 ↔ FP16 转译吞吐（带宽 / 解码 / 编码 / GEMV / GEMM / 地板），约 2 min |
| `bench_cpu_transcode.py` | CPU 基准 | 纯 CPU 转译吞吐（不初始化 CUDA），约 23 s |
| `benchmark.py` | 层基准 | 单层 4096×4096 各路径（BF16 / FP16 / 完整反量化 / fused / chunked）对比 |
| `bench_fp8_projection.py` | 层基准 | 大矩阵 W8A16 投影，含解码、矩阵乘、写回，支持旧版对照和 CUDA Graph |
| `bench_rows.py` | 微基准 | 按纯 kernel 时间比较 `GEMV_RADIUS` 变体 |
| `perf_decode.py` | 微基准 | M=1..8 decode 的 interleaved A/B：tfp8 GEMV vs 缓存 FP16 cuBLAS |
| `build_fp8_host.bat` | 构建 | 编译宿主测试程序（`cl`）；kernel 由 NVRTC 在运行时编译 |
| `fp8_gemm_host.cpp` | 宿主测试驱动 | 6 个配置对照 double 参考；同时导出 LUT 文件 |
| `fp8_gemm.exe` | 构建产物 | 宿主测试程序可执行文件（由上面两者生成） |
| `__init__.py` | 包标记 | 允许 `python -m tests.test_tfp8` 形式运行 |

## 复测 FP8 线性层

在不同显卡上使用相同命令和相同的 PyTorch 精度设置。第一条测量单次图回放，第二条测量每轮连续 64 次常规调用。去掉 `--square-only` 可覆盖多种行数、按通道和 128 元素分组的缩放方式，以及宽度为 11008 的前馈层投影。

```bash
python -I tests/bench_fp8_projection.py --reuse-output --rounds 31 --iters 192 --json .verify/bench/reuse.json
python -I tests/bench_fp8_projection.py --square-only --graph --rounds 101 --iters 1 --json .verify/bench/graph.json
python -I tests/bench_fp8_projection.py --square-only --rounds 15 --iters 64 --json .verify/bench/eager.json
python -I tests/bench_fp8_projection.py --square-only --rounds 15 --iters 64 --breakdown --json .verify/bench/parts.json
python -I tests/bench_fp8_projection.py --square-only --rounds 1 --iters 16384 --json .verify/bench/continuous.json
python -I tests/bench_gemv_pc.py --tokens 2 --group-size 128 --json .verify/bench/pair.json
python -I tests/bench_fp8_projection.py --small-batches --rounds 31 --iters 256 --json .verify/bench/tokens.json
```

`--reuse-output` 会对 1、2、8、16、32、64、128 行输入比较普通前向、复制结果和直接写入预分配输出。

`--breakdown` 在完整前向计时结束后，分别测量同一布局下的权重解码和纯 FP16 矩阵乘。它需要独立 cuBLAS 句柄和至少 32 MiB 工作区。JSON 中的 `isolated` 仅用于定位耗时，纯矩阵乘的计时跳过了权重解码。判断持续吞吐时请使用 `timings.current.overall_wall_tflops`，同时查看各轮耗时和中位数。

分块时，`isolated.panel_widths` 记录实际列宽。拆分测试在同一流上分别执行全部解码和全部矩阵乘，两个用时相加不能代替双流前向时间。`--rounds 1 --iters 16384` 连续执行 16384 次前向。`bench_gemv_pc.py` 比较双 token 的通用和专用 GEMV 内核，耗时对应一次双行调用。最后一条命令测量 1–8 个 token 的整批调用，分别使用按通道缩放和 128 分组缩放，另测 G=128 时的 9、12、16 个 token。可加 `--graph` 对比 CUDA Graph 回放。单行分组解码可用 `python -I tests/bench_gemv_pc.py --tokens 1 --group-size 64` 测量，包括复用输出的 `decode_into`。

需要指定形状时，可重复传入 `--shape M N K G`。M 是输入行数，N 是输出宽度，K 是输入宽度，G 是分组大小。G 应为 32 的正整数倍并整除 K，G=K 表示按通道缩放。M≤128 时终端会输出每批的微秒数，JSON 也记录吞吐量。以下命令依次测量 32 个 token 的分组解码、中等行数的融合投影和大矩阵双流分块。

```bash
python -I tests/bench_fp8_projection.py --rounds 31 --iters 192 --shape 32 4096 4096 128
python -I tests/bench_fp8_projection.py --rounds 23 --iters 80 --shape 512 4096 4096 4096 --shape 768 4096 4096 4096
python -I tests/bench_fp8_projection.py --rounds 21 --iters 36 --shape 3584 4096 4096 4096 --shape 4096 4096 8192 8192
```

可选的 `--baseline <旧版tfp8目录>` 加载本地可信的旧版包，目录应包含 `__init__.py`。两版使用相同的 E4M3FN 编码、缩放和 FP16 输入，交替执行。测试先与解码后的 FP16 权重、FP32 累加参考结果核对。每次推理都重新解码，计时排除首次编译、权重量化和预热。

吞吐量按 `2 × M × N × K` 除以耗时计算。JSON 中的 `effective_tflops` 取 CUDA 事件计时中位数，`median_wall_tflops` 取包含主机提交和同步的耗时中位数，`overall_wall_tflops` 按所有轮次总工作量和总耗时计算。它们反映 W8A16 单层的有效吞吐量，无法直接代表原生 W8A8 峰值或整模型生成速度。

## 常用命令

```bash
# 数值门禁 / 自检
python -I tests/test_tfp8.py
python -I tests/test_fp8_sim.py

# C++ 核心：重编译宿主测试驱动 + LUT 校验
tests\build_fp8_host.bat
tests\fp8_gemm.exe
python -I tests/verify_lut.py .

# 性能基准（GPU / CPU）
python -I tests/bench_transcode.py
CUDA_VISIBLE_DEVICES="" python -I tests/bench_cpu_transcode.py
python -I tests/benchmark.py
python -I tests/bench_rows.py
python -I tests/perf_decode.py
```

## 约定

- 从仓库根目录运行；`bench_transcode.py` / `bench_cpu_transcode.py` 用脚本位置推导仓库根目录，
  输出仍落在 `.verify/bench/`。
- 测试脚本在导入核心包之前把仓库根目录插入 `sys.path`（`test_fp8_sim.py` 还会加入 `train/`），
  因此 `python -I tests/xxx.py` 在任意 cwd 都能找到 `tfp8` / `fp8_sim`，同时 `-I` 仍可隔离外部环境变量。
- 历史验证报告（`.verify/`）保留写作当时的旧路径，不再随本次分类改动。

## FP4 与 FP8 推理对照

在仓库根目录运行以下命令。

- `python -I tests/test_fp4.py` 检查打包顺序、量化尾块、非对齐输入、融合计算和极小缩放因子。
- `python -I demos/nvfp4_demo.py --check-only` 检查内核寄存器、局部内存和 FP64 参考误差。
- `python -I tests/bench_fp4.py --llm --rounds 12` 对比 FP8 E4M3FN（每 128 个权重一组）、NVFP4（16）和 MXFP4（32）。省略 `--llm` 可只跑前馈模块。

每种格式从相同 FP16 权重转换。前馈模块为 4096 → 11008 → 4096 的门控 MLP，激活为 FP16。
计时包含解码、SiLU 和门控乘法，按三个稠密矩阵乘法的运算量折算有效 TFLOPS。
每轮轮换测试顺序，报告 CUDA 事件耗时中位数。相对 L2 误差以原始 FP16 输出为基准，越小越好。

模型测试使用随机初始化的 16 层解码器，按相同规则选择转换层。预填充 128 个 token 后，用 CUDA Graph
连续解码 24 步，计时包含 KV 缓存初始化和回放，不含编译、捕获、预填充及分词。每种格式分别与其常规生成结果核对。
模型状态大小只统计参数、缓冲区和 NVFP4 全局缩放值。输出偏差不能直接换算成任务准确率。

默认 NVFP4 在 513 行起转入分块 cuBLAS，现有配置指定的 `nvfp4_large_m` 仍优先。
MXFP4 在 5 至 512 行使用融合 Tensor Core 内核，无法加载时保留原有计算路径。

两种 FP4 格式共用 E2M1 解码器，每次在寄存器中展开四个数。对于 128 行以上且满足对齐和
规模条件的融合投影，内核直接读取压缩权重，计算当前分块时预取下一块。其余形状沿用带边界
检查的路径。NVFP4 的分块 cuBLAS 路径在 FP32 累加后、加偏置前应用全局缩放，避免小权重
因缩放因子提前转为 FP16 而消失。每次调用额外使用每行 4 字节的缩放向量。

`test_fp4.py` 穷举 65,536 种四元素编码组合，逐位验证解码结果，并分别测试两种预取分块、
不完整的末块、未对齐输入以及 512 和 513 行切换时的极小权重。
