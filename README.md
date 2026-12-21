# FP8 Compatibility Layer

在**没有原生 FP8 / FP4 硬件**的 NVIDIA Turing 显卡（RTX 2080 Ti，sm_75）上运行 **FP8、4-bit W4A16 与 TBF16** 模型的兼容层及多精度实测工具。

低精度权重以紧凑编码 + 缩放因子常驻显存：融合路径在 kernel 内即时解码，分块路径在有上限的临时工作区内解码并喂给 FP16 Tensor Core（FP32 累加），无需常驻完整 FP16 权重副本。

> 这个项目省的是**显存和带宽**，不是算力。Turing 没有 FP8 / FP4 张量核，它不会让你得到“原生 FP8 / FP4 算力”，但可以把原本 OOM 的 14B LLM 与 FLUX.1-dev 装进 11 GB 显存，并在带宽受限的 decode 阶段获得数倍提速。具体数字见下方[实测结果](#实测结果rtx-2080-ti)。

> [!IMPORTANT]
> **本项目只针对 NVIDIA GeForce RTX 2080 Ti。** 所有 kernel 的参数、性能数据和正确性验证都只在这张卡上做过。其他型号能否运行、结果是否正确、性能如何，目前都**尚不明确**，请勿直接套用。

## 特性

- **17 种机器学习精度格式统一管理**（[precision_runtime.py](precision_runtime.py)）：
  - **7 种 FP8 格式 + MXFP8 (`G=32`)**：`E4M3FN`、`E5M2`、`E4M3FNUZ`、`E5M2FNUZ`、`E4M3-IEEE`、`E3M4`（+6 dB）和 `E2M5`（最高 +10.3 dB）。对有 PyTorch 原生类型的格式，测试逐一核对全部 256 个编码；通用查表路径使用 512 B 共享内存缓存。
  - **5 种 4-bit W4A16 格式**（[demos/nvfp4_demo.py](demos/nvfp4_demo.py)、[w4a16_formats.py](w4a16_formats.py)）：`NVFP4`（Blackwell `E2M1 + G=16 E4M3FN + FP32`，4.50 b/w）、`MXFP4`（OCP `G=32 E8M0`，4.25 b/w）、`NF4`（QLoRA 16 档分位点，共享内存查表）、`INT4-Sym` 与 `INT4-Asym`。共 27 个 NVRTC `sm_75` 核函数，全部零寄存器溢出（`LocalB = 0`）。
  - **5 种原生高精度 + `TBF16`**：`FP16`、`BF16`、`TBF16`、`FP32`、`TF32`。`TBF16` 通过 2 的幂次逐行缩放借壳 Turing FP16 Tensor Core，保持 BF16 动态范围且大矩阵比原生 BF16 快 **8.1×**。
- **编码器与缩放粒度**：最近偶数舍入（RNE）+ 饱和防 Inf；支持 per-tensor、per-channel、per-K-group（16 / 32 / 64 / 128），scale 支持 FP32、FP16、E4M3FN 与 UE8M0（2 的幂）。
- **融合反量化与有界分块 kernel**：
  - GEMV（低 M decode）与 `NVFP4` 融合 `tc16 / tc32` Tensor Core 核
  - 64×64 WMMA GEMM，带寄存器预取双缓冲
  - 有界 `chunked` 路径（[tfp8/_chunked.py](tfp8/_chunked.py)）将 FP16 反量化权重和 cuBLAS FP32 累加缓冲放进同一块工作区（默认上限 32 MiB）
- **`tfp8` 运行库**：可直接替换 `nn.Linear` 的 `FP8Linear`，按 M 自动选路，支持 NaN/Inf 自动回退、tied weight 检测与逐模块精度规划。
- **真实场景 AI 画图引擎（文生图 / 图生图）**（[image_scenarios.py](image_scenarios.py)）：支持本地 `.safetensors` / Diffusers 预训练权重热替换，以及零下载完整管线（TextEncoder + 8× Conv2d VAE + CFG + DiT/FLUX，支持 `txt2img` 与 `img2img`）。
- **PySide6 桌面控制台**（[gui_switcher.py](gui_switcher.py) / [launch_gui.bat](launch_gui.bat)）：暗黑界面一键切换 17 种精度并同步配置，内置显存顾问及单层 / LLM / 文生图与图生图实测。
- **不依赖 nvcc**：kernel 由 NVRTC 在运行时编译，再用 ctypes 调 `cuLaunchKernel` 启动，绕开 Windows 上 MSVC 版本与 CUDA 冲突导致 nvcc 崩溃的问题。
- **FP8 训练数值模拟**：在小 Transformer 上对比 5 种 FP8 训练方案和 FP32 基线。

## 更新说明（2026-12）

相较上一版本（`52b0101`），本次更新包含以下主要改动：

1. **FP8 多格式与分块内存预算**：扩展至 7 种 ML FP8 格式 + `MXFP8 (G=32)`；`tfp8_dequant_f16` 新增 512 B 共享内存 LUT 缓存；引入 [tfp8/_chunked.py](tfp8/_chunked.py) 统一 `workspace_mb` 有界工作区；[tests/test_tfp8.py](tests/test_tfp8.py) 扩展至 **40 项**回归门禁并全部通过。
2. **新增 4-bit W4A16 与 `TBF16` 运行时**：新增 `NVFP4 / MXFP4 / NF4 / INT4-Sym / INT4-Asym` 27 个零溢出 `sm_75` 核函数与统一运行时 [precision_runtime.py](precision_runtime.py)。其中 `NF4` 码表迁入 `__shared__` 后 `4096² M=1` 提速 **2.92×**（`184.3 → 63.1 µs`）；`TBF16` 将 Turing 上 BF16 兼容计算从 `7.11 TF` 提升至 **57.70 TF（8.12×）**；单层权重显存相对 FP16 压缩 **72%–73%**，可在 11 GB 显存中运行 14B LLM 与 FLUX.1-dev。
3. **新增真实场景 AI 画图测试（文生图 + 图生图）**：新增 [image_scenarios.py](image_scenarios.py)，支持 Diffusers 真实 UNet/DiT 权重热替换与零下载全流程管线（含 TextEncoder、VAE、CFG、`strength` 图生图），并在大模型构建后主动清理显存碎片，消除 Windows WDDM 换页抖动，FLUX.1-dev `1024²` 20 步文生图实测稳定在 **24.49 s**（图生图 12 步 **14.83 s**）。
4. **新增 PySide6 图形化控制台**：新增 [gui_switcher.py](gui_switcher.py) 与 [launch_gui.bat](launch_gui.bat)，支持实时切换精度、查看显存估算与运行全套基准；修复 Windows Qt6 Fusion 暗黑模式下 `QComboBox` 下拉列表白底白字问题。
5. **许可证变更为 `MITNC-1.0`**：[LICENSE](LICENSE) 由原 `MIT` 切换为 **MIT + NO CLAUDE License (`MITNC-1.0`, `SPDX: LicenseRef-MITNC-1.0`)**，保留一般 MIT 使用权限，同时排除 Anthropic, PBC 及其关联方/爬虫/训练评估管线的授权并保留 TDM 权利。

## 环境要求

- **NVIDIA GeForce RTX 2080 Ti（Turing，sm_75）**：这是目前唯一支持的显卡。其他型号（包括其他 Turing 卡）的兼容性尚不明确
- Python 3.10+、PyTorch（CUDA 版，需要带 `torch.float8_*` dtype 和 NVRTC）
- 可选依赖：图形界面需 `PySide6`；Diffusers 预训练画图引擎需 `diffusers`、`transformers`、`safetensors`、`accelerate`
- 只编译 C++ 宿主测试程序时才需要 MSVC（`cl`）

```bash
pip install -r requirements.txt
```

## 快速开始

所有命令都在仓库根目录运行。

```bash
python -m tfp8                    # 自检 + 环境报告
python -I tests/test_tfp8.py      # 数值、分块显存和异常回退测试
```

### 在自己的模型上使用

```python
import torch
from tfp8 import FP8Config, prepare_model, report, weight_bytes

model = MyModel().half().cuda()

cfg = FP8Config(fmt="e4m3fn", profile="llm_safe", weight_group=None)  # None = per-channel；128 = 按 K 分组
model = prepare_model(model, domain="llm", config=cfg)                # 图像模型用 domain="image"

report(model)                 # 打印每个模块的处理决定（量化 / 保持原精度）及原因
print(weight_bytes(model))
```

也可以单独替换某一层：

```python
from tfp8 import FP8Linear

fp8_layer = FP8Linear.from_linear(linear, fmt="e4m3fn", group_size=128)
```

### 示例

```bash
python -m tfp8.examples.demo_llm --size tiny                       # Llama 结构 LLM：显存、logits 一致性、prefill/decode
python -m tfp8.examples.demo_image --size 64 --dim 512 --depth 8   # DiT 图像生成：显存、PSNR/SSIM、每步耗时
python -I demos/tiny_dlss.py --steps 800                           # 自建时域超分小网络，用 W8A8 融合 GEMM 推理
python -I demos/nvfp4_demo.py                                      # Blackwell NVFP4 (4.5 bit/w) W4A16 推理演示
python -I gui_switcher.py                                          # 启动多精度图形化控制台（FP8 / 4-bit / 原生高精度 + 文生图/图生图实测）
```

## 原理

### 1. FP8 是什么，以及为什么解码可以很便宜

FP8 就是用 1 个字节表示一个浮点数。8 位怎么分给指数和尾数有两种常见约定：E4M3FN 指数少、精度高、范围小，适合权重和前向激活；E5M2 指数多、范围大、精度低，适合梯度这类动态范围大的量。

关键在于：**FP16 也是指数在前、尾数在后的同构布局**，所以 FP8 转 FP16 不需要真的做浮点运算，只要把位搬到正确的位置上。E5M2 和 FP16 的指数 bias 都是 15，整体左移 8 位就得到对应的 FP16；E4M3FN 的 bias 是 7，差 8，补到指数字段上即可。

![FP8 的两种位布局及解码方式](docs/img/fp8-formats.svg)

CUDA 内核对 E4M3FN 和 E5M2 用位运算解码，另外五种格式各自使用 256 项查找表。

### 2. 核心思路：解码发生在 kernel 内部

常规的量化推理库通常是两步走：先用一个反量化 kernel 把 FP8 权重还原成完整的 FP16 张量写回显存，再调用 cuBLAS 做矩阵乘。这样确实能用上 Tensor Core，但显存里同时躺着 FP8 和 FP16 两份权重，**压缩带来的显存收益当场就还回去了**。

融合路径把解码放在矩阵乘 kernel 内部。每个线程块只解码自己要算的那一小块（tile），算完就丢。大矩阵还可选用下文的分块 cuBLAS 路径。

![常规反量化与融合解码的对比](docs/img/pipeline.svg)

代价是同一块权重会被不同的线程块重复解码。这个代价是否划算取决于 M，也就是下面的选路。

### 3. 缩放：为什么不能直接存 FP8

E4M3FN 的最大值只有 448，而且只有 3 位尾数。直接把权重塞进去，要么溢出，要么小值全被舍成 0。所以必须先除以一个缩放系数，把数值挪进 FP8 能表示的区间：

```
scale = max|w| / FP8_MAX        # 默认向上取整到 2 的幂
q     = RNE(clamp(w / scale, -FP8_MAX, FP8_MAX))
```

缩放系数**向上取整到 2 的幂**是有讲究的：乘除 2 的幂只动指数、不碰尾数，是无损的，因此量化和还原不会引入额外的舍入误差。

缩放的粒度是个取舍：每个输出通道一个系数（per-channel）开销最小；每 128 个输入维度一个系数（per-K-group）更能对付局部离群值，但系数更多、kernel 里也更麻烦。训练模拟那张表最能说明缩放的必要性——**完全不做缩放时，99.66% 的梯度直接下溢为 0，训练彻底停滞**。

激活侧还有一个独立的行缩放：每一行除以一个 2 的幂，把数值挪到远离 FP16 溢出的区间，这样 BF16 激活能安全地转成 FP16 去喂 Tensor Core（Turing 的 BF16 没有 Tensor Core 支持）。

### 4. 三条计算路径

同一个 `FP8Linear` 在不同 M 下走完全不同的 kernel，因为瓶颈不一样：M=1 时整层只读一遍权重，纯粹卡在显存带宽和 kernel 启动开销上；M 很大时计算量上来了，瓶颈变成算力。

![按 M 选路](docs/img/paths.svg)

这也解释了为什么 M ≥ 256 反而要退回「先展开再 cuBLAS」：这时解码只占总时间的 8% 左右，而自己写的 tile GEMM 实在追不上 cuBLAS。

#### 调整分块显存

`FP8Config(workspace_mb=32)` 为单次分块推理设置 32 MiB 的工作区。对输入 `[M, K]` 和权重 `[N, K]`，运行时每次解码 `n` 个输出通道，再按 `m` 行输入复用这份权重。工作区共需 `2 × n × K + 4 × m × n` 字节。行缩放和偏置在写回输出时应用。NVFP4、MXFP4、NF4 和两种 INT4 的分块路径使用相同策略。

调小工作区可降低显存峰值，也可能增加矩阵乘法次数。`workspace_mb=0` 保留最小分块模式，每块最多 64 个输出通道、256 行输入。预算不含输入、输出、激活转换、cuBLAS 内部缓冲或异常回退。并发调用各自使用工作区。

在桌面控制台的单层实测中，**权重**显示模型存储开销，**临时峰值**显示预热后单次前向的 PyTorch 显存增量峰值扣除输出张量后的数值。FP8 的 NaN/Inf 检查只在前三次前向执行，因此预热后的测量不含检查耗时。

### 5. 为什么主要省显存，不当算力卖

Turing 的 Tensor Core 只认 FP16，不认 FP8。所以无论怎么优化，最终送进计算单元的都是 FP16，**计算量和直接用 FP16 完全一样，还额外多了解码的开销**。能省的只有两样东西：权重占的显存（约 −44%），以及从显存搬运权重的带宽。

带宽是能换成速度的，但只在权重确实压着带宽的时候。M=1 时底层权重层（43–48 MB）已经跑到 1.32–1.53× 于 FP16 cuBLAS，小层（≤16 MB）只能到 0.86–1.01×（单次 kernel 提交约 28 µs 的地板），M≥4 则基本打平——那时 cuBLAS 自己也能吃满带宽。所以这个项目的定位仍然是**让放不下的模型能放下**：显存是它交付的东西，速度是顺带的，且只在一段 M 区间里成立。

### 参考资料

| 对应小节 | 资料 | 说明 |
|---|---|---|
| 1. 格式 | [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)（Micikevicius 等，2022） | E4M3 / E5M2 两种格式的定义，以及“前向用 E4M3、梯度用 E5M2”的依据 |
| 1. 格式 | [PyTorch 文档：`torch.float8_e4m3fn` / `float8_e5m2`](https://docs.pytorch.org/docs/stable/tensor_attributes.html) | 本项目逐位对照的参考实现 |
| 3. 缩放 | [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537)（Rouhani 等，2023） | 按 32 个元素一组、UE8M0（2 的幂）scale 的 block 缩放，对应本项目的 block32 / K-group 模式 |
| 3. 缩放 | [FP8 versus INT8 for efficient deep learning inference](https://arxiv.org/abs/2303.17951)（van Baalen 等，2023） | FP8 与 INT8 推理精度的对比 |
| 2、4. 融合解码 | [MARLIN](https://arxiv.org/abs/2408.11743)（Frantar 等，2024） | 同类思路：低比特权重常驻显存，在 kernel 内解码后喂 Tensor Core，用于 LLM 推理 |
| 2、4. kernel 实现 | [CUDA C++ Programming Guide：Warp Matrix Functions (WMMA)](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma) | 融合 GEMM 使用的 Tensor Core 接口 |
| 2、4. kernel 实现 | [NVRTC 文档](https://docs.nvidia.com/cuda/nvrtc/index.html) | 运行时编译 kernel、不依赖 nvcc 的方式 |
| 5. 硬件 | [NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine) | 在原生支持 FP8 的硬件（Hopper 及以后）上的 FP8 实现，可作为本项目所模拟对象的对照 |

这些资料说明的是思路的来源，不代表本项目复现了其中任何一个实现。

## 项目结构

| 路径 | 内容 |
|---|---|
| `tfp8/` | W8A16 运行库：`formats`（编解码 / LUT）、`quantize`、`linear`（`FP8Linear`）、`planner`、`_ext`（NVRTC + 启动）、`csrc/tfp8_kernels.cu`、`examples/` |
| `fp8.h`、`fp8_gemm_kernel.cu` | 独立的 C++/CUDA 核心：FP8 格式、编码器、LUT 和融合反量化 GEMM（W8A8，支持 block32 与 row/col 两种缩放） |
| `fp8_cuda.py` | 把 `fp8_gemm_kernel.cu` 接入 PyTorch 的最小 ctypes 绑定 |
| `lut_e4m3fn.bin`、`lut_e5m2.bin` | 宿主测试程序导出的 256 项解码表 |
| `train/` | FP8 训练数值模拟（`fp8_sim.py`）、对比实验（`train_compare.py`）、报告（`report.html`） |
| `demos/` | `tiny_dlss.py`：时域超分 demo；`nvfp4_demo.py`：NVFP4 (E2M1 + G=16 E4M3FN) W4A16 核函数与端到端演示 |
| `w4a16_formats.py` | 5 种 4-bit W4A16 格式（NVFP4、MXFP4、NF4、INT4-Sym、INT4-Asym）与零溢出 `sm_75` 融合核 |
| `precision_runtime.py` | 统一多精度运行时（7 种 FP8 + MXFP8 / 5 种 4-bit / 5 种原生高精度含 TBF16）与模型热替换 |
| `image_scenarios.py` | 真实 AI 画图引擎：支持文生图（txt2img）与图生图（img2img），兼容 Diffusers 预训练权重与零下载完整管线 |
| `gui_switcher.py`、`launch_gui.bat` | PySide6 暗黑桌面控制台：一键切换 17 种精度并运行单层 / LLM / 文生图与图生图实测 |
| `tests/` | 数值门禁、GPU/CPU 基准、C++ 宿主测试驱动，详见 [tests/README.md](tests/README.md) |
| `docs/` | C++ 核心、超分 demo 和训练实验的详细说明 |

## 实测结果（RTX 2080 Ti）

**全格式单层实测（`12288×4096`，高斯分布 + 0.5% `8×` 离群值）**：

| 精度格式 | 权重显存 | SNR | `M=1` Decode | `M=16` | `M=2048` 满载 |
|---|---:|---:|---:|---:|---:|
| `FP16` (cuBLAS) | 96.0 MB | 73.7 dB | 213.3 µs (472 GB/s) | 208.6 µs (7.72 TF) | 78.70 TF |
| `BF16` (原生) | 96.0 MB | 55.4 dB | 270.7 µs | 934.8 µs (1.72 TF) | 7.11 TF |
| **`TBF16` (Turing TC)** | 96.0 MB | 55.4 dB | 262.0 µs | **235.7 µs (6.83 TF, 3.97×)** | **57.70 TF (8.12× vs BF16)** |
| `FP8 E4M3FN` (PC) | 48.0 MB (−50%) | 31.5 dB | ~102–170 µs | **108.0 µs (14.92 TF)** | 52.9–58.0 TF |
| `FP8 E3M4` (PC) | 48.0 MB (−50%) | **37.5 dB (+6 dB)** | 110.6 µs | 134.6 µs (11.97 TF) | **58.65 TF** |
| `MXFP8 E4M3` (`G=32`) | 54.0 MB (−44%) | 31.5 dB | 135.5 µs | 180.7 µs (8.91 TF) | 55.35 TF |
| **`NVFP4` (`G=16 E4M3`)** | **27.0 MB (−72%)** | 20.5 dB | **57.0 µs (497 GB/s, 3.74×)** | **86.1 µs (18.70 TF, 2.42×)** | 57.72 TF |
| `MXFP4` (`G=32 E8M0`) | **25.5 MB (−73%)** | 16.8 dB | **62.8 µs (3.40×)** | 1,321 µs *(chunked)* | **59.68 TF** |
| `NF4` (`G=64` QLoRA) | **25.5 MB (−73%)** | 18.5 dB | 115.2 µs *(4096²: 63.1 µs)* | 1,406 µs *(chunked)* | 57.89 TF |
| `INT4-Asym` (`G=128` AWQ) | **25.5 MB (−73%)** | 16.6 dB | **65.1 µs (3.28×)** | 1,404 µs *(chunked)* | **61.67 TF** |

**端到端大尺寸推理实测（LLM CUDA Graph `@ctx=512` 与 AI 画图 `1024×1024` 完整管线）**：

| 任务 / 模型 | 精度方案 | 峰值显存 | 实测速度 | 说明 |
|---|---|---:|---|---|
| **LLM 7.1B** | `FP8 E4M3FN` | 7,546 MB | Prefill `3,443 t/s` · `B=1` `51.0` · `B=8` `260.0 t/s` | Prefill 吞吐最高 |
| **LLM 7.1B** | `NVFP4 (G16)` | 4,700 MB | Prefill `1,951 t/s` · `B=1` `57.9` · `B=8` **`298.8 t/s`** | 显存 −38%，并发最强 |
| **LLM 7.1B** | `NF4 (G64)` | **4,516 MB** | Prefill `2,021 t/s` · `B=1` **`61.4 t/s`** · `B=8` `210.0 t/s` | 单用户吐字最快 |
| **LLM 13.4B (14B 级)** | `NVFP4` / `NF4` | **8,449 / 8,056 MB** | `B=1` **`41.7 / 42.2 t/s`** · `B=8` `152.2 / 119.4 t/s` | FP16 与 FP8 均 OOM，4-bit 流畅运行 |
| **SD3.5-M 1.81B (`1024²`)** | `FP8` / `NVFP4` | 2,454 / 1,948 MB | 文生图 20 步 `12.77 / 13.03 s` · 图生图 12 步 **`7.74 / 7.79 s`** | 含 TextEncoder + 8× VAE + CFG |
| **FLUX.1-dev 11.83B (`1024²`)** | `NVFP4` (全 4-bit) | **7,090 MB** | 文生图 20 步 **`24.49 s`** · 图生图 12 步 **`14.83 s`** | FP16 / FP8 OOM，4-bit 零 Offload |

**单层 4096×4096 早期路径对照**（单位 ms，取中位数，`python -I tests/benchmark.py`）：

| M | BF16 | FP16 | 完整反量化 | tfp8 fused | tfp8 chunked |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.111 | 0.140 | 1.481 | 0.184 | 0.193 |
| 8 | 0.355 | 0.111 | 1.487 | 0.186 | 0.187 |
| 128 | 0.591 | 0.106 | 1.521 | 0.329 | 0.412 |
| 2048 | 8.791 | 0.766 | 2.092 | 4.304 | 1.528 |

**端到端**（模型均为随机权重，验证的是数值和显存，不代表生成质量）：

| 模型 | 权重显存 | 精度 | 速度 |
|---|---|---|---|
| LLM 1B（16 层） | 1501 → 846 MB（**−43.6%**） | — | decode ≈1.0×，prefill ≈1.0× |
| LLM tiny（2 层，dim 1024） | 59.0 → 38.6 MB（−34.6%） | logits cosine 0.9973 | decode 0.92× |
| DiT 64px（8 层，dim 512） | 76.4 → 52.6 MB（−31.1%） | PSNR 51.0 dB / SSIM 0.9951 | 慢 1.8× |

**FP8 训练模拟**（4 层 Transformer，3000 步）：只要做了缩放，FP8 方案和 FP32 的差距都在噪声范围内。不做缩放时，99.66% 的梯度下溢为 0，训练完全停滞。

| 方案 | val loss | 序列准确率 |
|---|---|---|
| FP32 基线 | 0.0004 | 99.80% |
| FP8 per-tensor E4M3 / E5M2 | 0.0005 | 99.85% |
| FP8 block32 UE8M0 E4M3 / E5M2 | 0.0009 | 99.76% |
| FP8 无缩放 E4M3 / E5M2 | 1.4922 | 0.00% |

更多数据和分析：

- [tfp8/README.md](tfp8/README.md)：各计算路径的延迟、decode 专项 A/B 测试、已修复的 bug
- [tfp8/BENCH_TRANSCODE.md](tfp8/BENCH_TRANSCODE.md)：FP8 转译吞吐实测
- [benchlab/README.md](benchlab/README.md)：基准测试页面（本机运行 + 任意显卡并排对比）
- [docs/fp8_gemm_and_demos.md](docs/fp8_gemm_and_demos.md)：C++ 核心、超分 demo、训练实验

## 已知限制

- `tfp8` 目前只支持 **W8A16**。W8A8 激活、FP8 KV Cache 会显式报 `NotImplementedError`，不会静默降级。
- `MXFP4 / NF4 / INT4` 目前实现了 `M=1` GEMV 与大 `M` chunked 路径，尚未补齐类似 `NVFP4` 的融合 `tc16/tc32` 中批量 Tensor Core 核，因此 `M=16` 延迟偏高。
- 融合 GEMM 是教学级 tile 实现（约 19–21 TFLOPS），远低于 cuBLAS FP16（约 76 TFLOPS）。M 大时默认走 chunked 路径。
- 在 Windows/WDDM 上，经 ctypes 启动一次 kernel 就要约 28 µs，小层（≤16 MB）的 decode 只能达到 FP16 cuBLAS 的 0.86–1.01×。
- `FP8Linear.from_fp8_checkpoint` 只校验 dtype 和 scale 形状，还没有对接任何社区 checkpoint 的真实 metadata 布局。
- **只在单张共享使用的 RTX 2080 Ti 上测过，其他型号尚不明确。** 即使在 2080 Ti 上，绝对耗时会受外部负载和时钟状态影响，比值更有参考价值。

## 许可证

[MITNC-1.0（MIT + NO CLAUDE License）](LICENSE)（`SPDX: LicenseRef-MITNC-1.0`）
