# FP8 Compatibility Layer

面向 **GeForce GTX 10、GTX 16、RTX 20 和 RTX 30 系列**的 FP8、4-bit W4A16 与 TBF16 推理兼容层及多精度实测工具。低精度权重以紧凑编码和缩放因子常驻显存。

| 显卡 | 默认执行路径 | 验证情况 |
| --- | --- | --- |
| GTX 10 系列（Pascal，如 1060、1080 Ti） | PyTorch 分块解码，FP32 矩阵乘法 | 兼容路径已在 2080 Ti 强制运行，待 Pascal 实机验证 |
| GTX 16 系列（如 1650、1660 Ti） | 同上，按 GTX 16 型号识别 | 待实机验证 |
| RTX 20 系列（如 2060、2080 Ti） | 按设备编译 sm_75 融合内核 | 2080 Ti 实机回归通过 |
| RTX 30 系列（如 3060、3090） | 按设备编译 sm_86 融合内核 | 三组 CUDA 源码交叉编译通过，待实机验证 |

PyTorch 兼容路径支持 FP8、NVFP4、MXFP4、NF4 和两种 INT4。它按块展开权重，保留压缩存储。此路径的 `workspace_mb` 用于估算分块大小，PyTorch 中间张量、输出和库工作区会带来额外开销。小显存卡建议先用小模型测试。下文的性能、寄存器和显存实测数据来自 RTX 2080 Ti。

## 特性

- **17 种机器学习精度格式统一管理**（[precision_runtime.py](precision_runtime.py)）：
  - **7 种 FP8 格式 + MXFP8 (`G=32`)**：`E4M3FN`、`E5M2`、`E4M3FNUZ`、`E5M2FNUZ`、`E4M3-IEEE`、`E3M4`（+6 dB）和 `E2M5`（最高 +10.3 dB）。对有 PyTorch 原生类型的格式，测试逐一核对全部 256 个编码；通用查表路径使用 512 B 共享内存缓存。
  - **5 种 4-bit W4A16 格式**（[demos/nvfp4_demo.py](demos/nvfp4_demo.py)、[w4a16_formats.py](w4a16_formats.py)）：`NVFP4`（Blackwell `E2M1 + G=16 E4M3FN + FP32`，4.50 b/w）、`MXFP4`（OCP `G=32 E8M0`，4.25 b/w）、`NF4`（QLoRA 16 档分位点，共享内存查表）、`INT4-Sym` 与 `INT4-Asym`。共 40 个 NVRTC `sm_75` 核函数（含融合寄存器流水 `pipe64/128` 与零共享内存转置解码核），全部零寄存器溢出（`LocalB = 0`）。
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
- **冻结基座 QLoRA / LoRA 反传与 FP8 训练模拟**：`FP8Linear`、`NVFP4Linear` 与 `W4A16Linear` 内置有界工作区、严格 FP32 累加的输入梯度反传（`dX = dY @ W`，零额外激活缓存，兼容 `gradient_checkpointing` 与 `autocast`，推理 `no_grad` 下零开销）；另提供 [train/fp8_sim.py](train/fp8_sim.py) 用于全参数 FP8 伪量化模拟训练。

## 更新说明（2026-12）

### 2026-12-26 更新
1. **FP8 大矩阵与中小 Batch 全面加速（严格 FP32 累加，`rel_l2 = 0.0`）**：
   - 新增私有 FP32 累加直出 cuBLAS 句柄 [tfp8/_blas.py](tfp8/_blas.py)（零 workspace、支持 FP32 标量 `alpha`）与双面板异步解码-计算流水重叠（`_overlap_projection`）、均衡分块宽度（`_balanced_width`）以及零共享内存转置解码核 `tfp8_dequant_e4m3_t`。
   - 新增 `FIXED_K` 单 token GEMV、`64×64` warp tile（`M=512..1024`）及 `M=1..128` 预准备分发路径（`decode_into` 扩展至 128 token）。
   - 在 366 W RTX 2080 Ti 上，`4096³` Eager / CUDA Graph 达 **85.64 / 85.35 TFLOPS**（占纯 FP16 cuBLAS 88.10 TF 的 **97.2%**），28 秒连续长烤稳态 **83.73 TFLOPS**，`8192×4096²` 达 **86.63 TFLOPS**，`M=16/32` 延迟最高缩短超 50%。
2. **4-bit 全格式直出 cuBLAS + 转置解码与 `M=1` 提速**：
   - `NVFP4`（通过 FP32 标量 `alpha=s_global` 免 FP16 下溢）与 `MXFP4 / NF4 / INT4-Sym / INT4-Asym` 全部接入私有 FP32 累加直出 cuBLAS 及零共享内存转置解码核（`nvfp4_dequant_f16_t`、`w4_dequant_*_t`），补齐 `MXFP4` 融合 `tc16/32/64` 与 `pipe64/128` 核。
   - 重构 `nvfp4_gemv_m1` 降低寄存器至 57 regs（0 溢出）并加入 `M=1` 快速分发路径；`4096³` 达 **80.6–83.7 TFLOPS**（+25%–27%），3 层 FFN 在 `M=1..4096` 全区间追平并反超 FP8（1B Llama Graph Decode `156.4 / 155.4 tok/s`）。
3. **多代显卡兼容与训练模拟加速**：
   - 完善 GTX 10 / GTX 16 便携分块 PyTorch 路径（`portable_linear`）与 RTX 20 / RTX 30 跨架构编译验证（[tests/test_gpu_compat.py](tests/test_gpu_compat.py)、[tests/check_cuda_archs.py](tests/check_cuda_archs.py)，`sm_75/80/86/89` 全通过）。
   - `train/fp8_sim.py` 新增 `tensor_core=True` 紧凑半精度加速路径与 CUDA Graph 训练回放验证（[tests/test_compute.py](tests/test_compute.py)）。
4. **新增冻结量化底座 `dX` 反传（原生支持 QLoRA / LoRA 微调）**：
   - 为 [tfp8/_blas.py](tfp8/_blas.py)（免转置 `NN` 布局 `try_mm_dx`）、[tfp8/_chunked.py](tfp8/_chunked.py)（`chunked_backward_dx`、`portable_backward_dx`、`frozen_linear_apply`）及 `FP8Linear` / `NVFP4Linear` / `W4A16Linear` 补齐轻量 `autograd` 封装：纯推理下零开销；开启梯度时以严格 FP32 累加与 `<= workspace_mb`（默认 32 MiB）有界工作区反传 `dX = dY @ W`，不额外缓存前向激活 `X`，兼容 `torch.utils.checkpoint.checkpoint` 与 `torch.amp.autocast`（含 `NVFP4` 极小 `s_global` 防下溢与 CPU / GTX 10 / 16 便携路径）。
   - 在 RTX 2080 Ti 上实测 `4096³` FP16 `dX` 反传吞吐达 `FP8 82.63 TFLOPS`、`NVFP4 84.04 TFLOPS`、`MXFP4 84.29 TFLOPS`，前向额外激活 `0.00 MB`，反传临时显存峰值严格受控在 `32.00 MB` 以内（含 `11008×4096` 大 FFN 分块反传），全套回归（[tests/test_tfp8.py](tests/test_tfp8.py)、[tests/test_fp4.py](tests/test_fp4.py)、[tests/test_gpu_compat.py](tests/test_gpu_compat.py)）通过。
5. **许可证升级为 `MITNC-1.1`**：[LICENSE](LICENSE) 由冻结的 `MITNC-1.0` 更新为最新版 **MIT + No Capture License (`MITNC-1.1`, `SPDX: LicenseRef-MITNC-1.1`)**（Source-Available 许可，从按实体排除升级为基于行为的 No Capture 条款，保留 TDM 权利与完整 Safe Harbors / Exit Ramp 机制）。

### 2026-12 早期更新（相对 `52b0101`）

1. **FP8 多格式与分块内存预算**：扩展至 7 种 ML FP8 格式 + `MXFP8 (G=32)`；`tfp8_dequant_f16` 新增 512 B 共享内存 LUT 缓存；引入 [tfp8/_chunked.py](tfp8/_chunked.py) 统一 `workspace_mb` 有界工作区；[tests/test_tfp8.py](tests/test_tfp8.py) 扩展至 **50+ 项**回归门禁并全部通过。
2. **新增 4-bit W4A16 与 `TBF16` 运行时**：新增 `NVFP4 / MXFP4 / NF4 / INT4-Sym / INT4-Asym` 零溢出 `sm_75` 核函数与统一运行时 [precision_runtime.py](precision_runtime.py)。其中 `NF4` 码表迁入 `__shared__` 后 `4096² M=1` 提速 **2.92×**（`184.3 → 63.1 µs`）；`TBF16` 将 Turing 上 BF16 兼容计算从 `7.11 TF` 提升至 **57.70 TF（8.12×）**；单层权重显存相对 FP16 压缩 **72%–73%**，可在 11 GB 显存中运行 14B LLM 与 FLUX.1-dev。
3. **新增真实场景 AI 画图测试（文生图 + 图生图）**：新增 [image_scenarios.py](image_scenarios.py)，支持 Diffusers 真实 UNet/DiT 权重热替换与零下载全流程管线（含 TextEncoder、VAE、CFG、`strength` 图生图），并在大模型构建后主动清理显存碎片，消除 Windows WDDM 换页抖动，FLUX.1-dev `1024²` 20 步文生图实测稳定在 **24.49 s**（图生图 12 步 **14.83 s**）。
4. **新增 PySide6 图形化控制台**：新增 [gui_switcher.py](gui_switcher.py) 与 [launch_gui.bat](launch_gui.bat)，支持实时切换精度、查看显存估算与运行全套基准；修复 Windows Qt6 Fusion 暗黑模式下 `QComboBox` 下拉列表白底白字问题。
5. **许可证切换至 `MITNC` 系列**：由原 `MIT` 切换为 `MITNC-1.0`，并于 2026-12-26 更新至 `MITNC-1.1`。

## 环境要求

- NVIDIA 显卡和支持该架构的 PyTorch CUDA 构建。融合路径还需要 PyTorch 的 NVRTC 编译、模块加载及驱动接口，接口缺失时主运行库会回退至 PyTorch。
- Python 3.10+、PyTorch（CUDA 版，需要带 `torch.float8_*` dtype）
- 可选依赖：图形界面需 `PySide6`；Diffusers 预训练画图引擎需 `diffusers`、`transformers`、`safetensors`、`accelerate`
- 只编译 C++ 宿主测试程序时才需要 MSVC（`cl`）

**GTX 10 系列**请在独立虚拟环境中先安装支持 Pascal 的 PyTorch。以下示例采用 [PyTorch 官方历史版本](https://pytorch.org/get-started/previous-versions/)中的 CUDA 12.6 构建。CUDA 13.x 构建已移除 Pascal 支持，切换计算路径也无法弥补底层缺失的支持。[PyTorch 架构支持说明](https://dev-discuss.pytorch.org/t/introducing-cuda-13-2-and-deprecating-cuda-12-8-release-2-12/3337)

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

**GTX 16、RTX 20 和 RTX 30 系列**可保留已有的 CUDA 版 PyTorch，再运行 `python -m pip install -r requirements.txt`。

## 快速开始

所有命令都在仓库根目录运行。

```bash
python -m tfp8                    # 自检 + 环境报告
python -I tests/test_gpu_compat.py  # 目标显卡的运行路径和数值检查
python -I tests/test_tfp8.py      # 融合内核、分块显存和异常回退测试
```

检查 `python -m tfp8` 输出的 `gpu` 和 `backend`。在多卡机器上，可在启动 Python 或 GUI 前用 PowerShell 设置 `$env:CUDA_VISIBLE_DEVICES="1"` 选择第二张物理卡。也可以在 Python 中把模型和输入都放到同一个 `cuda:i`。要在 RTX 卡上单独验证兼容路径，在启动前设置 `$env:TFP8_FORCE_TORCH="1"`，用 `Remove-Item Env:TFP8_FORCE_TORCH` 取消。

### 使用大模型 / AI 编程助手一键安装（复制以下提示词）

将下面这段提示词直接发送给支持终端执行的 AI 编程助手，即可根据你的系统、显卡型号与使用场景（低显存推理 / AI 画图 / LLM QLoRA 微调）自动完成克隆、依赖配置与全套回归验收：

````text
请帮我在当前机器上安装、配置并验证 GitHub 项目：
https://github.com/Pinkyswear-heart/FP8-compatibility-layer

请严格按以下步骤执行，遇到报错时自动排查修复，不要跳过验证步骤：

1. 探测硬件与环境
   - 检查操作系统、git、Python 版本（需 3.10+）以及 `nvidia-smi` 输出的显卡型号、显存与驱动版本。
   - 检查当前是否已有可用的 CUDA 版 PyTorch（以及 `torch.cuda.is_available()`、`hasattr(torch, "float8_e4m3fn")`）。

2. 克隆或更新仓库与准备虚拟环境
   - 若当前目录尚不是该仓库，则执行 `git clone https://github.com/Pinkyswear-heart/FP8-compatibility-layer.git` 并进入目录；若已在仓库内且工作区干净，先拉取最新 `main` 分支。
   - 优先使用独立虚拟环境（如 `.venv`），避免污染系统全局 Python（若我已处于指定 conda/venv 且已有合适 CUDA PyTorch，则直接复用）。

3. 按显卡架构与用途安装 PyTorch 与依赖（注意不要被 CPU 版 torch 覆盖）
   - 若为 GTX 10 系列（Pascal，sm_61）：必须安装支持 Pascal 的 CUDA 12.6 版 PyTorch（如 `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126`），严禁安装 CUDA 13.x 构建（已移除 Pascal 支持）。
   - 若为 GTX 16 / RTX 20 / RTX 30 / RTX 40+：已有支持 `torch.float8_e4m3fn` 的 CUDA 版 PyTorch 则保留，否则按驱动兼容性安装 CUDA 版 PyTorch。
   - 安装项目核心依赖 `numpy pillow psutil`（切勿让 `pip install -r requirements.txt` 将 CUDA 版 torch 降级或覆盖为 CPU 版）。
   - 可选依赖（按我补充的用途按需安装，默认先装核心依赖）：
     - 图形化控制台：`PySide6`
     - Diffusers 预训练 AI 画图：`diffusers transformers safetensors accelerate`
     - 加载 Hugging Face LLM 做低显存推理或 QLoRA 微调：`transformers accelerate`（本项目冻结量化底座 `FP8Linear` / `NVFP4Linear` / `W4A16Linear` 已原生内置有界显存 `dX` 反传，无需额外安装或编译 `bitsandbytes`）。

4. 运行环境自检与全套回归门禁（全部在仓库根目录执行，确认退出码均为 0）
   - `python -m tfp8`（确认识别到的 `gpu` 与 `backend`：RTX 20/30+ 应为 `NVRTC`，GTX 10/16 应自动走 PyTorch 便携兼容路径）
   - `python -I tests/test_gpu_compat.py`（验证便携路径前向与 `dX` 反向传播）
   - `python -I tests/test_tfp8.py`（验证 FP8 融合核、有界分块、NaN 回退及冻结底座 QLoRA `dX` 反传收敛）
   - 若为 RTX 20/30+ 且 `NVRTC` 后端可用，继续运行：
     - `python -I tests/test_fp4.py`（验证 5 种 4-bit 格式、极小 `s_global` 防下溢与 NVFP4/MXFP4 QLoRA `dX` 反传）
     - `python -I tests/test_compute.py`（验证 FP8 模拟训练与 CUDA Graph 回放）

5. 输出安装验收报告与场景化最小示例
   - 汇总本机显卡、显存、Python / PyTorch / CUDA 版本、生效后端（NVRTC 融合核或 PyTorch 分块兼容路径）以及每项测试结果（明确标出推理路径与 QLoRA `dX` 反传是否均通过）。
   - 给出我本机可直接运行的下一步命令（FP8/4-bit 算力基准、LLM/DiT/NVFP4 示例、图形控制台 `python -I gui_switcher.py`）。
   - 按我的需求给出最小接入代码：
     - 低显存推理：用 `tfp8.prepare_model` / `FP8Linear` / `NVFP4Linear` / `W4A16Linear` 替换线性层。
     - LLM 微调：用冻结的 `FP8Linear` / `NVFP4Linear` / `W4A16Linear` 外挂 **FP32 可训练 LoRA 旁路**做 QLoRA（提示保持 LoRA 参数为 FP32 以免 `AdamW` `eps=1e-8` 下溢，并可配合 `gradient_checkpointing` 与 `torch.amp.autocast`；若需全参 FP8 伪量化模拟训练则改用 `train/fp8_sim.py`）。
````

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

### 训练支持与常见模型适配

本项目支持**两种训练形态**，边界明确：

- **冻结基座 QLoRA / LoRA 微调（省显存，已原生支持 `dX` 反传）**：`tfp8.FP8Linear`、`NVFP4Linear` 与 `W4A16Linear`（`MXFP4 / NF4 / INT4`）内置轻量 `autograd` 桥接（[tfp8/_chunked.py](tfp8/_chunked.py) 的 `frozen_linear_apply` / `chunked_backward_dx` / `portable_backward_dx`）。只要 `x.requires_grad=True` 且处于梯度模式，反向传播会自动以**有界工作区（`<= workspace_mb`）+ 严格 FP32 累加**计算输入梯度 `dX = dY @ W`（且不额外保存前向输入激活 `X`，兼容 `torch.utils.checkpoint.checkpoint` 与 `torch.amp.autocast`；纯推理 / `torch.no_grad()` 下零额外开销）。量化基座权重本身保持冻结（不计算 `dW`），可直接外挂可训练 LoRA 旁路（建议 LoRA 权重保持 FP32）完成 LLM 微调。
- **全参数 FP8 模拟训练（[train/fp8_sim.py](train/fp8_sim.py)）**：提供继承 `nn.Linear`、带完整前向/反向 `autograd.Function`（覆盖 `Y`、`dX`、`dW` 三次 GEMM）的 `train.fp8_sim.FP8Linear` 与 `Recipe`，开启 `tensor_core=True`（仅 `granularity="tensor"`）可借助紧凑 FP16 Tensor Core + FP32 累加加速，兼容标准优化器与 CUDA Graph。

**常见训练模型适配一览**（仅针对 `nn.Linear` 层，暂无 FP8 卷积与融合 RNN 内核）：

| 模型类型 | 代表模型 | 能否直接调用训练 | 可覆盖算力占比 | 说明 |
|---|---|---|---:|---|
| **大语言模型（LLM）** | Llama / Qwen / GPT / DeepSeek / BERT | **可直接调用（QLoRA / 全参模拟）** | **~95%+** | Attention（`q/k/v/o`）与 FFN 全是 `nn.Linear`；跳过 `embed` / `lm_head` / `Norm` |
| **视觉 / 扩散 Transformer** | ViT / CLIP / DiT / SD3 / FLUX / Wan | **可直接调用（QLoRA / 全参模拟）** | **~90%+** | 主干 Transformer Block 全是 `nn.Linear`；首层 patch 卷积与 VAE 保持原精度 |
| **全连接 / 表格 / 推荐** | MLP / MLP-Mixer / DeepFM / DCN | **可直接调用（QLoRA / 全参模拟）** | **~90%–100%** | 主体均为 `nn.Linear` |
| **UNet 扩散模型** | SD1.5 / SDXL UNet | **部分可调用** | ~30%–45% | 仅 Cross-Attention 与时间步投影的 `Linear` 可换，主力 `Conv2d` 残差块不支持 |
| **传统 CNN / 检测** | ResNet / YOLO / ConvNeXt / MobileNet | **不适合** | <10% | 主力为 `Conv2d`，本项目无 FP8 卷积核（仅分类头 / 注意力 MLP 可换） |
| **原生循环网络** | `nn.RNN` / `nn.LSTM` / `nn.GRU` | **不支持原生层** | — | 底层走打包 cuDNN 融合算子；仅外围 `Linear` 或手写基于 `nn.Linear` 的 Cell 可换 |

**冻结量化底座 + LoRA 旁路（QLoRA 微调最小示例）**：

```python
import torch
import torch.nn as nn
from demos.nvfp4_demo import NVFP4Linear   # 也可用 tfp8.FP8Linear 或 w4a16_formats.W4A16Linear

class QuantLoRALinear(nn.Module):
    def __init__(self, base_quant, in_f, out_f, r=16, alpha=32.0):
        super().__init__()
        self.base = base_quant             # 冻结的 FP8 / NVFP4 / MXFP4 / NF4 底座（自动反传 dX）
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.randn(r, in_f, device="cuda", dtype=torch.float32) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(out_f, r, device="cuda", dtype=torch.float32))

    def forward(self, x):
        delta = ((x.float() @ self.lora_a.t()) @ self.lora_b.t()).to(x.dtype) * self.scale
        return self.base(x) + delta
```

**一键替换常见 Transformer 模型用于 FP8 全参模拟训练**：

```python
import torch.nn as nn
from train.fp8_sim import FP8Linear, Recipe

recipe = Recipe("fp8_tc", fwd="e4m3", bwd="e5m2", granularity="tensor", tensor_core=True)

def replace_linear_for_fp8_train(module, skip=("embed", "lm_head", "head")):
    for name, child in list(module.named_children()):
        if any(k in name.lower() for k in skip):
            continue
        if isinstance(child, nn.Linear):
            fp8 = FP8Linear(child.in_features, child.out_features, bias=child.bias is not None).to(
                device=child.weight.device, dtype=child.weight.dtype
            )
            fp8.weight.data.copy_(child.weight.data)
            if child.bias is not None:
                fp8.bias.data.copy_(child.bias.data)
            fp8.recipe = recipe
            setattr(module, name, fp8)
        else:
            replace_linear_for_fp8_train(child, skip)
```

> **训练使用提示**：
> 1. [train/fp8_sim.py](train/fp8_sim.py) 属于**伪量化模拟训练**，主权重与优化器状态仍为 **FP32**（**不省显存**），主要用于在无原生 FP8 硬件的显卡上验证 FP8 训练数值收敛或做量化感知训练（QAT）；平时训练 CNN / RNN 或日常追求最快速度与更低显存，建议直接使用 PyTorch 原生 `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`。
> 2. `granularity="tensor"`（含 `tensor_core=True`）对张量维度无整除限制；`granularity="block"` 要求参与矩阵乘收缩的维度为 32 的倍数。

### 示例

```bash
python -m tfp8.examples.demo_llm --size tiny                       # Llama 结构 LLM：显存、logits 一致性、prefill/decode
python -m tfp8.examples.demo_image --size 64 --dim 512 --depth 8   # DiT 图像生成：显存、PSNR/SSIM、每步耗时
python -I demos/tiny_dlss.py --steps 800                           # 自建时域超分小网络，用 W8A8 融合 GEMM 推理
python -I demos/nvfp4_demo.py                                      # Blackwell NVFP4 (4.5 bit/w) W4A16 推理演示
python -I gui_switcher.py                                          # 启动多精度图形化控制台（FP8 / 4-bit / 原生高精度 + 文生图/图生图实测）
```

## 原理

### 1. FP8 与 4-bit 的位级解码：为什么转译可以极便宜

低精度浮点权重常驻显存为紧凑整数码（FP8 为 `uint8`，4-bit 为每字节打包 2 个 nibble），运行时在寄存器内按位还原为 FP16，不需要昂贵的通用浮点除法或完整查表：

- **FP8（`E4M3FN` / `E5M2`）**：FP16 同样是指数在前、尾数在后的同构布局。`E5M2` 与 FP16 指数 bias 均为 15，用 `__byte_perm` 直接左移 8 位即可无损映射；`E4M3FN` 的 bias 为 7（相差 8），内核先通过位运算把 7 位幅值直接拼成精确的 `值 / 256` 打包 `half2`（正规数、次正规数与 ±0 一次统一覆盖），再把 `256 × weight_scale` 合并进单次 `half2` 乘法（`dec4x4_e4m3`，NaN 码单独修补）。其余 5 种 FP8 格式（`E4M3FNUZ`、`E5M2FNUZ`、`E4M3-IEEE`、`E3M4`、`E2M5`）则使用 512 B 共享内存 LUT 缓存解码。
- **4-bit（`NVFP4` / `MXFP4` / `NF4` / `INT4`）**：FP4 `E2M1` 的 16 个离散值对应的 FP16 位模式低字节恒为 `0x00`，内核（`decode4_e2m1`）仅用两条 `__byte_perm`（`PRMT`）指令即可无分支并行解出 4 个 nibble 的幅值与符号，不占用共享内存；`NF4` 的 16 档正态分位点码表则驻留在 `__shared__` 中，避免常量缓存 warp 串行化。

![FP8 的两种位布局及解码方式](docs/img/fp8-formats.svg)

### 2. 核心思路：中小 M 片上融合解码 + 大 M 有界双面板异步流水

常规的量化推理库通常是两步走：先用一个反量化 kernel 把整层低精度权重还原成完整的 FP16 矩阵写回显存，再调用 cuBLAS 做矩阵乘。这样显存里同时躺着压缩权重和完整 FP16 权重，**压缩带来的显存收益当场就还回去了**。

本项目按矩阵规模采用两种显存受控策略，全程不生成完整的全层 FP16 权重：

- **中小 M（片上融合路径）**：解码完全发生在 GEMV / GEMM kernel 内部。每个线程块只解码当前 tile 所需的极小块权重，经寄存器或共享内存直接送入 `mma.sync.m16n8k8`（`FP8` 与 `NVFP4 / MXFP4` 均已实现 `tc16/32/64`、寄存器双缓冲流水 `pipe64/128` 及 `warp64` tile），算完即弃，零 FP16 全局写回。
- **大 M（有界工作区 + 双面板异步流水）**：当计算密度足够高时，权重重复解码的成本反超单次写回，此时切到有界分块路径（默认 `workspace_mb = 32` MiB）：
  1. **零共享内存寄存器转置解码**：解码核（`tfp8_dequant_e4m3_t`、`nvfp4_dequant_f16_t`、`w4_dequant_*_t`）按 `32×64` 分块，在 warp 内用 `__shfl_xor_sync(..., 4)` 和 `__byte_perm` 直接在寄存器中完成 2×2 转置，写出 `[K, n]` 布局供 cuBLAS 走更高效的 `NN` 路径，避免共享内存同步开销。
  2. **双面板异步重叠（`_overlap_projection`）**：在同一个 32 MiB 工作区内划出两块互不重叠的面板（例如 `4096 = 1536 + 2560`），用辅助 CUDA Stream + 事件同步在主 Stream 执行当前面板 cuBLAS 矩阵乘的同时，异步解码下一块面板，将 ~142 µs 的解码耗时大部分隐藏在 GEMM 计算之后。

![常规反量化与融合解码的对比](docs/img/pipeline.svg)

### 3. 缩放：从 FP8 2 的幂缩放到 4-bit 多级微缩块缩放

低比特格式动态范围有限（`E4M3FN` 最大值 448、仅 3 位尾数；`FP4 E2M1` 仅 16 个码点、最大值 6）。直接量化会导致大值饱和截断或小值全部下溢为 0，因此必须配合缩放系数：

```
scale = max|w| / MAX_VAL        # FP8 默认向上取整到 2 的幂
q     = RNE(clamp(w / scale, -MAX_VAL, MAX_VAL))
```

- **FP8 缩放与粒度**：将 `scale` 向上取整到 2 的幂时，乘除只改动指数位而不影响尾数，不引入额外舍入误差。按需可在 `per-channel`（每输出通道 1 个缩放，开销最低）、`G=128`（每 128 个 K 维度一组，兼顾离群值）与 `MXFP8 (G=32)` 之间权衡。训练模拟实验证明缩放不可或缺——**完全不做缩放时，99.66% 的梯度直接下溢为 0，训练彻底停滞**。
- **4-bit 多级块缩放与防下溢**：
  - `NVFP4` 采用两级缩放：`G=16` 的 `E4M3FN` 局部块缩放 + 张量级 `FP32 s_global`。由于 `max(E2M1) × max(E4M3FN) = 6 × 448 = 2688 << 65504`，块缩放可在 FP16 内精确融合而不溢出；而可能极小的 `s_global` 不提前折进 FP16 权重，在融合核里于 FP32 累加完成后乘回，在大 M 直出路径则直接作为 `cublasGemmEx` 的 FP32 标量 `alpha` 应用，从根源避免 FP16 下溢。
  - `MXFP4` 采用 `G=32` 的纯指数 `E8M0`（2 的幂）缩放；`NF4 / INT4-Sym / INT4-Asym` 采用 `G=32/64/128` 的 FP16 缩放（及非对称零点 `min`）。
- **激活侧缩放（`TBF16` / `Online-TBF16`）**：Turing 没有原生 BF16 Tensor Core，面对 BF16 或 FP32 激活时，按行除以一个 2 的幂把行最大值挪入安全区间后再转 FP16 送入 Tensor Core，输出端再乘回行缩放系数，既保住 BF16 的动态范围，又吃到 FP16 Tensor Core 算力。

### 4. 按 M 自适应选路与严格 FP32 累加直出

同一层在不同 batch 大小 `M` 下的硬件瓶颈完全不同，运行时会按 `M` 自动切换执行路径：

![按 M 选路](docs/img/paths.svg)

- **极小 M（`M = 1..8`，显存带宽与启动受限）**：走融合 GEMV 路径，用 `ld.global.cs` 流式缓存加载权重防止冲刷 L1/L2 中的激活向量；针对常见维度提供 `K=4096` `FIXED_K` 展开，并通过 `_FastCudaLauncher`、`decode_into`（扩展至 `M=1..128` 复用输出缓冲）和 CUDA Graph 压缩 Python/WDDM 启动开销。
- **中小 M（`M = 9..512/1024`，融合 Tensor Core 路径）**：在片上完成解码与 `mma.sync.m16n8k8` 计算，包括紧凑 FP8 / `NVFP4` / `MXFP4` 的 `tc16/32/64`、寄存器双缓冲流水线 `pipe64/128`，以及针对 `M=512..1024` 优化的 `64×64` `warp64` tile（`4096² M=512` 已达 65.5 TFLOPS），无需整块解码工作区。
- **大 M（有界分块 + 私有严格 FP32 直出 cuBLAS）**：通过 [tfp8/_blas.py](tfp8/_blas.py) 维护的私有 cuBLAS 句柄（启用 `CUBLAS_COMPUTE_32F` 与 `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`，显式置零 cuBLAS workspace），在**不放宽精度、严格保持 FP32 累加（`rel_l2 = 0.0`）**的前提下直接写出 FP16 输出，省去 FP32 中间累加暂存区和独立 epilogue kernel；再叠加零共享内存转置解码（`NN` 布局）、均衡切块宽度（`_balanced_width`，如 `11008 → 3712+3712+3584`）与双面板异步重叠，FP8 与全部 5 种 4-bit 格式均受益。
- **老架构 / 无 NVRTC 回退**：GTX 10 / GTX 16（及无 NVRTC 或显式设置 `TFP8_FORCE_TORCH=1` 时）自动走 `portable_linear` 分块解码 + PyTorch FP32 路径，保持压缩常驻显存与数值正确性。

#### 调整分块显存

`FP8Config(workspace_mb=32)` 为单次分块推理设置 32 MiB 的工作区上限（`NVFP4`、`MXFP4`、`NF4` 与两种 `INT4` 使用同一套 `chunked_linear` 预算机制）：

- **直出路径（无 bias、无激活行缩放、FP16 输出）**：省去 FP32 累加暂存区，整块 `workspace_mb` 全部用于存放解码后的 FP16 权重切片（单块串行或双面板异步重叠）。
- **通用分块路径（含 bias、BF16/FP32 激活行缩放、小工作区或回退）**：在同一预算内同时容纳 `[n, K]` 的 FP16 权重与 `[m, n]` 的 FP32 累加缓冲（共 `2 × n × K + 4 × m × n` 字节），再经融合 `epilogue_into` 一次性施加缩放、偏置并写回目标精度。

调小工作区可进一步降低临时显存峰值，但会增加切块和矩阵乘次数；`workspace_mb=0` 保留最小分块模式（每块最多 64 输出通道、256 行输入）。预算不含输入、输出、激活转换或异常回退，并发调用各自独立持有工作区。

在桌面控制台的单层实测中，**权重**显示模型存储开销，**临时峰值**显示预热后单次前向的 PyTorch 显存增量峰值扣除输出张量后的数值。FP8 的 NaN/Inf 检查只在前三次前向执行，因此预热后的测量不含检查耗时。

### 5. 为什么本质仍受限于原卡 FP16 算力上限（但已逼近物理极限）

Turing / Ampere 的 Tensor Core 硬件只认 FP16/BF16，不原生执行 FP8/FP4 指令。因此无论转译内核如何优化，最终送入计算单元的仍是 FP16（配合严格 FP32 累加），**理论上限不可能超过该卡自身纯 FP16 Tensor Core 的算力天花板**。

真正可兑现的收益集中在三件事：

1. **显存容量**：FP8 将权重显存压缩约 44%–50%，4-bit 压缩 72%–73%，让原本 OOM 的 14B LLM、SD3.5-Large、FLUX.1-dev 能够零 Offload 留在 11 GB 显存内完整运行。
2. **带宽换速度（低并发 / 小 M）**：在 `M=1` 逐 token 解码这类显存带宽受限场景中，权重读取量减半（FP8）或缩至约四分之一（4-bit）可直接转化为提速（单层大矩阵 `M=1` 上 4-bit 可达 FP16 cuBLAS 的 3× 以上，1B Llama CUDA Graph 解码 `NVFP4/MXFP4` 反超 FP8 ~10%）。
3. **极低转译损耗（大 M 计算受限）**：早期分块方案因显式反量化、FP32 暂存和 epilogue 会损失 25%–35% 的大矩阵算力；当前版本借助私有严格 FP32 直出 cuBLAS、零共享内存转置与双面板异步流水重叠，已把大矩阵转译开销压缩到 **3%–5%**——在 366 W RTX 2080 Ti 上，`4096³` 持续 FP8 算力达 **83.7–85.6 TFLOPS**（占同卡纯 FP16 cuBLAS 88.1 TFLOPS 的 **95%–97%**，`rel_l2 = 0.0`），4-bit 同样达到 **80.6–83.7 TFLOPS**。

因此本项目的定位依然务实：**核心交付“放得下 + 不降累加精度”，并在小 M 兑现带宽提速、在大 M 把转译代价压到接近原生 FP16 上限**。

### 参考资料

| 对应小节 | 资料 | 说明 |
|---|---|---|
| 1. 格式 | [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)（Micikevicius 等，2022） | E4M3 / E5M2 两种格式的定义，以及“前向用 E4M3、梯度用 E5M2”的依据 |
| 1. 格式 | [PyTorch 文档：`torch.float8_e4m3fn` / `float8_e5m2`](https://docs.pytorch.org/docs/stable/tensor_attributes.html) | 本项目逐位对照的参考实现 |
| 1、3. 缩放 | [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537)（Rouhani 等，2023） | MXFP8 / MXFP4 的块缩放（UE8M0 2 的幂 scale）规范来源 |
| 3. 缩放 | [FP8 versus INT8 for efficient deep learning inference](https://arxiv.org/abs/2303.17951)（van Baalen 等，2023） | FP8 与 INT8 推理精度的对比 |
| 2、4. 融合解码 | [MARLIN](https://arxiv.org/abs/2408.11743)（Frantar 等，2024） | 同类思路：低比特权重常驻显存，在 kernel 内解码后喂 Tensor Core，用于 LLM 推理 |
| 2、4. kernel 实现 | [CUDA C++ Programming Guide：Warp Matrix Functions / PTX MMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions) | 融合 GEMM 使用的 `mma.sync` Tensor Core 指令与 warp 级 shuffle 规范 |
| 4. cuBLAS 直出 | [cuBLAS Documentation：`cublasGemmEx` & Math Mode](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex) | 私有句柄严格 FP32 累加（`CUBLAS_COMPUTE_32F` + 禁止降精度归约）与标量 `alpha` 接口 |
| 2、4. 编译 | [NVRTC 文档](https://docs.nvidia.com/cuda/nvrtc/index.html) | 运行时编译 kernel、不依赖 nvcc 的方式 |
| 5. 硬件对照 | [NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine) | 在原生支持 FP8/FP4 的硬件（Hopper / Ada / Blackwell）上的实现，可作对照 |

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

- **权重量化层仅冻结更新（W8A16 / W4A16 推理与 QLoRA `dX` 反传）**：`tfp8`、`NVFP4Linear` 与 `W4A16Linear` 均保持权重压缩常驻、激活以 FP16（或行缩放后转 FP16）参与计算。W8A8 激活与 FP8 KV Cache 会显式报 `NotImplementedError`，不会静默降级（独立原型 `fp8_cuda.py` 除外）；这些量化层已支持**冻结基座下的输入梯度反传（`dX = dY @ W`）**以配合 LoRA / QLoRA 微调，但**不计算量化权重本身的梯度 `dW` / `db`**（`decode_into` 也仅限推理）。全参数微调或预训练仍需使用 PyTorch 原生 AMP，或通过 [train/fp8_sim.py](train/fp8_sim.py) 进行 FP8 伪量化模拟训练。
- **4-bit 中批量融合核覆盖不均**：`NVFP4` 与 `MXFP4` 已完整支持融合 GEMV、融合 Tensor Core（`tc16/32/64` + `pipe64/128`）与大 `M` 直出分块 cuBLAS；`NF4 / INT4-Sym / INT4-Asym` 目前仅覆盖 `M=1..8` 融合 GEMV 与大 `M` 直出分块路径，缺少 `M=16..256` 中批量融合 Tensor Core 核，因此该区间延迟相对偏高。
- **直出 cuBLAS 与双面板异步流水有触发条件**：私有严格 FP32 累加直出 cuBLAS（[tfp8/_blas.py](tfp8/_blas.py)）仅在无 bias、原生 FP16 输入输出、非确定性模式且 `min(M, N, K) ≥ 512`、`workspace_mb > 0` 时启用，带 bias 或 BF16/FP32 激活时会回退至带 FP32 暂存区的通用分块路径；双面板异步重叠（`_overlap_projection`）与转置解码目前主要针对 Turing（`sm_75`）与常见对齐维度调优，且在 CUDA Graph 捕获前须于同一设备与线程完成预热。
- **无法突破原卡 FP16 Tensor Core 物理上限**：融合 GEMM（`warp64` / `pipe` / `gemm128`，约 45–65.5 TFLOPS）在超大 M 下仍低于 cuBLAS FP16（约 85–88 TFLOPS），大 M 需依赖有界直出 cuBLAS；同时最终计算仍跑在 FP16 Tensor Core（FP32 累加）上，大矩阵算力上限受制于原卡 FP16 算力，不等同于 Hopper / Ada / Blackwell 原生 FP8/FP4 的硬件倍速（尤其是 FP8→FP16 累加口径）。
- **Windows/WDDM 小批量启动开销**：在 Windows/WDDM 共享桌面环境下，eager 模式的小层低 batch 调用仍对提交延迟与 P-state 爬频敏感，生产或稳定基准测试建议配合 `decode_into`（支持 `M=1..128` 复用输出缓冲）或 CUDA Graph。
- **老架构依赖与实机验证范围**：GTX 10（Pascal）因 PyTorch CUDA 13.x 移除底层支持而必须使用独立 CUDA 12.6 环境，GTX 10 / GTX 16 均走 PyTorch 分块解码 + FP32 路径（优先解决显存容量而非算力）。全部融合核性能与长烤数据仅在单张共享使用的 **RTX 2080 Ti** 上实测；GTX 10/16 兼容路径已在 2080 Ti 强制跑通，RTX 30（`sm_86`）与 `sm_80 / sm_89` 已通过三组 CUDA 源码交叉编译，待对应实机进一步验证。
- **社区 Checkpoint 格式未自动映射**：`FP8Linear.from_fp8_checkpoint` 仅校验 `dtype` 与 `scale` 形状，尚未内置适配 Hugging Face / vLLM / DeepSeek / ComfyUI 等外部 checkpoint 的专有 metadata 键名布局，加载前需按接口约定自行整理权重与缩放张量。

## 贡献者

- **Google Antigravity（Gemini）** 协助完成 Turing FP8/4-bit 融合与分块核函数、多精度运行时、真实画图测试、PySide6 控制台、冻结底座 QLoRA `dX` 反传封装及多架构回归验证。
- **OpenAI Codex** 协助优化 FP8 矩阵乘与权重解码内核，并在 RTX 2080 Ti 上进行性能测试和正确性验证。

## 许可证

[MITNC-1.1（MIT + No Capture License）](LICENSE)（`SPDX: LicenseRef-MITNC-1.1`，Source-Available License）
