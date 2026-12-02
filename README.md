# Ascend950-DeepSeek-V4.1-Analysis

本仓库分析 [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer) 如何在**华为 Ascend 950 / 950DT NPU** 上运行 DeepSeek-V4.1（Flash）推理，配有架构图、时序图和核心技术模块说明。

> 分析基于 DeepInfer 提交 `7008148`（"update: inference runtime, dependencies and docs"）。文中路径均相对于 DeepInfer 仓库根目录，行号可能随上游更新而漂移。标记为 **⚠️ 待确认** 的内容是根据代码推断、未完全验证的结论。

## 一句话总结

DeepInfer 走的是"**CUDA 形态代码 + 平台抽象层 + 厂商算子库替换**"路线：

1. `deepinfer/platform.py` 中的 `PlatformNPU` 导入 `torch_npu` 并启用 `transfer_to_npu`，把 `torch.cuda.*` 映射到 `torch.npu.*`，于是 worker、CUDA Graph 等大部分代码无需改写；
2. 分布式后端换成 **HCCL**，TileLang 小算子后端换成 `tilelang_ops/asc`（`tilelang.ascend`）；
3. 重计算算子（GEMM / MoE / 注意力 / Top-k）由 Ascend 版厂商库提供：`DeepGEMM-Ascend`、`DeepEP-Ascend`、`DeepSelect`、`FlashMLA`，安装后包名与 GPU 版相同（`deep_gemm`、`deep_ep` …）；
4. 少量 Ascend 专属 C++：ACL 内存 / IPC 工具、基于 **SHMEM + UDMA** 的 EPLB 专家权重搬运；
5. KV cache 容量受 **1 GiB HBM 大页**空闲量约束。

## 支持的环境（摘自上游 README）

- Huawei Ascend 950 NPU + aarch64 主机，CANN 9.3，Python 3.12，GCC ≥ 13
- 构建：`export DEEPINFER_ACCELERATOR=ascend && ./build.sh`
- 基准测试：Prefill 8 卡、Decode 64 卡，均在单个 scale-up 域内

## 文档目录

| 文档 | 内容 |
| --- | --- |
| [01-总体架构](docs/01-总体架构.md) | 分层架构、代码目录映射、GPU/NPU 差异 |
| [02-时序图](docs/02-时序图.md) | 平台初始化与启动、Prefill/Decode 单步、MoE EP 与 EPLB |
| [03-核心技术模块](docs/03-核心技术模块.md) | 平台抽象、算子/TileLang、HCCL/SHMEM 通信、内存/KV/大页、图捕获、构建依赖 |
| [04-部署与构建](docs/04-部署与构建.md) | 构建流水线、关键环境变量、运行与调试、已知限制 |

## 免责声明

本仓库仅为个人学习分析笔记，不代表 DeepSeek 或华为官方观点。
