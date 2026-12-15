### Hi, I'm Xuan Xie (谢轩) 👋

M.S. student in Computer Science at **National University of Defense Technology (NUDT)** (Class of 2028; B.S. in Information & Computing Science @ HFUT, Rank 2/74).

My work focuses on **AI Infra & LLM Inference Optimization** — bridging **low-bit quantization algorithms**, **inference engine backends**, and **custom GPU/NPU kernels** across NVIDIA CUDA, Hygon DCU (HIP), Huawei Ascend (Ascend C), MetaX, and Iluvatar GPUs.

> 📬 **Open to AI Infra / LLM Inference Internships (4–6 months)** · Email: `xiexuan25@nudt.edu.cn`

---

### Core Technical Highlights

- **Inference Frameworks & Serving**: Built AWQ / GPTQ / GGUF / torchao quantization backends (Linear & MoE) from scratch in [`vllm-ascend`](https://github.com/rib12316/vllm-ascend) (National 2nd Prize, 8th China Open Source Innovation Competition); deep-dive notes in [`vllm-internals-notes`](https://github.com/rib12316/vllm-internals-notes).
- **Custom Kernels & Multi-Chip Optimization**:
  - **NVIDIA CUDA**: W2A16 CUTLASS fused dequant-GEMM ([`LGRQuant`](https://github.com/rib12316/LGRQuant)) & Turing INT4 W4A4 kernels ([`WUSH_int4_kernel`](https://github.com/rib12316/WUSH_int4_kernel)).
  - **Hygon DCU (HIP / gfx936)**: From-scratch HIP C++ / MFMA (`v_mmac`) forward kernels with `rocprof` micro-architecture profiling ([`DCU_kernel`](https://github.com/rib12316/DCU_kernel)).
  - **MetaX C500 & Iluvatar BI-V150**: W8A8 SmoothQuant + fused GEMM / RMSNorm+Quant / RoPE+cat & attention tuning for MiniCPM5-2B, achieving **+37.2% ~ +278%** throughput ([`FlagOS-MiniCPM-Inference`](https://github.com/rib12316/FlagOS-MiniCPM-Inference)).
  - **Huawei Ascend (Ascend C / CANN)**: 3 Atlas A2/A3 BLAS kernels (`aclblasChemm`, `aclblasGemmGroupedBatchedEx`, `aclblasScasum`, >80% A100 perf) & `GaussianBlur` ([`cann-ops-doc`](https://github.com/rib12316/cann-ops-doc)).
- **Low-Bit Quantization**: W2A16–W8A8, MXFP4 W4A4 (BAQ with Kronecker rotation & per-expert MoE calibration), INT8 KV Cache.

---

### Selected Publications

- **Boosting Post-Training Quantization for Large Language Models via Learnable Grids and Residuals**  
  **Xuan Xie**, et al. · *NLPCC 2026 (CCF-C, Accepted)* · [[Code: LGRQuant]](https://github.com/rib12316/LGRQuant)  
  *Reduces LLaMA-3-8B W2A16 perplexity by 43% over the best baseline via alternating refinement, learnable grids, and low-rank residual compensation.*

- **Refining Large Language Model Quantization via Asymmetrically Scaled Affine Transformation**  
  **Xuan Xie**, et al. · *NLPCC 2026 (CCF-C, Accepted)* · [[Code: ASAT]](https://github.com/rib12316/ASAT)  
  *Further closes the quantization accuracy gap by 27.6% over FlatQuant via asymmetrically scaled affine transformations.*
