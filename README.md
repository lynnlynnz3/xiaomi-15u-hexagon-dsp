# Xiaomi 15 Ultra — Qualcomm Hexagon v79 DSP (`HTP0`) Local LLM Benchmarks

**[日本語版 (Japanese)](README.ja.md)** | **Related Project: [KISNnoichigeki](https://github.com/lynnlynnz3/KISNnoichigeki)**

Hardware-verified `llama.cpp` measurements for running **7B Dense (`Qwen2.5-7B`)**, **56.4B-total MoE (`Qwen4-35B-A3B`)**, and **124B Multimodal MoE (`LingSante-3.1-air-VL`)** directly on an **unrooted Xiaomi 15 Ultra** (Snapdragon 8 Elite `SM8750`, Qualcomm Hexagon v79 DSP `HTP0`, 16 GB LPDDR5X, UFS 4.0, Android 15) using standard `llama.cpp` GGUF formats (`MXFP4`, `Q2_K`, `IQ2_XXS`, `IQ2_XS`).

> **Honest Engineering Scope**: Every table below reports **real unrooted device measurements** — including both idle-RAM CLI throughput **and** daytime `llama-server` reality (16 GB Android RAM ceiling, zram swap behavior, and UFS 4.0 `mmap` bandwidth limits).

---

## 1. Benchmark 1: `Qwen2.5-7B` Full-Residency on Hexagon v79 `HTP0`

All 28 layers resident on `HTP0` DSP using standard `llama.cpp` quantization formats:

| Format (All 28 Layers on `HTP0`) | File / `HTP0` Footprint | V100 WT2 PPL | **Decode (`tok/s`)** | Prompt (`tok/s`) | Effective BW / Notes |
|---|---:|---:|---:|---:|---|
| `IQ2_XXS` (8D-LUT) | `2.8 GB` / `~2.6 GiB` | `10.52` | `10.88` | `163.70` | `30.5 GB/s` (VTCM LUT-bound on Hexagon v79) |
| **`MXFP4` (4-bit)** | `4.3 GB` / `~4.1 GiB` | **`6.52`** | `12.55` | **`285.20`** | `54.0 GB/s` (cleanest quality & daily driver) |
| **`Q2_K` (LUT-free)** | `3.2 GB` / `2.87 GiB` | `8.56` | **`15.80`** | `226.73` | `50.6 GB/s` (fastest standard format; avoids VTCM LUT stall) |

**Key Finding**: On Qualcomm Hexagon v79 `HTP0`, lookup-table formats (`IQ2_XXS`, `30.5 GB/s`) are bottlenecked by VTCM gather latency and actually decode *slower* than 4-bit `MXFP4` (`12.55 tok/s`, `54.0 GB/s`), whereas LUT-free `Q2_K` reaches **`15.80 tok/s`**.

---

## 2. Benchmark 2: `Qwen4-35B-A3B` (56.38B Total Params) on Unrooted `HTP0`

Model: `Qwen4-35B-A3B` (`56.38B` total parameters including `10.73 GiB` per-layer token embeddings `PLE` kept on UFS 4.0 `mmap`).
Mixed GGUF recipe: `L00–L03 MXFP4 + L04–L39 IQ2_XXS`, `PLE = Q2_K` (`V100 WT2 PPL = 7.588` vs `ALL_MXFP4 6.027`).

### 2A. CLI (`llama-completion`, 128-token Japanese medical prompt, `temp=0`)

| Configuration (`Qwen4-35B-A3B`) | `HTP0` Allocation | Flash `mmap` | V100 WT2 PPL | Load Time | Prompt (`tok/s`) | **Decode (`tok/s`)** | Latency / tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `ALL_MXFP4` (`exps=CPU`) | `1,956 MiB` | `~26.6 GiB` | `6.027` | `2.03 s` | `20.74` | `3.12` | `320.4 ms` |
| Mixed `MXFP4+IQ2_XXS` (`exps=CPU`) | `1,478 MiB` | `10.73 GiB` (+CPU MoE) | `7.588` | `6.09 s` | `10.19` | `1.94` | `515.4 ms` |
| Mixed `MXFP4+IQ2_XXS` (`20/40 MoE HTP0`) | `6,278 MiB` | `10.73 GiB` (+20L CPU) | `7.588` | `14.85 s` | `17.91` | `2.89` | `346.1 ms` |
| Mixed `MXFP4+IQ2_XXS` (`37/40 MoE HTP0`, `-b 128 -ub 128`) | `9.42 GiB` | `10.73 GiB` (PLE + 3L) | `7.588` | `22.20 s` | `47.67` | **`11.21`** | `89.2 ms` |
| **Mixed `MXFP4+IQ2_XXS` (`40/40 MoE HTP0`, idle RAM peak)** | **`10.0 GiB`** (`10,238 MiB`) | **`10.73 GiB` (PLE only)** | **`7.588`** | `22.50 s` | **`56.72`** | **`13.03`** | **`76.8 ms`** (**`4.18×`** vs `MXFP4`) |

### 2B. Honest Reality Check: Daytime `llama-server` vs Idle CLI

- **Hard 16 GB Android RAM Ceiling (`~9.5 GiB` safe `HTP0` budget)**:
  - During daytime Android usage (`MemAvailable = 8.3–9.8 GiB`), allocating `10.88 GiB` on `HTP0` triggers Android zram swap and drops `40/40` CLI throughput from `13.03` down to **`3.05 tok/s`**.
  - Running `llama-server` with `-b 128 -ub 128 --cache-ram 0` (cutting compute buffers from `641 → 132 MiB`) and `37/40` MoE on `HTP0` (`9.42 GiB`) stabilizes HTTP `/v1/chat/completions` at **`5.06 → 6.22 tok/s`** (`MemAvailable = 1.13 GiB`), while default KV/batch settings (`-c 2048`) yielded `2.71–3.15 tok/s` with occasional Simplified Chinese / typo artifacts from 2-bit quantization.
  - **Takeaway**: For rock-solid `10–14 tok/s` daily chat on a 16 GB Android phone with zero swap and zero language artifacts, **7B–8B 4-bit (`MXFP4`/`Q4_0`)** or **PLE-free ≤9.5 GiB MoE** is the physical sweet spot.

---

## 3. Benchmark 3: `LingSante-3.1-air-VL` (124B Multimodal MoE + Vision) on Unrooted `HTP0`

- **Model**: `LingSante-3.1-air-VL` (`124B` total MoE, standard `IQ2_XS` `35.95 GiB` + Vision `mmproj` `0.81 GiB` = **`36.77 GiB`** on UFS 4.0).
- **Execution Architecture**: Dense spine + Vision `mmproj` resident on `HTP0` DSP; `120.8B` routed MoE experts streamed via UFS 4.0 `mmap` (`LLAMA_EXPERT_WILLNEED=1`).
- **Live `llama-server` Verified Result**:
  - Text decode: **`2.11 tok/s`**
  - Multimodal Vision OCR + Japanese clinical summary: **`1.79 tok/s`**
  - Remaining free RAM: **`9.97 GiB`** (zero OOM, accurate Japanese medical & vital-sign OCR)
  - Bottleneck: Physical UFS 4.0 random `mmap` read bandwidth (`33+ GiB` routed experts exceed 16 GB RAM).

---

## 4. Reproducible Launch Command (Unrooted `adb shell`)

Example launch for `Qwen4-35B-A3B` (`37/40` MoE on `HTP0`, low-buffer `llama-server`):

```bash
SD=/data/local/tmp/sd
export LD_LIBRARY_PATH="$SD/lib:/vendor/lib64:/system/lib64"
export ADSP_LIBRARY_PATH="$SD/lib;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
export LLAMA_EXPERT_WILLNEED=1

"$SD/bin/llama-server" \
  -m /data/local/tmp/qwen4_35b_mxfp4_iq2xxs.gguf \
  --alias "qwen4-35b-dsp" \
  --device HTP0 -ngl 99 \
  -ot "per_layer_token_embd\.weight=CPU" \
  -ot "blk\.(3[7-9]|40)\.ffn_.*_exps\.weight=CPU" \
  --load-mode mmap --no-repack \
  -c 1024 -b 128 -ub 128 --cache-ram 0 -np 1 -t 6 \
  --host 127.0.0.1 --port 18450
```

## License
MIT License.
