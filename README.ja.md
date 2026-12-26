# Xiaomi 15 Ultra — Qualcomm Hexagon v79 DSP (`HTP0`) 実機 LLM ベンチマーク記録

**[English Version](README.md)** | **関連プロジェクト: [KISNnoichigeki](https://github.com/lynnlynnz3/KISNnoichigeki)**

**未 root の Xiaomi 15 Ultra**（Snapdragon 8 Elite `SM8750` / Qualcomm Hexagon v79 DSP `HTP0` / 16 GB LPDDR5X / UFS 4.0 / Android 15）実機上で、標準 `llama.cpp` 量子化形式（`MXFP4`, `Q2_K`, `IQ2_XXS`, `IQ2_XS`）を用いて **7B Dense (`Qwen2.5-7B`)**・**56.4B 総パラメータ MoE (`Qwen4-35B-A3B`)**・**124B マルチモーダル MoE (`LingSante-3.1-air-VL`)** を動作させた実測記録です。

> **誇張なしの誠実な記録方針**: 本ドキュメントでは、深夜アイドル時の CLI 最高値だけでなく、日中の Android 実稼働環境における `llama-server` 実測速度・16 GB RAM の物理上限（`~9.5 GiB`）・zram スワップ・UFS 4.0 `mmap` 律速までそのまま併記しています。

---

## 1. 実測 1：`Qwen2.5-7B` 全 28 層 `HTP0` DSP 常駐比較

標準 `llama.cpp` 量子化形式で全 28 層を `HTP0` DSP に常駐させた比較：

| 形式（全 28 層 `HTP0` 常駐） | ファイル / `HTP0` 占有 | V100 WT2 PPL | **Decode (`tok/s`)** | Prompt (`tok/s`) | 実効帯域・備考 |
|---|---:|---:|---:|---:|---|
| `IQ2_XXS`（8D-LUT） | `2.8 GB` / `~2.6 GiB` | `10.52` | `10.88` | `163.70` | `30.5 GB/s`（Hexagon v79 VTCM LUT 律速） |
| **`MXFP4`（4-bit）** | `4.3 GB` / `~4.1 GiB` | **`6.52`** | `12.55` | **`285.20`** | `54.0 GB/s`（品質・実用性ともに最安定） |
| **`Q2_K`（LUT レス）** | `3.2 GB` / `2.87 GiB` | `8.56` | **`15.80`** | `226.73` | `50.6 GB/s`（標準形式中最速・LUT 詰まり回避） |

**実測から判明した特性**: Hexagon v79 `HTP0` では、ルックアップテーブル依存の `IQ2_XXS`（`30.5 GB/s`）は VTCM の `vgather` 待ちで 4-bit `MXFP4`（`12.55 tok/s`, `54.0 GB/s`）よりも逆に遅くなり、LUT レスの `Q2_K` が **`15.80 tok/s`** で標準形式中最速となりました。

---

## 2. 実測 2：`Qwen4-35B-A3B`（総パラメータ 56.38B）未 root `HTP0` 実機

`per_layer_token_embd`（PLE `10.73 GiB`）を UFS 4.0 `mmap` に残し、標準 `llama.cpp` 形式の層別混合（`L00–L03 MXFP4 + L04–L39 IQ2_XXS`, PLE `Q2_K`, `V100 WT2 PPL = 7.588` vs `ALL_MXFP4 6.027`）で MoE 層を `HTP0` へ常駐させた実測値です。

### 2A. CLI (`llama-completion`, 128 tok 日本語医療プロンプト, `temp=0`)

| 構成 (`Qwen4-35B-A3B`) | `HTP0` 占有 | Flash `mmap` | V100 WT2 PPL | Load 時間 | Prompt (`tok/s`) | **Decode (`tok/s`)** | 1 語時間 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 比較基準：`ALL_MXFP4` (`exps=CPU`) | `1,956 MiB` | `~26.6 GiB` | `6.027` | `2.03 s` | `20.74` | `3.12` | `320.4 ms` |
| 層別混合 `MXFP4+IQ2_XXS` (`exps=CPU`) | `1,478 MiB` | `10.73 GiB` (+CPU MoE) | `7.588` | `6.09 s` | `10.19` | `1.94` | `515.4 ms` |
| 層別混合 `MXFP4+IQ2_XXS` (`20/40 MoE HTP0`) | `6,278 MiB` | `10.73 GiB` (+20層CPU) | `7.588` | `14.85 s` | `17.91` | `2.89` | `346.1 ms` |
| 層別混合 `MXFP4+IQ2_XXS` (`37/40 MoE HTP0`, `-b 128 -ub 128`) | `9.42 GiB` | `10.73 GiB` (PLE+3層) | `7.588` | `22.20 s` | `47.67` | **`11.21`** | `89.2 ms` |
| **層別混合 `MXFP4+IQ2_XXS` (`全 40/40 MoE HTP0`, 空きRAM最大時)** | **`10.0 GiB`** (`10,238 MiB`) | **`10.73 GiB` (PLEのみ)** | **`7.588`** | `22.50 s` | **`56.72`** | **`13.03`** | **`76.8 ms`**（`MXFP4` 比 **`4.18×`**） |

### 2B. 日中実運用（`llama-server`）での現実と 16 GB RAM の物理壁

- **Android 15 (16 GB RAM) の安全 `HTP0` 上限は `~9.5 GiB`**:
  - 日中の `MemAvailable = 8.3〜9.8 GiB` 環境で `10.88 GiB` を `HTP0` に確保すると zram スワップが発生し、`40/40` CLI でも **`3.05 tok/s`** まで低下します。
  - 計算バッファを削減する `-b 128 -ub 128 --cache-ram 0`（`641 → 132 MiB`）と `37/40 MoE HTP0`（`9.42 GiB`）を組み合わせた `llama-server` では **`5.06 → 6.22 tok/s`**（`MemAvailable = 1.13 GiB`）まで安定しました（`-c 2048` 既定設定では `2.71〜3.15 tok/s`）。また 2-bit 量子化由来の簡体字・誤字混入が散見されます。
  - **実運用上の結論**: 16 GB スマホで日中も安定 `10〜14 tok/s`・日本語崩れゼロを求める場合は **7B〜8B 4-bit (`MXFP4`/`Q4_0`)** または **PLE なし `<= 9.5 GiB` MoE** が現実解です。

---

## 3. 実測 3：`LingSante-3.1-air-VL`（124B マルチモーダル MoE + Vision）未 root 実機

- **モデル**: `LingSante-3.1-air-VL`（124B 総パラメータ MoE、標準 `IQ2_XS` `35.95 GiB` + Vision `mmproj` `0.81 GiB` = **`36.77 GiB`**）。
- **構成**: 密な骨格＋Vision `mmproj` を `HTP0` DSP 常駐、`120.8B` Routed Experts は UFS 4.0 `mmap` ストリーミング（`LLAMA_EXPERT_WILLNEED=1`）。
- **`llama-server` 実測結果**:
  - テキスト生成：**`2.11 tok/s`**
  - Vision バイタル OCR ＋ 日本語医療要約：**`1.79 tok/s`**
  - 空き RAM：**`9.97 GiB`**（OOM ゼロ・日本語/OCR とも正確）
  - 物理ボトルネック：16 GB RAM を超える `33+ GiB` Expert の UFS 4.0 ランダム `mmap` 読出し帯域。

---

## 4. 再現起動コマンド（未 root `adb shell`）

`Qwen4-35B-A3B`（`37/40 MoE HTP0`, 低バッファ `llama-server`）の起動例：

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

## ライセンス
MIT License.
