<div align="center">

<img src="assets/banner.svg" alt="qwen4-musa-s4000-day0 banner" width="100%" />

<br />

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/English-Switch-1E293B?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-Switch-1E293B?style=for-the-badge" alt="简体中文" /></a>
  <a href="README.fr.md"><img src="https://img.shields.io/badge/Fran%C3%A7ais-Switch-1E293B?style=for-the-badge" alt="Français" /></a>
  <a href="README.ja.md"><img src="https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-%E8%A1%A8%E7%A4%BA%E4%B8%AD-FF5A1F?style=for-the-badge" alt="日本語" /></a>
  <a href="README.ru.md"><img src="https://img.shields.io/badge/%D0%A0%D1%83%D1%81%D1%81%D0%BA%D0%B8%D0%B9-Switch-1E293B?style=for-the-badge" alt="Русский" /></a>
</p>

<p>
  <img src="https://img.shields.io/badge/%E3%82%AB%E3%83%BC%E3%83%8D%E3%83%AB-13_mcc_%E5%AE%9F%E8%A3%85-6366F1?style=flat-square" alt="13 mcc kernels" />
  <img src="https://img.shields.io/badge/GPU-4%C3%97_MTT_S4000_(mp__22)-FF5A1F?style=flat-square" alt="4x MTT S4000" />
  <img src="https://img.shields.io/badge/MUSA-5.2.0-00A8CC?style=flat-square" alt="MUSA 5.2.0" />
  <img src="https://img.shields.io/badge/vLLM-0.32.1-3B82F6?style=flat-square" alt="vLLM 0.32.1" />
  <img src="https://img.shields.io/badge/%E3%82%B9%E3%83%AB%E3%83%BC%E3%83%97%E3%83%83%E3%83%88-1067%E2%80%931080_tok%2Fs-10B981?style=flat-square" alt="Throughput" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/%E3%83%A9%E3%82%A4%E3%82%BB%E3%83%B3%E3%82%B9-MITNC--1.0_(No_Claude)-E11D48?style=flat-square" alt="MITNC-1.0" /></a>
</p>

<p><strong>4× Moore Threads MTT S4000 上での <code>Qwen4-35B-A3B</code> Day-0 デプロイ実践・非侵襲 vLLM プラグイン・ネイティブ <code>mcc --offload-arch=mp_22</code> WMMA カーネル最適化。</strong></p>

</div>

---

## プロジェクト概要

ハイブリッド構成の最新 LLM（`Qwen4-35B-A3B`: GDN 30 層 + QSA 10 層 + MoE 40 層 + 38 GiB PLE + MTP ドラフト）を **4× Moore Threads MTT S4000（48 GiB GDDR6、`mp_22`、PCIe Gen5 x16、MTLink なし）** で動かす際、公開情報に乏しいハードウェア・コンパイラ固有の落とし穴が数多く存在します。

本リポジトリは `site-packages/vllm` やモデル重みを一切改変せず、64 並列定常デコードスループットを **`381.14 tok/s`**（BF16 eager ベースライン）から **`1,067.38 tok/s`**（`1000 in / 1000 out`、BF16 KV）および **`1,080.07 tok/s`**（`512 out`、FP8 KV）へ向上させ、`32K` TTFT `p50` も **`27.04 秒`** から **`18.94 秒`**（**`1.43×`** 高速化）へ短縮しました。

> **実測に関する注記：** 当初の社内目標値は `1,200 tok/s` でしたが、PCIe 接続のみの 4× S4000 では全 GPU 利用率が平均 **`90.8–91.0%`（ピーク `99%`）** で飽和しました。生ログは [`benchmarks/logs/`](benchmarks/logs/)、不採用となった検証結果は [`docs/negative_results.md`](docs/negative_results.md) にそのまま公開しています。

---

## ベンチマーク結果

<p align="center">
  <img src="assets/benchmarks.svg" alt="ベンチマーク推移とレイテンシ内訳" width="100%" />
</p>

| 指標 | BF16 Eager ベースライン | 最終確定構成（BF16 KV） | オプション FP8 KV モード |
| --- | ---: | ---: | ---: |
| 量子化・並列構成 | `TP=4` BF16 | `TP=4` W4A16 (group-64) | `TP=4` W4A16 + FP8 e4m3 KV |
| 最大コンテキスト長 | — | `40,960`（約 `1.91–1.97M` tokens） | `69,632` |
| `smoke`（決定性・長文生成） | PASS | **PASS** | **PASS** |
| `1K` TTFT `p50`（`1024` tokens） | — | **`572.82 ms`**（誤差 0） | — |
| `32K` TTFT `p50`（`32768` tokens） | `27,037.46 ms` | **`18,940.71 ms`**（**`1.43×`**） | — |
| 64 並列定常デコード（`tok/s`） | `381.14` | **`1,067.38`**（`1K/1K`） | **`1,080.07`**（`512 out`）/ **`1,061.43`**（`1K/1.5K`） |
| E2E 出力スループット（`tok/s`） | `345.23` | **`826.44`** | **`846.64`** |
| ストリーム毎 `TPOT p50` | `168.06 ms` | **`59.93 ms`** | **`59.11 ms`** |
| 成功率 | 64 / 64 | **64 / 64** | **64 / 64** |

---

## アーキテクチャとネイティブカーネル

<p align="center">
  <img src="assets/architecture.svg" alt="システムアーキテクチャ" width="100%" />
</p>

- **MoE & ルーター（`moe_w4a16_bm8.mu`、`router_fusion.mu`、`shared_expert_small.mu`）**：`S4000_ops` 固定の `BM=32` による `5.3×` パディング無駄を `BM=8` W4A16（FP32 スケール、`MAX_M=4096`）で解消。ゲートと共有エキスパートを `[528, 2048]` GEMM に統合し、Top-8 Softmax + SwiGLU を融合。
- **QSA スパース注意（`qsa_sparse_wmma.mu`、`qsa_score_wmma.mu`、`qsa_epilogue_fp8.mu`）**：4 warp-group（512 スレッド）構成で GPU 側の `<=2048` dense / `>2048` sparse 分岐を MUSA Graph 内に収容。Triton `tl.float8e4nv` の `ld.lld` リンクエラーを回避するため 256 エントリの SMEM LUT による完全一致 `OCP e4m3fn -> BF16` デコード（`max_abs = 0.0`）を実装。
- **GDN（`gdn_decode_bf16.cu`）& HyperConnection（`hc_wmma_lane.mu`、`hc_fused_large.mu`）**：BF16 状態＋128-bit `uint4` 融合更新（`M=192` で `208.9 µs/層`）。`store_matrix_sync` の汎用アドレス分岐を回避したレジスタ直書きにより、81 箇所の HC サイトを **`193.01 µs`** から **`133.49 µs`** に短縮。
- **MTP `k=2`・バリアクラス整合・NUMA 固定**：`target_only` 選択的同期（`+58.1 tok/s`）、1D TP-local argmax（PCIe `all_gather` を `>99.9%` 削減）、`-DMUSA_BARRIER_ALIGN=1` による `~19 µs` 切替ペナルティ解消、PID 毎の `TMPDIR` 分離、NUMA node0 物理コア固定。

---

## クイックスタート

```bash
git clone https://github.com/esp1509303472-dotcom/qwen4-musa-s4000-day0.git
cd qwen4-musa-s4000-day0
source scripts/musa_env.sh
pip install --no-build-isolation --no-deps -e .

python3 scripts/healthcheck.py
bash build.sh

MODEL_SRC=/path/to/Qwen4-35B-A3B \
MODEL_DST=/path/to/Qwen4-35B-A3B-W4A16 \
python3 scripts/convert_w4a16.py

MODEL_PATH=/path/to/Qwen4-35B-A3B-W4A16 bash scripts/launch.sh
```

> 長時間運用時はメモリ余裕を確保するため `GPU_MEM_UTIL=0.86` を推奨します。詳細資料：[`docs/subsystems/`](docs/subsystems/README.md)、[`tests/`](tests/README.md)、[`research/`](research/README.md)、[`benchmarks/logs/INDEX.md`](benchmarks/logs/INDEX.md)、ビルド済み `mp_22` `.so` は [Release `v0.1.0-day0`](https://github.com/esp1509303472-dotcom/qwen4-musa-s4000-day0/releases/tag/v0.1.0-day0) を参照してください。

---

## ライセンス

本リポジトリは **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**（`LicenseRef-MITNC-1.0`、テンプレート提供: The Shop）で公開されています。Anthropic, PBC およびその関連法人・モデル・クローラー（Claude、Claude Code、ClaudeBot 等）を除くすべての開発者・組織に MIT 相当の権利を許諾する **source-available** ライセンスです（OSI 認定オープンソースではありません）。モデル重みは含まれていません。
