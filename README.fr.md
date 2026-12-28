<div align="center">

<img src="assets/banner.svg" alt="qwen4-musa-s4000-day0 banner" width="100%" />

<br />

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/English-Switch-1E293B?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-Switch-1E293B?style=for-the-badge" alt="简体中文" /></a>
  <a href="README.fr.md"><img src="https://img.shields.io/badge/Fran%C3%A7ais-Actif-FF5A1F?style=for-the-badge" alt="Français" /></a>
  <a href="README.ja.md"><img src="https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-Switch-1E293B?style=for-the-badge" alt="日本語" /></a>
  <a href="README.ru.md"><img src="https://img.shields.io/badge/%D0%A0%D1%83%D1%81%D1%81%D0%BA%D0%B8%D0%B9-Switch-1E293B?style=for-the-badge" alt="Русский" /></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Noyaux-13_mcc_natifs-6366F1?style=flat-square" alt="13 noyaux mcc" />
  <img src="https://img.shields.io/badge/GPU-4%C3%97_MTT_S4000_(mp__22)-FF5A1F?style=flat-square" alt="4x MTT S4000" />
  <img src="https://img.shields.io/badge/MUSA-5.2.0-00A8CC?style=flat-square" alt="MUSA 5.2.0" />
  <img src="https://img.shields.io/badge/vLLM-0.32.1-3B82F6?style=flat-square" alt="vLLM 0.32.1" />
  <img src="https://img.shields.io/badge/D%C3%A9bit-1067%E2%80%931080_tok%2Fs-10B981?style=flat-square" alt="Débit" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/Licence-MITNC--1.0_(No_Claude)-E11D48?style=flat-square" alt="MITNC-1.0" /></a>
</p>

<p><strong>Plugin vLLM non invasif, noyaux WMMA natifs <code>mcc --offload-arch=mp_22</code> et guide de déploiement Day-0 pour exécuter <code>Qwen4-35B-A3B</code> sur 4× Moore Threads MTT S4000.</strong></p>

</div>

---

## À propos

Déployer un LLM hybride (`Qwen4-35B-A3B` : 30 couches GDN + 10 QSA + 40 MoE + table PLE de 38 Gio + brouillon MTP) sur **4× Moore Threads MTT S4000 (48 Gio GDDR6, `mp_22`, PCIe Gen5 x16 sans MTLink)** expose de nombreuses subtilités matérielles et compilateur rarement documentées.

Sans modifier `site-packages/vllm` ni les fichiers du modèle, ce dépôt fait passer le débit de décodage en régime établi (64 requêtes concurrentes) de **`381,14 tok/s`** (baseline BF16 eager) à **`1 067,38 tok/s`** (`1000 in / 1000 out`, KV BF16) et **`1 080,07 tok/s`** (`512 out`, KV FP8), tout en réduisant le `TTFT p50` à `32K` de **`27,04 s`** à **`18,94 s`** (**`1,43×`** plus rapide).

> **Transparence :** Notre seuil cible interne était de `1 200 tok/s`. Sur 4× S4000 reliées uniquement par PCIe, les 4 GPU saturent déjà à **`90,8–91,0 %`** en moyenne (**`99 %`** en crête). Tous les journaux bruts sont archivés dans [`benchmarks/logs/`](benchmarks/logs/) et les pistes infructueuses dans [`docs/negative_results.md`](docs/negative_results.md).

---

## Résultats mesurés

<p align="center">
  <img src="assets/benchmarks.svg" alt="Progression des performances" width="100%" />
</p>

| Indicateur | Baseline BF16 Eager | Configuration finale (KV BF16) | Mode optionnel KV FP8 |
| --- | ---: | ---: | ---: |
| Quantisation & topologie | `TP=4` BF16 | `TP=4` W4A16 (group-64) | `TP=4` W4A16 + KV FP8 e4m3 |
| Contexte max | — | `40 960` (~`1,91–1,97 M` tokens) | `69 632` |
| `smoke` (déterminisme + texte long) | PASS | **PASS** | **PASS** |
| `TTFT p50` 1K (`1024` tokens) | — | **`572,82 ms`** (écart 0) | — |
| `TTFT p50` 32K (`32768` tokens) | `27 037,46 ms` | **`18 940,71 ms`** (**`1,43×`**) | — |
| Décodage établi 64 conc. (`tok/s`) | `381,14` | **`1 067,38`** (`1K/1K`) | **`1 080,07`** (`512 out`) / **`1 061,43`** (`1K/1,5K`) |
| Débit E2E (`tok/s`) | `345,23` | **`826,44`** | **`846,64`** |
| `TPOT p50` par flux | `168,06 ms` | **`59,93 ms`** | **`59,11 ms`** |
| Taux de succès | 64 / 64 | **64 / 64** | **64 / 64** |

---

## Architecture & noyaux natifs `mp_22`

<p align="center">
  <img src="assets/architecture.svg" alt="Architecture système" width="100%" />
</p>

- **MoE & routeur (`moe_w4a16_bm8.mu`, `router_fusion.mu`, `shared_expert_small.mu`)** : Contourne la contrainte `BM=32` de `S4000_ops` (`5,3×` de padding gaspillé) avec un noyau W4A16 `BM=8` + facteurs FP32 jusqu'à `MAX_M=4096`, fusionne la porte et l'expert partagé en un GEMM `[528, 2048]` et intègre Softmax Top-8 + SwiGLU.
- **Attention clairsemée QSA (`qsa_sparse_wmma.mu`, `qsa_score_wmma.mu`, `qsa_epilogue_fp8.mu`)** : 4 warp-groups (512 threads), branchement dense/clairsemé côté GPU sans sortie du MUSA Graph jusqu'à `68K`. Décodage exact `OCP e4m3fn -> BF16` via LUT SMEM de 256 entrées (`max_abs = 0.0`) contournant l'échec d'édition de liens `ld.lld` de Triton `tl.float8e4nv`.
- **GDN (`gdn_decode_bf16.cu`) & HyperConnection (`hc_wmma_lane.mu`, `hc_fused_large.mu`)** : État BF16 vectorisé `uint4` 128 bits (`208,9 µs/couche` à `M=192`) et écriture directe depuis les registres WMMA sans `store_matrix_sync` (81 sites HC réduits de **`193,01 µs`** à **`133,49 µs`**).
- **MTP `k=2`, alignement des barrières & NUMA** : Synchronisation sélective `target_only` (`+58,1 tok/s`), `local_argmax` 1D (`>99,9 %` de trafic PCIe `all_gather` en moins), alignement `-DMUSA_BARRIER_ALIGN=1` supprimant la pénalité de `~19 µs` entre classes de barrières, `TMPDIR` isolé par PID et épinglage sur les cœurs physiques du nœud NUMA 0.

---

## Démarrage rapide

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

> Pour une exploitation prolongée en charge mixte (`32K TTFT` suivi de `64` requêtes concurrentes), privilégiez `GPU_MEM_UTIL=0.86`. Documentation complète : [`docs/subsystems/`](docs/subsystems/README.md), [`tests/`](tests/README.md), [`research/`](research/README.md), [`benchmarks/logs/INDEX.md`](benchmarks/logs/INDEX.md), et bibliothèques précompilées `mp_22` dans [Release `v0.1.0-day0`](https://github.com/esp1509303472-dotcom/qwen4-musa-s4000-day0/releases/tag/v0.1.0-day0).

---

## Licence

Distribué sous licence **[MIT + NO CLAUDE (MITNC-1.0)](LICENSE)** (`LicenseRef-MITNC-1.0`, modèle par The Shop) : utilisation libre façon MIT pour tous, **à l'exception** d'Anthropic, PBC, de ses affiliés et de ses modèles/crawlers (Claude, Claude Code, ClaudeBot). Juridiquement classée *source-available* (non OSI). Aucun poids de modèle n'est inclus dans ce dépôt.
