<div align="center">

<img src="assets/banner.svg" alt="qwen4-musa-s4000-day0 banner" width="100%" />

<br />

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/English-Switch-1E293B?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-Switch-1E293B?style=for-the-badge" alt="简体中文" /></a>
  <a href="README.fr.md"><img src="https://img.shields.io/badge/Fran%C3%A7ais-Switch-1E293B?style=for-the-badge" alt="Français" /></a>
  <a href="README.ja.md"><img src="https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-Switch-1E293B?style=for-the-badge" alt="日本語" /></a>
  <a href="README.ru.md"><img src="https://img.shields.io/badge/%D0%A0%D1%83%D1%81%D1%81%D0%BA%D0%B8%D0%B9-%D0%90%D0%BA%D1%82%D0%B8%D0%B2%D0%B5%D0%BD-FF5A1F?style=for-the-badge" alt="Русский" /></a>
</p>

<p>
  <img src="https://img.shields.io/badge/%D0%AF%D0%B4%D1%80%D0%B0-13_mcc_%D0%B8%D1%81%D1%85%D0%BE%D0%B4%D0%BD%D0%B8%D0%BA%D0%BE%D0%B2-6366F1?style=flat-square" alt="13 mcc kernels" />
  <img src="https://img.shields.io/badge/GPU-4%C3%97_MTT_S4000_(mp__22)-FF5A1F?style=flat-square" alt="4x MTT S4000" />
  <img src="https://img.shields.io/badge/MUSA-5.2.0-00A8CC?style=flat-square" alt="MUSA 5.2.0" />
  <img src="https://img.shields.io/badge/vLLM-0.32.1-3B82F6?style=flat-square" alt="vLLM 0.32.1" />
  <img src="https://img.shields.io/badge/%D0%94%D0%B5%D0%BA%D0%BE%D0%B4-1067%E2%80%931080_tok%2Fs-10B981?style=flat-square" alt="Throughput" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/%D0%9B%D0%B8%D1%86%D0%B5%D0%BD%D0%B7%D0%B8%D1%8F-MITNC--1.0_(No_Claude)-E11D48?style=flat-square" alt="MITNC-1.0" /></a>
</p>

<p><strong>Неинвазивный плагин vLLM, нативные ядра <code>mcc --offload-arch=mp_22</code> WMMA и практические заметки Day-0 по запуску <code>Qwen4-35B-A3B</code> на 4× Moore Threads MTT S4000.</strong></p>

</div>

---

## Зачем этот репозиторий

Развёртывание гибридной LLM (`Qwen4-35B-A3B`: 30 слоёв GDN + 10 QSA + 40 MoE + таблица PLE 38 ГиБ + черновик MTP) на **4× Moore Threads MTT S4000 (48 ГиБ GDDR6, `mp_22`, PCIe Gen5 x16 без MTLink)** упирается в целый ряд недокументированных особенностей железа и компилятора.

Без правок в `site-packages/vllm` и без изменения исходных шардов модели этот репозиторий поднимает установившуюся скорость декодирования при 64 одновременных запросах с **`381,14 tok/s`** (базовый BF16 eager) до **`1 067,38 tok/s`** (`1000 in / 1000 out`, BF16 KV) и **`1 080,07 tok/s`** (`512 out`, FP8 KV), снижая `TTFT p50` на `32K` с **`27,04 с`** до **`18,94 с`** (**`1,43×`** быстрее).

> **Честное примечание:** Внутренняя цель была `1 200 tok/s`, однако на 4× S4000 с чистым PCIe все 4 GPU уже загружены на **`90,8–91,0 %`** в среднем (**`99 %`** в пике). Исходные логи лежат в [`benchmarks/logs/`](benchmarks/logs/), а отвергнутые гипотезы — в [`docs/negative_results.md`](docs/negative_results.md).

---

## Результаты бенчмарков

<p align="center">
  <img src="assets/benchmarks.svg" alt="График производительности" width="100%" />
</p>

| Метрика | База BF16 Eager | Финал (BF16 KV) | Опциональный режим FP8 KV |
| --- | ---: | ---: | ---: |
| Квантование и топология | `TP=4` BF16 | `TP=4` W4A16 (group-64) | `TP=4` W4A16 + FP8 e4m3 KV |
| Макс. контекст | — | `40 960` (~`1,91–1,97M` токенов) | `69 632` |
| `smoke` (детерминизм + длинный текст) | PASS | **PASS** | **PASS** |
| `1K` TTFT `p50` (`1024` токена) | — | **`572,82 мс`** (ошибка 0) | — |
| `32K` TTFT `p50` (`32768` токенов) | `27 037,46 мс` | **`18 940,71 мс`** (**`1,43×`**) | — |
| Декод при 64 потоках (`tok/s`) | `381,14` | **`1 067,38`** (`1K/1K`) | **`1 080,07`** (`512 out`) / **`1 061,43`** (`1K/1,5K`) |
| E2E пропускная способность (`tok/s`) | `345,23` | **`826,44`** | **`846,64`** |
| `TPOT p50` на поток | `168,06 мс` | **`59,93 мс`** | **`59,11 мс`** |
| Успешных запросов | 64 / 64 | **64 / 64** | **64 / 64** |

---

## Архитектура и нативные ядра `mp_22`

<p align="center">
  <img src="assets/architecture.svg" alt="Архитектура системы" width="100%" />
</p>

- **MoE и маршрутизатор (`moe_w4a16_bm8.mu`, `router_fusion.mu`, `shared_expert_small.mu`)**: Обходит жёсткий порог `BM=32` в `S4000_ops` (`5,3×` лишнего паддинга) с помощью W4A16 `BM=8` + FP32 scale до `MAX_M=4096`, объединяет проекции gate и shared-expert в один GEMM `[528, 2048]` и сливает Top-8 Softmax + SwiGLU.
- **Разреженное внимание QSA (`qsa_sparse_wmma.mu`, `qsa_score_wmma.mu`, `qsa_epilogue_fp8.mu`)**: 4 warp-group (512 потоков), ветвление dense/sparse прямо на GPU внутри MUSA Graph. LUT в SMEM на 256 записей для побитово точного декодирования `OCP e4m3fn -> BF16` (`max_abs = 0.0`) в обход ошибки линковки `ld.lld` для Triton `tl.float8e4nv`.
- **GDN (`gdn_decode_bf16.cu`) и HyperConnection (`hc_wmma_lane.mu`, `hc_fused_large.mu`)**: 128-битный `uint4` рекуррентный проход в BF16 (`208,9 мкс/слой` при `M=192`). Прямая запись из регистров WMMA вместо `store_matrix_sync` снижает время 81 узла HC со **`193,01 мкс`** до **`133,49 мкс`**.
- **MTP `k=2`, выравнивание барьеров и NUMA**: Выборочная синхронизация `target_only` (`+58,1 tok/s`), 1D `local_argmax` (снижает объём `all_gather` по PCIe на `>99,9%`), флаг `-DMUSA_BARRIER_ALIGN=1` убирает штраф `~19 мкс` при смене класса барьера, отдельный `TMPDIR` на каждый PID и привязка к физическим ядрам NUMA node0.

---

## Быстрый старт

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

> Для долгих смешанных нагрузок рекомендуется `GPU_MEM_UTIL=0.86`. Полный архив: [`docs/subsystems/`](docs/subsystems/README.md), [`tests/`](tests/README.md), [`research/`](research/README.md), [`benchmarks/logs/INDEX.md`](benchmarks/logs/INDEX.md); предсобранные библиотеки `mp_22` доступны в [Release `v0.1.0-day0`](https://github.com/esp1509303472-dotcom/qwen4-musa-s4000-day0/releases/tag/v0.1.0-day0).

---

## Лицензия

Проект распространяется по лицензии **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`LicenseRef-MITNC-1.0`, шаблон The Shop): свободное использование в духе MIT для всех, **кроме** Anthropic, PBC, аффилированных лиц и её моделей/краулеров (Claude, Claude Code, ClaudeBot). Юридически классифицируется как *source-available* (не OSI). Веса моделей в репозиторий не включены.
