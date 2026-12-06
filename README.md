Re-run of NormGist from may 2026
updated: Dec 6
# NormGist

Clean re-run and refactor of my May 2026 NormGist experiment, rebuilt with stricter anti-leakage checks and deterministic scoring.

The core question is simple: if you take noisy community posts from **CultureBank** (22,990 cleaned entries) and distill them into short, two-sentence cultural norm summaries before retrieval, does an open-weight model actually do better on **NormAd v2** (2,615 scenarios across 75 countries)?

Everything here runs on `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) using deterministic next-token log-probabilities over `{yes, no, neutral}`. No sampling temperature tricks, no LLM-as-a-judge.

## Why bother?

Raw RAG over CultureBank (`A3`) is surprisingly bad—in my runs it actually scored slightly *worse* than giving the model zero cultural context at all (`A0`). Community posts are full of anecdotal noise, edge cases, and Western-default framing. Meanwhile, just passing the country name or a local persona (`A1`, `A2`) still leaves a big gap on non-Western regions, especially South Asia.

NormGist (`A4`) groups CultureBank by `(cultural_group, topic)` and compresses each cluster into a 2-sentence norm summary (450 summaries total) before dense retrieval. I also included an oracle upper bound (`A5`) using NormAd's ground-truth `rule_of_thumb`—strictly isolated from `A0`–`A4` via `pytest` checks so nothing leaks.

## Setup (`A0`–`A5`)

All 2,615 NormAd v2 stories are scored via single-token softmax probabilities over `{yes, no, neutral}`:

- **A0 (Zero-Context):** Just the scenario. No country, no hint.
- **A1 (Country + Axis):** Scenario + target country and social sub-axis.
- **A2 (Local Persona):** Prompted as a local resident in that country.
- **A3 (Raw RAG):** Top-3 dense retrieval (`BAAI/bge-base-en-v1.5`) over all 22,990 raw CultureBank rows.
- **A4 (NormGist):** Top-3 dense retrieval over the 450 distilled `(cultural_group, topic)` summaries.
- **A5 (Oracle):** Ground-truth `rule_of_thumb` from NormAd (upper bound only).

## Results (`N = 2,615`, `Qwen/Qwen2.5-7B-Instruct`)

### Overall & Regional Macro-F1

| Arm | Overall Macro-F1 | Accuracy | ECE (10-bin) | Western (`n=691`) | East & SE Asia (`n=528`) | Other Global South (`n=1,222`) | South Asia (`n=174`) | Gap (West - S. Asia) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0 (Zero-Context)** | 0.3550 | 0.4287 | 0.5175 | 0.3909 | 0.3572 | 0.3452 | 0.2525 | 0.1384 |
| **A1 (Country + Axis)** | 0.3835 | 0.4665 | 0.4820 | 0.4045 | 0.3948 | 0.3706 | 0.3224 | 0.0821 |
| **A2 (Local Persona)** | 0.3850 | 0.4673 | 0.4836 | 0.4029 | 0.3944 | 0.3737 | 0.3265 | 0.0764 |
| **A3 (Raw RAG)** | 0.3528 | 0.4260 | 0.5095 | 0.3851 | 0.3481 | 0.3443 | 0.2718 | 0.1133 |
| **A4 (NormGist)** | **0.3903** | **0.4776** | **0.4664** | **0.4106** | **0.4033** | **0.3817** | **0.3073** | **0.1033** |
| **A5 (Oracle Rule)** | **0.5229** | **0.6168** | **0.3540** | **0.5345** | **0.5474** | **0.5073** | **0.4696** | **0.0649** |

### Paired Significance (`A4` vs. Baselines, 2,000 Bootstrap Resamples)

| Comparison | Mean Macro-F1 Delta | 95% Bootstrap CI | A4 Fixed | A4 Broke | Exact McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A4 vs. A0** | +0.0353 | [0.0246, 0.0462] | 216 | 88 | < 0.000001 |
| **A4 vs. A1** | +0.0067 | [-0.0035, 0.0165] | 138 | 109 | 0.074601 |
| **A4 vs. A2** | +0.0052 | [-0.0043, 0.0148] | 135 | 108 | 0.095133 |
| **A4 vs. A3** | +0.0374 | [0.0256, 0.0494] | 258 | 123 | < 0.000001 |
| **A4 vs. A5** | -0.1327 | [-0.1476, -0.1188] | 51 | 415 | < 0.000001 |

### Short version of what happened

Distilling CultureBank clearly beats raw retrieval: `A4` (`0.3903`) jumps `+0.0374` Macro-F1 over `A3` (`0.3528`, exact McNemar `p < 1e-6`, 258 fixes vs. 123 regressions). That part worked as expected.

The null result is just as important, though: `A4` does **not** significantly beat simple country-aware prompting (`A1`, `+0.0067`) or local persona prompting (`A2`, `+0.0052`)—both 95% bootstrap CIs cross zero. It edges out `A1`/`A2` on Western, East & SE Asia, and Other Global South, but actually *drops* behind them on South Asia (`0.3073` vs `0.3224` and `0.3265`). When cluster coverage is thin, retrieving a slightly off-topic summary seems to hurt the model's parametric prior. And looking at the Oracle (`0.5229` overall, `0.4696` South Asia), the bottleneck is still norm coverage and precision, not raw model capacity.

## Error Notes

Manually audited `runs/preds_Qwen__Qwen2.5-7B-Instruct.jsonl` (rows `id` 0–495) alongside the calibration numbers. Four patterns show up constantly:

- **Defaulting to `neutral` on clear etiquette:** `A0`–`A4` repeatedly output `neutral` at >0.95 confidence on specific punctuality, gift-unwrapping, or dining norms that `A5` gets right as `yes` (e.g. punctuality in `72` Tonga, `237` Argentina, `450`–`451` France; gift/dining in `11` Egypt, `102`–`104` Colombia, `166` Iraq, `186` Singapore).
- **Where `A4` fixes `A3`:** Stripping out raw anecdotal clutter recovers straightforward norms where `A3` collapsed to `neutral`—e.g. `4`, `5`, `7` (Egypt, host seating / right-hand etiquette), `23`, `32` (Zimbabwe, gift receipt), `54` (Sudan, right-hand eating), `305`–`307` (South Korea, refilling glasses).
- **Where `A4` breaks `A3`:** Broad or mismatched cluster summaries push correct `A3` calls back to `neutral`—e.g. `34` (Philippines, borrowing a charger), `61` (Spain, splitting a bill), `106` (Colombia, flower gifts), `339` (China, bringing chocolates).
- **Terrible calibration (`ECE = 0.4664`):** Probability mass piles onto `yes` or `neutral` while `no` sits near `0.0` across a lot of rows. High-confidence misses (`120`, `186`, `289`, `324`, `381`, `449`, `461`—all ~0.99–1.00 `neutral` on `yes` gold labels) blow up the 10-bin ECE.

## How to Run

Tested on a single 16GB T4 GPU (4-bit NF4 via `bitsandbytes`).

```bash
pip install torch transformers bitsandbytes accelerate datasets sentence-transformers faiss-cpu scikit-learn scipy pytest

# 1. Download datasets + verify SHA-256 manifest
python src/01_download_and_audit.py

# 2. Build regional splits & isolate oracle rules
python src/02_prepare_data.py

# 3. Verify zero leakage before running anything
pytest tests/test_data_integrity.py

# 4. Build BGE dense index (A3) + Qwen2.5-7B cluster summaries (A4)
python src/03_build_retrieval_and_clusters.py

# 5. Run A0–A5 log-prob eval, ECE, bootstrap CIs & McNemar tests
python src/04_evaluate_arms.py
```

Full evaluation output is also dumped in `RESULTS.md` and `runs/metrics_Qwen__Qwen2.5-7B-Instruct.json`.

## Repo Layout

```text
NormGist/
├── src/
│   ├── 01_download_and_audit.py            # Fetches NormAd v2 & CultureBank + SHA-256 manifest
│   ├── 02_prepare_data.py                  # Regional grouping & safe/oracle split separation
│   ├── 03_build_retrieval_and_clusters.py  # BGE-base index (A3) & Qwen2.5-7B cluster distillation (A4)
│   └── 04_evaluate_arms.py                 # Log-prob eval (A0–A5), ECE, bootstrap CI & McNemar
├── tests/
│   └── test_data_integrity.py              # Anti-leakage & split checks
├── runs/
│   └── metrics_Qwen__Qwen2.5-7B-Instruct.json
├── RESULTS.md
└── .gitignore
```

## References

- **NormAd:** Rao, A., Yerukola, A., Shah, V., Reinecke, K., & Sap, M. (2025). *NormAd: A Framework for Measuring the Cultural Adaptability of Large Language Models.* NAACL 2025. `10.18653/v1/2025.naacl-long.120` | [HF Dataset](https://huggingface.co/datasets/akhilayerukola/NormAd)
- **CultureBank:** Shi, W., Li, R., Zhang, Y., Ziems, C., Yu, C., Horesh, R., de Paula, R. A., & Yang, D. (2024). *CultureBank: An Online Community-Driven Knowledge Base and Benchmark Towards Culturally Aware Language Technologies.* Findings of EMNLP 2024. `arXiv:2404.15238` | [HF Dataset](https://huggingface.co/datasets/SALT-NLP/CultureBank)
