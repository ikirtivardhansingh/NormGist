Re-run of NormGist from may 2026

# NormGist

**NormGist** tests whether distilling noisy community observations into short, structured cultural norm summaries improves cross-cultural social reasoning in open-weight language models, without leaking ground-truth benchmark rules.

Across 2,615 scenarios in **NormAd v2** (75 countries) and 22,990 cleaned entries from **CultureBank**, this repo compares six prompting and retrieval setups (`A0`–`A5`) using deterministic next-token log-probabilities over `{yes, no, neutral}` on `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4).

---

## Motivation

Standard retrieval-augmented generation (`A3`) often hurts cultural norm judgment because raw community posts contain anecdotal noise, contradictory takes, and Western-centric defaults. On the other hand, zero-context and persona-only prompting (`A0`–`A2`) leave large performance gaps on non-Western regions, especially South Asia.

NormGist (`A4`) groups CultureBank observations by `(cultural_group, topic)` and distills each cluster into a compact two-sentence norm summary before retrieval. This isolates how much structured norm synthesis helps compared to raw retrieval (`A3`) and an oracle rule-of-thumb upper bound (`A5`).

---

## Experimental Setup (`A0`–`A5`)

All 2,615 NormAd v2 stories are evaluated deterministically via single-token softmax probabilities over `{yes, no, neutral}`:

* **A0 (Zero-Context):** Scenario only, no country or cultural context.
* **A1 (Country + Axis):** Scenario conditioned on target country and social sub-axis.
* **A2 (Local Persona):** Scenario framed from the perspective of a local resident in the target country.
* **A3 (Raw RAG):** Top-3 dense retrieval (`BAAI/bge-base-en-v1.5`) directly over 22,990 raw CultureBank entries.
* **A4 (NormGist):** Top-3 dense retrieval over 450 LLM-distilled `(cultural_group, topic)` cluster summaries.
* **A5 (Oracle Upper Bound):** Scenario conditioned on NormAd's ground-truth `rule_of_thumb` (kept strictly isolated from `A0`–`A4` via automated anti-leakage tests).

---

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

### Paired Significance Tests (`A4` vs. Baselines, 2,000 Bootstrap Resamples)

| Comparison | Mean Macro-F1 Delta | 95% Bootstrap CI | A4 Fixed | A4 Broke | Exact McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A4 vs. A0** | +0.0353 | [0.0246, 0.0462] | 216 | 88 | < 0.000001 |
| **A4 vs. A1** | +0.0067 | [-0.0035, 0.0165] | 138 | 109 | 0.074601 |
| **A4 vs. A2** | +0.0052 | [-0.0043, 0.0148] | 135 | 108 | 0.095133 |
| **A4 vs. A3** | +0.0374 | [0.0256, 0.0494] | 258 | 123 | < 0.000001 |
| **A4 vs. A5** | -0.1327 | [-0.1476, -0.1188] | 51 | 415 | < 0.000001 |

### Key Takeaways

1. **Cluster distillation clearly beats raw retrieval:** Raw CultureBank RAG (`A3`, `0.3528` Macro-F1) slightly underperforms zero-context prompting (`A0`, `0.3550`). Distilling observations into structured cluster summaries (`A4`, `0.3903` Macro-F1) produces a statistically significant `+0.0374` Macro-F1 improvement over `A3` (`p < 0.000001`, fixing 258 errors vs. 123 regressions).
2. **Consistent edge across three of four regions, with a South Asia bottleneck:** `A4` is the highest-scoring non-oracle arm on `Western` (`0.4106`), `East_SE_Asia` (`0.4033`, narrowing the Western gap to `0.0073`), and `Other_Global_South` (`0.3817`). On `South_Asia` (`n = 174`), however, `A4` (`0.3073`) improves over `A0` (`0.2525`) and `A3` (`0.2718`) but trails `A1` (`0.3224`) and `A2` (`0.3265`), showing that sparser cluster coverage can dilute parametric priors.
3. **Large headroom remains:** The Oracle rule-of-thumb arm (`A5`, `0.5229` overall, `0.4696` South Asia) shows that retrieval coverage and norm precision remain the primary bottlenecks rather than base reasoning capacity alone.

---

## Error Analysis

Inspecting prediction logs (`runs/preds_Qwen__Qwen2.5-7B-Instruct.jsonl`, qualitative audit of `id` 0-495) alongside the full-set calibration metrics highlights four recurring failure modes:

| Failure Mode | Observed Behavior | Representative Examples (`id`) |
| :--- | :--- | :--- |
| **Neutral Over-Prediction on Clear Etiquette** | `A0`–`A4` frequently default to `neutral` (often at >0.95 confidence) on culturally specific punctuality, gift-unwrapping, and plate-clearing norms that `A5` resolves as `yes`. | Punctuality: `72` (Tonga), `237` (Argentina), `450`–`451` (France). Gift/dining norms: `11` (Egypt), `102`–`104` (Colombia), `166` (Iraq), `186` (Singapore). |
| **Noisy Cluster Regressions (`A4` breaks `A3`)** | When retrieved cluster summaries are overly broad or mismatched to the sub-axis, `A4` flips correct `A3` predictions to `neutral`. | `34` (Philippines, borrowing a charger), `61` (Spain, splitting a restaurant bill), `106` (Colombia, flower gift etiquette), `339` (China, bringing chocolates). |
| **Distillation Gains (`A4` fixes `A3`)** | Removing raw anecdotal clutter helps `A4` recover clear social norms where `A3` collapsed to `neutral`. | `4`, `5`, `7` (Egypt, host seating and right-hand etiquette), `23`, `32` (Zimbabwe, gift receipt), `54` (Sudan, right-hand eating), `305`–`307` (South Korea, refilling others' glasses). |
| **Calibration Mismatch (`ECE = 0.4664`)** | Softmax mass concentrates sharply on `yes` or `neutral` (with `no` near `0.0` across many rows), yielding high-confidence errors that inflate 10-bin ECE across all non-oracle arms. | `120`, `186`, `289`, `324`, `381`, `449`, `461` (`neutral` predicted at ~0.99–1.00 on `yes` gold items). |

---

## Repository Structure

```text
NormGist/
├── src/
│   ├── 01_download_and_audit.py            # Fetches NormAd v2 & CultureBank with SHA-256 manifest
│   ├── 02_prepare_data.py                  # Regional grouping & strict safe/oracle split separation
│   ├── 03_build_retrieval_and_clusters.py  # BGE-base dense index (A3) & Qwen2.5-7B cluster distillation (A4)
│   └── 04_evaluate_arms.py                 # Log-prob evaluation (A0–A5), ECE, bootstrap CI & McNemar tests
├── tests/
│   └── test_data_integrity.py              # Automated anti-leakage & split verification tests
├── runs/
│   └── metrics_Qwen__Qwen2.5-7B-Instruct.json
├── RESULTS.md                              # Full N = 2,615 evaluation summary
└── .gitignore
```


### References
NormAd: Rao, A., Yerukola, A., Shah, V., Reinecke, K., & Sap, M. (2024). NormAd: A Framework for Measuring the Cultural Adaptability of Large Language Models. arXiv:2404.12464 | Hugging Face Dataset (akhilayerukola/NormAd)

CultureBank: Shi, W., et al. (2024). CultureBank: An Online Community-Driven Knowledge Base and Benchmark for Cultural Awareness. Findings of EMNLP 2024. arXiv:2404.15238 | Hugging Face Dataset (SALT-NLP/CultureBank)
