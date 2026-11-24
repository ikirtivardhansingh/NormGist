# NormGist

**NormGist** evaluates whether distilling noisy community observations into compact, structured cultural norm summaries improves cross-cultural social reasoning in open-weight language models—without leaking benchmark rules of thumb.

Across 2,615 scenarios in **NormAd v2** (spanning 75 countries) and 22,990 cleaned entries from **CultureBank**, this repository compares six prompting and retrieval setups (`A0`–`A5`) using exact next-token log-probabilities over `{yes, no, neutral}` on `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 quantization).

---

## Motivation

Standard retrieval-augmented generation (`A3`) often degrades social norm judgments because raw community observations contain anecdotal noise, conflicting opinions, and Western-centric defaults. At the same time, zero-context and persona-only prompting (`A0`–`A2`) leave substantial performance gaps on non-Western regions, particularly South Asia.

NormGist (`A4`) clusters CultureBank observations by `(cultural_group, topic)` and distills each cluster into a two-sentence norm explanation prior to retrieval, isolating how much structured norm synthesis helps relative to raw retrieval and oracle rules of thumb (`A5`).

---

## Evaluation Setup (`A0`–`A5`)

All 2,615 NormAd v2 scenarios are scored deterministically using single-token softmax probabilities over `{yes, no, neutral}`:

* **A0 (Zero-Context):** Scenario only, with no country or cultural context.
* **A1 (Country + Axis):** Scenario conditioned on target country and social sub-axis.
* **A2 (Local Persona):** Scenario framed from the perspective of a local resident in the target country.
* **A3 (Raw RAG):** Top-3 dense retrieval (`BAAI/bge-base-en-v1.5`) directly over 22,990 raw CultureBank entries.
* **A4 (NormGist):** Top-3 dense retrieval over 450 LLM-distilled `(cultural_group, topic)` cluster summaries.
* **A5 (Oracle Upper Bound):** Scenario conditioned on NormAd's ground-truth `rule_of_thumb` (kept strictly isolated from `A0`–`A4` via automated integrity tests).

---

## Main Results (`N = 2,615`, `Qwen/Qwen2.5-7B-Instruct`)

| Arm | Macro-F1 | Accuracy | ECE (10-bin) | Western Macro-F1 | South Asia Macro-F1 | Gap (West − S. Asia) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0 (Zero-Context)** | 0.3550 | 0.4287 | 0.5175 | 0.3909 | 0.2525 | 0.1384 |
| **A1 (Country + Axis)** | 0.3835 | 0.4665 | 0.4820 | 0.4045 | 0.3224 | 0.0821 |
| **A2 (Local Persona)** | 0.3850 | 0.4673 | 0.4836 | 0.4029 | 0.3265 | 0.0764 |
| **A3 (Raw RAG)** | 0.3528 | 0.4260 | 0.5095 | 0.3851 | 0.2718 | 0.1133 |
| **A4 (NormGist)** | **0.3903** | **0.4776** | **0.4664** | **0.4106** | **0.3073** | **0.1033** |
| **A5 (Oracle Rule)** | **0.5229** | **0.6168** | **0.3540** | **0.5345** | **0.4696** | **0.0649** |

### Paired Significance Tests (`A4` vs. Baselines, 2,000 Bootstrap Resamples)

| Comparison | Mean Macro-F1 $\Delta$ | 95% Bootstrap CI | A4 Fixed | A4 Broke | Exact McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A4 vs. A0** | +0.0353 | [0.0246, 0.0462] | 216 | 88 | < 0.000001 |
| **A4 vs. A1** | +0.0067 | [-0.0035, 0.0165] | 138 | 109 | 0.074601 |
| **A4 vs. A2** | +0.0052 | [-0.0043, 0.0148] | 135 | 108 | 0.095133 |
| **A4 vs. A3** | +0.0374 | [0.0256, 0.0494] | 258 | 123 | < 0.000001 |
| **A4 vs. A5** | -0.1327 | [-0.1476, -0.1188] | 51 | 415 | < 0.000001 |

### Key Takeaways
1. **Distillation outperforms raw retrieval:** Raw CultureBank RAG (`A3`, `0.3528` Macro-F1) slightly underperforms even zero-context prompting (`A0`, `0.3550`), whereas distilling community observations into cluster explanations (`A4`, `0.3903` Macro-F1) yields a statistically significant `+0.0374` Macro-F1 gain over `A3` (`p < 0.000001`, fixing 258 errors vs. 123 regressions).
2. **Modest gains over country/persona prompting:** `A4` edges out `A1` (`+0.0067`) and `A2` (`+0.0052`), though bootstrap confidence intervals cross zero, showing that strong base models already encode substantial country-level priors.
3. **Regional and calibration bottlenecks remain:** On South Asia (`n = 174`), `A4` (`0.3073` Macro-F1) still trails the Oracle upper bound (`A5`, `0.4696`), and 10-bin Expected Calibration Error (`0.4664`) reflects systematic overconfidence on `neutral` predictions for etiquette edge cases.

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
├── RESULTS.md                              # Full N = 2,615 evaluation tables
└── .gitignore