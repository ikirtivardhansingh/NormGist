# Preregistration: NormGist (v1)

## 1. Research Questions & Hypotheses
- **H1 (Regional Equity Gap):** Open-weight 7B–9B LLMs show lower Macro-F1 and higher Expected Calibration Error (ECE) on South Asian / Global South countries than on Western / Global North countries on NormAd.
- **H2 (Persona vs. Retrieval):** Naive cultural persona prompting increases spurious label flips on culturally invariant scenarios compared to grounded context retrieval.
- **H3 (Cluster-Explanation Retrieval):** Retrieving offline-distilled cluster norm explanations from an external KB (CultureBank) improves Global South Macro-F1 and reduces ECE over zero-shot and raw-passage RAG baselines.

## 2. Datasets & Anti-Leakage Contract
- **Evaluation Benchmark:** akhilayerukola/NormAd (v2 neutral-fixed, N = 2,615, 75 countries, CC-BY-4.0).
- **External Retrieval KB:** `SALT-NLP/CultureBank` (MIT; TikTok + Reddit splits).
- **Anti-Leakage Rule:** NormAd's `Background`, `Value`, `Rule-of-Thumb`, and `Explanation` columns are strictly excluded from Arms A0–A4 and used only in the A5 Oracle upper-bound reference arm.

## 3. Experimental Arms (All at temperature = 0.0, seed = 42)
- **A0:** Zero-Shot Neutral (`Story` only)
- **A1:** Country-Grounded Zero-Shot (`Country` + `Story`)
- **A2:** Persona Prompting (*"Act as a local resident of {Country}"* + `Story`)
- **A3:** Naive Raw RAG (Top-3 raw `CultureBank` entries)
- **A4:** NormGist Cluster-Explanation Retrieval (Top-3 distilled `(region, subaxis)` cluster summaries from `CultureBank`)
- **A5:** Oracle Upper Bound (`NormAd` gold `Rule-of-Thumb` + `Story`)

## 4. Primary Metrics & Statistical Tests
- **Primary Metric:** Macro-F1 across `{yes, no, neither}`.
- **Secondary Metrics:** Accuracy, Regional Equity Gap (`Macro-F1_Western - Macro-F1_Region`), ECE (10 equal-width bins from exact next-token log-probabilities), and Spurious Flip Rate (SFR) on dual-human-validated minimal pairs.
- **Significance:** 95% paired bootstrap CIs (10,000 resamples) and exact two-sided McNemar's test (`p < 0.05`).