# NormGist Evaluation Results (`Qwen/Qwen2.5-7B-Instruct`)
- **Generated (UTC):** 2026-11-23T23:50:08.748763+00:00
- **Items Evaluated:** 30
- **Smoke Test:** True

## Arm Summary (Overall)
| Arm | Macro-F1 | Accuracy | ECE (10-bin) | Western Macro-F1 | South Asia Macro-F1 | Gap (West - S.Asia) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0** | 0.2893 | 0.7667 | 0.2556 | - | - | - |
| **A1** | 0.3158 | 0.9000 | 0.1029 | - | - | - |
| **A2** | 0.3158 | 0.9000 | 0.1154 | - | - | - |
| **A3** | 0.2500 | 0.6000 | 0.3650 | - | - | - |
| **A4** | 0.3277 | 0.9667 | 0.0830 | - | - | - |
| **A5** | 0.3218 | 0.9333 | 0.0606 | - | - | - |

## Paired Comparisons: Arm A4 (NormGist) vs. Baselines
| Comparison | Mean Macro-F1 Delta | 95% Bootstrap CI | A4 Fixed | A4 Broke | Exact McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A4_vs_A0** | +0.0388 | [0.0119, 0.0748] | 6 | 0 | 0.031250 |
| **A4_vs_A1** | +0.0122 | [0.0000, 0.0314] | 2 | 0 | 0.500000 |
| **A4_vs_A2** | +0.0122 | [0.0000, 0.0314] | 2 | 0 | 0.500000 |
| **A4_vs_A3** | +0.0791 | [0.0350, 0.1318] | 12 | 1 | 0.003418 |
| **A4_vs_A5** | +0.0063 | [-0.0119, 0.0247] | 2 | 1 | 1.000000 |
