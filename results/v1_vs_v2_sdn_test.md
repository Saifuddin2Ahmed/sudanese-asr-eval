# SDN test: paper v1 vs v2

Generated from `results/paper_numbers.json` (v1) and `results/paper_numbers_v2.json` (v2).
v2 re-decodes the 58 anti-phase test clips (see `CHANGELOG.md`); the other 311 hypotheses are unchanged. OOOK-Eval numbers are identical in v1 and v2.

## Corpus-level scores (%, 95% bootstrap CI)

| System | Metric | v1 | v2 |
|---|---|---|---|
| zs_small | wer_raw | 136.36 [115.33, 158.70] | 92.02 [81.09, 104.20] |
| zs_small | wer_basic | 135.72 [114.64, 157.92] | 91.30 [80.38, 103.51] |
| zs_small | wer_norm | 136.58 [113.39, 161.15] | 87.65 [75.93, 100.52] |
| zs_small | cer_raw | 88.88 [70.23, 106.85] | 49.96 [40.66, 60.68] |
| zs_small | cer_norm | 86.46 [67.69, 104.70] | 47.28 [37.88, 58.18] |
| zs_medium | wer_raw | 98.28 [83.44, 118.75] | 79.37 [68.85, 95.62] |
| zs_medium | wer_basic | 98.42 [83.27, 119.24] | 78.93 [68.45, 95.30] |
| zs_medium | wer_norm | 93.16 [76.79, 116.01] | 72.14 [60.65, 89.93] |
| zs_medium | cer_raw | 73.41 [57.30, 91.11] | 47.20 [36.62, 59.79] |
| zs_medium | cer_norm | 69.76 [53.68, 87.65] | 44.02 [33.53, 56.63] |
| zs_large_v2 | wer_raw | 75.98 [69.62, 83.63] | 68.15 [63.39, 75.21] |
| zs_large_v2 | wer_basic | 75.34 [68.96, 83.00] | 67.44 [62.67, 74.43] |
| zs_large_v2 | wer_norm | 67.69 [60.48, 76.38] | 58.43 [52.91, 66.41] |
| zs_large_v2 | cer_raw | 42.46 [35.74, 50.92] | 34.15 [27.81, 41.29] |
| zs_large_v2 | cer_norm | 39.60 [32.80, 48.18] | 31.09 [24.52, 38.44] |
| zs_large_v3 | wer_raw | 83.04 [70.43, 102.51] | 76.01 [64.69, 94.30] |
| zs_large_v3 | wer_basic | 85.19 [72.01, 105.61] | 78.18 [65.34, 97.15] |
| zs_large_v3 | wer_norm | 76.54 [62.56, 97.81] | 67.94 [55.45, 87.65] |
| zs_large_v3 | cer_raw | 47.12 [37.04, 61.85] | 38.29 [29.02, 51.63] |
| zs_large_v3 | cer_norm | 42.80 [33.13, 57.43] | 34.68 [25.54, 48.02] |
| zs_turbo | wer_raw | 80.23 [70.95, 91.36] | 83.16 [68.60, 100.33] |
| zs_turbo | wer_basic | 79.73 [70.52, 90.93] | 82.66 [68.21, 99.68] |
| zs_turbo | wer_norm | 72.89 [62.89, 84.68] | 75.52 [59.78, 94.04] |
| zs_turbo | cer_raw | 44.21 [35.49, 53.97] | 41.00 [30.12, 53.18] |
| zs_turbo | cer_norm | 41.21 [32.67, 50.90] | 38.08 [27.36, 50.29] |
| ft_small | wer_raw | 65.31 [59.91, 71.41] | 60.17 [52.93, 69.24] |
| ft_small | wer_basic | 64.03 [58.51, 70.06] | 58.71 [51.20, 67.76] |
| ft_small | wer_norm | 64.81 [59.30, 70.91] | 58.16 [52.08, 65.65] |
| ft_small | cer_raw | 36.45 [29.93, 44.22] | 28.71 [22.79, 36.26] |
| ft_small | cer_norm | 35.10 [28.58, 42.77] | 26.98 [21.29, 34.19] |
| lora_turbo | wer_raw | 59.91 [50.57, 71.40] | 42.96 [40.31, 45.56] |
| lora_turbo | wer_basic | 59.83 [50.52, 71.34] | 42.87 [40.23, 45.42] |
| lora_turbo | wer_norm | 61.68 [51.87, 74.14] | 43.48 [40.83, 46.14] |
| lora_turbo | cer_raw | 32.04 [24.24, 42.15] | 16.46 [15.07, 17.91] |
| lora_turbo | cer_norm | 31.53 [23.46, 41.79] | 15.87 [14.48, 17.28] |

## Paired bootstrap (A − B, raw / norm WER)

| Comparison | View | v1 Δ [CI] | v2 Δ [CI] |
|---|---|---|---|
| lora_turbo - zs_turbo | raw | -20.32 [-34.02, -5.90] | -40.20 [-56.48, -26.78] |
| lora_turbo - zs_turbo | norm | -11.20 [-25.92, 4.15] | -32.03 [-49.68, -17.10] |
| lora_turbo - zs_large_v3 | raw | -23.13 [-43.49, -6.99] | -33.06 [-50.52, -21.67] |
| lora_turbo - zs_large_v3 | norm | -14.86 [-37.30, 2.74] | -24.45 [-43.98, -11.94] |
| lora_turbo - ft_small | raw | -5.39 [-15.67, 5.33] | -17.22 [-26.40, -10.24] |
| lora_turbo - ft_small | norm | -3.13 [-13.91, 8.18] | -14.67 [-22.57, -8.82] |
| ft_small - zs_small | raw | -71.05 [-92.24, -49.97] | -31.85 [-46.32, -18.09] |
| ft_small - zs_small | norm | -71.77 [-94.83, -48.57] | -29.50 [-44.57, -15.62] |
| zs_large_v3 - zs_turbo | raw | 2.81 [-14.27, 23.22] | -7.14 [-28.40, 14.40] |
| zs_large_v3 - zs_turbo | norm | 3.65 [-15.22, 26.21] | -7.58 [-30.68, 15.90] |

## Normalisation gain (raw − norm WER) and runaway outputs

| System | gain v1 | gain v2 | runaway clips v1 | v2 | share of raw word errors v1 | v2 |
|---|---|---|---|---|---|---|
| zs_small | -0.22 | 4.37 | 27 | 7 | 46.1 | 18.7 |
| zs_medium | 5.12 | 7.23 | 8 | 3 | 24.5 | 13.6 |
| zs_large_v2 | 8.29 | 9.72 | 2 | 1 | 5.7 | 4.7 |
| zs_large_v3 | 6.50 | 8.07 | 5 | 3 | 19.1 | 15.6 |
| zs_turbo | 7.34 | 7.64 | 5 | 6 | 14.8 | 22.7 |
| ft_small | 0.50 | 2.01 | 2 | 3 | 5.1 | 12.5 |
| lora_turbo | -1.77 | -0.52 | 5 | 0 | 20.7 | 0.0 |
