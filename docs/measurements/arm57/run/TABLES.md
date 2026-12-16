# Paired phone results

Times are medians in milliseconds. Decode uses tokens per second after the first token. Each row compares only paired, full-budget runs with the same prompt length and visible output. ML2 against ML2 additionally requires the same prefill and decode score hashes. Percent changes are medians of within-pair ratios. Negative latency changes and positive decode changes favor the first column's engine.

## ML2 on / llama.cpp

| Model and case | Matched / paired | Load | TTFT | Load + TTFT | Decode | Load + TTFT change | Decode change |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen/short | 9 / 9 | 1095 / 1499 | 1425 / 329 | 2521 / 1886 | 11.25 / 7.65 | +34.2% | +46.0% |
| qwen/memo | 0 / 9 | - | - | - | - | - | - |
| qwen/sequence | 9 / 9 | 1086 / 1492 | 6764 / 3572 | 7831 / 5062 | 10.55 / 10.71 | +39.2% | -1.8% |
| lfm/short | 9 / 9 | 866 / 892 | 122 / 126 | 990 / 1103 | 18.55 / 15.48 | -4.0% | +21.0% |
| lfm/memo | 0 / 9 | - | - | - | - | - | - |
| smol/short | 9 / 9 | 180 / 158 | 24 / 59 | 205 / 219 | 61.39 / 18.97 | -15.1% | +166.5% |
| smol/memo | 0 / 9 | - | - | - | - | - | - |
| smol/sequence | 9 / 9 | 163 / 161 | 834 / 916 | 993 / 1113 | 49.88 / 33.12 | -6.4% | +50.5% |

## ML2 on / ML2 off

| Model and case | Matched / paired | Load | TTFT | Load + TTFT | Decode | Load + TTFT change | Decode change |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen/short | 9 / 9 | 1095 / 1085 | 1425 / 1421 | 2521 / 2493 | 11.25 / 11.24 | +0.5% | -0.0% |
| qwen/memo | 9 / 9 | 1097 / 1096 | 3742 / 3775 | 4840 / 4862 | 11.22 / 11.19 | -0.3% | +0.1% |
| qwen/sequence | 9 / 9 | 1086 / 1094 | 6764 / 6844 | 7831 / 7938 | 10.55 / 10.49 | -1.9% | +0.9% |
| lfm/short | 9 / 9 | 866 / 872 | 122 / 122 | 990 / 998 | 18.55 / 18.60 | -0.1% | -0.1% |
| lfm/memo | 9 / 9 | 878 / 862 | 1685 / 1700 | 2567 / 2559 | 18.20 / 18.22 | +0.3% | +0.1% |
| smol/short | 9 / 9 | 180 / 178 | 24 / 41 | 205 / 219 | 61.39 / 61.38 | -5.2% | -0.1% |
| smol/memo | 9 / 9 | 185 / 180 | 363 / 714 | 548 / 894 | 54.96 / 54.80 | -40.2% | +0.1% |
| smol/sequence | 9 / 9 | 163 / 186 | 834 / 1592 | 993 / 1775 | 49.88 / 49.63 | -43.1% | +0.2% |

## ML2 off / llama.cpp

| Model and case | Matched / paired | Load | TTFT | Load + TTFT | Decode | Load + TTFT change | Decode change |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen/short | 9 / 9 | 1085 / 1499 | 1421 / 329 | 2493 / 1886 | 11.24 / 7.65 | +34.4% | +47.3% |
| qwen/memo | 0 / 9 | - | - | - | - | - | - |
| qwen/sequence | 9 / 9 | 1094 / 1492 | 6844 / 3572 | 7938 / 5062 | 10.49 / 10.71 | +58.0% | -2.2% |
| lfm/short | 9 / 9 | 872 / 892 | 122 / 126 | 998 / 1103 | 18.60 / 15.48 | -7.2% | +19.9% |
| lfm/memo | 0 / 9 | - | - | - | - | - | - |
| smol/short | 9 / 9 | 178 / 158 | 41 / 59 | 219 / 219 | 61.38 / 18.97 | +0.4% | +222.6% |
| smol/memo | 0 / 9 | - | - | - | - | - | - |
| smol/sequence | 9 / 9 | 186 / 161 | 1592 / 916 | 1775 / 1113 | 49.63 / 33.12 | +53.8% | +49.5% |

## All complete outputs by engine

These descriptive rows include different text. Speed ratios require matched pairs. The range shows time to first token after loading. The final column counts distinct visible answers, including early stops.

| Case | Engine | Prompt | Full / trials | Load | TTFT | TTFT range | Load + TTFT | Decode | Outputs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen/short | llama.cpp | 4 | 9 / 9 | 1499 | 329 | 175 to 12088 | 1886 | 7.65 | 1 |
| qwen/short | ML2 off | 4 | 10 / 10 | 1085 | 1423 | 1382 to 1828 | 2495 | 11.23 | 1 |
| qwen/short | ML2 on | 4 | 9 / 9 | 1095 | 1425 | 1377 to 2407 | 2521 | 11.25 | 1 |
| qwen/memo | llama.cpp | 86 | 9 / 9 | 1487 | 1577 | 1496 to 1793 | 3065 | 10.68 | 1 |
| qwen/memo | ML2 off | 86 | 9 / 9 | 1096 | 3775 | 3453 to 3829 | 4862 | 11.19 | 1 |
| qwen/memo | ML2 on | 86 | 9 / 9 | 1097 | 3742 | 3408 to 3849 | 4840 | 11.22 | 1 |
| qwen/sequence | llama.cpp | 189 | 9 / 9 | 1492 | 3572 | 3261 to 15229 | 5062 | 10.71 | 1 |
| qwen/sequence | ML2 off | 189 | 9 / 9 | 1094 | 6844 | 6619 to 6871 | 7938 | 10.49 | 1 |
| qwen/sequence | ML2 on | 189 | 9 / 9 | 1086 | 6764 | 5781 to 7030 | 7831 | 10.55 | 1 |
| lfm/short | llama.cpp | 5 | 9 / 9 | 892 | 126 | 112 to 464 | 1103 | 15.48 | 1 |
| lfm/short | ML2 off | 5 | 9 / 9 | 872 | 122 | 121 to 126 | 998 | 18.60 | 1 |
| lfm/short | ML2 on | 5 | 9 / 9 | 866 | 122 | 120 to 125 | 990 | 18.55 | 1 |
| lfm/memo | llama.cpp | 87 | 9 / 9 | 901 | 1215 | 1051 to 7062 | 2139 | 14.27 | 1 |
| lfm/memo | ML2 off | 87 | 9 / 9 | 862 | 1700 | 1566 to 1707 | 2559 | 18.22 | 1 |
| lfm/memo | ML2 on | 87 | 9 / 9 | 878 | 1685 | 1683 to 1689 | 2567 | 18.20 | 1 |
| smol/short | llama.cpp | 4 | 9 / 9 | 158 | 59 | 56 to 10725 | 219 | 18.97 | 1 |
| smol/short | ML2 off | 4 | 9 / 9 | 178 | 41 | 41 to 42 | 219 | 61.38 | 1 |
| smol/short | ML2 on | 4 | 9 / 9 | 180 | 24 | 22 to 48 | 205 | 61.39 | 1 |
| smol/memo | llama.cpp | 89 | 9 / 9 | 163 | 432 | 416 to 12448 | 657 | 30.73 | 1 |
| smol/memo | ML2 off | 89 | 9 / 9 | 180 | 714 | 713 to 715 | 894 | 54.80 | 1 |
| smol/memo | ML2 on | 89 | 9 / 9 | 185 | 363 | 362 to 363 | 548 | 54.96 | 1 |
| smol/sequence | llama.cpp | 189 | 9 / 9 | 161 | 916 | 639 to 12962 | 1113 | 33.12 | 1 |
| smol/sequence | ML2 off | 189 | 9 / 9 | 186 | 1592 | 1250 to 1676 | 1775 | 49.63 | 1 |
| smol/sequence | ML2 on | 189 | 9 / 9 | 163 | 834 | 667 to 840 | 993 | 49.88 | 1 |
