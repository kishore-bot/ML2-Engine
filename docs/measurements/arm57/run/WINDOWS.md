# Changes over the 20-minute window

Each cell uses the start time of an eligible request. Values are medians for minutes 0-10 / 10-20. Different prompts, scheduling, storage cache and heat share one phone. These splits expose variation and cannot isolate thermal throttling. Rows include all full-budget results within each engine, including text that differs between engines.

| Workload | Engine | Requests | TTFT, ms | Open + first, ms | Decode, tokens/s |
|---|---|---:|---:|---:|---:|
| qwen/short | llama.cpp | 5 / 4 | 12033 / 220 | 13534 / 1779 | 7.65 / 8.51 |
| qwen/short | ML2 off | 5 / 5 | 1407 / 1445 | 2492 / 2536 | 11.24 / 11.19 |
| qwen/short | ML2 on | 5 / 4 | 1396 / 1479 | 2464 / 2578 | 11.26 / 11.22 |
| qwen/memo | llama.cpp | 5 / 4 | 1725 / 1562 | 3210 / 3044 | 10.45 / 10.85 |
| qwen/memo | ML2 off | 4 / 5 | 3773 / 3779 | 4850 / 4862 | 11.20 / 11.16 |
| qwen/memo | ML2 on | 4 / 5 | 3744 / 3742 | 4804 / 4848 | 11.17 / 11.22 |
| qwen/sequence | llama.cpp | 4 / 5 | 9240 / 3572 | 10735 / 5062 | 10.77 / 10.58 |
| qwen/sequence | ML2 off | 4 / 5 | 6846 / 6841 | 7938 / 7913 | 10.48 / 10.49 |
| qwen/sequence | ML2 on | 4 / 5 | 6758 / 6764 | 7835 / 7831 | 10.53 / 10.57 |
| lfm/short | llama.cpp | 4 / 5 | 205 / 126 | 1145 / 1027 | 13.32 / 15.49 |
| lfm/short | ML2 off | 4 / 5 | 121 / 122 | 995 / 998 | 18.63 / 18.59 |
| lfm/short | ML2 on | 4 / 5 | 121 / 124 | 1076 / 985 | 18.61 / 18.52 |
| lfm/memo | llama.cpp | 4 / 5 | 4118 / 1109 | 5162 / 2132 | 13.64 / 14.27 |
| lfm/memo | ML2 off | 4 / 5 | 1700 / 1700 | 2569 / 2559 | 18.20 / 18.22 |
| lfm/memo | ML2 on | 4 / 5 | 1685 / 1685 | 2557 / 2567 | 18.19 / 18.21 |
| smol/short | llama.cpp | 4 / 5 | 135 / 59 | 291 / 219 | 21.00 / 17.98 |
| smol/short | ML2 off | 4 / 5 | 41 / 41 | 228 / 218 | 61.45 / 61.26 |
| smol/short | ML2 on | 4 / 5 | 24 / 24 | 193 / 249 | 61.58 / 61.12 |
| smol/memo | llama.cpp | 4 / 5 | 534 / 432 | 696 / 657 | 27.83 / 35.14 |
| smol/memo | ML2 off | 4 / 5 | 714 / 714 | 884 / 894 | 54.89 / 54.73 |
| smol/memo | ML2 on | 4 / 5 | 362 / 363 | 543 / 549 | 54.98 / 54.96 |
| smol/sequence | llama.cpp | 5 / 4 | 1014 / 896 | 1175 / 1076 | 33.12 / 40.37 |
| smol/sequence | ML2 off | 5 / 4 | 1589 / 1592 | 1748 / 1806 | 49.54 / 49.65 |
| smol/sequence | ML2 on | 5 / 4 | 836 / 773 | 993 / 948 | 49.88 / 49.82 |

## Qwen3-1.7B short prompt by repetition

Time to first token in milliseconds after model opening. Each group uses a new process for each configuration.

| Group | First trial, s | Engine order | llama.cpp | ML2 off | ML2 on |
|---:|---:|---|---:|---:|---:|
| 0 | 0 | ref then base then opt | 10769 | 1382 | 1396 |
| 8 | 143 | ref then opt then base | 12049 | 1387 | 1391 |
| 16 | 296 | base then ref then opt | 12088 | 1430 | 1377 |
| 24 | 446 | base then opt then ref | 12033 | 1407 | 1433 |
| 32 | 574 | opt then ref then base | 203 | 1426 | 1425 |
| 40 | 691 | opt then base then ref | 205 | 1397 | 1512 |
| 48 | 809 | ref then base then opt | 329 | 1421 | 1407 |
| 56 | 940 | ref then opt then base | 235 | 1828 | 2407 |
| 64 | 1073 | base then ref then opt | 175 | 1596 | 1446 |
| 72 | 1190 | base | - | 1445 | - |
