# Snapdragon 7 and 8 on ML2

ML2 uses Android's existing CPU scheduler, memory manager, and Adreno kernel driver from userspace. The engine selects CPU kernels using the instruction sets Android exposes to the process. Direct GPU compute uses KGSL on qualified GPUs. Android and the device firmware manage clocks and the DRAM controller.

Run `ml2 hardware` from the process environment being tested. It prints JSON and needs no model. CPU fields include the allowed CPU IDs, available clock limits, the smallest reported L1 data cache across allowed CPUs, and NEON, DOTPROD, and I8MM availability. GPU fields include the read-only KGSL access result, raw hexadecimal chip ID and interface versions when available. Memory fields report kernel-visible RAM, estimated available RAM, and page size in bytes. Missing readings appear as `null` or empty collections. `automatic_placement` is `fast_cluster` or `os_placement`. `kgsl_access` is `opened`, `missing`, `denied`, `open_failed` or `unsupported_platform`. `schema_version` rises when a field changes its meaning or goes away. A shell and an installed Android app can have different GPU permissions.

## Snapdragon 7 platforms

CPU clusters, Adreno labels, and DRAM types are platform specifications. A particular device can ship a different memory configuration or run at lower clocks. ML2 bases memory decisions on the kernel's current availability estimate.

| Platform | Part family | CPU clusters | Adreno | DRAM |
| --- | --- | --- | --- | --- |
| 710 / 712 | SDM710 / SDM712 | 2 Cortex-A75 + 6 Cortex-A55 | 616 | LPDDR4X |
| 720G | SM7125 | 2 Cortex-A76 + 6 Cortex-A55 | 618 | LPDDR4X |
| 730 / 730G / 732G | SM7150-AA / -AB / -AC | 2 Cortex-A76 + 6 Cortex-A55 | 618 | LPDDR4X |
| 750G | SM7225 | 2 Cortex-A77 + 6 Cortex-A55 | 619 | LPDDR4X |
| 765 / 765G / 768G | SM7250-AA / -AB / -AC | 2 Cortex-A76 + 6 Cortex-A55 | 620 | LPDDR4X |
| 778G / 778G+ / 782G | SM7325 family | 4 Cortex-A78 + 4 Cortex-A55 | 642L | LPDDR5 |
| 780G | SM7350-AB | 4 Cortex-A78 + 4 Cortex-A55 | 642 | LPDDR4X |
| 7 Gen 1 and Accelerated Edition | SM7450 family | 4 Cortex-A710 + 4 Cortex-A510 | 644 | LPDDR5 |
| 7s Gen 2 | SM7435-AB | 4 Cortex-A78 + 4 Cortex-A55 | 710 | LPDDR4X / LPDDR5 |
| 7+ Gen 2 | SM7475-AB | 1 Cortex-X2 + 3 Cortex-A710 + 4 Cortex-A510 | 725 | LPDDR5 |
| 7 Gen 3 | SM7550-AB | 4 Cortex-A715 + 4 Cortex-A510 | 720 | LPDDR5 |
| 7s Gen 3 | SM7635 | 4 Cortex-A720 + 4 Cortex-A520 | 810 | LPDDR4X / LPDDR5 |
| 7+ Gen 3 | SM7675-AB | 1 Cortex-X4 + 4 Cortex-A720 + 3 Cortex-A520 | 732 | LPDDR5X |
| 7 Gen 4 | SM7750-AB | 5 Cortex-A720 + 3 Cortex-A520 | 722 | LPDDR4X / LPDDR5 / LPDDR5X |
| 7s Gen 4 | SM7635-AC | 4 Cortex-A720 + 4 Cortex-A520 | 810 | LPDDR4X / LPDDR5 |

Some Android builds expose just a shared part family. In that case `ml2 hardware` lists the possible platform names together. The SoC string and the KGSL identity are independent readings.

Sources for platform families and part numbers are the [Qualcomm 7-series catalog](https://www.qualcomm.com/smartphones/products/7-series), [7s Gen 2 brief](https://docs.qualcomm.com/doc/87-64361-1/87-64361-1_REV_B_Snapdragon_7s_Gen_2_Mobile_Platform_Product_Brief.pdf#page=2), [7+ Gen 3 brief](https://docs.qualcomm.com/doc/87-73943-1/87-73943-1_REV_D_S_Snapdragon_7__Gen_3_Mobile_Platform_Product_Brief.pdf#page=2), [7 Gen 4 brief](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Snapdragon-7-Gen-4-Mobile-Platform-Product-Brief.pdf#page=3), and [7s Gen 4 brief](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Snapdragon-7s-Gen-4-product-brief.pdf#page=3). Qualcomm's briefs often say only Kryo or Adreno. The [SoC reference table](https://en.wikipedia.org/wiki/List_of_Qualcomm_Snapdragon_systems_on_chips#Snapdragon_7_series) supplies core and GPU model names and legacy part mappings.

## Snapdragon 8 platforms

| Platform | Part family | CPU clusters | Adreno | DRAM |
| --- | --- | --- | --- | --- |
| 8 Gen 1 | SM8450 | 1 Cortex-X2 + 3 Cortex-A710 + 4 Cortex-A510 | 730 | LPDDR5 |
| 8+ Gen 1 and 4G variant | SM8475 / SM8425 | 1 Cortex-X2 + 3 Cortex-A710 + 4 Cortex-A510 | 730 | LPDDR5 |
| 8 Gen 2 | SM8550 | 1 Cortex-X3 + 2 Cortex-A715 + 2 Cortex-A710 + 3 Cortex-A510 | 740 | LPDDR5X |
| 8s Gen 3 | SM8635 | 1 Cortex-X4 + 4 Cortex-A720 + 3 Cortex-A520 | 735 | LPDDR5X |
| 8 Gen 3 | SM8650 | 1 Cortex-X4 + 5 Cortex-A720 + 2 Cortex-A520 on the eight-core part | 750 | LPDDR5X |
| 8s Gen 4 | SM8735 | 1 Cortex-X4 + 7 Cortex-A720 | 825 | LPDDR5X |
| 8 Elite | SM8750 | 2 Oryon prime + 6 performance on the eight-core part | 830 | LPDDR5X |
| 8 Gen 5 | SM8845 | 2 Oryon prime + 6 performance | 829 | LPDDR5X |
| 8 Elite Gen 5 | SM8850 | 2 Oryon prime + 6 performance on the eight-core part | 840 | LPDDR5X |
| 8 Elite Gen 6 | SM8950 | 2 Oryon prime + 6 performance | 845 | LPDDR5X / LPDDR6 |
| 8 Elite Extreme Gen 6 | SM8975 | 2 Oryon prime + 6 performance | 850 | LPDDR5X / LPDDR6 |

Qualcomm publishes branded platforms and specifications in its [8-series catalog](https://www.qualcomm.com/smartphones/products/8-series), [8 Elite brief](https://docs.qualcomm.com/doc/87-83196-1/87-83196-1_REV_B_Snapdragon_8_Elite_Mobile_Platform_Product_Brief.pdf#page=3), [8s Gen 4 brief](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Product-Brief-Snapdragon-8s-Gen-4.pdf#page=3), and [Gen 6 announcement](https://www.qualcomm.com/news/releases/2026/09/snapdragon-leads-the-agentic-ai-age-with-two-of-the-world-s-fast). Numeric GPU names, suffix variants, and core breakdowns also use the [SoC reference table](https://en.wikipedia.org/wiki/List_of_Qualcomm_Snapdragon_systems_on_chips#Snapdragon_8_(since_2021)).

## Execution support

| Component | How ML2 uses it |
| --- | --- |
| CPU | The portable ARM64 path dispatches kernels by runtime ISA support. Automatic thread selection reads CPU clocks and the process mask. On recognized numbered-generation Snapdragon 7 and 8 parts, `ML2_PIN_WORKERS=1` can request distinct fast worker placement when the CPU policy requests fast cores. The worker pool uses scheduler placement if the eligible cores or clock readings are insufficient. |
| GPU | Q8_0, Q4_K and Q6_K single-token decode can share eligible matrices with an Adreno GPU from the [list of chips](ADRENO_RUNTIME.md#which-chips) when KGSL reports interface 3.14. The model path checks its GPU results against the CPU and falls back on failure. A short trial during the first reply keeps the GPU only where it makes replies faster. On the tested Adreno 810 it does not, so the CPU does the work there. All other GPU identities use the CPU. The diagnostic's `q8_rows_identity_matches` field is true only for the tested chip `0x43030b00`. Actual inference also needs write access, GPU memory import, and successful dispatch. |
| Memory | The loader budgets resident weights, streaming, and working memory using the current kernel availability estimate. GPU row compute imports existing repacked weights through KGSL. Linux and Android page release uses the actual OS page size. The SmolLM2 GPU experiment uses the same availability parser and retains its 1.5 GiB threshold. |

The existing [Adreno device results](ADRENO_RUNTIME.md) cover Adreno 732 on the Xiaomi Pad 7 and Adreno 810 on the Nothing Phone (3a) Pro. Results for one GPU or device firmware do not qualify another device. The inventory and opt-in CPU entries for the other parts have host-side coverage and still need device measurements.
