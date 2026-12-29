# Published benchmark values

Quoted from CP-BG-Bench (arXiv 2609.12761), post-Harmony, one run per configuration. These are not our
measurements. `tests/test_report_retention.py` reads the R@10 table.

### DINO ViT-B/16

| Dataset | Metric | C | CD | S | SD |
| --- | --- | --- | --- | --- | --- |
| RxRx1 | R@1 | 0.552 | 0.519 | 0.137 | 0.154 |
| RxRx1 | R@10 | 0.742 | 0.716 | 0.322 | 0.368 |
| RxRx1 | replicate mAP | 0.756 | 0.773 | 0.251 | 0.209 |
| RxRx1 | CP pred. median r | 0.487 | 0.484 | 0.409 | 0.521 |
| RxRx3-core | R@1 | 0.075 | 0.071 | 0.025 | 0.023 |
| RxRx3-core | R@10 | 0.296 | 0.302 | 0.123 | 0.131 |
| RxRx3-core | replicate mAP | 0.626 | 0.611 | 0.469 | 0.484 |
| RxRx3-core | CP pred. median r | 0.217 | 0.215 | 0.283 | 0.302 |
| JUMP-CP | R@1 | 0.054 | 0.051 | 0.029 | 0.034 |
| JUMP-CP | R@10 | 0.156 | 0.158 | 0.108 | 0.130 |
| JUMP-CP | replicate mAP | 0.276 | 0.263 | 0.225 | 0.243 |
| JUMP-CP | CP pred. median r | 0.278 | 0.263 | 0.332 | 0.322 |

### All encoders

**Cross-batch R@10**

| Dataset | Encoder | C | CD | S | SD |
| --- | --- | --- | --- | --- | --- |
| RxRx1 | SubCell | 0.676 | 0.653 | 0.409 | 0.369 |
| RxRx1 | DINO | 0.742 | 0.716 | 0.322 | 0.368 |
| RxRx1 | OpenPhenom | 0.568 | 0.564 | 0.258 | 0.162 |
| RxRx3-core | SubCell | 0.313 | 0.300 | 0.100 | 0.117 |
| RxRx3-core | DINO | 0.296 | 0.302 | 0.123 | 0.131 |
| RxRx3-core | OpenPhenom | 0.121 | 0.093 | 0.035 | 0.033 |
| JUMP-CP | SubCell | 0.170 | 0.163 | 0.140 | 0.150 |
| JUMP-CP | DINO | 0.156 | 0.158 | 0.108 | 0.130 |
| JUMP-CP | OpenPhenom | 0.094 | 0.101 | 0.050 | 0.059 |

**Replicate mAP** (CPM: cp_measure features, defined on the segmented cell only)

| Dataset | Encoder | C | CD | S | SD |
| --- | --- | --- | --- | --- | --- |
| RxRx1 | SubCell | 0.787 | 0.843 | 0.330 | 0.290 |
| RxRx1 | DINO | 0.756 | 0.773 | 0.251 | 0.209 |
| RxRx1 | OpenPhenom | 0.239 | 0.233 | 0.122 | 0.077 |
| RxRx1 | CPM | — | — | 0.108 | — |
| RxRx3-core | SubCell | 0.760 | 0.725 | 0.716 | 0.753 |
| RxRx3-core | DINO | 0.626 | 0.611 | 0.469 | 0.484 |
| RxRx3-core | OpenPhenom | 0.312 | 0.296 | 0.136 | 0.127 |
| RxRx3-core | CPM | — | — | 0.011 | — |
| JUMP-CP | SubCell | 0.285 | 0.270 | 0.252 | 0.256 |
| JUMP-CP | DINO | 0.276 | 0.263 | 0.225 | 0.243 |
| JUMP-CP | OpenPhenom | 0.209 | 0.222 | 0.214 | 0.257 |
| JUMP-CP | CPM | — | — | 0.205 | — |

**CP feature prediction (median Pearson r)**

| Dataset | Encoder | C | CD | S | SD |
| --- | --- | --- | --- | --- | --- |
| RxRx1 | SubCell | 0.464 | 0.455 | 0.485 | 0.511 |
| RxRx1 | DINO | 0.487 | 0.484 | 0.409 | 0.521 |
| RxRx1 | OpenPhenom | 0.526 | 0.546 | 0.474 | 0.500 |
| RxRx3-core | SubCell | 0.183 | 0.189 | 0.233 | 0.247 |
| RxRx3-core | DINO | 0.217 | 0.215 | 0.283 | 0.302 |
| RxRx3-core | OpenPhenom | 0.311 | 0.335 | 0.432 | 0.425 |
| JUMP-CP | SubCell | 0.290 | 0.307 | 0.332 | 0.324 |
| JUMP-CP | DINO | 0.278 | 0.263 | 0.332 | 0.322 |
| JUMP-CP | OpenPhenom | 0.293 | 0.283 | 0.335 | 0.319 |
