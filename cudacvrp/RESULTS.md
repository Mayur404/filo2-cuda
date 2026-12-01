# Results

Benchmark of the single-file solver `cudacvrp.cu`, `--time-limit 60`, seed 0, one run per instance. Machine: AMD Ryzen 7
7735HS (8 cores, 16 threads), NVIDIA GeForce RTX 4070 Laptop GPU (8 GB), Windows 11, MSVC 2022 + CUDA 13. All 40
solutions are valid (checked with `tools/validate_solution.py`); wall-clock times 57.9–58.9 s per run, including reading the instance.

Reference values are the means over 10 seeds published by FILO2's authors (their machine): *short* = FILO2's default
budget (100k CoreOpt iterations), *long* = 1M iterations. Negative percentages mean that our solution is cheaper.
*BKS gap* = gap to the best known solution (available for the I set only).

Reproduce: `bash bench/proper.sh` (seeds 0–2, hybrid and CPU only; about 4 hours), then `python tools/compare.py ...`
and `python tools/ablation.py`.

## Summary

| Set | Instances | Better than FILO2 short (mean) | Better than FILO2 long (mean) |
|---|---:|---:|---:|
| I (Italy, 20k–1M customers) | 20 | **20** | **10** |
| B (Belgium, 3k–30k) | 10 | **9** | 2 |
| X (10 largest, 819–1,000) | 10 | **9** | **6** |
| Total | 40 | **38** | **18** |

FILO2 needs 66–600 s per run for the short budget and 690–8,000 s for the long one; ours takes 60 s.

**Contribution of the GPU** (same binary, `--gpu-share 0` = CPU only): the hybrid is cheaper on 30 of the 33 instances
with both runs (I 20/20, B 7/10, X 3/3; sign test p = 1.4e-6). On Lazio (1M customers) the GPU lowers the cost from
3,152.2M to 3,148.3M (−0.12%).

Limitations: one seed per instance (several seeds are needed for per-instance statistical claims); FILO2's numbers come
from a different machine; no solution beats the best known one (I set: gaps 0.08–0.69%).

## I set

| Instance | Ours | Time(s) | FILO2 short | t(s) | vs short % | FILO2 long | t(s) | vs long % | BKS gap % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lazio.vrp | 3,148,283,727 | 58.9 | 3,157,820,282 | 532 | -0.302 | 3,149,753,751 | 3938 | -0.047 | 0.092 |
| Marche.vrp | 422,461,763 | 58.5 | 423,403,790 | 408 | -0.222 | 421,587,454 | 3634 | +0.207 | 0.470 |
| Molise.vrp | 111,418,184 | 58.3 | 111,643,613 | 146 | -0.202 | 111,359,951 | 1901 | +0.052 | 0.210 |
| Puglia.vrp | 1,474,151,670 | 58.7 | 1,486,618,679 | 436 | -0.839 | 1,475,697,589 | 2957 | -0.105 | 0.639 |
| Umbria.vrp | 546,088,104 | 58.4 | 547,068,975 | 248 | -0.179 | 546,182,152 | 2124 | -0.017 | 0.106 |
| Veneto.vrp | 1,053,907,266 | 58.7 | 1,057,909,823 | 600 | -0.378 | 1,053,574,481 | 5131 | +0.032 | 0.325 |
| Abruzzo.vrp | 312,817,775 | 58.5 | 313,994,365 | 278 | -0.375 | 312,584,912 | 2613 | +0.074 | 0.355 |
| Liguria.vrp | 1,428,715,065 | 57.9 | 1,429,243,977 | 332 | -0.037 | 1,427,355,675 | 2964 | +0.095 | 0.163 |
| Sicilia.vrp | 1,780,241,109 | 58.8 | 1,798,253,486 | 469 | -1.002 | 1,785,366,437 | 3298 | -0.287 | 0.337 |
| Toscana.vrp | 1,086,829,911 | 58.9 | 1,092,806,631 | 488 | -0.547 | 1,088,042,729 | 5793 | -0.111 | 0.222 |
| Calabria.vrp | 1,968,253,964 | 58.5 | 1,972,412,830 | 292 | -0.211 | 1,967,293,939 | 2299 | +0.049 | 0.183 |
| Campania.vrp | 393,663,392 | 58.5 | 395,828,429 | 420 | -0.547 | 393,318,063 | 4417 | +0.088 | 0.460 |
| Piemonte.vrp | 2,629,696,706 | 58.6 | 2,635,899,036 | 404 | -0.235 | 2,631,386,495 | 2721 | -0.064 | 0.086 |
| Sardegna.vrp | 833,376,280 | 58.5 | 841,230,622 | 316 | -0.934 | 834,362,989 | 2690 | -0.118 | 0.657 |
| Lombardia.vrp | 1,341,660,364 | 58.9 | 1,349,887,604 | 562 | -0.609 | 1,344,470,798 | 7990 | -0.209 | 0.131 |
| Basilicata.vrp | 176,549,916 | 58.3 | 176,931,738 | 185 | -0.216 | 176,163,556 | 2722 | +0.219 | 0.527 |
| Valle-D-Aosta.vrp | 21,697,654 | 58.2 | 21,741,218 | 192 | -0.200 | 21,707,317 | 2620 | -0.045 | 0.084 |
| Emilia-Romagna.vrp | 5,410,076,491 | 58.8 | 5,418,251,005 | 501 | -0.151 | 5,410,452,732 | 3263 | -0.007 | 0.086 |
| Trentino-Alto-Adige.vrp | 102,761,993 | 58.2 | 102,997,870 | 194 | -0.229 | 102,466,872 | 2292 | +0.288 | 0.685 |
| Friuli-Venezia-Giulia.vrp | 417,753,149 | 58.5 | 418,296,247 | 393 | -0.130 | 416,839,284 | 4116 | +0.219 | 0.468 |

## B set

| Instance | Ours | Time(s) | FILO2 short | t(s) | vs short % | FILO2 long | t(s) | vs long % | BKS gap % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ghent1.txt | 470,799 | 58.2 | 472,626 | 114 | -0.386 | 470,805 | 1180 | -0.001 | - |
| Ghent2.txt | 260,298 | 58.2 | 261,544 | 127 | -0.476 | 258,808 | 1505 | +0.576 | - |
| Leuven1.txt | 193,439 | 58.3 | 193,656 | 98 | -0.112 | 193,240 | 992 | +0.103 | - |
| Leuven2.txt | 112,388 | 58.3 | 112,342 | 130 | +0.041 | 111,745 | 1479 | +0.575 | - |
| Antwerp1.txt | 478,376 | 58.2 | 479,775 | 105 | -0.292 | 478,473 | 1073 | -0.020 | - |
| Antwerp2.txt | 294,129 | 58.2 | 294,491 | 114 | -0.123 | 292,504 | 1226 | +0.555 | - |
| Brussels1.txt | 504,118 | 58.2 | 506,825 | 113 | -0.534 | 503,657 | 1206 | +0.092 | - |
| Brussels2.txt | 349,374 | 58.2 | 352,084 | 122 | -0.770 | 347,378 | 1430 | +0.575 | - |
| Flanders1.txt | 7,264,526 | 58.2 | 7,292,741 | 136 | -0.387 | 7,262,746 | 1575 | +0.025 | - |
| Flanders2.txt | 4,432,503 | 58.2 | 4,466,280 | 153 | -0.756 | 4,400,277 | 2040 | +0.732 | - |

## X set (10 largest)

| Instance | Ours | Time(s) | FILO2 short | t(s) | vs short % | FILO2 long | t(s) | vs long % | BKS gap % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| X-n856-k95.vrp | 89,023 | 58.2 | 89,112 | 100 | -0.100 | 89,026 | 1001 | -0.003 | - |
| X-n876-k59.vrp | 99,532 | 58.2 | 99,764 | 78 | -0.233 | 99,523 | 781 | +0.009 | - |
| X-n895-k37.vrp | 54,193 | 58.2 | 54,190 | 83 | +0.005 | 54,036 | 852 | +0.290 | - |
| X-n957-k87.vrp | 85,529 | 58.2 | 85,560 | 100 | -0.036 | 85,544 | 1021 | -0.017 | - |
| X-n979-k58.vrp | 119,363 | 58.2 | 120,173 | 104 | -0.674 | 119,174 | 1064 | +0.158 | - |
| X-n1001-k43.vrp | 72,652 | 58.2 | 72,832 | 78 | -0.247 | 72,548 | 777 | +0.143 | - |
| X-n819-k171.vrp | 158,347 | 58.2 | 159,324 | 66 | -0.613 | 159,001 | 690 | -0.411 | - |
| X-n837-k142.vrp | 193,927 | 58.2 | 194,675 | 81 | -0.384 | 194,308 | 861 | -0.196 | - |
| X-n916-k207.vrp | 329,330 | 58.2 | 331,360 | 85 | -0.613 | 330,450 | 853 | -0.339 | - |
| X-n936-k151.vrp | 133,108 | 58.2 | 133,949 | 71 | -0.628 | 133,424 | 690 | -0.237 | - |

## Hybrid vs CPU only (ablation)

Mean over the common seeds (here seed 0) of the hybrid and of the CPU-only run, their difference, and the hybrid against
FILO2's means and the BKS.

### I set

| instance | seeds | hybrid mean | CPU-only mean | hyb vs CPU % | hyb vs FILO2 short % | hyb vs FILO2 long % | best gap to BKS % |
|---|---|---|---|---|---|---|---|
| Abruzzo.vrp | 1 | 312817775 | 313514454 | -0.222 | -0.375 | +0.074 | 0.355 |
| Basilicata.vrp | 1 | 176549916 | 176549948 | -0.000 | -0.216 | +0.219 | 0.527 |
| Calabria.vrp | 1 | 1968253964 | 1969255507 | -0.051 | -0.211 | +0.049 | 0.183 |
| Campania.vrp | 1 | 393663392 | 394988982 | -0.336 | -0.547 | +0.088 | 0.460 |
| Emilia-Romagna.vrp | 1 | 5410076491 | 5414253113 | -0.077 | -0.151 | -0.007 | 0.086 |
| Friuli-Venezia-Giulia.vrp | 1 | 417753149 | 418264893 | -0.122 | -0.130 | +0.219 | 0.468 |
| Lazio.vrp | 1 | 3148283727 | 3152187869 | -0.124 | -0.302 | -0.047 | 0.092 |
| Liguria.vrp | 1 | 1428715065 | 1429090940 | -0.026 | -0.037 | +0.095 | 0.163 |
| Lombardia.vrp | 1 | 1341660364 | 1345544667 | -0.289 | -0.609 | -0.209 | 0.131 |
| Marche.vrp | 1 | 422461763 | 422888304 | -0.101 | -0.222 | +0.207 | 0.470 |
| Molise.vrp | 1 | 111418184 | 111571474 | -0.137 | -0.202 | +0.052 | 0.210 |
| Piemonte.vrp | 1 | 2629696706 | 2633501414 | -0.144 | -0.235 | -0.064 | 0.086 |
| Puglia.vrp | 1 | 1474151670 | 1474571490 | -0.028 | -0.839 | -0.105 | 0.639 |
| Sardegna.vrp | 1 | 833376280 | 833527376 | -0.018 | -0.934 | -0.118 | 0.657 |
| Sicilia.vrp | 1 | 1780241109 | 1782700059 | -0.138 | -1.002 | -0.287 | 0.337 |
| Toscana.vrp | 1 | 1086829911 | 1089213915 | -0.219 | -0.547 | -0.111 | 0.222 |
| Trentino-Alto-Adige.vrp | 1 | 102761993 | 102867260 | -0.102 | -0.229 | +0.288 | 0.685 |
| Umbria.vrp | 1 | 546088104 | 546658426 | -0.104 | -0.179 | -0.017 | 0.106 |
| Valle-D-Aosta.vrp | 1 | 21697654 | 21712946 | -0.070 | -0.200 | -0.045 | 0.084 |
| Veneto.vrp | 1 | 1053907266 | 1056701475 | -0.264 | -0.378 | +0.032 | 0.325 |

### B set

| instance | seeds | hybrid mean | CPU-only mean | hyb vs CPU % | hyb vs FILO2 short % | hyb vs FILO2 long % | best gap to BKS % |
|---|---|---|---|---|---|---|---|
| Antwerp1.txt | 1 | 478376 | 479562 | -0.247 | -0.292 | -0.020 | - |
| Antwerp2.txt | 1 | 294129 | 293740 | +0.132 | -0.123 | +0.555 | - |
| Brussels1.txt | 1 | 504118 | 504513 | -0.078 | -0.534 | +0.092 | - |
| Brussels2.txt | 1 | 349374 | 348953 | +0.121 | -0.770 | +0.575 | - |
| Flanders1.txt | 1 | 7264526 | 7274818 | -0.141 | -0.387 | +0.025 | - |
| Flanders2.txt | 1 | 4432503 | 4433944 | -0.032 | -0.756 | +0.732 | - |
| Ghent1.txt | 1 | 470799 | 471440 | -0.136 | -0.386 | -0.001 | - |
| Ghent2.txt | 1 | 260298 | 260411 | -0.043 | -0.476 | +0.576 | - |
| Leuven1.txt | 1 | 193439 | 193834 | -0.204 | -0.112 | +0.103 | - |
| Leuven2.txt | 1 | 112388 | 112339 | +0.044 | +0.041 | +0.575 | - |

### X set

| instance | seeds | hybrid mean | CPU-only mean | hyb vs CPU % | hyb vs FILO2 short % | hyb vs FILO2 long % | best gap to BKS % |
|---|---|---|---|---|---|---|---|
| X-n819-k171.vrp | 1 | 158347 | 159106 | -0.477 | -0.613 | -0.411 | - |
| X-n837-k142.vrp | 1 | 193927 | 194567 | -0.329 | -0.384 | -0.196 | - |
| X-n856-k95.vrp | 1 | 89023 | 89059 | -0.040 | -0.100 | -0.003 | - |
