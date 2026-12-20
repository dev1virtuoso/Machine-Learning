# Sweep: weyl_phase

Commutative ceiling (best accuracy of any multiset-only predictor):

| length | ceiling |
| ---: | ---: |
| 2 | 62.5% |
| 3 | 48.4% |
| 4 | 41.4% |
| 5 | 38.2% |

| variant | train/class | params | IID acc | OOD acc |
| --- | ---: | ---: | ---: | ---: |
| bag | 64 | 5,254 | 38.0 ± 0.0 | 32.1 ± 0.0 |
| nc_weyl | 64 | 1,741 | 43.8 ± 0.0 | 34.8 ± 0.0 |
| nc_weyl_fixed | 64 | 1,669 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| sum_weyl | 64 | 1,741 | 42.9 ± 0.0 | 32.0 ± 0.0 |
| transformer | 64 | 80,390 | 51.2 ± 0.0 | 34.2 ± 0.0 |
