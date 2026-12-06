# FABLE run report

Runs: 10 · dominated hyper-volume (stability × plasticity): **0.4406**

| method | ACC | F | ACC·(1-F) | learn ACC | peak MiB | rank | time s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| quickstart__budget1 | 0.450 | 0.021 | 0.441 | 0.450 | 5.410 | 16 | 50.420 |
| quickstart__budget10 | 0.000 | 0.396 | 0.000 | 0.317 | 5.410 | 16 | 182.480 |
| quickstart__ewc | 0.200 | 0.604 | 0.079 | 0.683 | 5.380 | 16 | 112.960 |
| quickstart__fable | 0.283 | 0.146 | 0.242 | 0.400 | 5.410 | 16 | 250.820 |
| quickstart__fable_no_anchor | 0.167 | 0.208 | 0.132 | 0.333 | 5.390 | 16 | 313.380 |
| quickstart__fable_no_gate | 0.050 | 0.583 | 0.021 | 0.517 | 5.380 | 16 | 138.650 |
| quickstart__fable_no_rank | 0.017 | 0.333 | 0.011 | 0.283 | 5.410 | 16 | 170.510 |
| quickstart__fixed_lora_16 | 0.050 | 0.583 | 0.021 | 0.517 | 5.380 | 16 | 109.700 |
| quickstart__fixed_lora_4 | 0.000 | 0.562 | 0.000 | 0.450 | 5.380 | 4 | 110.640 |
| quickstart__fixed_lora_8 | 0.033 | 0.708 | 0.010 | 0.600 | 5.380 | 8 | 96.330 |

## Figures

![methods](docs/figures/fig_methods.png)

![pareto](docs/figures/fig_pareto.png)

![matrix](docs/figures/fig_accuracy_matrix.png)

![curves](docs/figures/fig_task_curves.png)

![trace](docs/figures/fig_risk_trace.png)

![theory](docs/figures/fig_theory.png)
