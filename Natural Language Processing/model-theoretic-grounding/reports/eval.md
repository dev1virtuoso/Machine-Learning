# Evaluation report — Qwen2.5-0.5B-Instruct

Split: `test`  
Items: 143

## Provenance

- encoder: `qwen:Qwen2.5-0.5B-Instruct` (`Qwen/Qwen2.5-0.5B-Instruct`)
- pooled layers: [24], feature dimension 896
- probe parameters: 522,557
- lexicon checksum: `6666a4591a97d035`
- corpus: 957 claims over 60 worlds

## Probe metrics

| task | metric | value | baseline |
| --- | --- | --- | --- |
| type | accuracy | 0.4715 | majority 0.4455 |
| type | macro-F1 | 0.1918 | random 0.1667 |
| type | ECE | 0.0255 | - |
| denotation | top-1 | 0.5171 | chance 0.2182 |
| denotation | MRR | 0.6987 | - |
| verity | accuracy | 0.694 | random 0.3333 |
| verity | AUROC true/false | 0.5758 | - |
| verity | ECE | 0.0764 | - |

Total probe parameters: **522,557**

## Grounding decisions

| configuration | status acc. | coverage | precision on decided | detection AUROC |
| --- | --- | --- | --- | --- |
| symbolic + probes | 1.0 | 0.6224 | 1.0 | 1.0 |
| symbolic only | 1.0 | 0.6224 | 1.0 | 1.0 |
| probe only | 0.3427 | 1.0 | 0.3427 | 0.8091 |
| no type-based selection | 1.0 | 0.6224 | 1.0 | 1.0 |
| strict (abstain on disagreement) | 0.7203 | 0.3427 | 1.0 | 1.0 |

### Confusion matrix (gold rows, predicted columns)

| gold \ predicted | supported | contradicted | unverifiable |
| --- | --- | --- | --- |
| supported | 45 | 0 | 0 |
| contradicted | 0 | 44 | 0 |
| unverifiable | 0 | 0 | 54 |
