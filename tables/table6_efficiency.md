**Table 6. Model size and wall-clock cost under the shared protocol.**

| Model | Parameters | Inference (ms/batch) | Training step (ms) | Peak memory (MB) |
| --- | --- | --- | --- | --- |
| DLinear | 18,638 | 0.700 | 2.500 | 19.500 |
| Autoformer | 466,332 | 10.900 | 30.300 | 260.900 |
| PatchTST | 548,718 | 2.700 | 10.900 | 112.300 |
| iTransformer | 289,774 | 1.100 | 6.000 | 29.700 |
| Mamba (real poles) | 42,101 | 11.200 | 33.200 | 211.600 |
| FAMamba (ours) | 55,170 | 39.000 | 143.900 | 170.400 |
