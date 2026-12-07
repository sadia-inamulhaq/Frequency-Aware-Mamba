**Table 5. Ablations. Each variant differs from the complete model in exactly one respect.**

| Study | Variant | MSE | MAE | PBSE high | HFRR high | Delta % |
| --- | --- | --- | --- | --- | --- | --- |
| bands | 4 bands | 0.4329 | 0.4378 | 1.2813 | 0.2801 | 0.67 |
| bands | 3 bands | 0.4308 | 0.4379 | 1.3208 | 0.3239 | 0.17 |
| bands | 1 band | 0.4231 | 0.4302 | 1.2601 | 0.2614 | -1.62 |
| decomp | band widths fixed at initialisation | 0.4296 | 0.4371 | 1.3068 | 0.3095 | -0.10 |
| decomp | band centres fixed at the periodogram initialisation | 0.4289 | 0.4366 | 1.3023 | 0.3051 | -0.26 |
| decomp | fixed moving-average trend/seasonal split (Autoformer-style) | 0.4275 | 0.4342 | 1.2700 | 0.2756 | -0.58 |
| decomp | no decomposition; a single branch over the raw signal | 0.4253 | 0.4295 | 1.2886 | 0.3082 | -1.10 |
| decomp | top-k FFT component selection (FEDformer-style) | 0.4190 | 0.4327 | 1.3160 | 0.3225 | -2.58 |
| direction | bidirectional scan | 0.4231 | 0.4352 | 1.3173 | 0.3192 | -1.62 |
| lookback | lookback 48 | 0.4655 | 0.4535 | 1.3218 | 0.3254 | 8.25 |
| lookback | lookback 336 | 0.4208 | 0.4353 | 1.2062 | 0.2159 | -2.14 |
| lookback | lookback 192 | 0.4183 | 0.4250 | 1.2486 | 0.2557 | -2.74 |
| poles | complex poles with the textbook ZOH, so Omega = Delta * omega | 0.4538 | 0.4437 | 1.3208 | 0.3234 | 5.52 |
| poles | real diagonal A (Mamba's S6) in every band branch | 0.4375 | 0.4433 | 1.2741 | 0.2794 | 1.73 |
| poles | complex poles not tied to the band centres | 0.4315 | 0.4352 | 1.3064 | 0.3082 | 0.34 |
| poles | pole angles fixed at initialisation rather than learned | 0.4301 | 0.4370 | 1.3024 | 0.3055 | 0.00 |
| poles | complete model | 0.4301 | 0.4375 | 1.3081 | 0.3108 | 0.00 |
| spectral | L2 rather than L1 on the magnitude difference | 0.4950 | 0.4794 | 1.5811 | 0.5782 | 15.10 |
| spectral | spectral loss without per-band energy normalisation | 0.4548 | 0.4551 | 1.3813 | 0.3819 | 5.76 |
| spectral | spectral weight 0.5 | 0.4519 | 0.4565 | 1.6289 | 0.6304 | 5.08 |
| spectral | spectral weight 0.2 | 0.4230 | 0.4343 | 1.3703 | 0.3756 | -1.64 |
| spectral | spectral weight 0.05 | 0.4214 | 0.4334 | 1.2649 | 0.2674 | -2.02 |
| spectral | plain MSE, no spectral-consistency term | 0.4125 | 0.4292 | 1.2135 | 0.2162 | -4.09 |
| tokenisation | channel-independent tokenisation | 0.3987 | 0.4031 | 1.0626 | 0.2768 | -7.30 |
