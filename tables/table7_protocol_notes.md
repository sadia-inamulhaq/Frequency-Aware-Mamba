**Legend for Table 7: why each published/measured pair is not a like-for-like comparison.**

| Key | Protocol difference |
| --- | --- |
| P1 | Published: the authors' own implementation, per-dataset hyperparameters, full-length epochs. Ours: one shared configuration under the reduced budget of Section 3.8. |
| P2 | Published: a 3-layer channel-independent PatchTST with per-dataset patch length, trained to convergence. Ours: a reimplementation with shared hyperparameters and the budget. |
| P3 | Published: moving-average kernel tuned per dataset, trained to convergence. Ours: shared kernel and budget. The closest to comparable, because DLinear converges in few steps. |
| P4 | Published: the authors' encoder-decoder with label tokens, full-length training. Ours: a reimplementation under the shared budget. |
