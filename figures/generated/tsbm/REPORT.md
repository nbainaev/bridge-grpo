# Navigation on archived DSBM and 4→2 TSBM replication

The original frozen bridge checkpoints and local TSBM corrector came from bridges.zip.
Six controller seeds were paired, with the original three included.
All methods share the 4,546-parameter SiLU controller within their task.
The navigation runs apply the archived terminal-only reward consistently to Zigzag, U-trap, and Deep Wall. They use the frozen navigation DSBM without a marginal corrector. The tilt runs use the archive’s finite-basis TSBM corrector with the frozen 4→2 DSBM.
AM2 and navigation AM use differentiable surrogate rewards. RAM uses the archive’s rollout-based one-step estimator. The TSBM corrector also uses the archived adaptation.
Navigation AUC is integrated over rollout transitions. Tilt AUC integrates Sliced W1 over equal stages. Reported CIs bootstrap paired differences across controller seeds. Training times exclude evaluation, include correction during training and reflect concurrent execution.

| Task | Method | Final SPL or SW1 | AUC | Final minus GRPO (95% CI) | AUC minus GRPO (95% CI) | Train CPU s (median) | Train wall s (median) | CPU % (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| zigzag | grpo | 0.3594 | 0.2083 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 16.92 | 86.87 | 19.6 |
| zigzag | ram | 0.3548 | 0.1965 | -0.0046 [-0.0103, +0.0012] | -0.0119 [-0.0172, -0.0061] | 19.49 | 24.84 | 77.9 |
| zigzag | am | 0.3749 | 0.1962 | +0.0155 [+0.0047, +0.0241] | -0.0121 [-0.0250, -0.0027] | 22.07 | 27.66 | 79.8 |
| zigzag | explore | 0.2811 | 0.1360 | -0.0783 [-0.0942, -0.0569] | -0.0723 [-0.0852, -0.0609] | 15.34 | 21.34 | 71.4 |
| u_trap | grpo | 0.3703 | 0.2251 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 17.04 | 82.79 | 20.5 |
| u_trap | ram | 0.3744 | 0.2278 | +0.0041 [+0.0001, +0.0073] | +0.0026 [-0.0028, +0.0095] | 19.32 | 25.17 | 76.3 |
| u_trap | am | 0.3849 | 0.2261 | +0.0146 [+0.0095, +0.0207] | +0.0010 [-0.0115, +0.0138] | 24.10 | 83.71 | 28.9 |
| u_trap | explore | 0.3245 | 0.1786 | -0.0458 [-0.0543, -0.0363] | -0.0465 [-0.0512, -0.0416] | 16.28 | 49.72 | 46.5 |
| deep_wall | grpo | 0.2780 | 0.1050 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 16.27 | 52.73 | 46.0 |
| deep_wall | ram | 0.2614 | 0.0951 | -0.0166 [-0.0622, +0.0435] | -0.0099 [-0.0258, +0.0119] | 19.57 | 25.85 | 74.7 |
| deep_wall | am | 0.3742 | 0.1335 | +0.0962 [+0.0370, +0.1779] | +0.0285 [-0.0108, +0.0798] | 23.70 | 29.72 | 79.7 |
| deep_wall | explore | 0.2971 | 0.1538 | +0.0191 [-0.0590, +0.1302] | +0.0488 [+0.0009, +0.0985] | 16.31 | 50.06 | 45.9 |
| four_to_two | grpo | 0.1116 | 0.4953 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 16.61 | 49.38 | 46.9 |
| four_to_two | ram | 0.1228 | 0.5059 | +0.0112 [-0.0010, +0.0269] | +0.0106 [-0.0309, +0.0668] | 20.85 | 84.09 | 25.0 |
| four_to_two | am2 | 0.5258 | 0.7407 | +0.4142 [+0.1993, +0.6232] | +0.2454 [+0.1953, +0.2955] | 22.72 | 28.63 | 79.0 |
| four_to_two | ea | 0.1129 | 0.2194 | +0.0013 [-0.0062, +0.0079] | -0.2759 [-0.3160, -0.2312] | 19.16 | 72.84 | 26.4 |
| four_to_two | boost | 0.1099 | 0.2464 | -0.0017 [-0.0072, +0.0028] | -0.2489 [-0.2900, -0.2075] | 18.44 | 23.49 | 77.7 |

The benchmark uses two archived base checkpoints, one for each task family. The six seeds vary fine-tuning, so uncertainty across DSBM pretraining seeds remains unmeasured.
