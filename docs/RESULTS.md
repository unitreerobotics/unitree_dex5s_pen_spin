# Dex5s Pen Spin Evaluation

The [pretrained policy](../checkpoints/ref_model.pt) was evaluated in simulation on all 10 reference motions used for training. See the [evaluation commands](../README.md#evaluate-success-rates) to run the benchmark.

## Protocol

Both conditions used seed 42 and 128 randomized trials per clip. The first
frame was held for one second. Only the first episode counted. Both conditions
included observation noise and randomized physics. The disturbed condition
also enabled forces on the pen and fingertips, joint freezes and pose perturbations.

A success requires completing the clip without dropping the pen or crossing the
position or tilt limits (5.5 cm and 65 degrees). Survival measures the fraction of
the clip completed, with zero credit for a failure during the hold. No trials
were excluded for numerical instability.

## Successful trials by motion

| Clip | No extra disturbances | Training disturbances |
| --- | ---: | ---: |
| clip_001 | 125/128 | 121/128 |
| clip_002 | 117/128 | 103/128 |
| clip_004 | 127/128 | 114/128 |
| clip_005 | 125/128 | 119/128 |
| clip_006 | 124/128 | 107/128 |
| clip_007 | 126/128 | 119/128 |
| clip_008 | 119/128 | 110/128 |
| clip_009 | 96/128 | 95/128 |
| clip_010 | 120/128 | 109/128 |
| clip_011 | 116/128 | 108/128 |
| **Total** | **1,195/1,280** | **1,105/1,280** |

## RealSense and MuJoCo alignment

![RealSense footage of the Dex5s spinning a pen alongside the MuJoCo view, clip 008](real.webp)
