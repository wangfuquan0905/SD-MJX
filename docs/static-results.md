# Static scene optimization

[Home](../README.md) · [Experiments](experiments.md) · [Scene data](data/static.csv) · [Training stages](data/stages.csv)

See the [experiment guide](experiments.md) for the simulation code and hardware used in these runs.

![Figure 3. Four SPARCS scenes at maximum displacement. Rows show input RGB images, initial reconstructions and optimized shapes.](figures/static.png)

## Stability after release

For each scene, we released the initial and optimized reconstructions from
rest in native MuJoCo 3.9.0. We used a 1 ms step for 60 seconds with no
settling period. Peak energy is the largest total kinetic energy in the
first second. Drift is the largest displacement of any body origin from its
release position over the full minute. Both intervals include the endpoints.
Lower values are better.

| Scene | Convex parts | Vertices | Initial peak (J) | SD-MJX peak (J) | Initial drift (mm) | SD-MJX drift (mm) | Training (min) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 001 | 16 | 795 | 3.58 × 10⁻¹ | 5.06 × 10⁻⁴ | 70.74 | 2.29 | 18.08 |
| 002 | 10 | 487 | 4.16 × 10⁻¹ | 1.02 × 10⁻² | 48.30 | 3.73 | 10.27 |
| 003 | 12 | 597 | 6.24 × 10⁻² | 9.02 × 10⁻⁴ | 111.72 | 33.95 | 11.80 |
| 004 | 22 | 1,099 | 4.29 × 10⁻¹ | 2.07 × 10⁻² | 208.80 | 2.87 | 25.32 |

## Comparison with SPARCS

Scenes 001–004 correspond to scenarios 2–5 in
[SPARCS, Tables I and III](https://arxiv.org/html/2602.20150v3).
This comparison uses millimeters and millijoules so the smaller values
are easier to read. All means and percentage changes use unrounded inputs.

| Scene | SPARCS scenario | SPARCS drift (mm) | SD-MJX drift (mm) | SPARCS peak (mJ) | SD-MJX peak (mJ) |
| --- | --- | ---: | ---: | ---: | ---: |
| 001 | 2 | 8.300 | **2.285** | 2.240 | **0.506** |
| 002 | 3 | 31.000 | **3.729** | 11.200 | **10.228** |
| 003 | 4 | **7.300** | 33.951 | 3.320 | **0.902** |
| 004 | 5 | 22.800 | **2.874** | **4.360** | 20.747 |
| Mean | | 17.350 | **10.710** | **5.280** | 8.096 |

SD-MJX had less drift in three scenes and lower peak energy in three.
Only scenes 001 and 002 improved on both measures. Mean drift decreased
by 38.27% and mean peak energy increased by 53.33%. In scene 003, the
fourth body reached its maximum drift at 52.534 s. Scene 004 reached its
peak energy just 13 ms after release.

## Training times

| Scene | SPARCS wall time (min) | SD-MJX training (min) |
| --- | ---: | ---: |
| 001 | 259.70 | 18.08 |
| 002 | 224.20 | 10.27 |
| 003 | 202.15 | 11.80 |
| 004 | 539.92 | 25.32 |
| **Total** | **1,225.97** | **65.47** |

SD-MJX training time sums the three optimization stages on an RTX 5090
and excludes the native release evaluation. SPARCS reports wall time
with physics optimization on the CPU. The reported totals differ by a
factor of **18.73**. Different hardware and timing boundaries prevent a
same-hardware speedup comparison.

## Optimization protocol

Training used 5 ms steps and an elliptic friction cone. The proposal
budgets were 10 for Similarity, 50 for Fit and 50 for Support. Support
used a fixed step of 0.01L per body, where L is half the diagonal of
the axis-aligned bounding box of its observed points in the original
body axes. Geometry updates kept both the direction probe and the final
feasibility projection.

Each stage retained the checkpoint with the lowest training loss,
including the stage input. We evaluated the selected Support geometry
after training. Release metrics played no role in checkpoint selection.
The research driver rebuilt hull topology and applied contacts from
distance (CFD) in the forward and backward passes. The package mesh API
assumes fixed connectivity and its optional CFD affects the backward pass.
Reproducing the optimization requires the research driver, target data
and scene assets.
