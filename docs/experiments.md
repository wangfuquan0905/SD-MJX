# SD-MJX experiments

[Home](../README.md) · [Static scenes](static-results.md) · [Data tables](data/) · [Download figures, data and videos](https://github.com/wangfuquan0905/SD-MJX/releases/latest/download/SD-MJX-results.zip)

The [simulation code used in the paper](https://github.com/wangfuquan0905/SD-MJX/tree/release/src/sdmjx)
matches the simulation modules in the SD-MJX package byte for byte.
The experiments used JAX 0.10.2, MuJoCo and MJX 3.9.0, an NVIDIA GeForce
RTX 5090 and a 5 ms simulation step. The static release evaluation used
native MuJoCo at 1 ms. The supplementary native interface test also ran on CPU.

The CSV files contain measurements from the saved runs. The figures use
the same artwork as the paper and project page. Repeating the shape
optimizations requires the research driver, scene assets and observations.
The [examples](../examples/) exercise the package API.

## Static scenes

Across the four scenes, optimization reduced the range of maximum
displacements from **48.30–208.80 mm** to **2.29–33.95 mm**. Training took
65.47 minutes in total. See [Table I and Figure 3](static-results.md)
for the individual comparisons, evaluation windows and limitations.

[Scene metrics](data/static.csv) · [Proposal counts, selected checkpoints and timing by stage](data/stages.csv)

## Cup motion

![Figure 4. A real push, the reference cup and the simulated cup before and after fitting.](figures/cup.png)

The camera could not see the handle in the initial reconstruction. We
optimized 287 vertices in six convex parts while holding the recorded
pusher motion fixed. The initial height and orientation came from 500
settling steps. The fit covered 60 steps from 0.873 to 1.173 s.

At four RGB observation times we interpolated the simulated positions
and measured planar RMS error. The error fell from **4.234 mm to
0.524 mm**, a reduction of **87.6%**. Eight of ten proposals were
accepted. The final proposal had the lowest error. These measurements
describe the fitted interval only. The position loss cannot uniquely
determine the hidden handle geometry.

[Errors for the initial shape and ten proposals](data/cup.csv).
Attempt zero is the initial shape, so its acceptance field is empty.

## Forward dynamics

Each of 20 scenes ran for 1,000 steps in both native MJX and SD-MJX
with CFD disabled. Both used double precision, Euler integration,
elliptic friction, Newton and no warm start. For each moving body, we
divided the distance between corresponding positions by the diagonal
of its initial body-local mesh bounding box. We took the RMS over bodies
and steps 1–1,000, then expressed it as a percentage.

The median was **0.802%**. Ten scenes were below 1% and fourteen were
below 5%. The largest differences occurred in the rolling sphere
(82.735%), offset stack (57.696%) and 30° ramp (39.397%). This comparison
measures agreement between the two simulators. Physical accuracy would
require an independent reference.

[Relative position differences for all 20 scenes](data/forward.csv)

## Forward step timing

![Figure 5. Step times versus object count and triangular faces per object. The inset compares native MJX with SD-MJX when CFD is disabled.](figures/runtime.png)

The first sweep varied object count from 2 to 20 with 20 triangular faces
per object. The second used eight objects with 100 to 2,000 faces each.
Each point summarizes 200 individually synchronized calls on the same
input state. We excluded compilation, model preparation, input transfers
and ten warm-up calls.

| Configuration | Native MJX (ms) | SD-MJX, CFD off (ms) | SD-MJX, CFD on (ms) |
| --- | ---: | ---: | ---: |
| 20 objects, 20 faces each | 8.57 | 13.11 | 109.15 |
| 8 objects, 2,000 faces each | 13.81 | 24.52 | 72.72 |

With contacts from distance (CFD) disabled, the benchmark used the same
top-k broad phase as native MJX. With CFD enabled, the research driver
evaluated every eligible pair across rigid bodies. At 20 objects this
increased the pair count from 10 to 190. The timing difference includes
the cost of the additional pairs.

[All 90 medians, quartiles and pair counts](data/runtime.csv)

## Gradient timing

For eight objects with 100 faces each and CFD disabled, one forward pass
averaged **6.252 ms**. A forward pass with reverse-mode gradients averaged
**9.204 ms**, an increase of **47.20%**. The gradients covered position,
velocity and mesh vertex coordinates.

This test averaged three batches of 20 calls after five warm-ups. Each
batch synchronized at the end. Figure 5 synchronizes each call separately,
so its medians have a different timing boundary.

[Timing with CFD off and on](data/gradients.csv)

## Parameter identification

We minimized position mean squared error over 100-step simulated trajectories.
Both estimated parameters reached a relative error below 10⁻⁸.

| Experiment | Parameter | Initial | Target | Iterations | Optimization time |
| --- | --- | ---: | ---: | ---: | ---: |
| Sliding cube | Friction coefficient | 0.85 | 0.65 | 7 | 5.22 s |
| Two-cube collision | Mass | 1.1 kg | 1.4 kg | 6 | 5.29 s |

[Estimates, relative errors and timings](data/identification.csv)

## Supplementary native interface timing

This separate test advanced a sliding box for 1,000 steps with fixed
controls and no callback. Values are median wall times over five warmed
trials. The loop exposes the state to Python at every step. The two
batched calls write back only the final state.

| Backend | 1,000 single calls | One call with nstep=1000 | Same call with refresh=False |
| --- | ---: | ---: | ---: |
| CPU | 422.90 ms | 27.69 ms | 28.42 ms |
| RTX 5090 | 3,270.92 ms | 1,979.72 ms | 1,978.49 ms |

Batching changes how often data crosses the native interface. These
measurements include that transfer cost. With refresh disabled, native
contact buffers may be stale. See the [API contract](api.md#native-writeback)
and [individual timing trials](data/native.csv).
