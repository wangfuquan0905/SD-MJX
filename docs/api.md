# Python API

[Home](../README.md) · [Installation](installation.md) · [MuJoCo and MJX workflows](migration.md)

Import the core API with `import sdmjx`. For contact gradients, enable
double precision with `jax.config.update("jax_enable_x64", True)` before
creating arrays. Importing the package leaves global JAX settings unchanged.

## Choose a state type

| Inputs to `sdmjx.step` | Effect | Return value |
| --- | --- | --- |
| `mujoco.MjModel`, `mujoco.MjData` | Advances the supplied data in place | `None` |
| `mjx.Model`, `mjx.Data` with the JAX backend | Leaves the inputs intact | A new `mjx.Data` |

Both forms use Euler or implicitfast. Mixing the
two families raises `TypeError`. Only the MJX form supports `jax.jit`,
`jax.vmap` and reverse-mode differentiation. The optional `cfd` argument
affects derivatives only.

## Native MuJoCo

`sdmjx.step(model, data, nstep=1, *, cfd=None, refresh=True)` updates
the original `MjData` and returns `None`. Pass the exact `MjModel` that created
the data. SD-MJX uses a local 64-bit JAX context for the solve and preserves
the caller's precision settings.

### Consecutive steps

Pass an integer `nstep` as a positional or keyword argument. The default is
one step. Nonpositive counts leave the data untouched, as in MuJoCo 3.9.
Without a control callback, one call reads the initial integration state,
runs all steps on the device and writes back once. Inputs such as controls,
applied forces and mocap targets stay fixed during the call. Use separate
calls when inputs change. The first single step and the first multi-step
call can each require compilation. Later multi-step calls can reuse the
compiled loop across different counts.

### Native writeback

| Available after the call | `refresh=True` (default) | `refresh=False` |
| --- | --- | --- |
| Integration state including time, qpos, qvel, act and warm start | Final | Final |
| Body, geom, site and camera transforms | Final pose | Final pose |
| SD-MJX acceleration, actuator force, generalized constraint force and sensor readings | Last step | Last step |
| Native contacts, constraint rows, mass matrix and velocity-dependent caches | Final pose | May be stale |

The default runs one native forward evaluation at the final pose. It does
not advance time. The native contact rows describe that evaluation, while
`qacc`, `qfrc_constraint`, `actuator_force` and `sensordata` come from the
last SD-MJX solve before integration. Keep an MJX result when you need the
individual contacts that produced the SD-MJX forces. Native and device
contact layouts can differ.

With `refresh=False`, only native kinematics are refreshed. Choose the
default before reading `data.contact`, `data.efc_force`, or calling
`mujoco.mj_contactForce`. A separate `mujoco.mj_forward` call also updates
native caches, but can invoke a registered controller and overwrite
the stored SD-MJX outputs.

### Control callbacks

Register a feedback controller with `mujoco.set_mjcb_control` as in the
[controller example](../examples/control_callback.py). When actuation is
enabled, MuJoCo prepares the current position and velocity stages and calls
the controller once per physical step via `mj_step1`. The controller sees
native contacts and position and velocity sensors. It can write `ctrl`,
`qfrc_applied` and `xfrc_applied` on the original data. The final native
refresh skips the controller. SD-MJX leaves the global registration in place.

A host controller requires a state transfer for each step, even with
`nstep`. An exception propagates immediately. Completed steps and any
writes by the callback remain visible. Custom passive force, contact filter,
sensor and actuator callbacks raise an error before stepping. Use the
functional MJX path to differentiate a controller written in JAX.

### Model cache

The device copy uses elliptic friction and Newton. The native solver
settings stay intact. The cache shares a converted model and reset template
across data objects. It stores byte snapshots when a model is converted.
Subsequent checks compare live array buffers, scalar options and statistics
directly. The check reads the buffers without serializing a full binary
model or allocating another copy. The cost depends on model size.

SD-MJX checks once per device rollout or after each host controller call.
Edits to model parameters or changes to the default JAX device invalidate
the entry. The cache releases its entry when the native model is collected.
Synchronize mutable data, model edits and callback registration across threads.

## MJX

Import upstream MJX with `from mujoco import mjx`. Create device objects with
`mjx.put_model(native, impl="jax")` and either `mjx.make_data(model)` or
`mjx.put_data(native, host, impl="jax")`.
Use the upstream imports for standard state, geometry, rendering and
viewer operations.

The device model must use elliptic friction and Newton. Passing a pyramidal
MJX model directly raises an error. The helpers below are optional.

## Optional model and state conversion

### `from_mujoco(model, data=None)`

Return an upstream MJX JAX model and state. Supply a native `mujoco.MjModel`
and optionally a matching `mujoco.MjData`. Conversion uses elliptic friction
and Newton on an independent device copy. It retains the source timestep,
integrator and solver tolerances. Without a state, conversion starts from reset.
With a live state, the helper snapshots the integration fields. Evaluate
`sdmjx.forward` before reading derived values from the snapshot.

### `to_mujoco(model, data)`

Return a fresh native `MjData` using the original native model and one
unbatched MJX state. The transferred integration state includes time,
positions, velocities, actuator state, controls, applied forces, warm start,
equality flags, mocap targets and user data. Native `mj_forward` rebuilds
derived values. For direct export with the matching native model, use
`mjx.get_data` for a single state or batch and `mjx.get_data_into` to update
existing destinations. These functions follow upstream MJX transfer semantics.

## MJX dynamics

### `forward(model, data, *, cfd=None)`

Evaluate contact forces and accelerations without advancing time. Both
arguments must be compatible MJX JAX objects. The returned state contains
fields such as `qacc` and `qfrc_constraint`.

### `step(model, data, *, cfd=None)`

Return the state after one timestep. Use Euler or implicitfast. The stored
forces describe the solve before integration. For forces at the updated
pose, evaluate `forward` on the result. Inside a rollout, keep state on the
device and reuse a compiled function.

```python
advance = jax.jit(sdmjx.step)
state = advance(model, state)
at_current_pose = sdmjx.forward(model, state)
```

Use `jax.grad` or `jax.value_and_grad` for reverse-mode dynamics derivatives.
The contact solve uses a custom VJP. Forward-mode differentiation through
that solve with `jax.jvp` or `jax.jacfwd` is unsupported.
See the [batched control example](../examples/rollout.py).

## Geometry and gradients

### `Mesh.from_model(model, index=0)`

Read one compiled convex collision asset outside JIT. The index identifies a
mesh asset. `hull.vertices` has shape `(N, 3)` in the compiled geom frame.
The mesh needs a closed convex hull with two faces per edge.

### `hull.replace(model, vertices)`

Return a new MJX model with updated hull vertices. Keep the same shape,
connectivity, convexity, winding and planar polygon faces. Every geom sharing
the asset sees the edit. Visual geometry, mass and inertia stay fixed. To
change topology, rebuild the native model and convert again.

```python
hull = sdmjx.Mesh.from_model(model, index=0)
edited_model = hull.replace(model, 1.01 * hull.vertices)
```

Use the [shape gradient example](../examples/shape_gradient.py) with a model
that has a collision mesh. Face normals are recomputed for the forward
evaluation with local derivatives held fixed.

### `CFD(reference_width=0.001, impedance_width=0.01, boundary_match=True, pairs=None)`

By default, derivatives follow active physical constraints. Contacts from
distance (CFD) provide a surrogate derivative across gaps while preserving
physical forward values. Widths are finite positive distances in meters.

```python
guide = sdmjx.CFD(
    reference_width=0.003,
    impedance_width=0.003,
    boundary_match=False,
    pairs=((0, 1),),
)
result = jax.jit(sdmjx.step)(model, state, cfd=guide)
```

- Each entry in `pairs` contains two distinct geom IDs. Order within a pair
  is immaterial. `None` selects all candidate pairs. MJX broad-phase limits
  still apply.
- With boundary matching enabled, positive-gap impedance starts at the
  physical zero-gap value. Disabling it uses an independent tail.
- The configuration is static. Changing it can trigger JAX recompilation.

## Contact support and derivative limits

- Box–box, box–mesh, mesh–mesh and plane–mesh use the four-point construction.
  Plane–box uses analytic support points. Other supported pairs use upstream
  MJX collision geometry. Duplicate contacts are normalized by the constraint stage.
- Use frictional contact dimensions 3, 4 or 6. For an entirely frictionless
  layout, convert from native MuJoCo. Mixed frictionless and frictional
  contact layouts are unsupported. The model must also be supported by MJX.
- Convex contact normals use up to 10 differentiated Newton updates.
  The contact center and four ray endpoints use implicit derivatives.
  Principal directions use analytical gap covariance with eigenvector
  derivatives on the nondegenerate branch. The elliptic solve uses an
  implicit KKT adjoint.
- Contact switches, near-degenerate geometry and unconverged solves can
  affect gradient accuracy. CFD and the fixed local face-normal derivative
  can also produce differences from finite differences. Validate the
  quantity of interest on your own model.
