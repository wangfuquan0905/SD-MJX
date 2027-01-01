# Using SD-MJX with MuJoCo and MJX

[Home](../README.md) · [Installation](installation.md) · [API reference](api.md)

## Use an existing MuJoCo loop

Keep the model and data you already have. Add one import and choose the
step inside your existing loop.

```diff
 import mujoco
+import sdmjx

 model = mujoco.MjModel.from_xml_path("scene.xml")
 data = mujoco.MjData(model)
 for _ in range(1000):
-    mujoco.mj_step(model, data)
+    sdmjx.step(model, data)
```

Read the result from `data`. Assigning the return value to `data` would
replace your state with `None`. By default each call advances one timestep. Set
`data.ctrl` and applied forces before each call. You can reset with
`mujoco.mj_resetData` or resume with `mujoco.mj_step` on the same objects.
Keep your usual viewer synchronization. The
[native example](../examples/native_step.py) runs without a separate XML file.

This path handles conversion, compilation and writeback automatically.
It requires a model supported by MJX. Read the
[native limitations](api.md#native-mujoco) if you use callbacks or need
per-contact forces. For gradients or batching, convert the state once as
shown [below](#start-from-a-live-mujoco-state).

## Run several steps with one input

If controls and other inputs stay fixed for a while, pass the count to
`sdmjx.step`. In this example a motor receives one command for 50 steps
and a second command for 50 more. Keep the final refresh for native contact
queries. Both calls update the same data object.

```python
data.ctrl[0] = 2.0
sdmjx.step(model, data, nstep=50, refresh=False)
data.ctrl[0] = 0.0
sdmjx.step(model, data, nstep=50)
print(data.time, data.ncon)
```

The [complete example](../examples/native_step.py) includes the motor and scene.
If your program registers `mjcb_control`, keep the registration. SD-MJX
prepares native inputs and runs the controller on the host for each step,
including inside a multi-step call. See the
[feedback example](../examples/control_callback.py) and
[writeback table](api.md#native-writeback).

## Use an existing MJX program

Keep `from mujoco import mjx` and add `import sdmjx`. The calls below use
the same model and initial state for two independent trajectories. The XML
should specify `<option cone="elliptic" solver="Newton"/>` and use Euler
or implicitfast.

```python
import jax
import mujoco
from mujoco import mjx
import sdmjx

jax.config.update("jax_enable_x64", True)
native = mujoco.MjModel.from_xml_path("scene.xml")
model = mjx.put_model(native, impl="jax")
initial = mjx.make_data(model)

stock_step = jax.jit(mjx.step)
contact_step = jax.jit(sdmjx.step)
baseline = stock_step(model, initial)
result = contact_step(model, initial)
```

When `model` and `initial` already exist, reuse them. Compile each function
once. To evaluate forces at the current pose without advancing time, use
`sdmjx.forward(model, result)`. Use `mjx.forward` for the native MJX solve.

An SD-MJX result can feed a subsequent `mjx.step`, and vice versa. For a
reverse-mode gradient through a whole trajectory, use SD-MJX throughout the
differentiated contact steps. Native solver loops can limit reverse-mode
differentiation.

## Start from a live MuJoCo state

For differentiable rollouts, keep device arrays inside the loop. With a
compatible elliptic Newton model, use the upstream transfer functions at
the boundary.

```python
import jax
import mujoco
from mujoco import mjx
import sdmjx

jax.config.update("jax_enable_x64", True)
native = mujoco.MjModel.from_xml_path("scene.xml")
host = mujoco.MjData(native)
mujoco.mj_forward(native, host)

model = mjx.put_model(native, impl="jax")
state = mjx.put_data(native, host, impl="jax")
advance = jax.jit(sdmjx.step)
result = advance(model, state)

mjx.get_data_into(host, native, result)
mujoco.mj_step(native, host)
```

Use your existing `host` when resuming a live scene. Keep its original model
and synchronize viewer access as required by your viewer. For a fresh
destination, use `mjx.get_data(native, result)`. A single leading batch
dimension produces a list of native states. See the
[live-state example](../examples/native_state.py).

## Choose a conversion path

Run `sdmjx-check scene.xml` to check support. The command prints the
explicit device setup. The native step handles conversion for you.

- **Elliptic Newton with frictional contacts.** Use the standard MJX transfer
  functions above. Direct calls to SD-MJX validate the device model and
  leave its options unchanged.
- **Other native solver settings.** To keep your native settings while
  trying SD-MJX, call `model, state = sdmjx.from_mujoco(native, host)`.
  This creates an independent device copy with elliptic friction and Newton.
  Omit `host` to start from reset. Rebuild from the original native model
  when switching constraint layouts.
- **Purely frictionless contacts.** Use `sdmjx.from_mujoco` for the scalar
  contact layout in MJX 3.9. Mixed frictionless and frictional contacts
  are unsupported by the elliptic path.

The optional helper copies integration state. Call `sdmjx.forward` before
reading derived fields such as accelerations or contact forces from that
snapshot. To recompute native derived quantities in a fresh `MjData`, use
`sdmjx.to_mujoco(native, result)`. This runs MuJoCo's own forward solve,
so the forces can differ from the SD-MJX solve. Keep the original device
state if you need those forces.

## Update existing imports

If your code imports `sdmjx.mjx`, replace that import with the following pair.

```python
from mujoco import mjx
import sdmjx
```

| Operation | Current call |
| --- | --- |
| In-place step on MuJoCo objects | `sdmjx.step(native, host)` |
| Standard model upload and reset | `mjx.put_model`, `mjx.make_data` |
| Native state transfers | `mjx.put_data`, `mjx.get_data`, `mjx.get_data_into` |
| Previous automatic conversion to elliptic Newton | `sdmjx.from_mujoco` |
| Differentiable contact dynamics | `sdmjx.step(model, state)`, `sdmjx.forward(model, state)` |
| Stock MJX dynamics | `mjx.step(model, state)`, `mjx.forward(model, state)` |
| Frame transforms, Jacobians and state utilities | `mjx.kinematics`, `mjx.jac`, `mjx.get_state` and other upstream APIs |

If you used the old wrapper's `m=` and `d=` keyword arguments, call
`sdmjx.step` and `sdmjx.forward` with positional arguments or the keywords
`model=` and `data=`. Keep `cfd=` on the SD-MJX calls. Check any code that
reads forces immediately after an upload, step or export. The native
transfer functions follow upstream MJX semantics.
