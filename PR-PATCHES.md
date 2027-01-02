# HSTU v4 patch series

Start at `b262fd92`. Keep the existing PR numbers and apply **pr3 before pr2**.
The engine supplies the provider API used by the model. Examples and Ascend
are independent additions to the model. Each test patch applies directly to
its corresponding implementation.

| Patch | Base | Branch | Result | Files |
| --- | --- | --- | --- | ---: |
| `pr3.patch` | `b262fd92` | `feat/hstu-engine-v4` | `6623a19b` | 23 |
| `pr3-t.patch` | `6623a19b` | `test/hstu-engine-v4` | `ee648b87` | 6 |
| `pr2.patch` | `6623a19b` | `fix/hstu-model-v4` | `a8cd8caa` | 9 |
| `pr2-t.patch` | `a8cd8caa` | `test/hstu-model-v4` | `6c8a4894` | 20 |
| `pr4.patch` | `a8cd8caa` | `feat/hstu-examples-and-tools-v4` | `7d417315` | 4 |
| `pr4-t.patch` | `7d417315` | `test/hstu-examples-and-tools-v4` | `583cc057` | 5 |
| `pr5.patch` | `a8cd8caa` | `feat/hstu-npu-v4` | `931eee97` | 9 |
| `pr5-t.patch` | `931eee97` | `test/hstu-npu-v4` | `2f9d1f3d` | 4 |

To combine all slices in a checkout with the source commits available, apply
each patch with `git apply --3way` in this order.

1. `pr3.patch`, then `pr2.patch`
2. `pr4.patch` and `pr5.patch`
3. `pr3-t.patch`, `pr2-t.patch`, `pr4-t.patch`, then `pr5-t.patch`

The model and NPU test patches include the same synthetic checkpoint helper
so each test branch works on its own. The three-way application keeps one
copy when combining them.
