# HSTU v4 patch series

Start at `b262fd92`. Keep the existing PR numbers and apply **pr3 before pr2**.
The engine supplies the provider API used by the model. Examples and Ascend
are independent additions to the model. Each test patch applies directly to
its corresponding implementation.

| Patch | Base | Branch | Result | Files |
| --- | --- | --- | --- | ---: |
| `pr3.patch` | `b262fd92` | `feat/hstu-engine-v4` | `bee69939` | 23 |
| `pr3-t.patch` | `bee69939` | `test/hstu-engine-v4` | `aed80bcd` | 6 |
| `pr2.patch` | `bee69939` | `fix/hstu-model-v4` | `b05294eb` | 9 |
| `pr2-t.patch` | `b05294eb` | `test/hstu-model-v4` | `1b633011` | 20 |
| `pr4.patch` | `b05294eb` | `feat/hstu-examples-and-tools-v4` | `31a83042` | 4 |
| `pr4-t.patch` | `31a83042` | `test/hstu-examples-and-tools-v4` | `79df5846` | 5 |
| `pr5.patch` | `b05294eb` | `feat/hstu-npu-v4` | `249fe458` | 9 |
| `pr5-t.patch` | `249fe458` | `test/hstu-npu-v4` | `4327fef7` | 4 |

To combine all slices in a checkout with the source commits available, apply
each patch with `git apply --3way` in this order.

1. `pr3.patch`, then `pr2.patch`
2. `pr4.patch` and `pr5.patch`
3. `pr3-t.patch`, `pr2-t.patch`, `pr4-t.patch`, then `pr5-t.patch`

The model and NPU test patches include the same synthetic checkpoint helper
so each test branch works on its own. The three-way application keeps one
copy when combining them.
