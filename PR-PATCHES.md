# HSTU v4 patch series

Start at `b262fd92`. Keep the existing PR numbers and apply **pr3 before pr2**.
The engine supplies the provider API used by the model. Examples and Ascend
are independent additions to the model. Each test patch applies directly to
its corresponding implementation.

| Patch | Base | Branch | Result | Files |
| --- | --- | --- | --- | ---: |
| `pr3.patch` | `b262fd92` | `feat/hstu-engine-v4` | `009669ef` | 21 |
| `pr3-t.patch` | `009669ef` | `test/hstu-engine-v4` | `c2bd87b4` | 5 |
| `pr2.patch` | `009669ef` | `fix/hstu-model-v4` | `08e2cbb0` | 9 |
| `pr2-t.patch` | `08e2cbb0` | `test/hstu-model-v4` | `1773bdf1` | 19 |
| `pr4.patch` | `08e2cbb0` | `feat/hstu-examples-and-tools-v4` | `d6ab8145` | 4 |
| `pr4-t.patch` | `d6ab8145` | `test/hstu-examples-and-tools-v4` | `f03cf5dc` | 5 |
| `pr5.patch` | `08e2cbb0` | `feat/hstu-npu-v4` | `641963ba` | 8 |
| `pr5-t.patch` | `641963ba` | `test/hstu-npu-v4` | `529abdf0` | 4 |

To combine all slices in a checkout with the source commits available, apply
each patch with `git apply --3way` in this order.

1. `pr3.patch`, then `pr2.patch`
2. `pr4.patch` and `pr5.patch`
3. `pr3-t.patch`, `pr2-t.patch`, `pr4-t.patch`, then `pr5-t.patch`

The model and NPU test patches include the same synthetic checkpoint helper
so each test branch works on its own. The three-way application keeps one
copy when combining them.
