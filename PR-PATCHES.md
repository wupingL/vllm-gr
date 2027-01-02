# HSTU v4 patch series

Start at `b262fd92`. Keep the existing PR numbers and apply **pr3 before pr2**.
The engine supplies the provider API used by the model. Examples and Ascend
are independent additions to the model. Each test patch applies directly to
its corresponding implementation.

| Patch | Base | Branch | Result | Files |
| --- | --- | --- | --- | ---: |
| `pr3.patch` | `b262fd92` | `feat/hstu-engine-v4` | `46952dab` | 23 |
| `pr3-t.patch` | `46952dab` | `test/hstu-engine-v4` | `0a6f0f2a` | 6 |
| `pr2.patch` | `46952dab` | `fix/hstu-model-v4` | `2e23fd12` | 9 |
| `pr2-t.patch` | `2e23fd12` | `test/hstu-model-v4` | `f6b364f4` | 20 |
| `pr4.patch` | `2e23fd12` | `feat/hstu-examples-and-tools-v4` | `67f7f7e1` | 4 |
| `pr4-t.patch` | `67f7f7e1` | `test/hstu-examples-and-tools-v4` | `7ed66f23` | 5 |
| `pr5.patch` | `2e23fd12` | `feat/hstu-npu-v4` | `02eb60be` | 9 |
| `pr5-t.patch` | `02eb60be` | `test/hstu-npu-v4` | `acabf7bf` | 4 |

To combine all slices in a checkout with the source commits available, apply
each patch with `git apply --3way` in this order.

1. `pr3.patch`, then `pr2.patch`
2. `pr4.patch` and `pr5.patch`
3. `pr3-t.patch`, `pr2-t.patch`, `pr4-t.patch`, then `pr5-t.patch`

The model and NPU test patches include the same synthetic checkpoint helper
so each test branch works on its own. The three-way application keeps one
copy when combining them.
