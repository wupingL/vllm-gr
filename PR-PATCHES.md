# HSTU v4 patch series

Start at `b262fd92`. Keep the existing PR numbers and apply **pr3 before pr2**.
The engine supplies the provider API used by the model. Examples and Ascend
are independent additions to the model. Each test patch applies directly to
its corresponding implementation.

| Patch | Base | Branch | Result | Files |
| --- | --- | --- | --- | ---: |
| `pr3.patch` | `b262fd92` | `feat/hstu-engine-v4` | `fb350c0b` | 21 |
| `pr3-t.patch` | `fb350c0b` | `test/hstu-engine-v4` | `8e036634` | 6 |
| `pr2.patch` | `fb350c0b` | `fix/hstu-model-v4` | `76341205` | 9 |
| `pr2-t.patch` | `76341205` | `test/hstu-model-v4` | `03e4fdeb` | 20 |
| `pr4.patch` | `76341205` | `feat/hstu-examples-and-tools-v4` | `455b539f` | 4 |
| `pr4-t.patch` | `455b539f` | `test/hstu-examples-and-tools-v4` | `10fad423` | 5 |
| `pr5.patch` | `76341205` | `feat/hstu-npu-v4` | `cde08417` | 8 |
| `pr5-t.patch` | `cde08417` | `test/hstu-npu-v4` | `3b995851` | 4 |

To combine all slices in a checkout with the source commits available, apply
each patch with `git apply --3way` in this order.

1. `pr3.patch`, then `pr2.patch`
2. `pr4.patch` and `pr5.patch`
3. `pr3-t.patch`, `pr2-t.patch`, `pr4-t.patch`, then `pr5-t.patch`

The model and NPU test patches include the same synthetic checkpoint helper
so each test branch works on its own. The three-way application keeps one
copy when combining them.
