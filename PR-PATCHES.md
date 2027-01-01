# HSTU v4 patch series

Start at `b262fd92`. Keep the existing PR numbers and apply **pr3 before pr2**.
The engine supplies the provider API used by the model. Examples and Ascend
are independent additions to the model. Each test patch applies directly to
its corresponding implementation.

| Patch | Base | Branch | Result | Files |
| --- | --- | --- | --- | ---: |
| `pr3.patch` | `b262fd92` | `feat/hstu-engine-v4` | `d00a2b74` | 23 |
| `pr3-t.patch` | `d00a2b74` | `test/hstu-engine-v4` | `d9c31139` | 6 |
| `pr2.patch` | `d00a2b74` | `fix/hstu-model-v4` | `fe86ac22` | 9 |
| `pr2-t.patch` | `fe86ac22` | `test/hstu-model-v4` | `cc9ebb76` | 20 |
| `pr4.patch` | `fe86ac22` | `feat/hstu-examples-and-tools-v4` | `ceb7a91a` | 4 |
| `pr4-t.patch` | `ceb7a91a` | `test/hstu-examples-and-tools-v4` | `ad304638` | 5 |
| `pr5.patch` | `fe86ac22` | `feat/hstu-npu-v4` | `0e7f277b` | 9 |
| `pr5-t.patch` | `0e7f277b` | `test/hstu-npu-v4` | `5e5ee4e3` | 4 |

To combine all slices in a checkout with the source commits available, apply
each patch with `git apply --3way` in this order.

1. `pr3.patch`, then `pr2.patch`
2. `pr4.patch` and `pr5.patch`
3. `pr3-t.patch`, `pr2-t.patch`, `pr4-t.patch`, then `pr5-t.patch`

The model and NPU test patches include the same synthetic checkpoint helper
so each test branch works on its own. The three-way application keeps one
copy when combining them.
