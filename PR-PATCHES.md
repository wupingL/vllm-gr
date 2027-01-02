# HSTU v4 patch series

Start at `b262fd92` and apply **pr3 before pr2**. Each branch is a
self-contained snapshot. Each patch is the two-tree diff from Base to
Result, including the full blob IDs. The table records content dependencies.
Examples and Ascend extend the model independently. Each test patch applies
directly to its corresponding implementation.

| Patch | Base | Branch | Result | Files |
| --- | --- | --- | --- | ---: |
| `pr3.patch` | `b262fd92` | `feat/hstu-engine-v4` | `de91f9d5` | 20 |
| `pr3-t.patch` | `de91f9d5` | `test/hstu-engine-v4` | `d0a0a8c6` | 8 |
| `pr2.patch` | `de91f9d5` | `fix/hstu-model-v4` | `291d4e34` | 8 |
| `pr2-t.patch` | `291d4e34` | `test/hstu-model-v4` | `ffa2bc76` | 23 |
| `pr4.patch` | `291d4e34` | `feat/hstu-examples-and-tools-v4` | `be3a8753` | 2 |
| `pr4-t.patch` | `be3a8753` | `test/hstu-examples-and-tools-v4` | `36dea59a` | 8 |
| `pr5.patch` | `291d4e34` | `feat/hstu-npu-v4` | `e95260e0` | 10 |
| `pr5-t.patch` | `e95260e0` | `test/hstu-npu-v4` | `0a76ec40` | 7 |

## Reconstruct one snapshot

Use a clean checkout of the listed Base, or first apply the patches that
produce that base. Run `git apply --check` and then `git apply --index` with
the patch path. With the source commits available, compare `git write-tree`
with `git rev-parse <Result>^{tree}`. The two IDs must match.

## Combine all eight patches

From a clean `b262fd92` checkout, run `git apply --3way` separately for
each patch in this order. Keep the index intact between applications.

1. `pr3.patch`, `pr2.patch`
2. `pr4.patch`, `pr5.patch`
3. `pr3-t.patch`, `pr2-t.patch`, `pr4-t.patch`, `pr5-t.patch`

Three-way application combines the shared CI edits and retains one copy of
the provider tests, rollback checks, synthetic checkpoint and score helpers.
The resulting `git write-tree` must be `7b928db1355c9ddb39aadbf97617d1dfcb4b3efd`.

The engine patch includes `ranking_session_client.py` and its inventory
entries. The Ascend patch adds its worker coverage to both inventories.
The feature guides and navigation remain on `hstu-doc-v4` at
`3df654bb`, separate from the eight code and test snapshots.
