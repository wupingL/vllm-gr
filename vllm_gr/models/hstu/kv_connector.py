# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""V1 connector for transferring HSTU history between pooling requests."""

import os
from pathlib import Path
from tempfile import mkstemp

from safetensors import safe_open
from safetensors.torch import save_file
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)


class HSTUKVConnector(KVConnectorBase_V1, SupportsHMA):
    """Transfer model-owned history pages through a shared directory.

    HSTU decode pools only candidate tokens. Its historical KV lives outside
    the native token allocator, so the scheduler reports zero prefix hits.
    The model explicitly publishes complete snapshots and loads them before
    attention. Engine and worker instantiate this connector via the V1 factory.
    """

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        config = vllm_config.kv_transfer_config
        options = config.kv_connector_extra_config
        directory = options.get("cache_dir")
        self.version = options.get("cache_version")
        if not isinstance(directory, str) or not Path(directory).is_absolute():
            raise ValueError("HSTU KV cache_dir must be an absolute shared directory")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("HSTU KV cache_version must identify the model weights")
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise ValueError("HSTU KV cache_dir must already exist")
        self.producer = config.is_kv_producer
        self.consumer = config.is_kv_consumer

    def _path(self, cache_id):
        if (
            not isinstance(cache_id, str)
            or len(cache_id) != 32
            or any(char not in "0123456789abcdef" for char in cache_id)
        ):
            raise ValueError("Invalid HSTU cache ID")
        return self.directory / f"{cache_id}.safetensors"

    def publish_history(self, cache_id, length, layers):
        if not self.producer:
            raise ValueError("HSTU prefill requires a KV producer")
        path = self._path(cache_id)
        if not layers or any(t.ndim != 3 or len(t) != length for pair in layers for t in pair):
            raise ValueError("HSTU history cache tensor length or rank mismatch")
        tensors = {
            f"{index}.{kind}": tensor.detach().to(device="cpu", copy=True).contiguous()
            for index, (key, value) in enumerate(layers)
            for kind, tensor in (("key", key), ("value", value))
        }
        descriptor, temp = mkstemp(prefix=".hstu-", dir=self.directory)
        os.close(descriptor)
        try:
            save_file(
                tensors,
                temp,
                metadata={
                    "format": "hstu-v1",
                    "version": self.version,
                    "length": str(length),
                },
            )
            # A hard link makes a complete snapshot visible once, even if a
            # second producer tries to publish the same handle concurrently.
            os.link(temp, path)
        finally:
            Path(temp).unlink()

    def load_history(self, cache_id, length, layer_count):
        if not self.consumer:
            raise ValueError("HSTU decode requires a KV consumer")
        path = self._path(cache_id)
        if not path.is_file():
            raise FileNotFoundError(f"HSTU history cache miss for {cache_id}")
        with safe_open(path, framework="pt", device="cpu") as snapshot:
            if snapshot.metadata() != {
                "format": "hstu-v1",
                "version": self.version,
                "length": str(length),
            }:
                raise ValueError("HSTU history cache format, version, or length mismatch")
            if len(snapshot.keys()) != 2 * layer_count:
                raise ValueError("HSTU history cache layer count mismatch")
            layers = tuple(
                (snapshot.get_tensor(f"{i}.key"), snapshot.get_tensor(f"{i}.value"))
                for i in range(layer_count)
            )
        if any(tensor.ndim != 3 or len(tensor) != length for pair in layers for tensor in pair):
            raise ValueError("HSTU history cache tensor length or rank mismatch")
        return layers

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pass

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def request_finished_all_groups(self, request, block_ids):
        return False, None

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass
