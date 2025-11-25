import nvtx
from vllm.distributed.kv_transfer.kv_connector.v1.nvtx_range import nvtx_range

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole
)
from vllm.distributed.kv_transfer.kv_connector.v1.hbm_dram_manager import (
    TensorPool, HbmDramManager
)
from vllm.v1.core.sched.output import SchedulerOutput
import os, sys
from pathlib import Path
import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

class HbmDramConnectorMetadata(KVConnectorMetadata):
    """
    Metadata for the HBM↔DRAM KV connector.
    `device` here is a descriptive string (not enforced by vLLM),
    used for logging/telemetry.
    """
    def __init__(self, connector_name: str, connector_role: KVConnectorRole, device: str):
        self.connector_name = connector_name
        self.connector_role = connector_role
        self.device = device


class HbmDramConnector(KVConnectorBase_V1):
    """
    Minimal changes: replace CPU↔SSD (safetensors) with HBM↔DRAM via HbmDramManager.

    - save_kv_layer(): offload GPU tensor to DRAM pool using manager.hbm_to_dram(...)
    - wait_for_layer_load(): restore from DRAM to HBM using manager.dram_to_hbm(...)
    - No change to external connector interface or call sites.
    """

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole):
        super().__init__(vllm_config=vllm_config, role=role)
        transfer_config = vllm_config.kv_transfer_config

        # --- Read optional extras from kv_transfer_config.extra_config ---
        # fallbacks match your demo defaults
        extra = transfer_config.kv_connector_extra_config or {}
        pool_bytes = int(extra.get("dram_pool_bytes", 2 * 1024**3))  # default 2GB
        pool_name = str(extra.get("dram_pool_name", "kv_pool.bin"))
        use_dev_shm = bool(extra.get("use_dev_shm", True))
        self._target_device = str(extra.get("device", "cuda:0"))
        self._drop_gpu_after_save = bool(extra.get("drop_gpu_after_save", False))
        self._debug_overwrite_255 = bool(extra.get("debug_overwrite_255", False))

        # --- Build DRAM pool and manager (single-process simple mode) ---
        try:
            self._pool = TensorPool(pool_bytes=pool_bytes, name=pool_name, use_dev_shm=use_dev_shm)
        except TypeError:
            # Backward-compat with older TensorPool signature
            self._pool = TensorPool(pool_bytes=pool_bytes, name=pool_name)
        self.manager = HbmDramManager(self._pool)

        self.forward_context = None

        logger.info("HbmDramConnector init: pool_bytes=%s name=%s dev_shm=%s device=%s",
                    pool_bytes, pool_name, use_dev_shm, self._target_device)
        logger.info(vllm_config.kv_transfer_config)

    @nvtx_range(color="blue")
    def start_load_kv(self, forward_context, **kwargs):
        """
        Store forward_context so we can reach layers' kv_cache tensors.
        """
        self.forward_context = forward_context

    @nvtx_range(color="green")
    def wait_for_layer_load(self, layer_name: str) -> None:
        """
        Restore a single layer's full KV tensor from DRAM → HBM and copy into the
        layer's live kv_cache buffer for the current virtual engine.

        This replaces prior SSD→GPU safetensors loading.
        """
        if self.forward_context is None:
            logger.warning("wait_for_layer_load: forward_context is None")
            return

        layer = self.forward_context.no_compile_layers.get(layer_name)
        if layer is None:
            logger.warning("Layer %s not found in forward context.", layer_name)
            return

        kv_cache_attr = getattr(layer, "kv_cache", None)
        if kv_cache_attr is None:
            logger.warning("Layer %s has no kv_cache attribute.", layer_name)
            return

        # vLLM keeps a per-virtual-engine slice
        kv_cache_layer = kv_cache_attr[self.forward_context.virtual_engine]

        # Load from DRAM pool back to GPU (HBM). We target the same device as the live buffer.
        device_str = str(kv_cache_layer.device)
        try:
            # Manager returns a GPU tensor; non-blocking copy done inside manager.
            gpu_t = self.manager.dram_to_hbm(layer_name, device=device_str)
        except KeyError:
            logger.warning("No DRAM entry for %s; skipping load.", layer_name)
            return

        # Shape/dtype-safe copy into the pre-allocated kv_cache buffer.
        if kv_cache_layer.shape != gpu_t.shape or kv_cache_layer.dtype != gpu_t.dtype:
            logger.error("Shape/dtype mismatch for %s: live=%s/%s loaded=%s/%s",
                         layer_name, tuple(kv_cache_layer.shape), kv_cache_layer.dtype,
                         tuple(gpu_t.shape), gpu_t.dtype)
            raise RuntimeError("KV shape/dtype mismatch on restore")

        # Ensure accurate timing if caller measures — synchronize around copy
        torch.cuda.synchronize(device=kv_cache_layer.device)
        kv_cache_layer.copy_(gpu_t)
        torch.cuda.synchronize(device=kv_cache_layer.device)

        logger.info("Loaded KV cache for layer %s from DRAM into %s", layer_name, device_str)

    @nvtx_range(color="red")
    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor,
                      attn_metadata: "AttentionMetadata", **kwargs) -> None:
        """
        Offload a single layer's KV tensor from HBM (GPU) to DRAM pool.

        This replaces prior GPU→CPU→SSD safetensors saving.
        """
        with nvtx.annotate(f"Save KV cache", color="pink"):
            # Send the live GPU tensor to DRAM via the manager.
            self.manager.hbm_to_dram(layer_name, kv_layer)

        with nvtx.annotate(f"Overwrite KV cache", color="orange"):
            kv_layer.fill_(255)

        logger.info("Saved KV cache for layer %s to DRAM (pool-backed).", layer_name)

    def wait_for_save(self) -> None:
        """
        No-op for single-threaded DRAM manager; saving is synchronous.
        """
        return

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        # Device string is descriptive; choose something meaningful for logs.
        return HbmDramConnectorMetadata(
            connector_name="HbmDramConnector",
            connector_role=self.role,
            device=f"HBM↔DRAM@{self._target_device}",
        )

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        # Unchanged: no APC/prefix matching logic here.
        return 0, False

    def update_state_after_alloc(self, request: "Request",
                                 blocks: "KVCacheBlocks",
                                 num_external_tokens: int) -> None:
        # Unchanged: depending on your scheduler integration you may hook here later.
        pass
