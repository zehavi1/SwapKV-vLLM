from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole
from vllm.v1.core.sched.output import SchedulerOutput
import os
import safetensors
import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

import nvtx
import numpy as np
import time
from functools import wraps

def nvtx_range(color=None):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with nvtx.annotate(func.__name__, color=color):
                return func(*args, **kwargs)
        return wrapper
    return decorator


class SSDConnectorMetadata(KVConnectorMetadata):  
    """
    Metadata for KV Connector
    """
    def __init__(self, connector_name: str, connector_role: KVConnectorRole, device: str):
        self.connector_name = connector_name
        self.connector_role = connector_role
        self.device = device

class SSDConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole):
        super().__init__(vllm_config=vllm_config, role=role)
        transfer_config = vllm_config.kv_transfer_config
        self._storage_path = transfer_config.get_from_extra_config(
            "shared_storage_path", "/tmp")
        self.forward_context = None
        logger.info(vllm_config.kv_transfer_config)
        logger.info("Shared storage path is %s", self._storage_path)

    @nvtx_range(color="blue")
    def start_load_kv(self, forward_context, **kwargs):
        self.forward_context = forward_context
    
    @nvtx_range(color="green")
    def wait_for_layer_load(self, layer_name: str) -> None:
        """
        Load the full KV cache tensor for a specific layer only,
        using the provided forward_context.
        """
        
        layer = self.forward_context.no_compile_layers[layer_name]

        if layer is None:
            logger.warning(f"Layer {layer_name} not found in forward context.")
            return

        kv_cache_attr = getattr(layer, "kv_cache", None)
        if kv_cache_attr is None:
            logger.warning(f"Layer {layer_name} has no kv_cache attribute.")
            return

        kv_cache_layer = kv_cache_attr[self.forward_context.virtual_engine]
        filename = os.path.join(self._storage_path, f"{layer_name}.safetensors")

        if not os.path.exists(filename):
            logger.warning(f"KV cache file not found for {layer_name}: {filename}")
            return

        kv_cache = safetensors.torch.load_file(filename)["kv_cache"].cpu()
        kv_cache_layer.copy_(kv_cache)

        logger.info(f"Loaded KV cache for layer {layer_name} from {filename}")
    
    @nvtx_range(color="red")
    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor,
                      attn_metadata: "AttentionMetadata", **kwargs) -> None:
        """
        Save the full KV cache tensor of a specific layer.
        This version works for a single layer only.
        """

        # Ensure the folders exist
        filename = os.path.join(self._storage_path, f"{layer_name}.safetensors")

        # Save the full KV tensor
        with nvtx.annotate(f"Prepare KV cache", color="cyan"):
            tensors = {"kv_cache": kv_layer.detach().cpu()}
        with nvtx.annotate(f"Save KV cache", color="pink"):
            safetensors.torch.save_file(tensors, filename)
        logger.info(f"Saved KV cache for layer {layer_name} to {filename}")
         
        # Overwrite the tensor values with 255 (for testing loading)
        with nvtx.annotate(f"Overwrite KV cache", color="orange"):
            kv_layer.fill_(255)
        logger.info(f"KV cache for layer {layer_name} overwritten with 255 for testing")

    def wait_for_save(self) -> None:
        pass

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
            return SSDConnectorMetadata(
            connector_name="SSDConnector",
            connector_role=self.role, 
            device="cpu",
        )

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        return 0, False
        
    def update_state_after_alloc(self, request: "Request",
                                blocks: "KVCacheBlocks",
                                num_external_tokens: int) -> None:
        pass
