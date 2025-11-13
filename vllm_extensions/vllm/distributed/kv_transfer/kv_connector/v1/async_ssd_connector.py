from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole
from vllm.v1.core.sched.output import SchedulerOutput
import os
import safetensors
import torch
from vllm.logger import init_logger
import threading
import concurrent.futures
from enum import Enum
from functools import wraps

logger = init_logger(__name__)

import nvtx

def nvtx_range(color=None):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with nvtx.annotate(func.__name__, color=color):
                return func(*args, **kwargs)
        return wrapper
    return decorator

class KVState(Enum):
    LOADING = 0
    LOADED = 1
    SAVING = 2
    SAVED = 3

class AsyncSSDConnectorMetadata(KVConnectorMetadata):  
    def __init__(self, connector_name: str, connector_role: KVConnectorRole, device: str):
        self.connector_name = connector_name
        self.connector_role = connector_role
        self.device = device

class AsyncSSDConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole):
        super().__init__(vllm_config=vllm_config, role=role)
        transfer_config = vllm_config.kv_transfer_config
        self._storage_path = transfer_config.get_from_extra_config("shared_storage_path", "/tmp")
        self.forward_context = None
        self.num_physical_layers = int(transfer_config.get_from_extra_config("num_physical_layers", 0))
        
        self._physical_states = [KVState.SAVED for _ in range(self.num_physical_layers)]
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=transfer_config.get_from_extra_config("io_max_workers", 4))
        self._load_futures = [None for _ in range(self.num_physical_layers)]
        self._save_futures = [None for _ in range(self.num_physical_layers)]
        logger.info(vllm_config.kv_transfer_config)
        logger.info("Shared storage path is %s", self._storage_path)

    @nvtx_range(color="blue")
    def start_load_kv(self, forward_context, **kwargs):
        self.forward_context = forward_context
        all_layers = list(forward_context.no_compile_layers.keys())
        # load the first layers according to num_physical_layers
        for i in range(min(self.num_physical_layers, len(all_layers))):
            physical_index = i % self.num_physical_layers
            with self._condition:
                if self._physical_states[physical_index] in [KVState.SAVED, KVState.SAVED]:
                    self._physical_states[physical_index] = KVState.LOADING
                    layer_name = all_layers[i]
                    self._load_futures[physical_index] = self._executor.submit(self._async_load_layer, layer_name, physical_index)

    def _async_load_layer(self, layer_name: str, physical_index: int):
        filename = os.path.join(self._storage_path, f"{layer_name}.safetensors")
        try:
            kv_cache = safetensors.torch.load_file(filename)["kv_cache"].cpu()
            with self._condition:
                layer = self.forward_context.no_compile_layers[layer_name]
                kv_cache_attr = getattr(layer, "kv_cache", None)
                if kv_cache_attr is not None:
                    kv_cache_layer = kv_cache_attr[self.forward_context.virtual_engine]
                    kv_cache_layer.copy_(kv_cache)
                self._physical_states[physical_index] = KVState.LOADED
                self._condition.notify_all()
        except Exception as e:
            logger.warning(f"Failed to load KV for {layer_name}: {e}")
            with self._condition:
                self._physical_states[physical_index] = KVState.SAVED
                self._condition.notify_all()

    @nvtx_range(color="green")
    def wait_for_layer_load(self, layer_name: str) -> None:
        if self.forward_context is None:
            return
        layer = self.forward_context.no_compile_layers[layer_name]
        kv_cache_attr = getattr(layer, "kv_cache", None)
        if kv_cache_attr is None:
            return

        kv_cache_layer = kv_cache_attr[self.forward_context.virtual_engine]
        all_layers = list(self.forward_context.no_compile_layers.keys())
        layer_index = all_layers.index(layer_name)
        physical_index = layer_index % self.num_physical_layers

        with self._condition:
            while self._physical_states[physical_index] != KVState.LOADED:
                self._condition.wait(timeout=0.1)

    @nvtx_range(color="red")
    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: "AttentionMetadata", **kwargs) -> None:
        all_layers = list(self.forward_context.no_compile_layers.keys())
        layer_index = all_layers.index(layer_name)
        physical_index = layer_index % self.num_physical_layers
        filename = os.path.join(self._storage_path, f"{layer_name}.safetensors")

        def save_task():
            with nvtx.annotate(f"Save KV cache", color="pink"):
                tensors = {"kv_cache": kv_layer.detach().cpu()}
                safetensors.torch.save_file(tensors, filename)
            kv_layer.fill_(255)
            with self._condition:
                self._physical_states[physical_index] = KVState.SAVED
                self._condition.notify_all()

            # start loading the next layer that uses the same physical tensor
            next_index = layer_index + self.num_physical_layers
            if next_index < len(all_layers):
                next_layer = all_layers[next_index]
                with self._condition:
                    if self._physical_states[physical_index] == KVState.SAVED:
                        self._physical_states[physical_index] = KVState.LOADING
                        self._load_futures[physical_index] = self._executor.submit(self._async_load_layer, next_layer, physical_index)

        with self._condition:
            self._physical_states[physical_index] = KVState.SAVING
        self._save_futures[physical_index] = self._executor.submit(save_task)

    def wait_for_save(self) -> None:
        for fut in list(self._save_futures):
            if fut is not None:
                try:
                    fut.result()
                except Exception:
                    pass

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        return AsyncSSDConnectorMetadata(
            connector_name="AsyncSSDConnector",
            connector_role=self.role,
            device="cpu",
        )

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int, bool]:
        return 0, False

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int) -> None:
        pass
