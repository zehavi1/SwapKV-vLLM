# Layer Virtualization Changes in VLLM


These updates introduce virtualized KV-cache memory as part of the SwapKV project. Only KV blocks of the currently computed layers remain in HBM, while others are staged from DRAM, enabling larger input sizes and model capacity without sacrificing performance.


<br>

## vllm/config/__init__.py

***find :***
```python
kv_transfer_config: Optional[KVTransferConfig] = None
```

***add :***
```python
virtualization_config: Optional[VirtualLayerConfig] = None
```

---


***find :***
```python
if self.kv_transfer_config:
            vllm_factors.append(self.kv_transfer_config.compute_hash())
        else:
            vllm_factors.append("None")
```
***add :***
```python
if self.virtualization_config:
            vllm_factors.append(self.virtualization_config.compute_hash())
        else:
            vllm_factors.append("None")
```

---

***add :***
```python
@config
@dataclass
class VirtualLayerConfig:
    """Configuration for virtual layers."""

    enable_layer_virtualization: bool = False
    """Whether to use virtual layers."""

    num_physical_layers: int = None
    """The size of each physical layer, measured in number of transformer
    layers."""
 
    def compute_hash(self) -> str:
        """
        WARNING: Whenever a new field is added to this config,
        ensure that it is included in the factors list if
        it affects the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        # no factors to consider.
        # this config will not affect the computation graph.
        factors: list[Any] = []
        hash_str = hashlib.md5(str(factors).encode(),
                               usedforsecurity=False).hexdigest()
        return hash_str
```

<br>
<br>

## llm.py
***find :***
```python
if "kv_transfer_config" in kwargs and isinstance(
```
***add after :***
```python
if "virtualization_config" in kwargs and isinstance(
                kwargs["virtualization_config"], dict):
            from vllm.config import VirtualLayerConfig
            raw_config_dict = kwargs["virtualization_config"]
            try:
                kwargs["virtualization_config"] = VirtualLayerConfig(
                    **raw_config_dict)
            except ValidationError as e:
                logger.error(
                    "Failed to convert 'virtualization_config' dict to "
                    "VirtualLayerConfig object. Dict: %s. Error: %s",
                    raw_config_dict, e)
                raise ValueError(
                    f"Invalid 'virtualization_config' provided: {e}") from e
```

<br>
<br>

## arg_utiles.py
***add :***
```python
from vllm.config import VirtualLayerConfig
```
---

***find :***
```python
kv_events_config: Optional[KVEventsConfig] = None
```
***add :***
```python
virtualization_config: Optional[VirtualLayerConfig] = None
```

---


***find  :***
```python
kv_transfer_config=self.kv_transfer_config,
```
***add  :***
```python
virtualization_config=self.virtualization_config,
```

<br>
<br>

## kv_cache_utiles.py

***find :***
```python
num_blocks = int(available_memory // page_size // num_layers)
```
***replace :***
```python
num_blocks = int(available_memory // page_size // get_effective_num_layers(vllm_config, num_layers))
```

---

***add :***
```python
def get_effective_num_layers(vllm_config: VllmConfig,
                             total_num_layers: int) -> int:
    """
    Get the effective number of layers that need KV cache in memory.
    When layer virtualization is enabled, only num_physical_layers need
    to be in memory at once, while the rest can be swapped to DRAM.
    Args:
        vllm_config: The global VllmConfig
        total_num_layers: Total number of layers in the model
    Returns:
        The effective number of layers that need KV cache allocation
    """
    if (vllm_config.virtualization_config is not None and
        vllm_config.virtualization_config.enable_layer_virtualization and
        vllm_config.virtualization_config.num_physical_layers is not None):
        effective_layers = vllm_config.virtualization_config.num_physical_layers
        logger.info(
            "Layer virtualization enabled: using %d physical layers "
            "instead of %d total layers for KV cache allocation",
            effective_layers, total_num_layers)
        return effective_layers
    return total_num_layers
```

---

***replace functions :***
```python
def check_enough_kv_cache_memory(vllm_config: VllmConfig,
                                 kv_cache_spec: dict[str, KVCacheSpec],
                                 available_memory: int):
    """
    Checks whether `available\_memory` is enough for the KV cache to hold at
    least one request with the model's max_model_len.
    Args:
        vllm_config: The global VllmConfig
        kv_cache_spec: The kv cache spec of each attention layer in the model
        available_memory: Memory available for KV cache in bytes.
    Raises:
        ValueError: If there is not enough memory available for the KV cache.
    """
    # No need to check for available memory if the kv_cache_spec is empty
    if not kv_cache_spec:
        return
    if available_memory <= 0:
        raise ValueError("No available memory for the cache blocks. "
                         "Try increasing `gpu\_memory\_utilization` when "
                         "initializing the engine.")
    max_model_len = vllm_config.model_config.max_model_len
    effective_layers = get_effective_num_layers(vllm_config, len(kv_cache_spec))
    # Keep only the KV specs for the physical layers.
    physical_kv_specs = list(kv_cache_spec.values())[:effective_layers]
    needed_memory = max_memory_usage_bytes(vllm_config, physical_kv_specs)
    if needed_memory > available_memory:
        # Estimate the maximum model length that can fit in the available memory
        estimated_max_len = estimate_max_model_len(vllm_config, kv_cache_spec,
                                                   available_memory)
        estimated_msg = ""
        if estimated_max_len > 0:
            estimated_msg = (
                "Based on the available memory, "
                f"the estimated maximum model length is {estimated_max_len}.")
        raise ValueError(
            f"To serve at least one request with the models's max seq len "
            f"({max_model_len}), ({needed_memory/GiB_bytes:.2f} GiB KV "
            f"cache is needed, which is larger than the available KV cache "
            f"memory ({available_memory/GiB_bytes:.2f} GiB). "
            f"{estimated_msg} "
            f"Try increasing `gpu\_memory\_utilization` or decreasing "
            f"`max\_model\_len` when initializing the engine.")
```

```python
def _get_kv_cache_config_uniform_type(vllm_config: VllmConfig,
                                      kv_cache_spec: dict[str, KVCacheSpec],
                                      available_memory: int) -> KVCacheConfig:
    """
    Generates the KV cache configuration for a model with one type of KV cache.
    Divide the available memory equally among all layers.
    Args:
        vllm_config: The global VllmConfig
        kv_cache_spec: The kv cache spec of each attention layer in the model
        available_memory: Memory available for KV cache in bytes.
    Returns:
        The generated KVCacheConfig
    """
    page_size = get_uniform_page_size(kv_cache_spec)
    num_blocks = get_num_blocks(vllm_config, len(kv_cache_spec),
                                available_memory, page_size)
    per_layer_size = page_size * num_blocks
    # All layers have the same KV cache spec, so we create one kv cache group
    # for all layers.
    grouped_layer_names = [list(kv_cache_spec.keys())]
    # Get the effective number of layers that actually need KV cache allocation.
    # If layer virtualization is enabled, this value will be smaller than the total
    # number of model layers. Otherwise, it will be equal to total_num_layers.
    effective_layers = get_effective_num_layers(vllm_config, len(kv_cache_spec))
    # Create buckets of layer names based on: layer_index % effective_layers.
    # All layers that map to the same bucket will share the same KVCacheTensor.
    # Example: if effective_layers = 4 and we have 12 layers:
    # bucket 0 -> layers 0, 4, 8
    # bucket 1 -> layers 1, 5, 9
    # bucket 2 -> layers 2, 6, 10
    # bucket 3 -> layers 3, 7, 11
    layer_buckets = [[] for _ in range(effective_layers)]
    for idx, layer_name in enumerate(kv_cache_spec.keys()):
        bucket = idx % effective_layers
        layer_buckets[bucket].append(layer_name)
    # Create a single KVCacheTensor per bucket, shared by all layers in that bucket.
    # This reduces the number of KV tensors from total_num_layers
    # down to effective_layers (i.e., num_physical_layers when virtualization is enabled).
    kv_cache_tensors = [
        KVCacheTensor(size=per_layer_size, shared_by=bucket_layers)
        for bucket_layers in layer_buckets
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=create_kv_cache_group_specs(kv_cache_spec,
                                                    grouped_layer_names),
    )
    num_tokens = num_blocks * vllm_config.cache_config.block_size
    num_tokens_str = f"{num_tokens:,}"
    logger.info("GPU KV cache size: %s tokens", num_tokens_str)
    max_model_len_str = f"{vllm_config.model_config.max_model_len:,}"
    max_concurrency = get_max_concurrency_for_kv_cache_config(
        vllm_config, kv_cache_config)
    logger.info("Maximum concurrency for %s tokens per request: %.2fx",
                max_model_len_str, max_concurrency)
    return kv_cache_config
```