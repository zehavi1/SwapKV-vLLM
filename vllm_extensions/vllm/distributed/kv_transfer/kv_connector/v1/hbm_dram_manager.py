from __future__ import annotations
import sys, os, argparse, time, hashlib
import torch


import os
import math
import mmap
import ctypes
import fcntl
import resource
import logging
import threading
from typing import Dict, Tuple, Optional, List, Literal
from collections import OrderedDict

import numpy as np

libc = ctypes.CDLL(None)

log = logging.getLogger("memory_allocation")
if not log.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
    log.addHandler(h)
log.setLevel(logging.INFO)


def is_power_of_2(x: int) -> bool:
    return (x != 0) and ((x & (x - 1)) == 0)


_TORCH2NP = {
    torch.float16: np.float16,
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.int8: np.int8,
    torch.int16: np.int16,
    torch.int32: np.int32,
    torch.int64: np.int64,
    torch.uint8: np.uint8,
}


class TensorRef:
    """Safe handle referring to a tensor stored inside a pool mmap region."""

    def __init__(self, pool: "TensorPool", offset: int, shape: Tuple[int, ...], dtype: torch.dtype):
        self._pool = pool
        self._offset = int(offset)
        self._shape = tuple(shape)
        self._dtype = dtype
        self._freed = False

    def _check_active(self):
        if self._freed:
            raise RuntimeError("Tensor has been freed.")
        if self._pool._closed:
            raise RuntimeError("Pool is closed.")

    @property
    def numpy_view(self) -> np.ndarray:
        """Return a read-only NumPy ndarray view into the pool memory.

        WARNING: this returns a view into backing memory. Modifying it will change pool contents
        (we enforce read-only by default to avoid accidental corruption).
        """
        self._check_active()
        dtype_np = _TORCH2NP[self._dtype]
        itemsize = np.dtype(dtype_np).itemsize
        count = int(math.prod(self._shape))
        nbytes = count * itemsize
        buf = (ctypes.c_char * nbytes).from_address(
            ctypes.addressof(ctypes.c_char.from_buffer(self._pool._mmap, self._offset))
        )
        arr = np.frombuffer(buf, dtype=dtype_np, count=count).reshape(self._shape)
        arr.setflags(write=False)
        return arr

    def mark_freed(self):
        self._freed = True


class TensorPool:
    """
    Pool with:
      - backing file: either /dev/shm/<name> or anonymous mmap
      - alignment and free-list allocator
      - optional mlock
      - helpers to save/load tensors with pinned staging for CUDA transfers
      - dedicated CUDA stream for non-blocking transfers
    """

    def __init__(self,
                 pool_bytes: int,
                 *,
                 name: Optional[str] = None,
                 alignment: int = 64,
                 use_dev_shm: bool = True,
                 mlock_pool: bool = False):
        if pool_bytes <= 0:
            raise ValueError("pool_bytes must be positive")
        if alignment <= 0 or not is_power_of_2(alignment):
            raise ValueError("alignment must be a positive power of two")
        if pool_bytes < alignment:
            raise ValueError("pool_bytes must be at least alignment")

        self.pool_size = int(pool_bytes)
        self.alignment = int(alignment)
        self._closed = False

        # backing: either /dev/shm/<name> (persistent until reboot) or anonymous
        self._use_dev_shm = bool(use_dev_shm) and (name is not None)
        self._path = None
        if self._use_dev_shm:
            assert name is not None
            path = f"/dev/shm/{name}"
            fd_rw = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd_rw, fcntl.LOCK_EX)
                os.ftruncate(fd_rw, self.pool_size)
            finally:
                fcntl.flock(fd_rw, fcntl.LOCK_UN)
            self._mmap = mmap.mmap(fd_rw, self.pool_size, access=mmap.ACCESS_WRITE)
            os.close(fd_rw)
            self._path = path
            log.info(f"TensorPool: using /dev/shm backing at {self._path}")
        else:
            self._mmap = mmap.mmap(-1, self.pool_size)
            log.info("TensorPool: using anonymous mmap backing")

        if mlock_pool:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(self._mmap))
            if libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(self.pool_size)) != 0:
                err = ctypes.get_errno()
                rlim = resource.getrlimit(resource.RLIMIT_MEMLOCK)
                raise OSError(err, f"mlock failed (errno {err}). RLIMIT_MEMLOCK={rlim}")

        self.free_offsets: List[Tuple[int, int]] = [(0, self.pool_size)]
        self.mapping_table: Dict[str, TensorRef] = {}
        
        # LRU tracking for eviction
        self._lru: OrderedDict[str, int] = OrderedDict()  # name -> nbytes_aligned
        self._lock = threading.RLock()  # Protect concurrent access to pool state

        self._pinned_staging: Optional[torch.Tensor] = None
        self._cuda_stream = torch.cuda.Stream() if torch.cuda.is_available() else None

    def _align_size(self, nbytes: int) -> int:
        return (nbytes + self.alignment - 1) // self.alignment * self.alignment

    def _find_free_block(self, nbytes: int) -> int:
        """Find a block, carve it out, return offset."""
        self.free_offsets.sort()
        for i, (start, size) in enumerate(self.free_offsets):
            if size >= nbytes:
                offset = start
                remaining = size - nbytes
                if remaining > 0:
                    self.free_offsets[i] = (start + nbytes, remaining)
                else:
                    self.free_offsets.pop(i)
                return offset
        raise MemoryError("Not enough memory in pool.")

    def _coalesce_free_blocks(self):
        self.free_offsets.sort()
        merged: List[Tuple[int, int]] = []
        for start, size in self.free_offsets:
            if merged and (merged[-1][0] + merged[-1][1] == start):
                prev_start, prev_size = merged[-1]
                merged[-1] = (prev_start, prev_size + size)
            else:
                merged.append((start, size))
        self.free_offsets = merged

    def _free_least_recently_used(self) -> Optional[str]:
        """
        Evict the least-recently-used tensor from the pool.
        Removes from LRU tracking and calls free_tensor (which is NOT re-entrant).
        Must be called WHILE holding self._lock.
        Returns the name of the freed tensor, or None if nothing to evict.
        """
        if not self._lru:
            return None
        # popitem(last=False) gives the first (oldest) entry in OrderedDict
        name, nbytes_aligned = self._lru.popitem(last=False)
        print(f"[LRU evict] Evicting '{name}' ({nbytes_aligned} bytes)")
        
        # free_tensor will remove from mapping_table and coalesce blocks
        # (called while holding lock, so no re-entrancy issue)
        if name in self.mapping_table:
            tref = self.mapping_table.pop(name)
            nbytes = int(math.prod(tref._shape)) * torch.empty(0, dtype=tref._dtype).element_size()
            nbytes_aligned_check = self._align_size(nbytes)
            self.free_offsets.append((tref._offset, nbytes_aligned_check))
            tref.mark_freed()
            self._coalesce_free_blocks()
            print(f"Freed tensor '{name}' ({nbytes} bytes) via LRU eviction")
            self.print_memory_state()
        
        return name

    def _ensure_pinned_staging(self, nbytes: int):
        """Ensure pinned staging CPU tensor is large enough for transfers."""
        if self._pinned_staging is None or self._pinned_staging.element_size() * self._pinned_staging.numel() < nbytes:
            nelem = (nbytes + 0)
            self._pinned_staging = torch.empty(nelem, dtype=torch.uint8, device="cpu", pin_memory=True)

    def save_tensor(self, name: str, tensor: torch.Tensor) -> TensorRef:
        """
        Save a tensor into the pool (copy). Returns a TensorRef.
        If tensor is on GPU, uses a pinned buffer + CUDA stream to perform GPU->CPU transfer
        with a single copy into the backing mmap region.
        
        If insufficient free space, evicts least-recently-used tensors until there's room.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Pool is closed")
            
            # If tensor with same name exists, free it first
            if name in self.mapping_table:
                self.free_tensor(name)

            nbytes = int(tensor.numel()) * tensor.element_size()
            nbytes_aligned = self._align_size(nbytes)
            
            # Evict LRU tensors until we have enough free space
            while True:
                free_bytes = self.get_memory_state()["free_bytes"]
                if free_bytes >= nbytes_aligned:
                    print(f"Enough free space available: {free_bytes} bytes")
                    break
                print(f"not enough free space i have {free_bytes} bytes, need {nbytes_aligned} bytes, evicting LRU")
                freed_name = self._free_least_recently_used()
                if freed_name is None:
                    # Nothing left to evict
                    raise MemoryError(
                        f"Not enough memory in pool even after evicting everything. "
                        f"Requested {nbytes_aligned} bytes, pool_size={self.pool_size}"
                    )
            
            offset = self._find_free_block(nbytes_aligned)

        # Copy data outside the lock (heavy operation)
        dest_ptr = ctypes.addressof(ctypes.c_char.from_buffer(self._mmap, offset))
        dest_buf = (ctypes.c_char * nbytes).from_address(dest_ptr)

        if tensor.device.type == "cuda":
            self._ensure_pinned_staging(nbytes)
            pinned_view = torch.empty_like(tensor, device="cpu", pin_memory=True)
            if self._cuda_stream is not None:
                with torch.cuda.stream(self._cuda_stream):
                    pinned_view.copy_(tensor, non_blocking=True)
                self._cuda_stream.synchronize()
            else:
                pinned_view.copy_(tensor, non_blocking=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

            src_np = pinned_view.numpy().view(np.uint8).reshape(-1)
            ctypes.memmove(dest_buf, src_np.ctypes.data, nbytes)

        else:
            cpu_t = tensor.detach().cpu().contiguous()
            src_np = cpu_t.numpy().view(np.uint8).reshape(-1)
            ctypes.memmove(dest_buf, src_np.ctypes.data, nbytes)

        # Update mapping_table and LRU (back under lock)
        with self._lock:
            tref = TensorRef(self, offset, tuple(tensor.shape), tensor.dtype)
            self.mapping_table[name] = tref
            
            # Mark as most-recently-used (move to end of OrderedDict)
            self._lru[name] = nbytes_aligned
            self._lru.move_to_end(name, last=True)
        
        print(f"Saved tensor '{name}' ({nbytes} bytes) at offset {offset}")
        self.print_memory_state()
        
        return tref

    def load_tensor(self, name: str, device: str | torch.device = "cpu") -> torch.Tensor:
        """
        Load a tensor from the pool into the requested device.
        If device is CUDA, uses pinned staging + dedicated CUDA stream for efficient H2D.
        Returns a fresh torch.Tensor on the requested device (copy).
        
        Marks the tensor as most-recently-used (protected from LRU eviction).
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Pool is closed")
            if name not in self.mapping_table:
                raise KeyError(f"Tensor {name} not found")
            
            tref = self.mapping_table[name]
            # Mark as most-recently-used
            if name in self._lru:
                self._lru.move_to_end(name, last=True)

            dtype_np = _TORCH2NP[tref._dtype]
            itemsize = np.dtype(dtype_np).itemsize
            count = int(math.prod(tref._shape))
            nbytes = count * itemsize

            src_ptr = ctypes.addressof(ctypes.c_char.from_buffer(self._mmap, tref._offset))
            src_buf = (ctypes.c_char * nbytes).from_address(src_ptr)
            src_np_bytes = np.frombuffer(src_buf, dtype=np.uint8, count=nbytes)

            arr = src_np_bytes.view(dtype_np).reshape(tref._shape).copy()

        print(f"load tensor '{name}' ({nbytes} bytes) at offset {tref._offset}")
        
        if isinstance(device, str):
            device = torch.device(device)
        if device.type == "cpu":
            return torch.from_numpy(arr).clone()
        else:
            pinned = torch.from_numpy(arr).pin_memory()
            out = torch.empty(tref._shape, dtype=tref._dtype, device=device)
            if self._cuda_stream is not None:
                with torch.cuda.stream(self._cuda_stream):
                    out.copy_(pinned, non_blocking=True)
                self._cuda_stream.synchronize()
            else:
                out.copy_(pinned, non_blocking=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            return out


    def free_tensor(self, name: str):
        if self._closed:
            raise RuntimeError("Pool is closed")
        if name not in self.mapping_table:
            raise KeyError(f"Tensor {name} not found")
        tref = self.mapping_table.pop(name)
        self._lru.pop(name, None)  # Remove from LRU tracking
        nbytes = int(math.prod(tref._shape)) * torch.empty(0, dtype=tref._dtype).element_size()
        nbytes_aligned = self._align_size(nbytes)
        self.free_offsets.append((tref._offset, nbytes_aligned))
        tref.mark_freed()
        self._coalesce_free_blocks()

        print(f"Freed tensor '{name}' ({nbytes} bytes)")
        self.print_memory_state()

    def close(self):
        if self._closed:
            raise RuntimeError("Pool already closed")
        if self.mapping_table:
            raise RuntimeError(f"Cannot close pool: {len(self.mapping_table)} tensors still active")
        try:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(self._mmap))
            libc.munlock(ctypes.c_void_p(addr), ctypes.c_size_t(self.pool_size))
        except Exception:
            pass
        try:
            self._mmap.close()
        except Exception:
            pass
        self._mmap = None
        self._closed = True

    def get_memory_state(self):
        """Return stats about used/free bytes in the pool."""
        used = self.pool_size - sum(size for _, size in self.free_offsets)
        free = self.pool_size - used
        return {
            "pool_size": self.pool_size,
            "used_bytes": used,
            "free_bytes": free,
            "free_blocks": list(self.free_offsets)
        }

    def print_memory_state(self):
        state = self.get_memory_state()
        print(f"[MEMORY] total={state['pool_size']:,}  used={state['used_bytes']:,}  free={state['free_bytes']:,}")
        print(f"[MEMORY] free blocks: {state['free_blocks']}")


Location = Literal["GPU", "CPU"]


class HbmDramManager:
    """
    Manages layer transfers between HBM (GPU) and DRAM (pool).
    - hbm_to_dram:   move layer from GPU to DRAM (offload / evict)
    - dram_to_hbm:   move layer from DRAM back to GPU (prefetch / restore)
    - free_from_dram: free the DRAM slot for a layer
    - get_location:  check current location ("GPU" / "CPU")
    """

    def __init__(self, pool: "TensorPool"):
        self.pool = pool
        self._location: Dict[str, Location] = {}

    def hbm_to_dram(self, layer_name: str, gpu_tensor: torch.Tensor) -> None:
        """
        Copies the layer from HBM (GPU) into the DRAM pool and updates location to CPU.
        """
        self.pool.save_tensor(layer_name, gpu_tensor)
        self._location[layer_name] = "CPU"

    def dram_to_hbm(self, layer_name: str, device: str = "cuda:0") -> torch.Tensor:
        """
        Loads the layer from DRAM back to HBM (GPU) and updates location to GPU.
        Returns the tensor on GPU.
        """
        t = self.pool.load_tensor(layer_name, device=device)
        self._location[layer_name] = "GPU"
        return t

    def free_from_dram(self, layer_name: str) -> None:
        """
        Frees the DRAM slot of the layer (if we don't need it stored anymore).
        """
        self.pool.free_tensor(layer_name)
        self._location.pop(layer_name, None)

    def get_location(self, layer_name: str) -> Optional[Location]:
        """
        Returns "GPU" / "CPU" if known, otherwise None.
        """
        return self._location.get(layer_name)


if __name__ == "__main__":
    # ---------- CLI ----------
    p = argparse.ArgumentParser("HBM<->DRAM demo using HbmDramManager")
    p.add_argument("--teammate-dir", type=str, default="/workspace/rachel_t",
                   help="The directory where the team's memory_alloc.py is located")
    p.add_argument("--pool-bytes", type=int, default= 2 * 1024**3,
                   help="The size of the pool in /dev/shm (bytes), e.g. 2GB")
    p.add_argument("--pool-name", type=str, default="kv_pool.bin",
                   help="The name of the memmap file in /dev/shm")
    p.add_argument("--shape", type=str, default="8,16",
                   help="The shape of the tensor to test, e.g. '8,16' or '1024,1024,64'")
    p.add_argument("--dtype", type=str, default="f16",
                   choices=["f16","f32","i8","i16","i32","i64","u8"],
                   help="The dtype to test")
    p.add_argument("--device", type=str, default="cuda:0",
                   help="CUDA device, e.g. cuda:0")
    p.add_argument("--name", type=str, default="L0",
                   help="Logical name for the layer under test")
    p.add_argument("--drop-original", action="store_true",
                   help="Drop the original GPU tensor after offload (for HBM savings demonstration)")
    args = p.parse_args()

    # ---------- environment ----------
    assert torch.cuda.is_available(), "CUDA not available - GPU required."
    torch.cuda.init()
    print(f"[env] torch={torch.__version__} cuda={torch.version.cuda} device={args.device}")

    # ---------- create pool in /dev/shm ----------
    try:
        pool = TensorPool(pool_bytes=args.pool_bytes, name=args.pool_name, use_dev_shm=True)
    except TypeError:
        pool = TensorPool(pool_bytes=args.pool_bytes, name=args.pool_name)
    print(f"[pool] /dev/shm/{args.pool_name} size={args.pool_bytes/1024**3:.2f}GB")

    # ---------- manager creation ----------
    mgr = HbmDramManager(pool)

    # ---------- mapping ----------
    dt_map = {
        "f16": torch.float16, "f32": torch.float32,
        "i8": torch.int8, "i16": torch.int16, "i32": torch.int32, "i64": torch.int64,
        "u8": torch.uint8
    }
    dtype = dt_map[args.dtype]
    shape = tuple(int(x) for x in args.shape.replace("x", ",").split(",") if x.strip())
    device = torch.device(args.device)

    # ---------- create GPU tensor ----------
    gpu_t = torch.randn(*shape, device=device, dtype=dtype)
    print(f"[gen] GPU tensor shape={tuple(gpu_t.shape)} dtype={gpu_t.dtype} device={gpu_t.device}")

    orig_hash = hashlib.sha256(gpu_t.detach().cpu().numpy().tobytes()).hexdigest()

    # ---------- HBM -> DRAM ----------
    t0 = time.time()
    mgr.hbm_to_dram(args.name, gpu_t)
    dt = (time.time() - t0) * 1000
    print(f"[HBM->DRAM] {args.name}: done in {dt:.2f} ms; location={mgr.get_location(args.name)}")

    if args.drop_original:
        del gpu_t
        torch.cuda.empty_cache()
        print("[HBM->DRAM] original GPU tensor dropped (empty_cache).")

    # ---------- DRAM -> HBM ----------
    t1 = time.time()
    gpu_back = mgr.dram_to_hbm(args.name, device=args.device)
    dt2 = (time.time() - t1) * 1000
    print(f"[DRAM->HBM] {args.name}: done in {dt2:.2f} ms; location={mgr.get_location(args.name)}")

    # ---------- verification ----------
    back_hash = hashlib.sha256(gpu_back.detach().cpu().numpy().tobytes()).hexdigest()
    print(f"[verify] hash equal: {back_hash == orig_hash}")

    # ---------- cleanup ----------
    mgr.free_from_dram(args.name)
    if hasattr(pool, "close"):
        try: pool.close()
        except Exception: pass
    print("[done] freed DRAM slot and closed pool (if supported).")
