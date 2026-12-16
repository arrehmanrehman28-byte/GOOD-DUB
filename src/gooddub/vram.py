"""Sequential heavy-model residency for the free T4 envelope."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
from typing import Any, Callable, Iterator

from .config import T4


def assert_t4_runtime(torch_module: Any) -> bool:
    cuda = torch_module.cuda
    if not cuda.is_available():
        raise RuntimeError("real-t4 profile requires a visible CUDA GPU")
    # Identity check first: the GPU must be Turing-class (T4). Doing this before the bf16
    # check keeps the error message truthful for non-Turing GPUs (Ampere+ would otherwise
    # be rejected with a confusing bf16 complaint).
    capability = getattr(cuda, "get_device_capability", None)
    if callable(capability):
        actual = tuple(capability(0))
        if actual != T4["compute_capability"]:
            raise RuntimeError(
                f"expected T4 compute capability {T4['compute_capability']}, got {actual}; "
                "use Runtime > Change runtime type > T4 GPU"
            )
    # bf16 law: forbidden on the T4 profile. torch's is_bf16_supported() defaults to
    # including_emulation=True, which is True on a genuine T4 (software emulation, no
    # native bf16) — so the hardware-only query is what must be checked, or every real
    # T4 would be rejected by our own guard.
    bf16_supported = getattr(cuda, "is_bf16_supported", None)
    if callable(bf16_supported):
        try:
            hardware_bf16 = bool(bf16_supported(including_emulation=False))
        except TypeError:
            hardware_bf16 = bool(bf16_supported())
        if hardware_bf16:
            raise RuntimeError("bf16 is forbidden on Turing T4; the T4 profile is fp16-only")
    if importlib.util.find_spec("flash_attn") is not None:
        raise RuntimeError("flash-attn is forbidden on the T4 profile; use SDPA")
    backends_cuda = getattr(getattr(torch_module, "backends", None), "cuda", None)
    flash_check = getattr(backends_cuda, "is_flash_attention_available", None)
    enable_flash_sdp = getattr(backends_cuda, "enable_flash_sdp", None)
    if callable(enable_flash_sdp):
        # torch's is_flash_attention_available() reports a BUILD-TIME flag ("built with
        # FlashAttention") — True on every CUDA build incl. Colab's, regardless of GPU.
        # The T4 law is therefore enforced, not detected: disable the flash SDP backend
        # process-wide (SDPA then uses mem-efficient/math kernels) and require the
        # off-state to hold.
        enable_flash_sdp(False)
        flag_reader = getattr(backends_cuda, "flash_sdp_enabled", None)
        if callable(flag_reader) and bool(flag_reader()):
            raise RuntimeError(
                "could not disable the PyTorch flash-attention SDP backend; "
                "the T4 profile forbids flash-attention"
            )
    elif callable(flash_check) and bool(flash_check()):
        raise RuntimeError("PyTorch flash-attention backend is active; use SDPA")
    return True


def verify_fp16(model: Any, torch_module: Any) -> None:
    tensors = []
    parameters = getattr(model, "parameters", None)
    buffers = getattr(model, "buffers", None)
    if callable(parameters):
        tensors.extend(parameters())
    if callable(buffers):
        tensors.extend(buffers())
    for tensor in tensors:
        is_float = getattr(tensor, "is_floating_point", None)
        if callable(is_float) and is_float() and tensor.dtype != torch_module.float16:
            raise RuntimeError(f"T4 requires fp16 model tensors, found {tensor.dtype}")
        if not callable(is_float) and getattr(tensor, "dtype", None) not in (None, torch_module.float16):
            raise RuntimeError(f"T4 requires fp16 model tensors, found {tensor.dtype}")


def cast_conditionals_fp16(conds: Any, torch_module: Any) -> Any:
    def cast(value: Any) -> Any:
        if hasattr(value, "to") and hasattr(value, "dtype"):
            try:
                return value.to(dtype=torch_module.float16)
            except TypeError:
                return value
        if isinstance(value, dict):
            return {key: cast(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cast(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cast(item) for item in value)
        return value

    return cast(conds)


def inference_context(torch_module: Any | None) -> Iterator[None]:
    if torch_module is None:
        yield
        return
    with torch_module.inference_mode():
        yield


class VRAMManager:
    def __init__(self, torch_module: Any | None = None, unload_hook: Callable[[str], None] | None = None):
        self.torch = torch_module
        self.unload_hook = unload_hook
        self._objects: dict[str, Any] = {}
        self._heavy: dict[str, bool] = {}
        self._heavy_name: str | None = None

    def get(self, name: str) -> Any | None:
        return self._objects.get(name)

    def acquire(self, name: str, factory: Callable[[], Any], heavy: bool = True) -> Any:
        if name in self._objects:
            return self._objects[name]
        if heavy and self._heavy_name is not None and self._heavy_name != name:
            self.release(self._heavy_name)
        obj = factory()
        self._objects[name] = obj
        self._heavy[name] = heavy
        if heavy:
            self._heavy_name = name
        return obj

    def release(self, name: str) -> None:
        if name not in self._objects:
            return
        if self.unload_hook is not None:
            self.unload_hook(name)
        del self._objects[name]
        was_heavy = self._heavy.pop(name, False)
        if was_heavy and self._heavy_name == name:
            self._heavy_name = None
        gc.collect()
        cuda = getattr(self.torch, "cuda", None) if self.torch is not None else None
        if cuda is not None and callable(getattr(cuda, "empty_cache", None)):
            cuda.empty_cache()

    def unload_all(self) -> None:
        for name in list(self._objects):
            self.release(name)

    @contextlib.contextmanager
    def phase(self, name: str, factory: Callable[[], Any], heavy: bool = True) -> Iterator[Any]:
        obj = self.acquire(name, factory, heavy=heavy)
        try:
            yield obj
        finally:
            if heavy:
                self.release(name)
