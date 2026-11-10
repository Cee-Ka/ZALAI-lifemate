"""Small CUDA policies shared by inference and the manual training notebook."""


def cuda_compute_dtype(torch):
    # Tensor creation may emulate BF16 on older NVIDIA cards. Native arithmetic
    # requires Ampere (SM 8.x) or newer; e.g. T4 (SM 7.5) must use FP16.
    native_bf16 = (
        torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    return torch.bfloat16 if native_bf16 else torch.float16


def is_fatal_cuda_error(exc):
    message = str(exc).lower()
    return any(marker in message for marker in (
        "illegal memory access", "cudaerrorillegaladdress",
        "device-side assert", "cudaerrorassert", "unspecified launch failure",
        "cudaerrorlaunchfailure", "cudaerrorcontextisdestroyed",
        "cuda error: the context is destroyed",
        "cuda error: context is destroyed",
    ))


def merge_inference_adapter(model, enabled, component):
    """Merge dense LoRA in memory only; preserve quantized inference weights."""
    if not enabled:
        return model
    import sys

    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        print(f"{component}: skipping adapter merge for quantized base", file=sys.stderr)
        return model
    merged = model.merge_and_unload(safe_merge=True)
    print(f"{component}: dense LoRA merged in memory", file=sys.stderr)
    return merged
