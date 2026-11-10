"""Local deterministic Qwen action generator."""

import time
import sys
from pathlib import Path

from src.runtime import cuda_compute_dtype, merge_inference_adapter


class TransformersActionModel:
    def __init__(self, model_path: str, adapter_path: str | None = None, max_input_tokens: int = 8192,
                 merge_adapter: bool = False, reuse_prefix_cache: bool = False,
                 agent_quantization: str = "auto"):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Local model weights not found: {model_path}")
        if adapter_path and not Path(adapter_path).exists():
            raise FileNotFoundError(f"Local adapter not found: {adapter_path}")
        if agent_quantization not in {"auto", "none", "nf4"}:
            raise ValueError(f"Invalid agent_quantization: {agent_quantization!r}. Must be 'auto', 'none', or 'nf4'.")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        is_qwen3 = "qwen3" in str(model_path).lower()
        if not is_qwen3 and (Path(model_path) / "config.json").is_file():
            try:
                import json
                cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
                is_qwen3 = "qwen3" in cfg.get("model_type", "").lower() or "qwen3" in cfg.get("_name_or_path", "").lower()
            except Exception:
                pass
        if is_qwen3:
            from src.agent.baseline import QWEN3_CHAT_TEMPLATE
            self.tokenizer.chat_template = QWEN3_CHAT_TEMPLATE
        model_kwargs = {
            "local_files_only": True,
            "trust_remote_code": False,
        }
        gpu_name = None
        compute_capability = None
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            compute_dtype = cuda_compute_dtype(torch)
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = getattr(torch.cuda.get_device_properties(0), "name", None)
            compute_capability = list(torch.cuda.get_device_capability(0))
            model_kwargs["device_map"] = {"": 0}
            model_kwargs["dtype"] = compute_dtype

            if agent_quantization == "nf4":
                should_quantize = True
            elif agent_quantization == "none":
                should_quantize = False
            else:  # "auto"
                should_quantize = vram_gb < 8.0

            if should_quantize:
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=True,
                )
        else:
            if agent_quantization == "nf4":
                raise ValueError("Explicit agent_quantization='nf4' requires CUDA; no GPU available.")
            model_kwargs["device_map"] = "cpu"
            model_kwargs["dtype"] = torch.float32

        self.requested_quantization = agent_quantization
        self.gpu_name = gpu_name
        self.compute_capability = compute_capability

        self.model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        self.parameter_count = self.model.num_parameters()
        if self.parameter_count >= 5_000_000_000:
            raise ValueError("Agent model exceeds the <5B parameter limit")

        # --- Observe loaded model state ---
        # Inspect first parameter for device and storage dtype.
        try:
            param = next(self.model.parameters())
            observed_param_dtype = str(param.dtype)
            observed_device = str(param.device)
        except Exception:
            observed_param_dtype = str(model_kwargs.get("dtype", torch.float32))
            observed_device = str(model_kwargs.get("device_map", "cpu"))

        # Determine actual quantization from loaded model state, not from request.
        is_4bit = getattr(self.model, "is_loaded_in_4bit", False) is True
        requested_nf4 = "quantization_config" in model_kwargs

        # Inspect bnb Linear4bit modules for quant_type and compute_dtype.
        bnb_compute_dtype = None
        bnb_quant_type = None
        try:
            from bitsandbytes.nn import Linear4bit
            for mod in self.model.modules():
                if isinstance(mod, Linear4bit):
                    bnb_compute_dtype = str(mod.compute_dtype) if mod.compute_dtype is not None else None
                    bnb_quant_type = getattr(mod, "quant_type", None)
                    break
        except ImportError:
            pass  # bitsandbytes not installed — no NF4 modules possible

        if is_4bit and bnb_quant_type == "nf4":
            self.actual_quantization = "nf4"
        elif is_4bit:
            # Loaded in 4-bit but unexpected quant_type
            self.actual_quantization = "nf4"  # still 4-bit
        elif requested_nf4 and not is_4bit:
            # NF4 was requested via kwargs but model did NOT load in 4-bit — inconsistent
            raise RuntimeError(
                "NF4 quantization was requested but model did not load in 4-bit mode "
                f"(is_loaded_in_4bit={is_4bit}). Check GPU/bitsandbytes compatibility."
            )
        else:
            self.actual_quantization = "none"

        self.param_dtype = observed_param_dtype
        self.device = observed_device
        # For NF4 models, compute_dtype comes from bnb module; for dense, from loaded parameters.
        self.compute_dtype = bnb_compute_dtype if bnb_compute_dtype else observed_param_dtype
        self.bnb_quant_type = bnb_quant_type

        print(
            f"Agent runtime: device={self.device}, "
            f"param_dtype={self.param_dtype}, compute_dtype={self.compute_dtype}, "
            f"NF4={self.actual_quantization == 'nf4'}, "
            f"bnb_quant_type={self.bnb_quant_type}, "
            f"GPU={self.gpu_name} (capability={self.compute_capability})",
            file=sys.stderr,
        )

        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path, is_trainable=False)
            self.model = merge_inference_adapter(self.model, merge_adapter, "Agent")
            self.actual_agent_merged = bool(
                merge_adapter
                and not getattr(self.model, "is_loaded_in_4bit", False)
                and not getattr(self.model, "is_loaded_in_8bit", False)
            )
        else:
            self.actual_agent_merged = False
        self.model.eval()
        self.max_input_tokens = min(max_input_tokens, 16384)
        self.reuse_prefix_cache = reuse_prefix_cache
        self.session_prompt_stats = []
        self.begin_sample()

    def get_prompt_summary(self) -> dict:
        if not hasattr(self, "session_prompt_stats") or not self.session_prompt_stats:
            return {"total_turns": 0, "truncated_turns": 0, "max_untruncated_tokens": 0, "mean_untruncated_tokens": 0}
        untruncated = [s["prompt_tokens_untruncated"] for s in self.session_prompt_stats]
        truncated = [s for s in self.session_prompt_stats if s.get("is_truncated", False)]
        return {
            "total_turns": len(self.session_prompt_stats),
            "truncated_turns": len(truncated),
            "max_untruncated_tokens": max(untruncated) if untruncated else 0,
            "mean_untruncated_tokens": round(sum(untruncated) / len(untruncated), 2) if untruncated else 0,
        }

    def get_runtime_info(self) -> dict:
        try:
            param = next(self.model.parameters())
            param_dtype = str(param.dtype)
            param_device = str(param.device)
        except Exception:
            param_dtype = self.param_dtype
            param_device = self.device
        return {
            "requested_quantization": self.requested_quantization,
            "actual_quantization": self.actual_quantization,
            "param_dtype": param_dtype,
            "compute_dtype": self.compute_dtype,
            "bnb_quant_type": self.bnb_quant_type,
            "device": param_device,
            "gpu_name": self.gpu_name,
            "compute_capability": self.compute_capability,
            "actual_agent_merged": self.actual_agent_merged,
        }

    def begin_sample(self):
        self.end_sample()
        self.sample_generation_stats = []

    def end_sample(self):
        self._prefix_cache = None
        self._prefix_ids = None

    def next_action(self, messages: list[dict], deadline: float) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            self.end_sample()
            raise TimeoutError("Agent generation budget exhausted before next action")
        t_start = time.monotonic()
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", truncation=True, max_length=self.max_input_tokens,
            return_dict=True,
        )
        input_len = inputs["input_ids"].shape[-1]
        is_truncated = (input_len >= self.max_input_tokens)
        untruncated_len = input_len
        if is_truncated:
            try:
                raw_inputs = self.tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_tensors="pt", truncation=False, return_dict=True,
                    max_length=self.max_input_tokens,
                )
                untruncated_len = raw_inputs["input_ids"].shape[-1]
            except Exception:
                untruncated_len = input_len
        # Keep a CPU snapshot before BatchEncoding.to replaces its tensor values.
        prompt_ids = inputs["input_ids"].clone() if self.reuse_prefix_cache else None
        cached_tokens = 0
        unpadded = bool(inputs["attention_mask"].all().item())
        if self.reuse_prefix_cache and self._prefix_cache is not None:
            prefix_len = self._prefix_ids.shape[-1]
            if (unpadded and input_len < self.max_input_tokens and prefix_len < input_len
                    and self._prefix_cache.get_seq_length() == prefix_len
                    and self.torch.equal(prompt_ids[:, :prefix_len], self._prefix_ids)):
                cached_tokens = prefix_len
            else:
                self.end_sample()
        stats = {
            "turn_index": len(self.sample_generation_stats),
            "prompt_tokens_untruncated": untruncated_len,
            "prompt_tokens": input_len,
            "is_truncated": untruncated_len > self.max_input_tokens,
            "cached_prompt_tokens": cached_tokens,
            "uncached_prompt_tokens": input_len - cached_tokens,
            "tokenize_ms": (time.monotonic() - t_start) * 1000,
        }
        self.sample_generation_stats.append(stats)
        if hasattr(self, "session_prompt_stats"):
            self.session_prompt_stats.append(stats)
        try:
            inputs = inputs.to(self.model.device)
            remaining = deadline - time.monotonic()
            if remaining <= 0.5:
                raise TimeoutError("Agent generation budget exhausted after tokenization")
            kwargs = {}
            cache_enabled = self.reuse_prefix_cache and unpadded and input_len < self.max_input_tokens
            if cache_enabled:
                kwargs["past_key_values"] = self._prefix_cache
            t_generate = time.monotonic()
            with self.torch.inference_mode():
                result = self.model.generate(
                    **inputs, max_new_tokens=192, do_sample=False,
                    max_time=max(0.1, remaining - 0.25),
                    pad_token_id=self.tokenizer.eos_token_id,
                    use_cache=True, return_dict_in_generate=cache_enabled, **kwargs,
                )
            stats["generate_ms"] = (time.monotonic() - t_generate) * 1000
            output = result.sequences if cache_enabled else result
            stats["generated_tokens"] = output.shape[-1] - input_len
            if cache_enabled:
                cache = result.past_key_values
                if cache is None or not callable(getattr(cache, "crop", None)):
                    raise RuntimeError("Agent prefix experiment requires a crop-capable KV cache")
                excess = cache.get_seq_length() - input_len
                if excess < 0:
                    raise RuntimeError("KV cache is shorter than its input prompt")
                if excess:
                    cache.crop(-excess)  # Negative means remove N trailing KV entries.
                if cache.get_seq_length() != input_len:
                    raise RuntimeError("KV cache length does not match the retained input prefix")
                self._prefix_cache, self._prefix_ids = cache, prompt_ids
            else:
                self.end_sample()
            return self.tokenizer.decode(output[0, input_len:], skip_special_tokens=True).strip()
        except Exception as exc:
            stats["error"] = type(exc).__name__
            self.end_sample()
            raise
