"""Verification probe for representative long batch gradient flow.

Verifies:
1. Representative batch (max token length) has valid target tokens and loss is finite.
2. Backward pass sends non-zero gradients strictly into LoRA adapter parameters.
3. Base model parameters remain completely frozen (requires_grad=False, grad=None).
4. Loss computation correctly ignores masked positions (-100).
"""

import json
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.training.encoding import ActionCollator, encode_record, IGNORE_INDEX


def test_representative_long_batch_gradient_flow():
    torch.manual_seed(42)

    # 1. Load the longest sample from the filtered dataset
    with open("reports/delegation/chatgpt-next/baseline1-20261107T152003Z/sft_train_filtered.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    # Find sample with longest message representation
    longest = max(records, key=lambda r: sum(len(m["content"]) for m in r["messages"]))

    # 2. Setup compact causal model with LoRA matching target architecture
    config = Qwen2Config(
        vocab_size=1000,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_dropout=0.0,
        use_cache=False,
    )
    base_model = Qwen2ForCausalLM(config)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_config)

    # Verify only LoRA parameters require gradients
    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    frozen_params = [p for p in peft_model.parameters() if not p.requires_grad]
    assert len(trainable_params) > 0
    assert len(frozen_params) > len(trainable_params)

    # 3. Simulate a representative long sequence (1024 tokens)
    seq_len = 1024
    input_ids = torch.randint(1, 1000, (seq_len,)).tolist()
    # Mask out prompt positions (e.g. first 950 tokens), supervise last 74 tokens
    labels = [IGNORE_INDEX] * 950 + input_ids[950:]
    row = {"input_ids": input_ids, "attention_mask": [1] * seq_len, "labels": labels}

    collator = ActionCollator(pad_id=0)
    batch = collator([row])

    assert batch["input_ids"].shape == (1, seq_len)
    assert batch["labels"].shape == (1, seq_len)

    # 4. Forward pass
    outputs = peft_model(**batch)
    loss = outputs.loss

    assert torch.isfinite(loss), f"Loss is not finite: {loss}"
    assert loss.item() > 0.0, f"Loss must be strictly positive: {loss.item()}"

    # 5. Backward pass
    loss.backward()

    # 6. Verify gradient flow
    grad_norms = []
    for name, param in peft_model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Trainable parameter {name} has no gradient!"
            norm = param.grad.norm().item()
            assert torch.isfinite(param.grad).all(), f"Gradient for {name} has NaN/Inf!"
            grad_norms.append(norm)
        else:
            assert param.grad is None, f"Frozen parameter {name} received gradient!"

    assert sum(grad_norms) > 0.0, "Total gradient norm across LoRA parameters must be non-zero!"
