"""Real Qwen2/PEFT gradients must retain the original masked causal objective."""

import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.training.encoding import ActionCollator


@pytest.mark.parametrize('targets', [[11,12,13,40,41,42,66],[66]])
def test_selected_logits_match_full_masked_loss_and_lora_gradients(targets):
    torch.manual_seed(42)
    config=Qwen2Config(vocab_size=256,hidden_size=32,intermediate_size=64,
                      num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                      attention_dropout=0.0,use_cache=False)
    base=get_peft_model(Qwen2ForCausalLM(config),LoraConfig(
        r=2,lora_alpha=4,lora_dropout=0.0,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    with torch.no_grad():
        for value in base.parameters():
            if value.requires_grad:
                value.normal_(std=.01)
    full_model,selected_model=copy.deepcopy(base),copy.deepcopy(base)
    ids=torch.randint(1,256,(67,)).tolist()
    labels=[ids[i] if i in targets else -100 for i in range(67)]
    row={'input_ids':ids,'attention_mask':[1]*67,'labels':labels}
    full=ActionCollator(0)([row])
    selected=ActionCollator(0,supervised_logits=True)([row])
    for name in ['input_ids','attention_mask','labels']:
        assert torch.equal(full[name],selected[name])
    assert selected['logits_to_keep'].tolist()==[position-1 for position in targets]
    full_loss,selected_loss=full_model(**full).loss,selected_model(**selected).loss
    torch.testing.assert_close(full_loss,selected_loss,rtol=1e-6,atol=1e-7)
    full_loss.backward();selected_loss.backward()
    for (name,left),(other,right) in zip(full_model.named_parameters(),selected_model.named_parameters()):
        assert name==other
        if left.requires_grad:
            torch.testing.assert_close(left.grad,right.grad,rtol=1e-5,atol=1e-7)


def test_selected_projection_rejects_unsupported_batch_and_empty_shifted_targets():
    collator=ActionCollator(0,supervised_logits=True)
    row={'input_ids':[1,2,3],'attention_mask':[1,1,1],'labels':[-100,-100,3]}
    with pytest.raises(ValueError,match='batch_size=1'):
        collator([row,row])
    row['labels']=[1,-100,-100]
    with pytest.raises(ValueError,match='next-token'):
        collator([row])
