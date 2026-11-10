"""Assistant/EOS masking and train/dev rejection before any GPU job."""

import json

import pytest

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from src.training.encoding import ActionCollator, encode_record
from scripts.prepare_sft_continue import prepare


@pytest.fixture
def tokenizer():
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<unk>":0,"<|im_start|>":1,"<|im_end|>":2},unk_token="<unk>"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=backend,unk_token="<unk>",pad_token="<unk>",
                                               additional_special_tokens=["<|im_start|>","<|im_end|>"])
    tok.chat_template = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}"
    return tok


def record():
    return {"id":"train-only","variant":"gold","messages":[
        {"role":"user","content":'{"action":"finish"}'},
        {"role":"assistant","content":'{"action":"finish"}'},
    ],"loss_mask":[0,1]}


def test_mask_targets_the_assistant_copy_and_its_eos_only(tokenizer):
    encoded = encode_record(record(),tokenizer)
    positive = [index for index, value in enumerate(encoded["labels"]) if value != -100]
    assert len(positive) == 2  # One content token and the assistant EOT.
    assert encoded["labels"][positive[-1]] == tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert all(value == -100 for value in encoded["labels"][:positive[0]])


def test_encoder_rejects_truncation_and_nonassistant_supervision(tokenizer):
    with pytest.raises(ValueError,match="no silent truncation"):
        encode_record(record(),tokenizer,max_length=3)
    row=record(); row["loss_mask"]=[1,1]
    with pytest.raises(ValueError,match="Only assistant"):
        encode_record(row,tokenizer)
    row["loss_mask"]=[0]
    with pytest.raises(ValueError,match="aligned loss_mask"):
        encode_record(row,tokenizer)


def test_collator_masks_padding_and_omits_metadata():
    pytest.importorskip("torch")
    batch=ActionCollator(0)([
        {"id":"a","input_ids":[1,2],"attention_mask":[1,1],"labels":[-100,2]},
        {"id":"b","input_ids":[3],"attention_mask":[1],"labels":[3]},
    ])
    assert set(batch)=={"input_ids","attention_mask","labels"}
    assert batch["labels"].tolist()==[[-100,2],[3,-100]]
    assert batch["attention_mask"].tolist()==[[1,1],[1,0]]


def test_prepare_rejects_dev_overlap_before_loading_tokenizer(tmp_path):
    train,dev,source=[tmp_path/name for name in ['train.jsonl','dev.jsonl','source.jsonl']]
    for path in [train,dev,source]:
        path.write_text(json.dumps({"id":"same"})+'\n')
    with pytest.raises(ValueError,match="Train/dev ID overlap"):
        prepare(source,train,dev,tmp_path/'unused-catalog',tmp_path/'unused-tokenizer',tmp_path/'out')
    assert not (tmp_path/'out').exists()
