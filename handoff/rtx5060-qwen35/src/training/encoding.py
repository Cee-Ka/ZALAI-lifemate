"""Offline ChatML trajectory encoding shared by CPU preparation and SFT jobs."""

import json
import unicodedata

IGNORE_INDEX = -100
EOS_TOKEN = "<|im_end|>"
ACTION_NAMES = {"call_tool", "ask_missing_info", "finish"}

CANONICAL_FUZZY_PROPERTIES = {
    "alarm.create": {"label"},
    "alarm.update": {"label"},
    "banking.transfer": {"note"},
    "bike_rental.find_bikes": {"near"},
    "calculator.calculate": {"expression"},
    "calendar.create_event": {"location", "title"},
    "calendar.update_event": {"location", "title"},
    "chat_ott.send_message": {"content"},
    "door_lock.grant_guest_code": {"label"},
    "email.create_draft": {"body", "subject"},
    "email.reply": {"body"},
    "email.send": {"body", "subject"},
    "ewallet.transfer": {"note"},
    "food_delivery.place_order": {"address"},
    "home_automation.create_rule": {"title"},
    "home_security.get_camera": {"location"},
    "maps.get_route": {"destination", "origin"},
    "maps.save_place": {"label"},
    "maps.search_place": {"near"},
    "medication.add": {"name"},
    "notes.append": {"content"},
    "notes.create": {"content", "title"},
    "package_tracking.schedule_pickup": {"address"},
    "reminders.create": {"content"},
    "ride_hailing.book": {"dropoff", "pickup"},
    "ride_hailing.get_quotes": {"dropoff", "pickup"},
    "shopping_list.add": {"name"},
    "sms.send": {"content"},
    "tasks.add": {"title"},
    "video_meeting.create": {"title"},
    "weather.get_current": {"location"},
    "weather.get_forecast": {"location"},
}


def extract_fuzzy_properties(catalog: dict | None) -> dict[str, set[str]]:
    """Extract tool properties having 'x-match: fuzzy' from tools catalog."""
    if not catalog or not isinstance(catalog, dict):
        return CANONICAL_FUZZY_PROPERTIES
    fuzzy_map: dict[str, set[str]] = {}
    for app in catalog.get("apps", []):
        for tool in app.get("tools", []):
            name = tool.get("name")
            props = tool.get("parameters", {}).get("properties", {})
            for p_name, p_spec in props.items():
                if p_spec.get("x-match") == "fuzzy":
                    fuzzy_map.setdefault(name, set()).add(p_name)
    return fuzzy_map if fuzzy_map else CANONICAL_FUZZY_PROPERTIES


def encode_record(record, tokenizer, max_length=8192, catalog=None, fuzzy_weight=0.3):
    messages = record.get("messages", [])
    mask = record.get("loss_mask")
    if not messages or not isinstance(mask, list) or len(mask) != len(messages):
        raise ValueError("Nonempty messages and an aligned loss_mask are required")
    fuzzy_properties = extract_fuzzy_properties(catalog)
    normalized = []
    for message in messages:
        content = message.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        normalized.append({"role": message["role"], "content": unicodedata.normalize("NFC", content)})
    rendered = tokenizer.apply_chat_template(normalized, tokenize=False, add_generation_prompt=False)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if len(ids) > max_length:
        raise ValueError(f"{record.get('id')}: {len(ids)} tokens exceeds {max_length}; no silent truncation")
    labels = [IGNORE_INDEX] * len(ids)
    loss_weights = [0.0] * len(ids)
    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    targets = 0
    for index, (message, supervise) in enumerate(zip(normalized, mask)):
        if supervise not in (0, 1):
            raise ValueError("loss_mask entries must be 0 or 1")
        if not supervise:
            continue
        if message["role"] != "assistant":
            raise ValueError("Only assistant actions may be supervised")
        action = json.loads(message["content"])
        if not isinstance(action, dict) or action.get("action") not in ACTION_NAMES:
            raise ValueError("Supervised assistant message is not an action JSON")
        prefix = tokenizer.apply_chat_template(normalized[:index], tokenize=False,
                                               add_generation_prompt=False) if index else ""
        start = rendered.find(message["content"], len(prefix))
        if start < 0:
            raise ValueError("Cannot locate supervised content in rendered template")
        eos_at = rendered.find(EOS_TOKEN, start + len(message["content"]))
        if eos_at < 0:
            raise ValueError("Supervised action lacks a ChatML end-of-turn token")
        end = eos_at + len(EOS_TOKEN)
        positions = [pos for pos, (left, right) in enumerate(offsets) if start <= left < right <= end]
        if not positions or ids[positions[-1]] != eos_id:
            raise ValueError("Action token mask failed to include its end-of-turn token")

        # Identify spans corresponding to fuzzy arguments (Slide 29 & 30)
        fuzzy_spans = []
        if action.get("action") == "call_tool":
            tool_name = action.get("name", "")
            args = action.get("arguments", {})
            fuzzy_keys = fuzzy_properties.get(tool_name, set())
            for k in fuzzy_keys:
                if k in args and isinstance(args[k], str) and args[k]:
                    val_json = json.dumps(args[k], ensure_ascii=False)
                    key_pattern = f'"{k}":'
                    k_pos = message["content"].find(key_pattern)
                    if k_pos >= 0:
                        v_pos = message["content"].find(val_json, k_pos)
                        if v_pos >= 0:
                            abs_start = start + v_pos
                            abs_end = abs_start + len(val_json)
                            fuzzy_spans.append((abs_start, abs_end))

        for pos in positions:
            labels[pos] = ids[pos]
            left, right = offsets[pos]
            is_fuzzy = any(f_start <= left and right <= f_end for f_start, f_end in fuzzy_spans)
            loss_weights[pos] = fuzzy_weight if is_fuzzy else 1.0
        targets += 1
    if not targets:
        raise ValueError("Record has no supervised assistant actions")
    return {"id": record["id"], "variant": record.get("variant", "unknown"),
            "input_ids": ids, "attention_mask": encoded["attention_mask"],
            "labels": labels, "loss_weights": loss_weights}


class ActionCollator:
    def __init__(self, pad_id, supervised_logits=False):
        self.pad_id = pad_id
        self.supervised_logits = supervised_logits

    def __call__(self, rows):
        import torch

        width = max(len(row["input_ids"]) for row in rows)
        batch = {
            "input_ids": torch.tensor([r["input_ids"] + [self.pad_id] * (width-len(r["input_ids"])) for r in rows]),
            "attention_mask": torch.tensor([r["attention_mask"] + [0] * (width-len(r["input_ids"])) for r in rows]),
            "labels": torch.tensor([r["labels"] + [IGNORE_INDEX] * (width-len(r["input_ids"])) for r in rows]),
        }
        if "loss_weights" in rows[0]:
            batch["loss_weights"] = torch.tensor(
                [r["loss_weights"] + [0.0] * (width - len(r["loss_weights"])) for r in rows],
                dtype=torch.float32,
            )
        if self.supervised_logits:
            if len(rows) != 1:
                raise ValueError("Supervised-position logits currently require batch_size=1")
            # Position p predicts labels[p+1]. Keep the full transformer input;
            # only omit unused vocabulary projections, including masked prompts.
            positions = torch.nonzero(batch['labels'][0, 1:] != IGNORE_INDEX, as_tuple=False).flatten()
            if not positions.numel():
                raise ValueError("No supervised next-token targets")
            batch['logits_to_keep'] = positions
            batch['shift_labels'] = batch['labels'][:, positions+1]
            if "loss_weights" in batch:
                batch['shift_weights'] = batch['loss_weights'][:, positions+1]
        return batch
