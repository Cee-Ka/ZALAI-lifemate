# Delta Specification: Schema Context Ablation

## `src/agent/baseline.py`

### `_tool_specs(item: dict, catalog: dict, transcript: str, limit: int | None = 20) -> list[dict]`
- Parameter `limit` now accepts `int | None`.
- When `limit is not None`: sort allowed tools by word overlap with transcript and select top `limit`, appending `sys.ask_missing_info` if permitted and not already in chosen tools.
- When `limit is None`: include all permitted tools in `chosen` without ranking truncation.
- Format all chosen tools using the existing compact serializer preserving `type`, `enum`, `format`, `x-ref`, and `x-match` properties.

### `initial_messages(item: dict, transcript: str, catalog: dict, history_tools: bool = False, limit: int | None = 20) -> list[dict]`
- Propagate `limit` to `_tool_specs(item, catalog, transcript, limit=limit)`.
- When `limit is None`, `_allowed(item) - detailed_names` is empty, setting `other_tools = []`.
- When `limit=20` (default), preserves 100% bit-for-bit parity with Baseline 0.

### `run_agent(..., limit: int | None = 20, ...) -> tuple[list, str]`
- Propagate `limit` to `initial_messages(..., limit=limit)`.
- Record `limit` in `sample_trace.schema_config = {"limit": limit}`.
