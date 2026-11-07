# Specification: Schema & Timeout Guard Layer

## Capability: `guard`
Defensive boundary protecting `ToolEnv` from illegal calls, malformed arguments, type mismatches, and runaway execution latencies.

### 1. Schema Validation & Type Coercion
- **Requirement 1.1**: Call `env.validate(tool_name, arguments)` before `env.call()`.
- **Requirement 1.2**: Auto-coerce numeric arguments (e.g. string `"26"` or `"26.0"` to integer `26` when schema specifies `type: "integer"`).
- **Requirement 1.3**: Validate enum constraints. If model produces slightly misspelled enum values, fuzzy match against valid enum members defined in the tool schema.
- **Requirement 1.4**: If tool requires mandatory parameter `x-ref` from other apps (e.g. `contact_id`), verify against recent tool results or context before failing.

### 2. Edge & Fallback Handling
- **Requirement 2.1**: When mandatory arguments cannot be grounded or inferred, transform call into `sys.ask_missing_info` with `{"tool_name": "...", "params": [...]}`.
- **Requirement 2.2**: When user intent is purely chit-chat or outside of all installed app tools, do not invoke random tools; return empty tool call array `[]`.

### 3. Execution Timeout Guard
- **Requirement 3.1**: Measure wall-clock time per sample.
- **Requirement 3.2**: If elapsed time reaches 24.5 seconds, immediately abort the agent inference loop.
- **Requirement 3.3**: Retrieve whatever state and tool calls were already successfully committed via `env.get_tool_calls()` and `env.get_state_hash()` and emit safe submission record.
