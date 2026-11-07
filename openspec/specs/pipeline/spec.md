# Specification: 5-Layer Agentic Pipeline

## Capability: `pipeline`
An end-to-end multi-turn voice-to-tool-calling pipeline for Vietnamese smart assistant requests.

### Layer 1: Audio Preprocessing & ASR
- **Requirement 1.1**: Resample input audio to 16kHz mono.
- **Requirement 1.2**: Apply lightweight Voice Activity Detection (VAD) to trim leading/trailing silence (> 1.5s).
- **Requirement 1.3**: Transcribe speech using fine-tuned `PhoWhisper-large` or `PhoWhisper-medium` with `beam_size = 1` for speed.
- **Requirement 1.4**: If ground truth transcript is already available (training/validation mode), bypass ASR or inject ASR-simulated noise for robust fine-tuning.

### Layer 2: Inverse Text Normalization (ITN) & NFC
- **Requirement 2.1**: Normalize all transcription text into Unicode NFC format via `unicodedata.normalize('NFC', text)`.
- **Requirement 2.2**: Convert spoken Vietnamese numbers (e.g., "hai mươi sáu" -> 26).
- **Requirement 2.3**: Normalize currency mentions (e.g., "năm trăm nghìn" -> 500000).
- **Requirement 2.4**: Parse temporal expressions ("mai", "tối nay", "thứ hai tuần sau") against `current_time` from sample context into ISO-8601 strings.

### Layer 3: Dynamic Context & Few-Shot Builder
- **Requirement 3.1**: Filter installed apps and allowed tools from `sample["context"]["installed_apps"]`.
- **Requirement 3.2**: Retrieve 2–3 closest few-shot demonstrations from `train.jsonl` using character n-gram TF-IDF similarity.
- **Requirement 3.3**: Construct ChatML system and user prompt with fixed tool ordering to enable vLLM Prefix Caching.

### Layer 4: Multi-Turn Agentic Loop
- **Requirement 4.1**: Initialize `ToolEnv(split, item["id"], root=ROOT)`.
- **Requirement 4.2**: Execute multi-turn loop (max 6 iterations) with greedy decoding (`temperature = 0.0`).
- **Requirement 4.3**: Parse model output for JSON tool calls. If model emits finished conversational response or empty tool call `[]`, terminate loop.
- **Requirement 4.4**: Feed tool results back into the conversation context as tool observation turns.

### Layer 5: Guard & State Capture
- **Requirement 5.1**: Pass all planned tool calls through `SchemaGuard` before calling `env.call()`.
- **Requirement 5.2**: Upon completion or timeout, call `env.get_tool_calls()` and `env.get_state_hash()`.
- **Requirement 5.3**: Format output line as `{"id": id, "tool_calls": calls, "state_hash": hash}`.
