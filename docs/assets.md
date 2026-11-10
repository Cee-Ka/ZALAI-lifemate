# Assets retained for Track1

- Guide: root `Zalo_AI_Track1_2026.md` (one authoritative copy).
- Dataset: `data/train`, `data/public_test`, `data/train_sub.jsonl`, `data/val.jsonl`; SDK state fixtures are opaque and accessible only through ToolEnv at inference.
- Gipformer pretrained: `models/gipformer1.5-68M-rnnt`; upstream support code/license retained under `external/gipformer`.
- Fine-tuned ASR: `reports/p2-gipformer-ft/ft-run2/best-model.pt` and `last.pt`; ONNX assets under `onnx_exported` include encoder/tokenizer dependencies.
- Reproduction: normalized train/validation manifests, FT config, ASR paired metrics and per-utterance predictions; dev FP32/INT8 caches and full200 downstream traces/results retained.
- Raw inputs: `reports/b6-gipformer-ft/{train,validation}.jsonl` + manifest used by P2 prepare script (not failed model weights).
- Agent data: `reports/track1-guide/p3/sft_train_p3.jsonl`, reported OOF transcripts and clean heldout manifests in `reports/delegation/chatgpt-next/`. OOF designation still needs lineage verification.
- Reference models supplied locally: `models/qwen2.5-3b-instruct/` and `models/agent89/`; verified SHA256 entries in `models/agent89-local-manifest.json`.
- Not supplied: target Qwen3.5 base/trained adapters and finalized vLLM/Docker.

Data/audio/models and reports are local ignored assets, not automatically transferred by a Git clone. Do not force-add protected state, private data or weights merely to share the code repository. Keep original historical manifests immutable; use explicit relocated copies for absolute audio paths.
