# Completed stages and acceptance boundary

The authoritative source is `../Zalo_AI_Track1_2026.md`. Completed local artifacts:

| Stage | Evidence | Result |
|---|---|---|
| Semantic label normalization + Gipformer P2 | reports/p2-gipformer-ft/{train,validation,manifest}.jsonl/json | train/validation manifests retained unchanged |
| Fine-tune run2 | reports/p2-gipformer-ft/ft-run2/asr-wer-eval.json | WER12.5405%, CER7.9737%,453 utterances |
| Export/inference | reports/p2-gipformer-ft/onnx_exported/ and benchmark_val/ | FP32/INT8 assets and dev caches |
| Cached downstream200 | reports/p2-gipformer-ft/downstream_fp32_lowercase/ | Mean36.8861%,State47%,ToolExact31.5%,F151.0020% |
| SFT data preparation | reports/track1-guide/p3/sft_train_p3.jsonl | 1486 rows; no completed agent adapter supplied |

Pending: independent split/OOF audit, full-schema/guard/recovery activation audit, Qwen3.5 BF16 LoRA training acceptance,3-adapter next-call vote,vLLM/SDK deployment,online200 and frozen Docker. Source/tests exist for some preparation; this does not establish model or deployment completion.

Corrections to historical Agy reports: scorer mathematical checks do not establish official BTC equivalence (fuzzy threshold unspecified); the 100% entity precision claim lacks full denominator; P0 historical39.5861% row should have State49.5%, not45%. The +1.6028pp downstream comparison combines fine-tuning and lowercase and has CI95[-4.40,+7.93]pp. It does not isolate ASR gain. No new public score is available for this snapshot.

Legacy B6 collapse checkpoint and Medium/Large/Kaggle orchestration assets were removed from this repo. Raw B6 train/validation manifests remain only because the successful P2 data-preparation script consumes them. Agent89 comparisons remain as recorded evidence, not an included deployment model.

## Cleanup-time regression finding

153 retained CPU tests passed,2 skipped,2 failed. The two train/inference prefix-parity failures reproduce in the original research tree; these are pre-existing unresolved preparation issues. Preserve tests and fix prompt option parity before new SFT. The completed ASR/result artifacts remain unchanged.
