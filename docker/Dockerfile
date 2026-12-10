# LifeMate Final V4 private-test image (Zalo AI Challenge 2026, Track 1):
#   /code/predict.sh  /code/flags.sh  /code/README.md  /code/requirements.txt  /code/src/lifemate
#   /code/models/{llm_base,llm-lora-v4,asr-gipformer}  /code/predict_notebook.ipynb  /code/start_jupyter.sh
#   /code/training_code
#   /code/configs/final_v4.sh (sourced by flags.sh)
# Build with docker/build.sh after restoring or staging models/ + outputs/final_v4/zalai_v4_sg1_stage/.
# Scoring command:
#   docker run --rm --gpus '"device=0"' --network none -v /path/to/data:/data:ro -v /path/to/result:/result zac2026_lifemate_zalai:v1 bash /code/predict.sh
# Base image: vLLM 0.32.0 (loads Qwen3.5 and runs on A30/A100/L4/RTX 5090), CUDA <= 13.2.
FROM vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34
ENTRYPOINT []
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_CACHE_DIR=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false \
    PYTHONHASHSEED=0 PYTHONPATH=/code/src TZ=Asia/Ho_Chi_Minh
WORKDIR /code
COPY docker/requirements.txt /code/requirements.txt
# The pinned base contains an unused newer exporter whose SDK requirement conflicts with its LMCache stack.
RUN python3 -m pip uninstall -y opentelemetry-exporter-otlp-common \
    && python3 -m pip install --no-cache-dir -r /code/requirements.txt && python3 -m pip check
# Weights first, so code changes do not invalidate their layers.
ARG BASE_MODEL=outputs/final_v4/zalai_v4_sg1_stage/llm_base
ARG RELEASE=outputs/final_v4/zalai_v4_sg1_stage/models
ARG LIFEMATE_SCHEMA_GUIDANCE=1
COPY ${BASE_MODEL}/ /code/models/llm_base/
COPY ${RELEASE}/ /code/models/
COPY pyproject.toml README.md /code/training_code/
COPY configs/ /code/training_code/configs/
COPY scripts/ /code/training_code/scripts/
COPY src/ /code/training_code/src/
COPY configs/final_v4.sh /code/configs/final_v4.sh
COPY docker/README.md docker/predict.sh docker/flags.sh docker/start_jupyter.sh docker/predict_notebook.ipynb /code/
COPY src/lifemate /code/src/lifemate
ENV LIFEMATE_SUBMISSION_CONFIG=v4 \
    LIFEMATE_SCHEMA_GUIDANCE=${LIFEMATE_SCHEMA_GUIDANCE}
RUN chmod +x /code/predict.sh /code/start_jupyter.sh \
    && case "${LIFEMATE_SCHEMA_GUIDANCE}" in 0|1) ;; *) echo "invalid LIFEMATE_SCHEMA_GUIDANCE: ${LIFEMATE_SCHEMA_GUIDANCE}" >&2; exit 1 ;; esac \
    && python3 -c "import sherpa_onnx, soundfile, jupyterlab, lifemate.docker_predict, lifemate.schema_guidance, lifemate.agent; lifemate.agent.prompt_for('E1P')"
CMD ["bash", "/code/predict.sh"]
