ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends bash git \
    && rm -rf /var/lib/apt/lists/*
LABEL org.rsi-framework.history-protocol="1"
LABEL org.rsi-framework.trace-protocol="1"
LABEL org.rsi-framework.tool-registry="1"
LABEL org.rsi-framework.tool-events="1"
LABEL org.rsi-framework.environment-snapshot="1"
LABEL org.rsi-framework.work-order="1"
LABEL org.rsi-framework.candidate-workspace="1"
LABEL org.rsi-framework.model-bridge="1"
LABEL org.rsi-framework.task-workspace="1"
WORKDIR /opt/rsi
COPY rsi_framework/__init__.py rsi_framework/core.py rsi_framework/tracing.py rsi_framework/tools.py rsi_framework/tool_output.py rsi_framework/_docker_worker.py rsi_framework/environment.py rsi_framework/workspace.py rsi_framework/model.py ./rsi_framework/
COPY rsi_framework/_starter_bash.py rsi_framework/task_workspace.py ./rsi_framework/
USER 65532:65532
ENTRYPOINT ["python", "-B", "-u", "-m", "rsi_framework._docker_worker"]
