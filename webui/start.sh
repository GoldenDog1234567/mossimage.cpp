#!/usr/bin/env bash
set -euo pipefail

WEBUI_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$WEBUI_DIR/.."

MOSS_PYTHON=${MOSS_PYTHON:-python3}
MOSS_DATA_DIR=${MOSS_DATA_DIR:-$HOME/moss-webui/data}
MOSS_WEBUI_HOST=${MOSS_WEBUI_HOST:-127.0.0.1}
MOSS_WEBUI_PORT=${MOSS_WEBUI_PORT:-7860}
MOSS_IDLE_UNLOAD_SECONDS=${MOSS_IDLE_UNLOAD_SECONDS:-3600}

if [[ -z ${MOSS_SERVER:-} ]]; then
    MOSS_SERVER=moss-server
    if [[ -x build/moss-server ]]; then
        MOSS_SERVER="$PWD/build/moss-server"
    fi
fi

args=(--server "$MOSS_SERVER" --data-dir "$MOSS_DATA_DIR" --host "$MOSS_WEBUI_HOST" --port "$MOSS_WEBUI_PORT"
      --idle-unload-seconds "$MOSS_IDLE_UNLOAD_SECONDS")
if [[ -n ${MOSS_COMFYUI_MODELS:-} ]]; then
    args+=(--comfyui-models "$MOSS_COMFYUI_MODELS")
fi
if [[ -n ${MOSS_MODEL_DIR:-} ]]; then
    args+=(--model-dir "$MOSS_MODEL_DIR")
fi
if [[ -n ${MOSS_CONFIG:-} ]]; then
    args+=(--config "$MOSS_CONFIG")
fi

if ! "$MOSS_PYTHON" -B -c 'import flask, PIL' >/dev/null; then
    echo "请安装 WebUI 依赖，或把 MOSS_PYTHON 指向已有环境的 Python：" >&2
    printf '  %q -m pip install -r %q\n' "$MOSS_PYTHON" "$WEBUI_DIR/requirements.txt" >&2
    exit 1
fi

exec "$MOSS_PYTHON" -B -m webui "${args[@]}" "$@"
