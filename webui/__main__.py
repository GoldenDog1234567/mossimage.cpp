"""Run the Flask studio independently of the C++ build."""

import argparse
from ipaddress import ip_address, ip_network
import os
from pathlib import Path
import re
import signal

from .app import create_app
from .comfyui import add_asset, directory, models_root
from .jobs import DEFAULT_IDLE_UNLOAD_SECONDS, JobQueue, ServerRejected, ServerStopped
from .options import read_assets
from .scan import AssetScan


def stop(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description="MossInfer Flask WebUI")
    parser.add_argument("--server", default="moss-server", help="moss-server executable (default: on PATH)")
    parser.add_argument("--config", type=Path, help="JSON file listing model/adapter paths")
    parser.add_argument("--comfyui-models", type=Path, action="append", default=[],
                        help="scan a ComfyUI models folder or installation directory (repeatable)")
    parser.add_argument("--model-dir", type=Path, action="append", default=[],
                        help="MOSS-Image bundle with tokenizer and configs (repeatable)")
    parser.add_argument("--data-dir", required=True, type=Path, help="directory for input, output, scratch files and caches")
    parser.add_argument("--host", default="127.0.0.1", help="listen address (use 0.0.0.0 for LAN)")
    parser.add_argument("--port", default=7860, type=int, help="HTTP port (default: 7860)")
    parser.add_argument("--idle-unload-seconds", type=int, default=DEFAULT_IDLE_UNLOAD_SECONDS,
                        help="Unload the model after this many idle seconds (default: %(default)s, 0 disables)")
    parser.add_argument("--allow-ip", type=ip_network, action="append", default=[],
                        help="allow a client IP address or CIDR network (repeatable; loopback is always allowed)")
    args = parser.parse_args()
    entries = re.split(r"[,\s]+", os.environ.get("MOSS_WEBUI_ALLOWLIST", "").strip())
    try:
        allowlist = args.allow_ip + [ip_network(entry) for entry in entries if entry]
    except ValueError as exc:
        parser.error(f"MOSS_WEBUI_ALLOWLIST: {exc}")
    try:
        loopback = ip_address(args.host).is_loopback
    except ValueError:
        loopback = args.host == "localhost"
    if not loopback and not allowlist:
        parser.error("非回环监听需要白名单：请设置 MOSS_WEBUI_ALLOWLIST，或传入 --allow-ip。")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    if not 0 <= args.idle_unload_seconds <= 86400:
        parser.error("--idle-unload-seconds must be between 0 and 86400.")
    if not (args.config or args.comfyui_models or args.model_dir):
        parser.error("Specify --comfyui-models, --config or --model-dir.")

    signal.signal(signal.SIGTERM, stop)
    jobs = None
    scan = None
    try:
        assets = read_assets(args.config)
        roots = list(dict.fromkeys(models_root(path) for path in args.comfyui_models))
        for path in args.model_dir:
            path = directory(path)
            add_asset(assets["model"], path.name, path)
        if not (assets["model"] or roots):
            raise ValueError("请在 --config 的 model 中登记 MOSS-Image bundle，或用 --model-dir 指定。")
        data = args.data_dir.expanduser().resolve()
        work, output, cache = (data / name for name in ("work", "output", "cache"))
        for folder in (work, output, cache):
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        executable = str(args.server)
        if os.path.dirname(executable):
            executable = str(Path(executable).expanduser().resolve(strict=True))
        jobs = JobQueue(executable, work, output, cache, args.idle_unload_seconds)
        if roots and not jobs.hello["capabilities"].get("inspect"):
            raise ValueError("扫描 ComfyUI 模型目录需要支持 inspect 的 moss-server。")
        if roots or args.config:
            scan = AssetScan(assets, roots, jobs, args.config)
        if not assets["model"]:
            raise ValueError("未找到 MOSS-Image bundle。请通过 --model-dir 指定含 tokenizer 和模型配置的目录。")
        app = create_app(assets, jobs, allowlist, scan)
        if scan:
            scan.start()
        app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)
    except (OSError, ValueError, ServerRejected, ServerStopped) as exc:
        parser.exit(1, f"MossInfer WebUI: {exc}\n")
    except KeyboardInterrupt:
        pass
    finally:
        if jobs is not None:
            jobs.close()
        if scan is not None:
            scan.join()


if __name__ == "__main__":
    main()
