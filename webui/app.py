"""HTTP interface for the independent Flask workbench."""

from ipaddress import ip_address
from pathlib import PureWindowsPath
from tempfile import SpooledTemporaryFile
from urllib.parse import urlsplit

from flask import Flask, Request, Response, abort, jsonify, render_template, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from .images import thumbnail
from .jobs import MAX_IN_FLIGHT, QueueBusy, QueueFull, ServerRejected, ServerStopped
from .options import (
    COMPONENTS, LOAD_CHOICES, MAX_LORAS, MAX_REFERENCES, MAX_SEED, MAX_UPLOAD, InputError, menu_values, parse_form,
)
from .png_metadata import MAX_METADATA_UPLOAD, MAX_METADATA_UPLOAD_MIB, read_generation


def create_app(assets, jobs, allowlist, scan=None):
    class StudioRequest(Request):
        def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
            return SpooledTemporaryFile(max_size=512 * 1024, mode="w+b", dir=jobs.work_dir)

    app = Flask(__name__)
    app.request_class = StudioRequest
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_REFERENCES * MAX_UPLOAD + 1024 * 1024,
        MAX_FORM_PARTS=2 * MAX_LORAS + 50,
    )

    @app.before_request
    def access():
        try:
            # Take the socket peer from WSGI without trusting client-supplied forwarding headers.
            peer = ip_address(request.remote_addr)
        except ValueError:
            abort(403, description="无法确认来源 IP。请直接访问工作台。")
        address = getattr(peer, "ipv4_mapped", None) or peer
        if not address.is_loopback and not any(peer in network or address in network for network in allowlist):
            abort(403, description="当前设备的 IP 不在白名单中。请在工作台的启动配置中添加该 IP 后重启。")

        # Keep browser requests bound to a literal address (or localhost), even when LAN access is allowed.
        try:
            host = urlsplit(request.host_url).hostname
            if host != "localhost":
                ip_address(host)
        except ValueError:
            abort(403, description="请用工作台的 IP 地址打开页面。")
        if request.method == "POST" and request.headers.get("X-Moss-WebUI") != "1":
            return jsonify(error="请从工作台提交，或让 API 请求携带 X-Moss-WebUI: 1。"), 403

    @app.after_request
    def response_headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def upload_limit(_error):
        if request.endpoint == "import_metadata":
            return jsonify(error=f"PNG 最大 {MAX_METADATA_UPLOAD_MIB} MiB。"), 413
        return jsonify(error="请求过大。每张参考图最大 8 MiB，每次最多 4 张。", field="references"), 413

    @app.get("/")
    def index():
        hello = jobs.hello
        available, status, progress = scan.snapshot if scan else (assets, "", "")
        return render_template(
            "studio.html", assets=available, scan_status=status, scan_progress=progress, can_refresh=scan is not None,
            components=COMPONENTS, load_choices=LOAD_CHOICES,
            caps=hello["capabilities"], probe=hello["probe"], version=hello["version"], values=menu_values(hello),
            max_loras=MAX_LORAS, max_seed=MAX_SEED, max_in_flight=MAX_IN_FLIGHT,
            max_metadata_upload_mib=MAX_METADATA_UPLOAD_MIB,
            idle_unload_seconds=jobs.idle_unload_seconds,
        )

    @app.post("/api/release")
    def release_memory():
        try:
            return jsonify(unloaded=jobs.release_memory())
        except QueueBusy as exc:
            return jsonify(error=str(exc)), 409
        except ServerRejected:
            return jsonify(error="引擎未能卸载模型，请稍后重试。"), 503
        except ServerStopped as exc:
            return jsonify(error=str(exc)), 503

    @app.get("/api/model-cache")
    def model_cache():
        if not jobs.hello["capabilities"].get("model_cache"):
            return jsonify(error="当前引擎不支持查询模型缓存，请使用新版 moss-server 重启工作台。"), 501
        try:
            status = jobs.model_cache()
        except ServerRejected:
            return jsonify(error="引擎暂时无法读取模型缓存，请稍后刷新。"), 503
        except ServerStopped:
            return jsonify(error="无法连接引擎，请检查工作台后刷新。"), 503

        # Only expose catalog labels and file names, never full server paths or job parameters.
        catalog = scan.snapshot[0] if scan else assets
        labels = {path: label for entries in catalog.values() for label, path in entries.items()}

        def name(path):
            # Accept either path separator, even when the HTTP host and engine differ.
            label = labels.get(path)
            if label and not PureWindowsPath(label).anchor:
                return label
            return PureWindowsPath(path).name

        rows = status["model_cache"]
        models = []
        fields = ("kind", "host_bytes", "vram_bytes", "resident_blocks", "total_blocks", "stream_source", "host_aux_only")
        for row in rows or []:
            item = {key: row[key] for key in fields if key in row}
            item["name"] = name(row["path"])
            item["adapters"] = [name(path) for path in row.get("adapters", ())]
            models.append(item)
        index = status.get("device")
        devices = jobs.hello["probe"].get("devices", [])
        device = next((d["name"] for d in devices if d["index"] == index), None)
        return jsonify(state=status["state"], phase=status.get("model_cache_phase"), models=None if rows is None else models,
                       model=name(status.get("model", "")), device=device, device_index=index)

    def refresh_weights(field, key):
        if not scan:
            return jsonify(error="请先配置 ComfyUI 模型目录或模型配置文件。"), 400
        try:
            result = scan.refresh(field)
        except (OSError, ValueError, ServerStopped):
            app.logger.exception("刷新 %s 列表失败", field)
            return jsonify(error="刷新失败，已保留原列表。请检查模型目录、配置和引擎状态后重试。"), 503
        if result is None:
            return jsonify(error="模型库正在扫描。若扫描结束后仍未找到新文件，请再刷新一次。"), 409
        names, errors = result
        return jsonify({key: names, "errors": errors})

    @app.post("/api/loras/refresh")
    def refresh_loras():
        if not jobs.hello["capabilities"].get("lora"):
            return jsonify(error="当前 moss-server 不支持 LoRA。"), 400
        return refresh_weights("lora", "loras")

    @app.post("/api/unets/refresh")
    def refresh_unets():
        if not jobs.hello["capabilities"].get("model_files"):
            return jsonify(error="当前 moss-server 不支持单独选择 UNet。"), 400
        return refresh_weights("dit_file", "unets")

    @app.get("/api/jobs")
    def job_list():
        return jsonify(jobs.snapshot())

    @app.post("/api/jobs")
    def enqueue():
        try:
            uploads = [file for file in request.files.getlist("references") if file.filename]
            available = scan.snapshot[0] if scan else assets
            keys = request.form.getlist("reference_ids")
            load, generate, preview_every = parse_form(request.form, len(uploads) + len(keys), available, jobs.hello)
            task_id = jobs.enqueue(request.form["model"], load, generate, preview_every, uploads, keys)
        except InputError as exc:
            return jsonify(error=str(exc), field=exc.field), 400
        except QueueFull as exc:
            return jsonify(error=str(exc)), 409
        except OSError:
            app.logger.exception("Could not store a job upload")
            return jsonify(error="无法写入任务文件；请检查工作台数据目录的权限和可用空间。"), 503
        return jsonify(id=task_id), 202

    @app.post("/api/inputs")
    def save_inputs():
        uploads = [file for file in request.files.getlist("references") if file.filename]
        if not jobs.hello["capabilities"].get("references") or not 1 <= len(uploads) <= MAX_REFERENCES:
            return jsonify(error=f"请上传 1 至 {MAX_REFERENCES} 张参考图。", field="references"), 400
        try:
            keys = jobs.images.save_inputs(uploads)
        except InputError as exc:
            return jsonify(error=str(exc), field=exc.field), 400
        except OSError:
            app.logger.exception("Could not persist reference images")
            return jsonify(error="无法保存参考图，请检查 input 目录的权限和剩余空间。", field="references"), 503
        return jsonify(keys=keys), 201

    @app.get("/api/images")
    def history():
        kind = request.args.get("kind", "output")
        if kind not in ("input", "output"):
            return jsonify(error="请选择输入或输出。"), 400
        try:
            return jsonify(jobs.images.page(kind, request.args.get("page", 1, type=int)))
        except OSError:
            return jsonify(error="无法读取图片目录，请检查权限后重试。"), 503

    @app.get("/api/images/<source>/<name>")
    def saved_image(source, name):
        try:
            path = jobs.images.path(f"{source}/{name}")
            if path is None:
                abort(404)
            if request.args.get("thumbnail") == "1":
                info = path.stat()
                return Response(thumbnail(path, info.st_mtime_ns, info.st_size), mimetype="image/png")
            if request.args.get("metadata") == "1":
                with path.open("rb") as stream:
                    return metadata_response(stream)
            return send_file(path, as_attachment=request.args.get("download") == "1", download_name=name)
        except InputError as exc:
            return jsonify(error=str(exc)), 422
        except OSError:
            abort(404)

    @app.post("/api/images/<source>/<name>/favorite")
    def favorite(source, name):
        try:
            if source == "preview":
                # The producer replaces a single preview.png. Check again after the
                # read so a concurrent step cannot be filed under the previous frame.
                version = request.args.get("v", type=int)
                path = jobs.image_path(name, preview=True, version=version) if version else None
                raw = path.read_bytes() if path else None
                if raw is None or jobs.image_path(name, preview=True, version=version) != path:
                    return jsonify(error="预览帧已更新，请查看当前图片后再收藏。"), 409
                filename = f"{name}-preview-{version}.png"
            else:
                path = jobs.images.path(f"{source}/{name}")
                if path is None:
                    return jsonify(error="找不到原图，请刷新图片历史后重试。"), 404
                filename, raw = path.name, path.read_bytes()
            filename = jobs.images.favorite(filename, raw)
        except FileNotFoundError:
            return jsonify(error="原图已不可用，请重新选择图片。"), 404
        except OSError:
            app.logger.exception("无法收藏图片")
            return jsonify(error="收藏失败，请检查 favo 目录的写入权限和磁盘空间。"), 503
        return jsonify(filename=filename)

    @app.get("/api/events")
    def events():
        source = jobs.events(scan if request.args.get("assets") == "1" else None)
        return Response(source, mimetype="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @app.post("/api/jobs/<task_id>/cancel")
    def cancel(task_id):
        status = jobs.cancel(task_id)
        if status is None:
            return jsonify(error="该任务已不在当前队列中。"), 404
        return jsonify(status=status)

    @app.get("/api/jobs/<task_id>/preview.png")
    def preview(task_id):
        path = jobs.image_path(task_id, preview=True)
        if path is not None:
            # Close the file before serving it; the next preview replaces it atomically, including on Windows.
            try:
                return Response(path.read_bytes(), mimetype="image/png")
            except OSError:
                pass
        # A preview fetch can arrive after the final frame replaced it in the queue snapshot.
        final = jobs.image_path(task_id)
        if final is not None and final.is_file():
            return send_file(final, mimetype="image/png")
        abort(404)

    @app.get("/api/jobs/<task_id>/image.png")
    def image(task_id):
        path = jobs.image_path(task_id)
        if path is None or not path.is_file():
            abort(404)
        return send_file(path, mimetype="image/png", as_attachment=request.args.get("download") == "1",
                         download_name=f"moss-{task_id}.png")

    def metadata_response(stream):
        try:
            return jsonify(metadata=read_generation(stream))
        except ValueError as exc:
            return jsonify(error=str(exc)), 422

    @app.get("/api/jobs/<task_id>/metadata")
    def job_metadata(task_id):
        path = jobs.image_path(task_id)
        if path is not None:
            try:
                with path.open("rb") as stream:
                    return metadata_response(stream)
            except OSError:
                pass
        return jsonify(error="找不到这项任务的成图。可以选择已下载的 PNG 读取。"), 404

    @app.post("/api/metadata")
    def import_metadata():
        request.max_content_length = MAX_METADATA_UPLOAD + 64 * 1024  # Multipart headers.
        request.max_form_parts = 1
        upload = request.files.get("image")
        if not upload or not upload.filename:
            return jsonify(error="请选择一张 PNG。"), 400
        if upload.stream.seek(0, 2) > MAX_METADATA_UPLOAD:
            raise RequestEntityTooLarge
        upload.stream.seek(0)
        return metadata_response(upload.stream)

    return app
