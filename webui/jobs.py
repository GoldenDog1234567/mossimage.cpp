"""One moss-server process and a FIFO of browser jobs."""

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
import json
import logging
import os
import re
from pathlib import Path
from queue import Empty, Queue
import subprocess
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Condition, Lock, Thread
from time import monotonic
from uuid import uuid4

from .images import ImageLibrary


LOG = logging.getLogger(__name__)
MAX_IN_FLIGHT = 8
RECENT_JOBS = 24
TERMINAL = {"ok", "cancelled", "error"}
REPLY_TIMEOUT = 120
DEFAULT_IDLE_UNLOAD_SECONDS = 3600


class ServerStopped(RuntimeError):
    pass


class ServerRejected(RuntimeError):
    pass


class QueueFull(RuntimeError):
    pass


class QueueBusy(RuntimeError):
    pass


def error_message(message):
    return message.get("error", {}).get("message", "引擎没有提供错误详情。")[:2000]


class MossServer:
    def __init__(self, executable):
        env = os.environ.copy()
        env.pop("MOSS_WEBUI_TOKEN", None)  # Do not pass an old launcher secret to the inference process.
        # The queue owns the timer here: only it knows about pending jobs and can notify all browsers.
        env["MOSS_IDLE_UNLOAD_SECONDS"] = "0"
        self.process = subprocess.Popen(
            [executable, "--parent-pid", str(os.getpid())], env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        self.messages = Queue()
        # Blocking calls (including background file inspections) have their own
        # mailboxes. Generate events and cancellation replies stay on the job stream.
        self.replies = {}
        self.reply_lock = Lock()
        self.stopped = False
        self.write_lock = Lock()
        self.reader = Thread(target=self._read, name="moss-server stdout", daemon=True)
        self.reader.start()

    def _read(self):
        try:
            with self.process.stdout as output:
                for line in output:
                    if line.strip():
                        message = json.loads(line)
                        with self.reply_lock:
                            self.replies.get(message.get("id"), self.messages).put(message)
        except (OSError, ValueError):
            LOG.exception("moss-server stdout stopped")
        finally:
            self._wake_readers()

    def _wake_readers(self):
        with self.reply_lock:
            if not self.stopped:
                self.stopped = True
                self.messages.put(None)
                for inbox in self.replies.values():
                    inbox.put(None)

    def send(self, method, params, request_id):
        line = json.dumps(dict(id=request_id, method=method, params=params), allow_nan=False)
        with self.write_lock:
            try:
                self.process.stdin.write(line + "\n")
                self.process.stdin.flush()
            except (OSError, ValueError) as exc:
                raise ServerStopped("无法向 moss-server 发送请求。") from exc

    def receive(self, deadline=None, inbox=None):
        try:
            timeout = None if deadline is None else max(0, deadline - monotonic())
            message = (self.messages if inbox is None else inbox).get(timeout=timeout)
        except Empty as exc:
            raise ServerStopped("等待 moss-server 响应超时。") from exc
        if message is None:
            raise ServerStopped("moss-server 已退出或连接已关闭。")
        return message

    def call(self, method, params):
        request_id = uuid4().hex
        inbox = Queue()
        with self.reply_lock:
            if self.stopped:
                raise ServerStopped("moss-server 已退出或连接已关闭。")
            self.replies[request_id] = inbox
        try:
            self.send(method, params, request_id)
            deadline = monotonic() + REPLY_TIMEOUT
            reply = self.receive(deadline, inbox)
            while "event" in reply:
                reply = self.receive(deadline, inbox)
            if "error" in reply:
                raise ServerRejected(error_message(reply))
            return reply["result"]
        finally:
            with self.reply_lock:
                del self.replies[request_id]

    def disconnect(self):
        # EOF requests a normal shutdown (including cancellation). Wake the WebUI reader even if CUDA is stuck.
        with self.write_lock:
            try:
                self.process.stdin.close()
            except OSError:
                pass
        self._wake_readers()

    def close(self):
        self.disconnect()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join()


@dataclass
class Job:
    id: str
    scratch: TemporaryDirectory
    load: dict
    generate: dict
    view: dict


class JobQueue:
    def __init__(self, executable, work_dir, output_dir, cache_dir, idle_unload_seconds=DEFAULT_IDLE_UNLOAD_SECONDS):
        self.executable = executable
        self.work_dir = work_dir
        self.output_dir = output_dir
        self.images = ImageLibrary(output_dir)
        self.cache_dir = cache_dir
        self.changed = Condition()
        self.slots = BoundedSemaphore(MAX_IN_FLIGHT)
        self.jobs = {}
        self.pending = deque()
        self.recent = deque()
        self.revision = 0
        self.closed = False
        self.server = None
        self.loaded = None
        self.idle_unload_seconds = idle_unload_seconds
        self.release_request = None
        self.last_release = None

        try:
            self.hello = self._connect()
        except BaseException:
            self._drop_server()
            raise
        self.worker = Thread(target=self._work, name="MossInfer job queue")
        self.worker.start()

    def _connect(self):
        server = MossServer(self.executable)
        with self.changed:
            self.server = server
            if self.closed:
                raise ServerStopped("工作台正在关闭。")
        hello = server.call("hello", {"client": "moss-webui", "protocol_version": 2, "devices": True})
        if hello.get("protocol_version") != 2:
            raise ServerStopped("WebUI 需要 moss-server 协议 v2。")
        return hello

    def _drop_server(self):
        with self.changed:
            server, self.server = self.server, None
            self.loaded = None
        if server is not None:
            server.close()

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
            server = self.server
        if server is not None:
            server.disconnect()
        self.worker.join()

    def _notify(self):
        # Call with the condition lock held.
        self.revision += 1
        self.changed.notify_all()

    def enqueue(self, model_name, load, generate, preview_every, uploads, reference_ids=()):
        if not self.slots.acquire(blocking=False):
            raise QueueFull("任务队列已满，请等一个任务结束或取消后再提交。")
        scratch = None
        try:
            task_id = uuid4().hex
            scratch = TemporaryDirectory(prefix=f"{task_id}-", dir=self.work_dir)
            folder = Path(scratch.name)
            load["cache_dir"] = str(self.cache_dir)
            generate["output"] = str(self.output_dir / f"{task_id}.png")
            if preview_every:
                generate.update(preview_output=str(folder / "preview.png"), preview_every=preview_every)
            if uploads or reference_ids:
                keys = [*reference_ids, *self.images.save_inputs(uploads, len(reference_ids))]
                paths = []
                for index, key in enumerate(keys, 1):
                    path = folder / f"reference-{index}.png"
                    self.images.prepare(key, path, index)
                    paths.append(str(path))
                generate["references"]["images"] = paths
            view = dict(id=task_id, status="queued", model=model_name, prompt=generate["prompt"][:200],
                        width=generate["width"], height=generate["height"], steps=generate["steps"])
            with self.changed:
                if self.closed:
                    raise QueueFull("工作台正在关闭。")
                self.jobs[task_id] = Job(task_id, scratch, load, generate, view)
                self.pending.append(task_id)
                self._notify()
            return task_id
        except BaseException:
            self._release(scratch)
            raise

    def _release(self, scratch):
        try:
            if scratch is not None:
                scratch.cleanup()
        except OSError:
            LOG.exception("Could not clean job scratch directory %s", scratch.name)
        finally:
            self.slots.release()

    def _finish(self, job, status, **details):
        # Call with the condition lock held. Only terminal jobs expire from the visible history.
        job.view.update(status=status, **details)
        self.recent.append(job.id)
        if len(self.recent) > RECENT_JOBS:
            del self.jobs[self.recent.popleft()]
        self._notify()

    def cancel(self, task_id):
        with self.changed:
            job = self.jobs.get(task_id)
            if job is None:
                return None
            state = job.view["status"]
            if state in {"loading", "running"}:
                if state == "running" and self.server is not None:
                    try:
                        self.server.send("cancel", {"id": task_id}, f"cancel-{task_id}")
                    except ServerStopped:
                        # The worker will resolve the job from done or EOF.
                        pass
                job.view["status"] = "cancelling"
                self._notify()
                return "cancelling"
            if state != "queued":
                return state
            self.pending.remove(task_id)
            self._finish(job, "cancelled")
        self._release(job.scratch)
        return "cancelled"

    def snapshot(self):
        with self.changed:
            return [dict(job.view) for job in self.jobs.values()]

    def _memory_state(self):
        # Called under changed. A job submitted during unload waits for the same worker.
        if any(job.view["status"] not in TERMINAL for job in self.jobs.values()):
            return "busy"
        if self.release_request is not None:
            return "releasing"
        return self.last_release or ("ready" if self.loaded is not None else "empty")

    def model_cache(self):
        # Never wait for engine I/O with the queue locked. The status mailbox is independent
        # of the generation stream and doesn't wake the idle-unload timer.
        with self.changed:
            server = self.server
            if self.release_request is not None:
                return {"state": "releasing", "model_cache": None}
            if any(job.view["status"] == "loading" for job in self.jobs.values()):
                return {"state": "loading", "model_cache": None}
            if self.closed or server is None:
                raise ServerStopped("引擎已断开，下次生成时会重新连接。")
        return server.call("status", {"model_cache": True})

    def release_memory(self):
        with self.changed:
            if self.closed:
                raise ServerStopped("工作台正在关闭。")
            if self._memory_state() == "busy":
                raise QueueBusy("还有任务正在运行或排队，请等队列空闲后再卸载模型。")
            if self.release_request is None:
                if self.loaded is None:
                    return False
                self.release_request = Future()
                self._notify()
            request = self.release_request
        return request.result()  # Concurrent clicks share one unload. Never wait under the queue lock.

    def _unload(self, request):
        error = None
        try:
            # Full engine teardown drops pinned weights and in-memory caches too. Keep the inspector available.
            unloaded = self.server.call("unload", {})["unloaded"]
            self.loaded = None
        except ServerRejected as exc:
            error = exc
        except Exception:
            LOG.exception("卸载模型时引擎连接异常")
            self._drop_server()  # Unknown engine state: the next generation must reconnect and load.
            error = ServerStopped("引擎连接中断，已关闭推理进程。下次生成时会重新连接。")
        with self.changed:
            self.last_release = "error" if error and self.loaded is not None else "released"
            self.release_request = None
            self._notify()
        if error:
            request.set_exception(error)
        else:
            request.set_result(unloaded)

    def events(self, scan=None):
        revision = -1
        catalog = None
        memory = None
        while True:
            with self.changed:
                changed = self.changed.wait_for(
                    lambda: self.closed or revision != self.revision or (scan and catalog is not scan.snapshot),
                    timeout=15,
                )
                if self.closed:
                    return
                jobs_changed = revision != self.revision
                if jobs_changed:
                    revision = self.revision
                    snapshot = [dict(job.view) for job in self.jobs.values()]
                state = self._memory_state()
                assets_changed = scan and catalog is not scan.snapshot
                if assets_changed:
                    previous, catalog = catalog, scan.snapshot
            if jobs_changed:
                yield f"event: jobs\ndata: {json.dumps(snapshot)}\n\n"
            if state != memory:
                memory = state
                yield f"event: memory\ndata: {json.dumps(state)}\n\n"
            if assets_changed:
                assets, status, progress = catalog
                update = dict(status=status, progress=progress)
                names = {field: list(entries) for field, entries in assets.items()
                         if previous is None or (entries is not previous[0][field]
                                                 and list(entries) != list(previous[0][field]))}
                if names:
                    update["names"] = names
                yield f"event: assets\ndata: {json.dumps(update)}\n\n"
            if not changed:
                yield ": keep-alive\n\n"

    def image_path(self, task_id, *, preview=False, version=None):
        if not re.fullmatch(r"[0-9a-f]{32}", task_id):
            return None
        with self.changed:
            job = self.jobs.get(task_id)
            if job is None:
                if preview:
                    return None
                return self.images.path(f"output/{task_id}.png") or self.images.path(f"results/{task_id}.png")
            if preview:
                if version is not None and job.view.get("preview") != version:
                    return None
                path = job.generate.get("preview_output") if job.view["status"] not in TERMINAL else None
            else:
                path = job.generate["output"] if job.view["status"] == "ok" else None
            return Path(path) if path else None

    def _work(self):
        try:
            while True:
                with self.changed:
                    timeout = self.idle_unload_seconds if self.loaded is not None else None
                    if not self.changed.wait_for(lambda: self.closed or self.pending or self.release_request is not None,
                                                 timeout=timeout or None):
                        self.release_request = Future()
                        self._notify()
                    if self.closed:
                        return
                    release = self.release_request
                    if release is None:
                        self.last_release = None
                        job = self.jobs[self.pending.popleft()]
                        job.view["status"] = "loading"
                        self._notify()
                if release is not None:
                    self._unload(release)
                    continue
                try:
                    outcome = self._generate(job)
                except ServerRejected as exc:
                    outcome = dict(status="error", error=str(exc))
                except (OSError, ServerStopped) as exc:
                    self._drop_server()
                    outcome = dict(status="error", error=str(exc))
                except Exception:
                    LOG.exception("Unexpected error running job %s", job.id)
                    self._drop_server()
                    outcome = dict(status="error", error="运行出错；请查看工作台终端日志，再提交一次。")
                with self.changed:
                    self._finish(job, **outcome)
                self._release(job.scratch)
        finally:
            self._drop_server()
            with self.changed:
                if self.release_request is not None:
                    self.release_request.set_exception(ServerStopped("工作台正在关闭。"))
                    self.release_request = None
                waiting = [self.jobs[task_id] for task_id in self.pending]
                self.pending.clear()
            for job in waiting:
                self._release(job.scratch)

    def _generate(self, job):
        if self.server is None or self.server.process.poll() is not None:
            self._drop_server()
            try:
                self.hello = self._connect()
            except ServerRejected as exc:
                raise ServerStopped(str(exc)) from exc
        if self.loaded != job.load:
            try:
                self.server.call("load", job.load)
            except ServerRejected:
                # Parameter validation precedes teardown. A rejected switch can leave the old engine loaded;
                # keep it releasable, but never reuse it if engine creation failed after teardown.
                if self.loaded is not None and self.server.call("status", {})["state"] == "unloaded":
                    self.loaded = None
                raise
            self.loaded = job.load
        with self.changed:
            if self.closed or job.view["status"] == "cancelling":
                return dict(status="cancelled")
            self.server.send("generate", job.generate, job.id)
            job.view["status"] = "running"
            self._notify()

        accepted = False
        done = None
        deadline = monotonic() + REPLY_TIMEOUT
        while not accepted or done is None:
            message = self.server.receive(None if accepted else deadline)
            if message.get("id") != job.id:
                continue  # Cancel has its own id; the generate done event is the authoritative outcome.
            if "event" not in message and "error" in message:
                if message["error"].get("code") == "no_engine":
                    self.loaded = None
                raise ServerRejected(error_message(message))
            if "result" in message:
                accepted = message["result"].get("accepted") is True
            elif message.get("event") == "done":
                done = message
            else:
                self._update(job, message)
        status = done["status"]
        details = {"status": status, "warnings": done.get("warnings", [])[:8]}
        if status == "ok":
            if not Path(job.generate["output"]).is_file():
                raise ServerRejected("引擎已结束，但没有找到生成的 PNG。")
            report = done.get("report") or {}
            details["seed"] = report.get("seed_used")
            timings = report.get("timings_s") or {}
            details["elapsed_seconds"] = timings.get("total")
            phases = {key: timings[key] for key in ("load", "encode", "denoise", "decode")
                      if isinstance(timings.get(key), (float, int))}
            # Planning, reference prefill and adapter work are outside the four main phases.
            if len(phases) == 4 and isinstance(timings.get("total"), (float, int)):
                other = timings["total"] - sum(phases.values())
                if other >= 0.1:
                    phases["other"] = other
            details["timings"] = phases
            accel = report.get("accelerators") or {}
            if accel.get("step_cache_calls"):
                details["cache_reused"] = accel["step_cache_reused"]
                details["cache_calls"] = accel["step_cache_calls"]
            if accel.get("cfg_truncated_steps"):
                details["cfg_truncated_steps"] = accel["cfg_truncated_steps"]
        elif status == "error":
            details["error"] = error_message(done)
        return details

    def _update(self, job, message):
        event = message.get("event")
        with self.changed:
            if event == "progress":
                fields = ("phase", "step", "step_seconds", "total_steps", "fraction", "eta_seconds", "elapsed_seconds")
                job.view["progress"] = {key: message.get(key) for key in fields}
            elif event == "plan":
                estimate = (message.get("plan", {}).get("estimate") or {}).get("total_s")
                job.view["estimated_seconds"] = estimate
            elif event == "preview":
                job.view["preview"] = job.view.get("preview", 0) + 1
                job.view["preview_step"] = message.get("step")
            else:
                return
            self._notify()
