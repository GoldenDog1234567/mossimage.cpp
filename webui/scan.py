"""Incremental ComfyUI index. Only scan operator-configured locations."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import sqlite3
from threading import Lock, Thread
from time import monotonic

from .comfyui import add_asset, available_label, discover, weight_field
from .jobs import ServerRejected, ServerStopped
from .options import ASSET_FIELDS, read_assets


LOG = logging.getLogger(__name__)
INDEX_VERSION = 1  # Bump when the WebUI's recognition rules change.
LIKELY = re.compile(r"moss|snapref|qwen[._ -]*3[._ -]*5|flux[._ -]*2.*vae", re.I)


def _priority(label):
    # Hints affect latency only. Unusually named files get exactly the same checks.
    return (not LIKELY.search(label), "lora" in label.casefold())


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _ready_status(assets):
    count = sum(len(assets[field]) for field in ASSET_FIELDS if field != "model")
    return f"模型库已就绪 · {count} 个可用权重"


@dataclass
class Weight:
    label: str
    path: Path
    identity: tuple
    field: str | None = None  # None: unchecked; empty string: not a supported weight.


class AssetScan:
    def __init__(self, assets, roots, jobs, config_path=None):
        self.started = monotonic()
        self.jobs = jobs
        self.roots = roots
        self.config_path = config_path
        self.refresh_lock = Lock()
        self.aliases = {"lora": {}, "dit_file": {}}
        self.base = assets
        self.database = jobs.cache_dir / "comfyui.sqlite3"
        self.engine = (INDEX_VERSION, jobs.hello["version"], jobs.hello["probe"].get("build_flavour"))
        self.weights = self._discover(assets)
        self.pending = [w for w in self.weights if w.field is None]
        self.errors = 0
        self.thread = None
        self.hits = len(self.weights) - len(self.pending)
        self.done = self.hits
        self._publish()
        if roots:
            print(f"ComfyUI：{len(self.weights)} 个权重，命中缓存 {self.hits} 个，"
                  f"待识别 {len(self.pending)} 个（{monotonic() - self.started:.2f} 秒）。", flush=True)

    def _discover(self, assets, *, refreshing=False):
        cached = self._read_cache() if self.roots and self.database else {}
        weights = []
        for label, path, info in discover(assets, self.roots, refreshing=refreshing):
            weight = Weight(label, path, _identity(info))
            weights.append(weight)
            stamp, field = cached.get(str(path), (None, None))
            if stamp == self._stamp(weight) and field in ("", *ASSET_FIELDS[1:]):
                weight.field = field
        return weights

    def _stamp(self, weight):
        return repr(self.engine + weight.identity)

    def _read_cache(self):
        try:
            with closing(sqlite3.connect(self.database, timeout=1)) as db:
                db.execute("CREATE TABLE IF NOT EXISTS weights (path TEXT PRIMARY KEY, stamp TEXT, field TEXT)")
                return {path: (stamp, field) for path, stamp, field in db.execute("SELECT path, stamp, field FROM weights")}
        except sqlite3.Error as exc:
            LOG.warning("无法读取模型索引，本次将重新识别：%s", exc)
            self.database = None
            return {}

    def _save(self, updates):
        if not self.database or not updates:
            return
        try:
            with closing(sqlite3.connect(self.database, timeout=1)) as db, db:
                db.executemany("INSERT OR REPLACE INTO weights (path, stamp, field) VALUES (?, ?, ?)", updates)
        except sqlite3.Error as exc:
            LOG.warning("无法保存模型索引：%s", exc)
            self.database = None

    def _publish(self, error=None):
        # Build in directory order, independent of cache hits and worker completion.
        # Don't let a same-named entry from a later root take an unresolved alias.
        assets = {key: dict(entries) for key, entries in self.base.items()}
        unresolved = set()
        for weight in self.weights:
            if weight.field is None:
                unresolved.add(weight.label)
            elif weight.field and weight.label not in unresolved:
                add_asset(assets[weight.field], weight.label, weight.path)
        total = len(self.weights)
        progress = ""
        if not self.roots:
            status = ""
        elif error:
            status = error
        elif self.done < total:
            status = "正在识别模型"
            progress = f" · {self.done} / {total}"
        elif self.errors:
            status = f"{self.errors} 个文件读取失败或正在写入，请检查文件后重启工作台。"
        else:
            status = _ready_status(assets)
        with self.jobs.changed:
            self.snapshot = (assets, status, progress)
            self.jobs.changed.notify_all()

    def start(self):
        if self.pending:
            self.thread = Thread(target=self._run, name="ComfyUI model discovery")
            self.thread.start()

    def join(self):
        if self.thread:
            self.thread.join()

    def _inspect(self, weight):
        if self.jobs.closed:
            return None
        server = self.jobs.server
        if server is None:
            raise ServerStopped("引擎暂不可用。")
        try:
            field = weight_field(server, weight.path)
            if _identity(weight.path.stat()) == weight.identity:
                return field or ""
        except (OSError, ServerRejected) as exc:
            LOG.warning("跳过 %s：%s", weight.path, exc)
        return None  # Transient read errors and concurrent replacements must not be cached.

    def _identify(self, pending):
        updates = []
        try:
            pending.sort(key=lambda w: _priority(w.label))
            # Protocol v2 permits at most two concurrent inspect calls. Bound the
            # number of outstanding futures even for very large libraries.
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="inspect") as workers:
                for start in range(0, len(pending), 128):
                    batch = pending[start:start + 128]
                    futures = {workers.submit(self._inspect, weight): weight for weight in batch}
                    for future in as_completed(futures):
                        if self.jobs.closed:
                            raise ServerStopped("工作台正在关闭。")
                        weight, result = futures[future], future.result()
                        weight.field = result or ""
                        if result is not None:
                            updates.append((str(weight.path), self._stamp(weight), result))
                        yield result is not None
                    self._save(updates)
                    updates.clear()
        finally:
            self._save(updates)

    def _run(self):
        last = monotonic()
        try:
            for ok in self._identify(self.pending):
                if not ok:
                    self.errors += 1
                self.done += 1
                if monotonic() - last >= 0.5:
                    self._publish()
                    last = monotonic()
            self._publish()
            print(f"ComfyUI：{self.snapshot[1]}（共 {monotonic() - self.started:.2f} 秒）。", flush=True)
        except Exception:
            if not self.jobs.closed:
                LOG.exception("ComfyUI 模型识别中断")
                self._publish("模型识别中断。可使用已列出的模型，请查看终端日志后重启工作台。")

    def refresh_loras(self):
        return self.refresh("lora")

    def refresh(self, field):
        # Share the two inspect slots with startup and other browsers. Never hold
        # the queue lock during a walk, disk I/O or an engine call.
        if (self.thread and self.thread.is_alive()) or not self.refresh_lock.acquire(blocking=False):
            return None
        try:
            aliases = self.aliases[field]
            base = read_assets(self.config_path, fields=(field,))
            if any(not root.is_dir() for root in self.roots):
                raise OSError("模型库目录不可用。")
            weights = self._discover(base, refreshing=True)
            errors = sum(not ok for ok in self._identify([w for w in weights if w.field is None]))
            assets, status, progress = self.snapshot
            # Reserve aliases for the lifetime of the server. If a file disappears,
            # a namesake in another root must not take over an open form's selection.
            aliases.update(assets[field])
            previous = {path: name for name, path in aliases.items()}
            entries = {}
            for label, path in base[field].items():
                if label in aliases and aliases[label] != path:
                    # A re-pointed config alias is a different selection, just like a namesake in another root.
                    label = previous.get(path) or available_label(aliases, label)
                aliases[label] = path
                entries[label] = path
            registered = set(entries.values())
            for weight in weights:
                path = str(weight.path)
                if weight.field != field or path in registered:
                    continue
                label = previous.get(path)
                if label is None:
                    label = available_label(aliases, weight.label)
                    aliases[label] = path
                entries[label] = path
            updated = {**assets, field: entries}
            if self.roots and not self.errors and self.done == len(self.weights):
                status = _ready_status(updated)
            with self.jobs.changed:
                self.snapshot = (updated, status, progress)
                self.jobs.changed.notify_all()
            return list(entries), errors
        finally:
            self.refresh_lock.release()
