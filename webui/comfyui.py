"""Discover existing MOSS-Image assets in a local ComfyUI model library."""

import json
import os
from pathlib import Path
import re
from stat import S_ISREG


INSPECT_FIELDS = {"dit": "dit_file", "text_encoder": "text_encoder_file", "vae": "vae_file", "lora": "lora"}
WEIGHT_EXTENSIONS = {".safetensors", ".sft", ".gguf"}
SKIP_DIRS = {".git", "archive"}
MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_CONFIG_BYTES = 4 * 1024 * 1024
# Look for required tensor names in raw UTF-8 before building a JSON tree. A Unicode
# escape can spell any part of a key, so always take the full path for those headers.
LAYER_PROJECTION = re.compile(rb"layers[._]\d+[._]proj[._]")
HEADER_MARKERS = (
    b"video_embedder", b"text_embedder", b"time_embedding", b"shared_block_modulation",
    b"video_head_modulation", b"final_linear_video", b"embed_tokens.weight", b"bn.running_mean",
    b"mean_in", b"read.layers.0.q.A", b"\\u",
)


def directory(path):
    try:
        path = path.expanduser().resolve(strict=True)
    except RuntimeError as exc:
        raise ValueError(f"无法解析目录 {path}：{exc}") from exc
    if not path.is_dir():
        raise ValueError(f"{path} 须为目录。")
    return path


def models_root(path):
    root = directory(path)
    if (root / "folder_paths.py").is_file() and (root / "models").is_dir():
        return directory(root / "models")
    return root


def available_label(entries, label):
    name = label
    number = 2
    while name in entries:
        name = f"{label} ({number})"
        number += 1
    return name


def add_asset(entries, label, path):
    value = str(path)
    if value not in entries.values():
        entries[available_label(entries, label)] = value


def _scan_path(path):
    try:
        target = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return None  # An entry can disappear, or a symlink can be dangling or circular.
    if any(part.casefold() in SKIP_DIRS for part in target.parts):
        return None
    return target


def _tree(root, refreshing):
    """Walk linked folders once per library, preserving their visible names."""
    pending = [(root, _scan_path(root))]
    visited = set(root.parents)
    while pending:
        folder, target = pending.pop()
        if target is None or target in visited:
            continue
        visited.add(target)
        try:
            with os.scandir(target) as listing:
                entries = sorted(listing, key=lambda entry: (entry.name.casefold(), entry.name))
        except OSError as exc:
            if folder == root or (refreshing and isinstance(exc, PermissionError)):
                raise
            continue
        files = []
        children = []
        for entry in entries:
            if entry.name.casefold() in SKIP_DIRS:
                continue
            try:
                # scandir already used the real parent. Avoid a full path walk for
                # each ordinary file; junctions on Windows also require resolution.
                path = Path(entry.path)
                if entry.is_symlink() or os.name == "nt":
                    path = _scan_path(path)
                    if path is None:
                        continue
                if entry.is_dir():
                    children.append((folder / entry.name, path))
                elif Path(entry.name).suffix.lower() in WEIGHT_EXTENSIONS and entry.is_file():
                    info = path.stat() if os.name == "nt" else entry.stat()
                    if S_ISREG(info.st_mode):
                        files.append((entry.name, path, info))
            except OSError as exc:
                if refreshing and isinstance(exc, PermissionError):
                    raise
                continue
        pending.extend(reversed(children))
        yield folder, target, any(child.name == "transformer" for child, _ in children), files


def _open_nonblocking(path, flags):
    # A model can be replaced during discovery; opening a FIFO in that race must not hang startup.
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def _looks_like_bundle(path):
    config = _scan_path(path / "transformer/config.json")
    if config is None:
        return False
    try:
        with open(config, "rb", opener=_open_nonblocking) as file:
            info = os.fstat(file.fileno())
            if not S_ISREG(info.st_mode) or info.st_size > MAX_CONFIG_BYTES:
                return False
            spec = json.loads(file.read(info.st_size))
        if not (isinstance(spec, dict) and spec.get("dim") == 3072 and spec.get("text_dim") == 4096
                and spec.get("num_layers") == 42):
            return False
        for name in ("text_encoder/config.json", "tokenizer/tokenizer.json"):
            required = _scan_path(path / name)
            if required is None or not required.is_file():
                return False
        return True
    except (OSError, ValueError, RecursionError):
        return False


def _header(path):
    """Read only the safetensors header; None identifies GGUF for native inspection."""
    try:
        with open(path, "rb", opener=_open_nonblocking) as file:
            info = os.fstat(file.fileno())
            if not S_ISREG(info.st_mode) or info.st_size < 8:
                return {}
            prefix = file.read(8)
            if prefix.startswith(b"GGUF"):
                return None
            length = int.from_bytes(prefix, "little")
            if not 0 < length <= min(MAX_HEADER_BYTES, info.st_size - 8):
                return {}
            data = file.read(length)
            if len(data) != length:
                return {}
            if not LAYER_PROJECTION.search(data) and not any(key in data for key in HEADER_MARKERS):
                return {}
            header = json.loads(data)
        return header if isinstance(header, dict) else {}
    except (ValueError, RecursionError):
        return {}


def _shape(header, tensor):
    entry = header.get(tensor)
    return entry.get("shape") if isinstance(entry, dict) else None


def _snapref_bank(header, metadata, prefix):
    return (isinstance(metadata, dict) and metadata.get("format") in ("snapref-moss/1", "snapref-moss-train/1")
            and metadata.get("wiring") == "TA" and metadata.get("dim") == 3072
            and metadata.get("layers") == 42 and metadata.get("heads") == 24
            and prefix + "read.layers.0.q.A" in header)


def _is_student(header):
    for prefix in ("model.language_model.", "language_model.", "model."):
        embed = _shape(header, prefix + "embed_tokens.weight")
        if (embed in ([248320, 1024], [248320, 2048], [248320, 2560])
                and _shape(header, prefix + "norm.weight") == [embed[1]]
                and _shape(header, prefix + "layers.3.self_attn.q_norm.weight") == [256]
                and prefix + "layers.0.linear_attn.in_proj_qkv.weight" in header):
            return True
    return False


def _extension_field(header):
    # Protocol v2 has no standalone inspect verdict for these adapters.
    metadata = header.get("__metadata__")
    if not isinstance(metadata, dict):
        metadata = {}
    weight = _shape(header, "weight")
    if (metadata.get("format") in (None, "", "potatoforge_moss_encoder_projection_v1")
            and isinstance(weight, list) and len(weight) == 2 and weight[1] == 4096
            and type(weight[0]) is int and weight[0] > 0
            and all(_shape(header, name) == [weight[0]] for name in ("mean_in", "std_in"))
            and all(_shape(header, name) == [4096] for name in ("mean_out", "std_out"))):
        return "mini_encoder_projection"
    if not isinstance(metadata.get("snapref"), str):
        return None
    try:
        snap = json.loads(metadata["snapref"])
    except (ValueError, RecursionError):
        return None
    if isinstance(snap, dict) and (_snapref_bank(header, snap, "") or _snapref_bank(header, snap.get("multi"), "multi.")):
        return "snapref_adapter"
    return None


def weight_field(server, path):
    header = _header(path)
    if header is not None and not header:
        return None
    extension = _extension_field(header) if header else None
    info = server.call("inspect", {"path": str(path)})
    if extension:
        # For extensions, inspect confirms a readable safetensors container; the loader checks the selected pairing.
        return extension if info.get("tensors") else None
    if info.get("loadable"):
        return INSPECT_FIELDS.get(info.get("kind"))
    if header is not None and info.get("tensors") and _is_student(header):
        return "text_encoder_file"
    return None


def discover(assets, roots, *, refreshing=False):
    """Register bundles and enumerate weights without opening any weight files."""
    seen = set()
    for root in roots:
        for folder, resolved, transformer, files in _tree(root, refreshing):
            if not refreshing and transformer and _looks_like_bundle(resolved):
                label = root.name if folder == root else folder.relative_to(root).as_posix()
                add_asset(assets["model"], label, resolved)
            for name, path, info in files:
                if path in seen:
                    continue
                seen.add(path)
                yield (folder / name).relative_to(root).as_posix(), path, info
