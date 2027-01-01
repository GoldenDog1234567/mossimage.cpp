"""Persistent input/output library. The files themselves are the index, including pre-library results."""

from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import re
from threading import BoundedSemaphore, Lock

from PIL import Image

from .options import InputError, MAX_UPLOAD, reference_image


PAGE_SIZE = 12
_decoders = BoundedSemaphore(2)


def image_name(name, source):
    if not name or name.startswith(".") or any(c in name for c in ("/", "\\", ":", "\0")):
        return False
    return Path(name).suffix.lower() in ((".png", ".jpg", ".jpeg") if source == "input" else (".png",))


@lru_cache(maxsize=96)
def thumbnail(path, modified, size):
    # The file stamp is part of the cache key. Never decode a folder of full-resolution images at page load.
    with _decoders, path.open("rb") as stream:
        image, _ = reference_image(stream, 1)
        with image, BytesIO() as data:
            image.thumbnail((256, 256), Image.Resampling.LANCZOS)
            image.save(data, format="PNG", compress_level=2)
            return data.getvalue()


class ImageLibrary:
    def __init__(self, output):
        self.inputs = output.parent / "input"
        self.favorites = output.parent / "favo"
        self.inputs.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.folders = {"input": self.inputs, "output": output}
        legacy = output.parent / "results"
        if legacy != output and legacy.is_dir() and not legacy.is_symlink():
            self.folders["results"] = legacy
        self.writer = Lock()

    def path(self, key):
        source, _, name = key.partition("/")
        if source not in self.folders or not image_name(name, source):
            return None
        path = self.folders[source] / name
        if not path.is_symlink() and path.is_file():
            return path
        return None

    def page(self, kind, page):
        files = []
        for source, folder in self.folders.items():
            if (kind == "input") != (source == "input"):
                continue
            with os.scandir(folder) as entries:
                for item in entries:
                    if not image_name(item.name, source) or not item.is_file(follow_symlinks=False):
                        continue
                    try:
                        stamp = item.stat(follow_symlinks=False).st_mtime_ns
                    except FileNotFoundError:
                        continue
                    files.append((stamp, f"{source}/{item.name}"))
        files.sort(reverse=True)
        pages = (len(files) + PAGE_SIZE - 1) // PAGE_SIZE
        page = max(1, min(page, pages))
        start = (page - 1) * PAGE_SIZE
        return dict(page=page, pages=pages, total=len(files),
                    items=[dict(key=key, time=stamp // 1_000_000) for stamp, key in files[start:start + PAGE_SIZE]])

    def save_inputs(self, uploads, offset=0):
        # Validate the whole selection before writing any of it. Decode one image at a time.
        checked = []
        for index, upload in enumerate(uploads, offset + 1):
            raw = upload.stream.read(MAX_UPLOAD + 1)
            if len(raw) > MAX_UPLOAD:
                raise InputError("references", f"第 {index} 张参考图超过 8 MiB。")
            with _decoders:
                image, fmt = reference_image(BytesIO(raw), index)
                image.close()
            checked.append((upload.filename, fmt, raw))
        return [self._store_input(*item) for item in checked]

    def _store_input(self, filename, fmt, raw):
        base = Path(filename.replace("\\", "/")).stem
        stem = re.sub(r"[^\w. -]", "_", base)[:48].strip(" .") or "image"
        if Path(stem).is_reserved():
            stem = "_" + stem
        extension = ".png" if fmt == "PNG" else ".jpg"
        return "input/" + self._store(self.inputs, stem, extension, raw)

    def favorite(self, filename, raw):
        if not image_name(filename, "input") or self.favorites.is_symlink():
            raise OSError("无效的收藏路径。")
        self.favorites.mkdir(mode=0o700, exist_ok=True)
        path = Path(filename)
        return self._store(self.favorites, path.stem, path.suffix, raw)

    def _store(self, folder, stem, extension, raw):
        # Keep the original bytes, including alpha, EXIF and PNG metadata. Never overwrite a namesake.
        with self.writer:
            number = 0
            while True:
                name = (stem if not number else f"{stem} ({number})") + extension
                target = folder / name
                try:
                    with target.open("xb") as stream:
                        stream.write(raw)
                    break
                except FileExistsError:
                    if (not target.is_symlink() and target.is_file() and target.stat().st_size == len(raw)
                            and target.read_bytes() == raw):
                        break
                    number += 1
        return name

    def prepare(self, key, path, index):
        # Snapshot the selection when enqueuing. Replacing a source later cannot change a waiting job.
        source = self.path(key)
        if source is None:
            raise InputError("references", f"第 {index} 张参考图已找不到，请移除后重新选择。")
        with _decoders, source.open("rb") as stream:
            image, _ = reference_image(stream, index)
            with image:
                image.save(path, format="PNG", compress_level=1)
