"""Translate the studio form into the subset of protocol v2 it exposes."""

import json
import math
from pathlib import Path

from PIL import Image, ImageOps


COMPONENTS = {
    "dit_file": "DiT",
    "text_encoder_file": "文本编码器",
    "mini_encoder_projection": "Mini Encoder 投影",
    "vae_file": "VAE",
}
ASSET_FIELDS = ("model", *COMPONENTS, "snapref_adapter", "lora")
LOAD_CHOICES = {
    "tier": ("质量档", "reference"),
    "mode": ("显存模式", "balanced"),
    "attention": ("注意力", "default"),
    "dit_direct_io": ("DiT 读取", "auto"),
    "te_host_pin": ("文本编码器锁页内存", "auto"),
}
MAX_REFERENCES = 4
MAX_UPLOAD = 8 * 1024 * 1024
MAX_LORAS = 64
MAX_SEED = (1 << 53) - 1
MAX_FLOAT = 3.4028234663852886e38
DP4A_DEVICES = {"6.1", "6.2"}
DP4A_MODES = {"q8_dp4a", "q8_dp4a_guarded"}


class InputError(ValueError):
    def __init__(self, field, message):
        super().__init__(message)
        self.field = field


def read_assets(config_path=None, *, fields=ASSET_FIELDS):
    """Read operator-supplied aliases, before adding any paths found by directory scans."""
    assets = {field: {} for field in ASSET_FIELDS}
    if config_path is None:
        return assets
    config_path = Path(config_path).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) - set(ASSET_FIELDS):
        raise ValueError(f"配置须是 JSON 对象，可用键：{', '.join(ASSET_FIELDS)}")
    for field in fields:
        entries = config.get(field, {})
        if not isinstance(entries, dict):
            raise ValueError(f"{field} 须是名称到路径的 JSON 对象。")
        for label, value in entries.items():
            if not label.strip() or not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} 中的名称和路径不能为空。")
            path = (config_path.parent / Path(value).expanduser()).resolve(strict=True)
            exists = path.is_dir() if field == "model" else path.is_file()
            if not exists:
                expected = "模型目录" if field == "model" else "文件"
                raise ValueError(f"{field}: {path} 须为{expected}。")
            assets[field][label] = str(path)
    return assets


def menu_values(hello):
    values = dict(hello["values"])
    # The studio does not provide a dataspace schedule file.
    values["sampler"] = [name for name in values["sampler"] if name != "dataspace"]
    if "attention" in values:
        devices = hello["probe"].get("devices", [])
        archs = {d.get("compute_capability") for d in devices if d["supported"]}
        if not archs.intersection(DP4A_DEVICES):
            values["attention"] = [a for a in values["attention"] if a not in DP4A_MODES]
        if archs and archs <= DP4A_DEVICES | {"6.0"}:
            values["attention"] = [a for a in values["attention"] if a in ("default", "exact") or a in DP4A_MODES]
    return values


def parse_form(form, reference_count, assets, hello):
    values = menu_values(hello)
    caps = hello["capabilities"]

    def choice(field, default, *, options=None):
        value = form.get(field, default)
        if value not in (values[field] if options is None else options):
            raise InputError(field, "请从列表中选择一项。")
        return value

    def number(field, parser, default, minimum, maximum, *, positive=False):
        try:
            value = parser(form.get(field, default))
        except (TypeError, ValueError):
            raise InputError(field, "请输入有效数字。") from None
        if not minimum <= value <= maximum or (positive and value == 0):
            lower = f"大于 {minimum:g}" if positive else f"不小于 {minimum}"
            raise InputError(field, f"请输入{lower}且不超过 {maximum} 的数字。")
        return value

    def asset(field, *, required=False, label=None):
        name = form.get(field, "") if label is None else label
        if not name and not required:
            return None
        if name not in assets[field]:
            raise InputError(field, "请选择已配置的模型或组件。")
        return assets[field][name]

    load = {"model": asset("model", required=True)}
    if form.get("attention") in DP4A_MODES and form["attention"] not in hello["values"].get("attention", ()):
        raise InputError("attention", "当前 moss-server 不支持所选的 Pascal INT8 模式，请更新引擎或选择 exact。")
    for field in LOAD_CHOICES:
        if field in values:
            load[field] = choice(field, LOAD_CHOICES[field][1])
    if form.get("device", "") != "":
        devices = [str(d["index"]) for d in hello["probe"].get("devices", []) if d["supported"]]
        load["device"] = int(choice("device", "", options=devices))
    if load.get("attention") in DP4A_MODES:
        if load.get("tier") not in ("high", "turbo"):
            raise InputError("attention", "Pascal INT8 需要 high 或 turbo 档。使用 reference 档时请选择 exact。")
        if not any(d["index"] == load.get("device", 0) and d["supported"] and d.get("compute_capability") in DP4A_DEVICES
                   for d in hello["probe"]["devices"]):
            raise InputError("device", "Pascal INT8 需要计算能力 6.1 或 6.2 的显卡。请切换设备或选择 exact。")
    for field in COMPONENTS:
        path = asset(field)
        if not path:
            continue
        capability = "mini_encoder" if field == "mini_encoder_projection" else "model_files"
        if not caps.get(capability):
            raise InputError(field, "当前 moss-server 不支持该组件。")
        load[field] = path
    if "mini_encoder_projection" in load and "text_encoder_file" not in load:
        raise InputError("text_encoder_file", "选用 Mini Encoder 投影时，请同时选择匹配的学生文本编码器。")

    # Browsers normalize multipart text fields to CRLF; keep the editor's LF in generation and PNG metadata.
    prompt = form.get("prompt", "").replace("\r\n", "\n").replace("\r", "\n")
    negative = form.get("negative_prompt", "").replace("\r\n", "\n").replace("\r", "\n")
    if not prompt.strip():
        raise InputError("prompt", "请填写提示词。")
    for field, text in (("prompt", prompt), ("negative_prompt", negative)):
        if "\0" in text or len(text) > 16_000:
            raise InputError(field, "提示词最多 16,000 字符，不能包含空字符。")
    width = number("width", int, 1024, 16, 4096)
    height = number("height", int, 1024, 16, 4096)
    for field, side in (("width", width), ("height", height)):
        if side % 16:
            raise InputError(field, "宽和高都须为 16 的倍数。")
    if width * height > 4_200_000:
        raise InputError("width", "总像素不能超过 420 万；请减小宽或高。")
    gen = dict(
        prompt=prompt, negative_prompt=negative, width=width, height=height,
        steps=number("steps", int, 50, 1, 10_000), cfg=number("cfg", float, 3, 0, MAX_FLOAT),
        shift=number("shift", float, 5, 0, MAX_FLOAT, positive=True),
        seed=number("seed", int, -1, -1, MAX_SEED), sampler=choice("sampler", "euler"),
        scheduler=choice("scheduler", "moss"), save_metadata=choice("save_metadata", "1", options=("0", "1")) == "1",
    )
    preview_every = number("preview_every", int, 5 if caps.get("preview") else 0, 0, 10_000)
    if preview_every and not caps.get("preview"):
        raise InputError("preview_every", "当前 moss-server 不支持预览。")

    if form.get("cfg_truncation", "") != "":
        fraction = number("cfg_truncation", float, 1, 0, 1)
        if fraction < 1 and gen["cfg"] != 1:
            if not caps.get("accel"):
                raise InputError("cfg_truncation", "当前 moss-server 不支持提前结束 CFG。")
            gen["cfg_truncation"] = fraction

    if form.get("step_cache") == "fbcache":
        if not caps.get("accel") or "fbcache" not in values.get("step_cache", []):
            raise InputError("step_cache", "当前 moss-server 不支持 First-Block Cache。")
        gen["step_cache"] = "fbcache"
        if form.get("step_cache_threshold", "").strip():
            gen["step_cache_threshold"] = number("step_cache_threshold", float, None, 0, 1, positive=True)
        interval = number("step_cache_full_interval", int, 0, 0, 10_000)
        if interval:
            if not caps.get("step_cache_full_interval"):
                raise InputError("step_cache_full_interval", "当前 moss-server 不支持定期完整重跑，请更新引擎或设为 0。")
            gen["step_cache_full_interval"] = interval

    loras = form.getlist("lora")
    strengths = form.getlist("lora_strength")
    if len(loras) > MAX_LORAS or len(loras) != len(strengths):
        raise InputError("lora", f"最多选择 {MAX_LORAS} 条 LoRA，每条都需要强度。")
    if loras:
        if not caps.get("lora"):
            raise InputError("lora", "当前 moss-server 不支持 LoRA。")
        gen["loras"] = []
        for label, raw in zip(loras, strengths):
            try:
                strength = float(raw)
            except ValueError:
                raise InputError("lora_strength", "请为每条 LoRA 输入有效的强度。") from None
            if not math.isfinite(strength) or abs(strength) > MAX_FLOAT:
                raise InputError("lora_strength", "LoRA 强度须为有限数值。")
            gen["loras"].append({"path": asset("lora", required=True, label=label), "strength": strength})
        if "lora_placement" in values:
            gen["lora_placement"] = choice("lora_placement", "default")

    if reference_count:
        if not caps.get("references") or reference_count > MAX_REFERENCES:
            raise InputError("references", f"当前服务须支持参考图，单个任务最多 {MAX_REFERENCES} 张。")
        gen["references"] = {"max_edge": number("reference_max_edge", int, 512, 16, 2048)}
    adapter = asset("snapref_adapter")
    if adapter:
        if not caps.get("snapref"):
            raise InputError("snapref_adapter", "当前 moss-server 不支持 SnapRef。")
        mode = choice("snapref_mode", "auto", options=values.get("snapref.mode", []))
        strength = number("snapref_strength", float, 1, 0, MAX_FLOAT)
        fidelity = number("snapref_fidelity", float, 1, 0, 1)
        if strength > 0:
            if reference_count < (2 if mode == "multi" else 1):
                raise InputError("references", "SnapRef multi 至少需要两张参考图。" if mode == "multi" else
                                 "请为 SnapRef 添加至少一张参考图。")
        snap = dict(adapter=adapter, mode=mode, strength=strength, fidelity=fidelity)
        if mode in ("character_style", "mix"):
            if not caps.get("snapref_mix"):
                raise InputError("snapref_mode", "当前 moss-server 不支持角色与风格混合，请更新引擎。")
            for field in ("character_strength", "style_strength"):
                snap[field] = number("snapref_" + field, float, 1, 0, 2)
            if mode == "mix":
                roles = form.getlist("snapref_role")
                if len(roles) != reference_count or any(role not in ("char", "style", "cs") for role in roles):
                    raise InputError("snapref_role", "请为每张参考图选择角色、风格或两者。")
                snap["mix_roles"] = ",".join(roles)
        if caps.get("snapref_mix") and mode in ("character", "character_style", "mix") and form.get("snapref_multi_character") == "1":
            snap["multi_character"] = True
        gen["snapref"] = snap

    return load, gen, preview_every


def reference_image(stream, index):
    """Validate the pixels and orientation before storage or handing a reference to the engine."""
    try:
        with Image.open(stream, formats=("PNG", "JPEG")) as source:
            width, height = source.size
            if max(width, height) > 8192 or width * height > 16_000_000:
                raise InputError("references", f"第 {index} 张参考图过大；上限为 1,600 万像素、单边 8,192 像素。")
            if source.format == "JPEG":
                ImageOps.exif_transpose(source, in_place=True)
            mode = "RGBA" if "A" in source.getbands() or "transparency" in source.info else "RGB"
            image = source.convert(mode)
            image.info.clear()
            return image, source.format
    except InputError:
        raise
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise InputError("references", f"第 {index} 张参考图无法读取，请选择有效的 PNG 或 JPEG。") from exc
