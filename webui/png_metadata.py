"""Read the native mossinfer.generation/1 record from a saved PNG."""

import json

from PIL import Image


MAX_METADATA_UPLOAD_MIB = 32
MAX_METADATA_UPLOAD = MAX_METADATA_UPLOAD_MIB * 1024 * 1024
MAX_GENERATION_TEXT = 512 * 1024


def read_generation(stream):
    try:
        # MossInfer writes the generation chunk before IDAT, so the pixels do not need decoding.
        with Image.open(stream, formats=("PNG",)) as image:
            encoded = image.info.get("generation")
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取 PNG，请选择一张有效的成图。") from exc
    if encoded is None:
        return None
    try:
        if not isinstance(encoded, str) or len(encoded) > MAX_GENERATION_TEXT:
            raise ValueError("invalid generation chunk")
        record = json.loads(encoded)
        if not isinstance(record, dict) or record.get("schema") != "mossinfer.generation/1":
            raise ValueError("unknown generation schema")
        prompt = record.pop("prompt", None)
        negative_prompt = record.pop("negative_prompt", None)
        if any(text is not None and not isinstance(text, str) for text in (prompt, negative_prompt)):
            raise ValueError("invalid prompt")
        # Break at top-level fields only: heavily nested uploaded JSON cannot amplify the formatting size.
        settings = ",\n".join(
            f"  {json.dumps(key, ensure_ascii=False)}: {json.dumps(value, ensure_ascii=False, allow_nan=False)}"
            for key, value in record.items()
        )
        return dict(prompt=prompt, negative_prompt=negative_prompt, settings="{\n" + settings + "\n}")
    except (ValueError, RecursionError) as exc:
        raise ValueError("这张 PNG 的 MossInfer 生成元数据格式无效。") from exc
