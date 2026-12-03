"""Transcribe restored screen images with the Gemini vision API."""

from __future__ import annotations

import logging
import os
import time
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

DEFAULT_MODEL = "gemini-2.5-flash"
MAX_IMAGE_BYTES = 4_500_000
MAX_SIDES = (10_000, 2560, 2048, 1600, 1280)
RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 4


class OCRError(Exception):
    """Transcription failed or is not configured."""


def transcribe(
    enhanced_path: Path | str,
    sharpest_path: Path | str,
    second_sharpest_path: Path | str | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    """Send the restored image and the sharpest raw frames in one request.

    The restored image is the primary reading. The raw frames let the model
    check glyph shapes against pixels the enhancer has not touched.
    """

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise OCRError(
            "google-genai is not installed. From the project directory, run: pip install -r requirements.txt"
        ) from exc

    model = (model or "").strip()
    if not model:
        raise OCRError("Pass a Gemini model id, for example gemini-2.5-flash or gemini-2.5-pro.")

    enhanced = Path(enhanced_path)
    sharpest = Path(sharpest_path)
    second = None if second_sharpest_path is None else Path(second_sharpest_path)
    for path in (enhanced, sharpest, second):
        if path is not None and not path.is_file():
            raise OCRError(f"OCR input image is missing: {path}")

    api_key = os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise OCRError(
            "GEMINI_API_KEY is not set. Set it to your Gemini API key, or rerun with --skip-ocr "
            "to keep the restored images on this machine."
        )

    contents: list = [_prompt(second is not None)]
    labeled = [
        ("FINAL RESTORED IMAGE", enhanced),
        ("SHARPEST RAW FRAME", sharpest),
    ]
    if second is not None:
        labeled.append(("SECOND-SHARPEST RAW FRAME", second))
    for label, path in labeled:
        data = _image_bytes(path)
        logger.info("Attaching %s (%d KB) for %s.", path.name, max(1, len(data) // 1024), model)
        contents.append(f"{label}:")
        contents.append(types.Part.from_bytes(data=data, mime_type="image/png"))

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(temperature=0.1, max_output_tokens=8192)
    try:
        response = _generate_with_retries(client, model, contents, config)
    except OCRError:
        raise
    except Exception as exc:
        raise OCRError(f"Gemini request failed: {exc}") from exc
    return _response_text(response)


def _prompt(has_second_raw: bool) -> str:
    image_lines = [
        "1. FINAL RESTORED IMAGE. Glare-suppressed multi-frame stack after illumination correction and contrast enhancement. Prefer this image when looking for faint strokes and washed-out symbols.",
        "2. SHARPEST RAW FRAME. Unaltered pixels from the least motion-blurred video frame. Use it to check glyph shapes and to reject restoration artifacts.",
    ]
    if has_second_raw:
        image_lines.append(
            "3. SECOND-SHARPEST RAW FRAME. A second unaltered frame of the same screen. Use it when the restored image and the sharpest frame disagree."
        )
    images = "\n".join(image_lines)
    return f"""You are transcribing a handheld video frame of a smartphone or monitor screen. The pictures show the same content. Glare, motion blur, or blown-out highlights may hide parts of the text.

The attached images are in this order:
{images}

Transcribe the screen into GitHub-flavored Markdown.

- Transcribe every visible heading, paragraph, list, table, caption, code line, number, and symbol, in reading order.
- Reconstruct a partially washed-out word or mathematical symbol when the remaining shape and the surrounding context support one reading. Use the raw frames to confirm strokes that the restoration may have thickened or broken.
- Format inline mathematics as $...$ and display equations as $$...$$. Use standard LaTeX.
- Put source code in fenced code blocks when the screen shows code.
- Mark a low-confidence token by placing [?] immediately after it, for example: theorem[?] or $\\alpha[?]$.
- When a span cannot be read, write [illegible] in its place.
- Do not add commentary, descriptions of the photos, or text that none of the images support.
- Output only the transcription.
"""


def _image_bytes(path: Path) -> bytes:
    """Keep small images intact. Shrink anything that would blow the inline request limit."""

    try:
        image = Image.open(path)
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise OCRError(f"Could not read OCR input image {path}: {exc}") from exc
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    raw = path.read_bytes()
    if len(raw) <= MAX_IMAGE_BYTES and max(image.size) <= 3000:
        return raw

    last = raw
    original_size = image.size
    for side in MAX_SIDES:
        working = image.copy()
        working.thumbnail((side, side), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        working.save(buffer, format="PNG", optimize=True)
        last = buffer.getvalue()
        if len(last) <= MAX_IMAGE_BYTES:
            if working.size != original_size:
                logger.info(
                    "Scaled %s to %dx%d for the API (%d KB).",
                    path.name,
                    working.size[0],
                    working.size[1],
                    max(1, len(last) // 1024),
                )
            return last
    logger.warning(
        "%s is still %d KB after downscaling. Sending it anyway.",
        path.name,
        max(1, len(last) // 1024),
    )
    return last


def _generate_with_retries(client, model: str, contents: list, config) -> object:
    delay = 2.0
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as exc:
            last_error = exc
            if attempt == MAX_ATTEMPTS or not _is_retryable(exc):
                raise
            logger.warning(
                "Gemini request failed (%s). Retrying in %.0fs (attempt %d of %d).",
                exc,
                delay,
                attempt,
                MAX_ATTEMPTS,
            )
            time.sleep(delay)
            delay *= 2
    assert last_error is not None
    raise last_error


def _is_retryable(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    if code in RETRYABLE_CODES:
        return True
    status = str(getattr(exc, "status", "") or "").upper()
    if status in {"UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "INTERNAL"}:
        return True
    message = str(exc).lower()
    tokens = (
        "resource_exhausted",
        "unavailable",
        "deadline exceeded",
        "try again",
        " 429",
        " 503",
        " 502",
        " 504",
    )
    return any(token in message for token in tokens)


def _response_text(response: object) -> str:
    text = None
    try:
        text = getattr(response, "text", None)
    except Exception:
        text = None
    if isinstance(text, str) and text.strip():
        return text.strip()

    chunks: list[str] = []
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            value = getattr(part, "text", None)
            if value:
                chunks.append(value)
    combined = "\n".join(chunks).strip()
    if combined:
        return combined

    feedback = getattr(response, "prompt_feedback", None)
    raise OCRError(
        "Gemini returned no transcription text. "
        f"The response may have been blocked ({feedback})."
    )
