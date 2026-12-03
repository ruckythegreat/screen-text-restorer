"""Transcribe restored screen images with the xAI Grok vision API."""

from __future__ import annotations

import base64
import logging
import os
import re
import time
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

DEFAULT_MODEL = "grok-4.7"
MERGE_MODEL = "grok-4.3"
XAI_BASE_URL = "https://api.x.ai/v1"
MAX_IMAGE_BYTES = 4_500_000
MAX_SIDES = (10_000, 2560, 2048, 1600, 1280)
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 6


class OCRError(Exception):
    """Transcription failed or is not configured."""


def transcribe(
    enhanced_path: Path | str | None = None,
    sharpest_path: Path | str | None = None,
    second_sharpest_path: Path | str | None = None,
    sharp_paths: list[Path | str] | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    """Send cropped upright screen image(s) in one Grok Vision request.

    Prefer ``sharp_paths`` (scroll-aware enhanced frames). Otherwise the
    restored stack image is primary and the raw frames are cross-checks.
    """

    client = _client()
    model = (model or "").strip()
    if not model:
        raise OCRError("Pass a Grok vision model id, for example grok-4.7 or grok-4.3.")

    labeled = _build_labeled_images(
        enhanced_path=enhanced_path,
        sharpest_path=sharpest_path,
        second_sharpest_path=second_sharpest_path,
        sharp_paths=sharp_paths,
    )
    content: list[dict] = [{"type": "text", "text": _prompt(labeled)}]
    for label, path in labeled:
        data_url = _image_data_url(path)
        logger.info("Attaching %s (%s) for %s.", path.name, _data_url_size_kb(data_url), model)
        content.append({"type": "text", "text": f"{label}:"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": data_url, "detail": "high"},
            }
        )

    try:
        response = _chat_with_retries(
            client,
            model=model,
            messages=[
                {"role": "system", "content": _system_prompt()},
                {"role": "user", "content": content},
            ],
            temperature=0.1,
            max_tokens=8192,
        )
    except OCRError:
        raise
    except Exception as exc:
        raise OCRError(_format_api_error(exc, model)) from exc
    return _response_text(response)


def transcribe_chunks(
    chunks: list[dict],
    model: str = DEFAULT_MODEL,
    merge_model: str = MERGE_MODEL,
) -> tuple[str, list[tuple[str, str]]]:
    """Transcribe each restored chunk, then merge overlapping readings.

    ``chunks`` is a list of dicts with keys ``label``, ``enhanced_path``,
    ``sharpest_path``, optional ``sharp_paths``, and optional ``start`` /
    ``end`` seconds. Returns the merged Markdown body and a list of
    ``(label, transcription)`` pairs in chronological order.
    """

    if not chunks:
        raise OCRError("No restored chunks were provided for OCR.")

    per_chunk: list[tuple[str, str]] = []
    for index, chunk in enumerate(chunks, start=1):
        label = str(chunk.get("label") or f"chunk_{index:02d}")
        logger.info("Transcribing %s (%d of %d).", label, index, len(chunks))
        body = transcribe(
            enhanced_path=chunk.get("enhanced_path"),
            sharpest_path=chunk.get("sharpest_path"),
            second_sharpest_path=chunk.get("second_sharpest_path"),
            sharp_paths=chunk.get("sharp_paths"),
            model=model,
        )
        per_chunk.append((label, body))

    if len(per_chunk) == 1:
        return per_chunk[0][1], per_chunk

    merged = merge_transcriptions(per_chunk, model=merge_model or model)
    return merged, per_chunk


def merge_transcriptions(
    per_chunk: list[tuple[str, str]],
    model: str = MERGE_MODEL,
) -> str:
    """Ask Grok to merge chronological chunk transcriptions and drop duplicates."""

    if not per_chunk:
        raise OCRError("No chunk transcriptions to merge.")
    if len(per_chunk) == 1:
        return per_chunk[0][1]

    client = _client()
    model = (model or MERGE_MODEL).strip() or MERGE_MODEL
    sections = []
    for label, body in per_chunk:
        sections.append(f"### {label}\n\n{body.strip()}")
    prompt = (
        "You are merging OCR transcriptions of consecutive overlapping ~0.5–0.8s windows "
        "from one continuous phone-screen recording of an Indonesian math worksheet. "
        "Adjacent chunks overlap on purpose so partial glyphs can be completed across time.\n\n"
        "Merge into one continuous GitHub-flavored Markdown transcription in chronological order.\n\n"
        "Reconstruction rules (critical):\n"
        "- Treat overlapping chunks as multiple observations of the same strokes. When one "
        "chunk has `3[?]` and a neighbor clearly shows `32` or `3x`, emit the completed form.\n"
        "- Resolve digits, signs, fraction bars, exponents, matrix entries, coordinates, and "
        "Indonesian stems (`Diketahui`, `Tentukan`, `fungsi`, `maka hasil dari`, A–E options) "
        "using mathematical and syntactic consistency across chunks.\n"
        "- Prefer a concrete reading supported by any overlapping chunk over a `[?]`-filled "
        "line. Drop `[?]` whenever another window supplies the missing character.\n"
        "- Keep `[?]` only for spans that remain unreadable in every overlapping section and "
        "cannot be deduced from equation structure.\n"
        "- Keep every distinct heading, paragraph, list, table, equation, and option (A–E). "
        "Remove duplicate/near-duplicate overlap lines; prefer the most complete reading.\n"
        "- Preserve LaTeX as $...$ and $$...$$. Never replace recoverable math with `[illegible]`.\n"
        "- Do not add commentary or invent text absent from all sections.\n"
        "- Output only the merged transcription.\n\n"
        + "\n\n".join(sections)
    )

    try:
        response = _chat_with_retries(
            client,
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=8192,
        )
    except OCRError:
        raise
    except Exception as exc:
        raise OCRError(_format_api_error(exc, model, action="merge")) from exc
    return _response_text(response)


def detect_orientation_grok(
    image_path: Path | str,
    model: str = DEFAULT_MODEL,
) -> int:
    """Ask Grok whether the cropped screen text is upright; return 0 or 180."""

    path = Path(image_path)
    if not path.is_file():
        raise OCRError(f"Orientation check image is missing: {path}")

    client = _client()
    model = (model or "").strip() or DEFAULT_MODEL
    data_url = _image_data_url(path)
    prompt = (
        "This is a cropped smartphone screen from a handheld video. "
        "Decide whether the on-screen text and math are upright for normal reading "
        "or upside-down (rotated 180 degrees).\n\n"
        "Reply with exactly one token: UPRIGHT or UPSIDE_DOWN."
    )
    try:
        response = _chat_with_retries(
            client,
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url, "detail": "low"},
                        },
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=16,
        )
    except OCRError:
        raise
    except Exception as exc:
        raise OCRError(_format_api_error(exc, model, action="orientation check")) from exc

    text = _response_text(response).strip().upper()
    if "UPSIDE" in text or "180" in text or "INVERTED" in text:
        logger.info("Grok orientation check on %s: UPSIDE_DOWN.", path.name)
        return 180
    logger.info("Grok orientation check on %s: UPRIGHT.", path.name)
    return 0


def _build_labeled_images(
    enhanced_path: Path | str | None,
    sharpest_path: Path | str | None,
    second_sharpest_path: Path | str | None,
    sharp_paths: list[Path | str] | None,
) -> list[tuple[str, Path]]:
    labeled: list[tuple[str, Path]] = []
    sharp_list = [Path(path) for path in (sharp_paths or []) if path is not None]
    # Prefer scroll-aware enhanced frames when present.
    useful_sharp = [path for path in sharp_list if path.is_file()]
    scroll_like = len(useful_sharp) >= 2 or any(
        re.search(r"sharp_\d+", path.name) for path in useful_sharp
    )
    if scroll_like:
        for index, path in enumerate(useful_sharp, start=1):
            labeled.append((f"ENHANCED SHARP FRAME {index}", path))
        if sharpest_path is not None:
            raw = Path(sharpest_path)
            if raw.is_file() and raw.resolve() not in {path.resolve() for path in useful_sharp}:
                labeled.append(("SHARPEST RAW CROPPED FRAME", raw))
        if not labeled:
            raise OCRError("OCR input images are missing.")
        return labeled

    enhanced = None if enhanced_path is None else Path(enhanced_path)
    sharpest = None if sharpest_path is None else Path(sharpest_path)
    second = None if second_sharpest_path is None else Path(second_sharpest_path)
    if enhanced is not None and enhanced.is_file():
        labeled.append(("FINAL RESTORED IMAGE", enhanced))
    elif useful_sharp:
        labeled.append(("FINAL RESTORED IMAGE", useful_sharp[0]))
    if sharpest is not None and sharpest.is_file():
        labeled.append(("SHARPEST RAW CROPPED FRAME", sharpest))
    if second is not None and second.is_file():
        labeled.append(("SECOND-SHARPEST RAW CROPPED FRAME", second))
    for path in (enhanced, sharpest, second):
        if path is not None and not path.is_file():
            raise OCRError(f"OCR input image is missing: {path}")
    if not labeled:
        raise OCRError("OCR input images are missing.")
    return labeled


def _client():
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise OCRError(
            "openai is not installed. From the project directory, run: pip install -r requirements.txt"
        ) from exc

    api_key = os.environ.get("XAI_API_KEY", "").strip()
    if not api_key:
        raise OCRError(
            "XAI_API_KEY is not set. Set it to your xAI API key, or rerun with --skip-ocr "
            "to keep the restored images on this machine."
        )
    return OpenAI(api_key=api_key, base_url=XAI_BASE_URL)


def _system_prompt() -> str:
    return (
        "You are an expert multi-frame OCR reconstructive reader for Indonesian "
        "secondary-school mathematics on a smartphone screen. Compare every attached "
        "frame: each may reveal different stroke fragments through glare, blur, or a "
        "moving finger. Reconstruct characters by combining partial evidence across "
        "frames and by using algebraic/syntactic consistency. Prefer a concrete best "
        "reading over placeholders. Use [?] only on a character that remains unreadable "
        "in every frame and cannot be deduced from math structure. Reserve [illegible] "
        "only for spans with no recoverable ink in any frame."
    )


def _prompt(labeled: list[tuple[str, Path]]) -> str:
    image_lines = []
    for index, (label, _path) in enumerate(labeled, start=1):
        image_lines.append(f"{index}. {label}.")
    images = "\n".join(image_lines)
    return f"""You are transcribing a cropped, upright smartphone screen from a handheld video of an Indonesian math worksheet. The attached pictures are overlapping views of the same (or nearly the same) content: restored/enhanced frames plus sharp raw frames. Glare, motion blur, compression, or a finger may hide different glyphs in different frames.

The attached images are in this order:
{images}

Transcribe into GitHub-flavored Markdown with multi-frame character reconstruction.

Hard rules:
- Read ALL images together. If digit/operator strokes are split across frames (e.g. a `2` clear in frame 1, a fraction bar clear in frame 2), fuse them into one reading.
- NEVER output a bare `[illegible]` for a whole chunk or line when any faint strokes, digits, fraction bars, operators, matrices, coordinates, or Indonesian prompt words are partially visible in any frame.
- Minor compression or partial occlusion is NOT enough to emit `[?]`. First try to complete the glyph from another frame or from mathematical consistency (balanced parentheses, matrix shape, rational-function form, choice lists A–E).
- Reserve `[?]` for a single character/span that is genuinely unreadable in every attached frame and cannot be deduced. Example of last resort: `3[?]x`. Do not sprinkle `[?]` on every uncertain token when a high-confidence completion exists.
- Deduce washed-out symbols using Indonesian exam phrasing and algebra. Expect `Diketahui`, `Tentukan`, `fungsi`, `maka hasil dari`, `f(x)`, `f^{{-1}}(x)`, compositions, rationals, polynomials, matrices, coordinates, and options `A.`–`E.`.
- Format inline math as `$...$` and display math as `$$...$$`. Use standard LaTeX (`\\frac`, `^{{}}`, `_{{}}`, `\\begin{{array}}`, `\\left(`, `\\right)`).
- Keep reading order top-to-bottom. Skip desk/hand content outside the screen; ignore status-bar chrome unless it is part of the document body.
- Do not add commentary or invent text that no image supports.
- Output only the transcription.
"""


def _image_data_url(path: Path) -> str:
    data = _image_bytes(path)
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _data_url_size_kb(data_url: str) -> str:
    # Rough payload size without decoding the base64 again.
    comma = data_url.find(",")
    payload = data_url[comma + 1 :] if comma >= 0 else data_url
    return f"{max(1, (len(payload) * 3) // 4 // 1024)} KB"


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


def _chat_with_retries(client, *, model: str, messages: list, temperature: float, max_tokens: int):
    delay = 2.0
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            last_error = exc
            if attempt == MAX_ATTEMPTS or not _is_retryable(exc):
                raise
            logger.warning(
                "Grok request failed (%s). Retrying in %.0fs (attempt %d of %d).",
                exc,
                delay,
                attempt,
                MAX_ATTEMPTS,
            )
            time.sleep(delay)
            delay *= 2
    assert last_error is not None
    raise last_error


def _format_api_error(exc: BaseException, model: str, action: str = "request") -> str:
    status = getattr(exc, "status_code", None)
    detail = _api_error_detail(exc)
    if status == 404 or "model" in str(exc).lower() and "not found" in str(exc).lower():
        return (
            f"Grok {action} failed: model `{model}` is not available for this API key "
            f"(HTTP {status or '404'}{': ' + detail if detail else ''}). "
            f"Pass a current vision-capable id with --model, for example {DEFAULT_MODEL}."
        )
    if detail:
        return f"Grok {action} failed: {detail}"
    return f"Grok {action} failed: {exc}"


def _api_error_detail(exc: BaseException) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("error")
            if message:
                return str(message)
        message = body.get("message")
        if message:
            return str(message)
    message = getattr(exc, "message", None)
    if isinstance(message, str) and message.strip():
        return message.strip()
    text = str(exc).strip()
    return text


def _is_retryable(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status == 404:
        return False
    if status in RETRYABLE_STATUS:
        return True
    code = getattr(exc, "code", None)
    if code in RETRYABLE_STATUS:
        return True
    message = str(exc).lower()
    tokens = (
        "rate limit",
        "timeout",
        "timed out",
        "temporarily unavailable",
        "try again",
        "connection error",
        "connection reset",
        "connection aborted",
        "connect error",
        "network",
        "ssl",
        " 429",
        " 503",
        " 502",
        " 504",
        " 500",
    )
    return any(token in message for token in tokens)


def _response_text(response: object) -> str:
    choices = getattr(response, "choices", None) or []
    chunks: list[str] = []
    for choice in choices:
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None) if message is not None else None
        if isinstance(content, str) and content.strip():
            chunks.append(content.strip())
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                else:
                    text = getattr(part, "text", None)
                if text:
                    chunks.append(str(text).strip())
    combined = "\n".join(chunk for chunk in chunks if chunk).strip()
    if combined:
        return combined

    raise OCRError(
        "Grok returned no transcription text. "
        "The response may have been empty or blocked by the model."
    )
