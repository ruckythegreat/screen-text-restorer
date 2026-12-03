"""Restore text in a shaky, glare-struck screen recording.

The pipeline detects the bright phone screen, perspective-crops and upscales
it, scores frames by Laplacian variance, and either (a) aligns and stacks
frames when the screen is mostly static, or (b) keeps the sharpest spaced
frames when scrolling would smear a low-percentile stack. Illumination
flattening and CLAHE then lift faint strokes.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

try:
    cv2.ocl.setUseOpenCL(False)
except (AttributeError, cv2.error):
    pass

SHARPEST_NAME = "01_sharpest_raw.png"
SECOND_SHARPEST_NAME = "01b_second_sharpest_raw.png"
STACKED_NAME = "02_stacked_glare_reduced.png"
ENHANCED_NAME = "03_final_enhanced.png"

# Frames softer than this fraction of the sharpest score are motion-smeared
# relative to the best moment in the clip, so they never enter the stack.
# 0.25 rejects fast-scroll smears while still keeping slightly soft but usable frames.
DEFAULT_MIN_SHARPNESS_RATIO = 0.25
# Temporal low-percentile for glare spikes. Lower is harsher; 35 keeps thin ink.
DEFAULT_GLARE_PERCENTILE = 35.0
# Soft-clip only the brightest specular tail (~top 3%) so thin strokes survive.
SPECULAR_CLIP_PERCENTILE = 97.0
# Half-width (in frames) for local Laplacian peak picking inside a window.
SHARPNESS_PEAK_RADIUS = 2
ORB_FEATURES = 3000
LOWE_RATIO = 0.75
MIN_GOOD_MATCHES = 12
MIN_INLIERS = 20
MIN_INLIER_RATIO = 0.25
MIN_OVERLAP = 0.50
FEATURE_MAX_DIM = 1600

SCREEN_UPSCALE = 2.5
# Mean absdiff (0–255) inside the cropped screen that indicates scrolling text.
SCROLL_MOTION_THRESHOLD = 4.0
SCROLL_SHARP_COUNT = 3
ORIENTATION_CHOICES = ("auto", "0", "90", "180", "270")
DEFAULT_ALL_SECTIONS_CHUNK_SECONDS = 0.8
DEFAULT_ALL_SECTIONS_OVERLAP = 0.3


class RestorationError(Exception):
    """The video could not be restored."""


@dataclass
class RestorationResult:
    """Artifacts and counts from one restoration run."""

    output_dir: Path
    video_path: Path
    fps: float
    duration_sec: float
    requested_start: float | None
    requested_end: float | None
    frames_extracted: int
    frames_selected: int
    frames_discarded_blur: int
    frames_aligned: int
    frames_rejected: int
    rejection_reasons: dict[str, int]
    best_sharpness: float
    percentile: float
    min_sharpness_ratio: float
    file_prefix: str
    sharpest_path: Path
    second_sharpest_path: Path | None
    stacked_path: Path | None
    enhanced_path: Path
    chunk_label: str | None = None
    orientation: int = 0
    scroll_detected: bool = False
    screen_detected: bool = False
    sharp_paths: list[Path] = field(default_factory=list)


@dataclass
class _Frame:
    index: int
    timestamp: float
    sharpness: float
    image: np.ndarray


@dataclass
class _Alignment:
    images: list[np.ndarray]
    masks: list[np.ndarray]
    accepted_candidates: int
    rejected_candidates: int
    reasons: dict[str, int] = field(default_factory=dict)
    detector_name: str = ""


def restore(
    video_path: Path | str,
    output_dir: Path | str,
    start: float | None = None,
    end: float | None = None,
    top_n: int = 25,
    percentile: float = DEFAULT_GLARE_PERCENTILE,
    min_sharpness_ratio: float = DEFAULT_MIN_SHARPNESS_RATIO,
    file_prefix: str = "",
    chunk_label: str | None = None,
    orientation: str | int = "auto",
) -> RestorationResult:
    """Run extraction, screen crop, optional stack, and contrast enhancement.

    ``start`` and ``end`` are seconds. The end time is exclusive. ``percentile``
    is the lower temporal percentile used to drop bright glare (35 is the tuned
    default; 15–20 is harsher and can erase thin digits, 40–50 is gentler).
    ``file_prefix`` renames the output PNGs (for example ``chunk_01_``) without
    changing their roles. ``orientation`` is ``auto`` or a clockwise rotation
    in ``{0, 90, 180, 270}``.
    """

    video_path = Path(video_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    file_prefix = _normalize_prefix(file_prefix)
    orientation_mode = _normalize_orientation(orientation)
    _validate_settings(
        video_path,
        output_dir,
        start,
        end,
        top_n,
        percentile,
        min_sharpness_ratio,
        file_prefix,
    )
    if percentile < 20:
        logger.warning(
            "Percentile %.1f is aggressive and can erase thin digits/fractions. "
            "Edge-preserving fusion will soften the effect; prefer 30–40 for math text.",
            percentile,
        )
    elif percentile > 50:
        logger.warning(
            "Percentile %.1f keeps brighter pixels and suppresses glare less.",
            percentile,
        )

    selected, extracted, discarded_blur, fps, duration = _select_sharp_frames(
        video_path, start, end, top_n, min_sharpness_ratio
    )
    if not selected:
        raise RestorationError(
            "No frames were decoded in the requested segment. "
            "Check --start and --end against the video length."
        )

    reference = selected[0]
    height, width = reference.image.shape[:2]
    logger.info(
        "Extracted %d frames (%.3f fps, %dx%d, duration %.3fs).",
        extracted,
        fps,
        width,
        height,
        duration,
    )
    logger.info(
        "Sharpest full frame is #%d at %.3fs (Laplacian variance %.1f). "
        "Kept %d of the top candidates and discarded %d heavily blurred one(s) "
        "(min sharpness ratio %.3f).",
        reference.index,
        reference.timestamp,
        reference.sharpness,
        len(selected),
        discarded_blur,
        min_sharpness_ratio,
    )

    cropped, screen_hits = _crop_frames_to_screen(selected)
    screen_detected = screen_hits > 0
    if screen_detected:
        logger.info(
            "Perspective-cropped the phone screen on %d of %d frame(s) and upscaled %.1fx.",
            screen_hits,
            len(selected),
            SCREEN_UPSCALE,
        )
    else:
        # Full-frame fallback: still mark screen=yes when the frame clearly holds
        # a bright document / equation layout so the merger does not discard it.
        screen_detected = any(_frame_has_legible_document(frame.image) for frame in cropped)
        if screen_detected:
            logger.warning(
                "Phone-quad crop failed, but document/equation layout was detected. "
                "Keeping full frames and marking screen=yes."
            )
        else:
            logger.warning(
                "Phone screen detection failed on every frame. "
                "Falling back to the full frame (text will stay small and harder to read)."
            )

    # Re-rank by sharpness of the cropped upright-candidate pixels.
    for item in cropped:
        item.sharpness = _sharpness(item.image)
    cropped.sort(key=lambda item: item.sharpness, reverse=True)
    cropped, discarded_after_crop = _drop_blurred(cropped, min_sharpness_ratio)
    discarded_blur += discarded_after_crop
    if not cropped:
        raise RestorationError("No usable frames remained after screen cropping.")

    applied_orientation = _resolve_orientation(cropped[0].image, orientation_mode)
    if applied_orientation:
        logger.info("Rotating cropped screens by %d degrees clockwise.", applied_orientation)
        for item in cropped:
            item.image = rotate_image(item.image, applied_orientation)
            item.sharpness = _sharpness(item.image)
        cropped.sort(key=lambda item: item.sharpness, reverse=True)

    reference = cropped[0]
    output_dir.mkdir(parents=True, exist_ok=True)
    sharpest_name, second_name, stacked_name, enhanced_name = _output_names(file_prefix)
    sharpest_path = output_dir / sharpest_name
    _save_png(sharpest_path, reference.image)
    second_sharpest_path: Path | None = None
    if len(cropped) > 1:
        second_sharpest_path = output_dir / second_name
        _save_png(second_sharpest_path, cropped[1].image)

    scroll_score = _scroll_motion_score(cropped)
    scroll_detected = scroll_score >= SCROLL_MOTION_THRESHOLD
    logger.info(
        "Inner-screen motion score %.2f (threshold %.2f) → %s.",
        scroll_score,
        SCROLL_MOTION_THRESHOLD,
        "scroll-aware sharp frames" if scroll_detected else "try glare-suppression stack",
    )

    rejection_reasons: dict[str, int] = {}
    frames_aligned = 0
    frames_rejected = 0
    stacked_path: Path | None = None
    sharp_paths: list[Path] = []
    use_sharp_frames = scroll_detected

    if not use_sharp_frames:
        alignment = _align_frames(reference.image, [item.image for item in cropped[1:]])
        frames_aligned = alignment.accepted_candidates + 1
        frames_rejected = alignment.rejected_candidates
        rejection_reasons = dict(alignment.reasons)
        logger.info(
            "Homography alignment passed for %d of %d candidate frame(s) using %s. "
            "The stack has %d frame(s), including the reference. Rejected: %s.",
            alignment.accepted_candidates,
            alignment.rejected_candidates + alignment.accepted_candidates,
            alignment.detector_name or "n/a",
            frames_aligned,
            _format_reasons(alignment.reasons),
        )
        if alignment.accepted_candidates == 0 and len(cropped) > 1:
            logger.warning(
                "Stack alignment failed on cropped screens (likely scrolling or changing content). "
                "Falling back to spaced sharp frames."
            )
            use_sharp_frames = True
            scroll_detected = True
        else:
            if alignment.accepted_candidates == 0 and alignment.rejected_candidates > 0:
                logger.warning(
                    "No candidate frame produced a stable homography. "
                    "The enhanced image is the sharpest cropped frame only."
                )
            stacked = _stack_glare_reduced(alignment.images, alignment.masks, percentile)
            stacked_path = output_dir / stacked_name
            _save_png(stacked_path, stacked)
            logger.info("Enhancing contrast.")
            enhanced = enhance(stacked)
            enhanced_path = output_dir / enhanced_name
            _save_png(enhanced_path, enhanced)
            sharp_paths = [enhanced_path]
            _log_output(sharpest_path, second_sharpest_path, stacked_path, enhanced_path)

    if use_sharp_frames:
        spaced = _pick_spaced_sharp(cropped, SCROLL_SHARP_COUNT)
        logger.info(
            "Enhancing %d spaced sharp frame(s) instead of stacking.",
            len(spaced),
        )
        for index, frame in enumerate(spaced, start=1):
            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY) if frame.image.ndim == 3 else frame.image
            enhanced_frame = enhance(gray)
            path = output_dir / _sharp_frame_name(file_prefix, index)
            _save_png(path, enhanced_frame)
            sharp_paths.append(path)
            logger.info("Wrote %s", path)
        enhanced_path = sharp_paths[0]
        frames_aligned = len(spaced)
        stacked_path = None

    return RestorationResult(
        output_dir=output_dir,
        video_path=video_path,
        fps=fps,
        duration_sec=duration,
        requested_start=start,
        requested_end=end,
        frames_extracted=extracted,
        frames_selected=len(cropped),
        frames_discarded_blur=discarded_blur,
        frames_aligned=frames_aligned,
        frames_rejected=frames_rejected,
        rejection_reasons=rejection_reasons,
        best_sharpness=reference.sharpness,
        percentile=percentile,
        min_sharpness_ratio=float(min_sharpness_ratio),
        file_prefix=file_prefix,
        sharpest_path=sharpest_path,
        second_sharpest_path=second_sharpest_path,
        stacked_path=stacked_path,
        enhanced_path=enhanced_path,
        chunk_label=chunk_label,
        orientation=applied_orientation,
        scroll_detected=scroll_detected,
        screen_detected=screen_detected,
        sharp_paths=sharp_paths,
    )


def probe_video(video_path: Path | str) -> tuple[float, float, int]:
    """Return ``(fps, duration_sec, frame_count)`` for a readable video file."""

    video_path = Path(video_path).expanduser().resolve()
    if not video_path.is_file():
        raise RestorationError(f"Video file not found: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RestorationError(
            f"Could not open video: {video_path}. "
            "The file may be locked or stored in a codec this OpenCV build cannot decode."
        )
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps < 1e-3:
            logger.warning("The container did not report a usable frame rate. Assuming 30 fps.")
            fps = 30.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count < 0:
            frame_count = 0
        duration = frame_count / fps if frame_count else 0.0
        return fps, duration, frame_count
    finally:
        capture.release()


def sliding_windows(
    duration_sec: float,
    chunk_seconds: float = DEFAULT_ALL_SECTIONS_CHUNK_SECONDS,
    overlap: float = DEFAULT_ALL_SECTIONS_OVERLAP,
    start: float | None = None,
    end: float | None = None,
) -> list[tuple[float, float]]:
    """Build overlapping half-open ``[start, end)`` windows across a time range."""

    if not math.isfinite(duration_sec) or duration_sec <= 0:
        raise RestorationError("Video duration must be greater than 0 to build sliding windows.")
    if not math.isfinite(chunk_seconds) or chunk_seconds <= 0:
        raise RestorationError("--chunk-seconds must be greater than 0.")
    if not math.isfinite(overlap) or overlap < 0:
        raise RestorationError("--overlap must be greater than or equal to 0.")
    if overlap >= chunk_seconds:
        raise RestorationError("--overlap must be smaller than --chunk-seconds.")

    range_start = 0.0 if start is None else float(start)
    range_end = float(duration_sec) if end is None else float(end)
    if range_start < 0:
        raise RestorationError("--start must be a number of seconds greater than or equal to 0.")
    if range_end <= range_start:
        raise RestorationError("The sliding-window range must cover a positive duration.")
    range_end = min(range_end, float(duration_sec))
    if range_start >= range_end:
        raise RestorationError("The sliding-window range is empty after clipping to the video length.")

    step = chunk_seconds - overlap
    windows: list[tuple[float, float]] = []
    cursor = range_start
    while cursor < range_end:
        window_end = min(cursor + chunk_seconds, range_end)
        if window_end - cursor <= 1e-9:
            break
        windows.append((cursor, window_end))
        if window_end >= range_end - 1e-9:
            break
        next_start = cursor + step
        # Avoid a tiny trailing stub when the next full step would barely move.
        if next_start + 1e-9 >= range_end:
            break
        if next_start + chunk_seconds > range_end and range_end - next_start < step * 0.25:
            # Extend the last accepted window instead of emitting a near-empty stub.
            windows[-1] = (windows[-1][0], range_end)
            break
        cursor = next_start
    if not windows:
        windows.append((range_start, range_end))
    return windows


def chunk_prefix(index: int) -> str:
    """Return ``chunk_01_``-style filename prefix for a 1-based chunk index."""

    if index < 1:
        raise RestorationError("Chunk index must be at least 1.")
    return f"chunk_{index:02d}_"


def enhance(image: np.ndarray) -> np.ndarray:
    """Flatten backlight, then recover faint strokes without boosting noise."""

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim != 2:
        raise RestorationError("Enhancement expects a single-channel image.")
    # Soft-clip only specular bloom before flattening so thin ink is not crushed.
    deglared = _soften_specular_highlights(image)
    flattened = _flatten_illumination(deglared)
    # Milder CLAHE than before: clipLimit 3 keeps fraction bars from blowing out.
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(flattened)
    # Re-inject high-frequency stroke energy lost to glare/flattening.
    contrasted = _preserve_stroke_edges(deglared, contrasted)
    # Denoise before sharpening. The reverse order would blur the edges just added.
    denoised = cv2.bilateralFilter(contrasted, d=5, sigmaColor=22, sigmaSpace=22)
    return _unsharp_mask(denoised, amount=0.55, sigma=0.9)


def rotate_image(image: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate ``image`` by a clockwise multiple of 90 degrees."""

    angle = int(degrees) % 360
    if angle == 0:
        return image
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise RestorationError(f"Orientation must be one of 0, 90, 180, 270 (got {degrees}).")


def estimate_orientation(image: np.ndarray) -> tuple[int, float]:
    """Guess upright rotation using notch cues, Tesseract OSD, or text lines.

    Returns ``(degrees_clockwise, confidence)`` where confidence is in ``[0, 1]``.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    notch = _notch_orientation(gray)
    if notch is not None:
        return notch

    osd = _tesseract_orientation(gray)
    if osd is not None:
        return osd

    scores: dict[int, float] = {}
    for angle in (0, 90, 180, 270):
        rotated = gray if angle == 0 else rotate_image(gray, angle)
        scores[angle] = _text_line_score(rotated)
    best_angle = max(scores, key=scores.get)
    ordered = sorted(scores.values(), reverse=True)
    best = ordered[0]
    second = ordered[1] if len(ordered) > 1 else 0.0
    if best <= 1e-9:
        return 0, 0.0
    confidence = float(max(0.0, min(1.0, (best - second) / best)))
    # Prefer 0/180 for portrait phone screens when scores are close.
    if abs(scores[0] - scores[180]) / max(scores[0], scores[180], 1e-9) < 0.08:
        portrait = 0 if scores[0] >= scores[180] else 180
        return portrait, max(confidence, 0.2)
    return best_angle, confidence


def _notch_orientation(gray: np.ndarray) -> tuple[int, float] | None:
    """Use the darker camera-notch / status-bar edge to decide 0 vs 180."""

    if gray.size == 0:
        return None
    height, width = gray.shape[:2]
    if height < 32 or width < 32:
        return None

    band = max(10, height // 16)
    inset = max(4, width // 6)
    top = gray[:band, inset : width - inset]
    bottom = gray[height - band :, inset : width - inset]
    top_mean = float(np.mean(top))
    bottom_mean = float(np.mean(bottom))
    # On a bright document, the physical top (notch / status icons) is darker.
    delta = bottom_mean - top_mean
    if abs(delta) < 4.0:
        # Also compare the darkest decile in each band (notch is a dark pocket).
        top_dark = float(np.percentile(top, 10))
        bottom_dark = float(np.percentile(bottom, 10))
        delta = bottom_dark - top_dark
        if abs(delta) < 6.0:
            return None
        # Darker pocket at top => already upright.
        if top_dark <= bottom_dark:
            return 0, min(0.9, 0.45 + abs(delta) / 80.0)
        return 180, min(0.9, 0.45 + abs(delta) / 80.0)

    if delta > 0:
        # Top darker than bottom => notch/status already at top.
        return 0, min(0.95, 0.5 + abs(delta) / 60.0)
    return 180, min(0.95, 0.5 + abs(delta) / 60.0)



def apply_orientation_to_paths(paths: list[Path], degrees: int) -> None:
    """Rotate existing PNG outputs in place by ``degrees`` clockwise."""

    angle = int(degrees) % 360
    if angle == 0:
        return
    for path in paths:
        if path is None or not path.is_file():
            continue
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            logger.warning("Could not re-orient missing image %s", path)
            continue
        _save_png(path, rotate_image(image, angle))
        logger.info("Re-oriented %s by %d degrees.", path.name, angle)


def detect_phone_screen_quad(frame: np.ndarray) -> np.ndarray | None:
    """Return ordered screen corners ``(tl, tr, br, bl)`` or ``None``."""

    if frame is None or frame.size == 0:
        return None
    bgr = _as_bgr(frame)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Try a few brightness cuts. A single high cut often clips a tilted phone
    # whose glare makes the bright blob long and non-convex (finger, bloom).
    percentile_cuts = (
        max(110.0, float(np.percentile(gray, 72))),
        max(120.0, float(np.percentile(gray, 78))),
        max(130.0, float(np.percentile(gray, 85))),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    candidates: list[np.ndarray] = []
    for threshold in percentile_cuts:
        _, binary = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        candidates.append(binary)

    # Adaptive is only a fallback because it often merges the glowing screen
    # with lighter desk clutter.
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        -5,
    )
    adaptive = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel, iterations=2)
    candidates.append(cv2.bitwise_and(candidates[1], adaptive))

    frame_area = float(gray.shape[0] * gray.shape[1])
    best_quad: np.ndarray | None = None
    best_score = -1.0
    for mask_img in candidates:
        contours, _ = cv2.findContours(mask_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
            area = float(cv2.contourArea(contour))
            # Allow large fill: a close-up phone often occupies most of the frame.
            if area < 0.04 * frame_area or area > 0.92 * frame_area:
                continue
            hull = cv2.convexHull(contour)
            peri = cv2.arcLength(hull, True)
            if peri < 1e-3:
                continue
            approx_quad = None
            for eps in (0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    approx_quad = approx.reshape(4, 2).astype(np.float32)
                    break
            rect = cv2.minAreaRect(hull)
            box_quad = np.asarray(cv2.boxPoints(rect), dtype=np.float32)
            # Prefer a non-self-intersecting quad. Bow-tie corner order fails
            # geometry checks even when the bright phone blob is obvious.
            for quad in (approx_quad, box_quad):
                if quad is None:
                    continue
                ordered = _stabilize_quad(quad, gray.shape)
                if ordered is None:
                    continue
                width_a = float(np.linalg.norm(ordered[1] - ordered[0]))
                width_b = float(np.linalg.norm(ordered[2] - ordered[3]))
                height_a = float(np.linalg.norm(ordered[3] - ordered[0]))
                height_b = float(np.linalg.norm(ordered[2] - ordered[1]))
                mean_w = max(1.0, 0.5 * (width_a + width_b))
                mean_h = max(1.0, 0.5 * (height_a + height_b))
                long_side = max(mean_w, mean_h)
                short_side = min(mean_w, mean_h)
                aspect = long_side / short_side
                # Perspective foreshortening can push phone aspect past 3.8.
                if aspect < 1.08 or aspect > 5.2:
                    continue
                fill = np.zeros(gray.shape, np.uint8)
                cv2.fillConvexPoly(fill, np.round(ordered).astype(np.int32), 255)
                mean_luma = float(cv2.mean(gray, mask=fill)[0])
                if mean_luma < 100:
                    continue
                # Prefer bright document-like interiors (legible text / worksheets).
                ink_score = _document_ink_score(gray, fill)
                if ink_score < 0.002 and mean_luma < 150:
                    continue
                xs = ordered[:, 0]
                ys = ordered[:, 1]
                if (
                    float(xs.max() - xs.min()) > 0.98 * gray.shape[1]
                    and float(ys.max() - ys.min()) > 0.92 * gray.shape[0]
                ):
                    continue
                quad_area = abs(float(cv2.contourArea(ordered.reshape(-1, 1, 2))))
                score = (
                    quad_area
                    * (mean_luma / 255.0)
                    * min(aspect, 2.8)
                    * (1.0 + 8.0 * min(ink_score, 0.08))
                )
                if score > best_score:
                    best_score = score
                    best_quad = ordered
        if best_quad is not None:
            break
    return best_quad

def warp_phone_screen(
    frame: np.ndarray,
    quad: np.ndarray | None = None,
    upscale: float = SCREEN_UPSCALE,
) -> np.ndarray | None:
    """Perspective-crop the phone screen and upscale with Lanczos."""

    bgr = _as_bgr(frame)
    if quad is None:
        quad = detect_phone_screen_quad(bgr)
    if quad is None:
        return None

    ordered = _order_corners(np.asarray(quad, dtype=np.float32))
    width_a = float(np.linalg.norm(ordered[1] - ordered[0]))
    width_b = float(np.linalg.norm(ordered[2] - ordered[3]))
    height_a = float(np.linalg.norm(ordered[3] - ordered[0]))
    height_b = float(np.linalg.norm(ordered[2] - ordered[1]))
    width = max(32, int(round(max(width_a, width_b))))
    height = max(32, int(round(max(height_a, height_b))))
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    try:
        matrix = cv2.getPerspectiveTransform(ordered, destination)
        warped = cv2.warpPerspective(
            bgr,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except cv2.error:
        return None

    scale = float(upscale)
    if scale > 1.0 + 1e-6:
        warped = cv2.resize(
            warped,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_LANCZOS4,
        )
    # Phone documents in this project are portrait. A tilted handset often
    # yields a landscape warp; rotate so the long side is vertical before
    # the 0/180 upright check.
    if warped.shape[1] > warped.shape[0]:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    return warped


def _normalize_orientation(orientation: str | int | None) -> str:
    if orientation is None:
        return "auto"
    if isinstance(orientation, (int, float)):
        value = int(orientation) % 360
        if value not in (0, 90, 180, 270):
            raise RestorationError("Orientation must be auto, 0, 90, 180, or 270.")
        return str(value)
    text = str(orientation).strip().lower()
    if text not in ORIENTATION_CHOICES:
        raise RestorationError("Orientation must be auto, 0, 90, 180, or 270.")
    return text


def _resolve_orientation(image: np.ndarray, mode: str) -> int:
    if mode != "auto":
        return int(mode)
    angle, confidence = estimate_orientation(image)
    logger.info("Auto-orientation estimate: %d° (confidence %.2f).", angle, confidence)
    return int(angle) % 360


def _tesseract_orientation(gray: np.ndarray) -> tuple[int, float] | None:
    try:
        import pytesseract
    except ImportError:
        return None
    try:
        osd = pytesseract.image_to_osd(gray)
    except Exception as exc:  # noqa: BLE001 - OSD is best-effort
        logger.debug("Tesseract OSD unavailable: %s", exc)
        return None

    rotate = None
    confidence = 0.5
    for line in str(osd).splitlines():
        lowered = line.strip().lower()
        if lowered.startswith("rotate:"):
            try:
                rotate = int(lowered.split(":", 1)[1].strip())
            except ValueError:
                continue
        elif "orientation confidence" in lowered:
            try:
                confidence = float(lowered.split(":", 1)[1].strip()) / 100.0
            except ValueError:
                continue
    if rotate is None:
        return None
    # Tesseract's rotate is the clockwise amount needed to make text upright.
    angle = int(rotate) % 360
    if angle not in (0, 90, 180, 270):
        return None
    return angle, float(max(0.0, min(1.0, confidence)))


def _text_line_score(gray: np.ndarray) -> float:
    """Higher score when dark ink forms clear horizontal text lines."""

    if gray.size == 0:
        return 0.0
    # Focus on darker ink against a bright page.
    threshold = float(np.percentile(gray, 45))
    ink = (gray < threshold).astype(np.float32)
    if float(ink.mean()) < 0.01:
        return 0.0
    horizontal = ink.sum(axis=1)
    vertical = ink.sum(axis=0)
    h_var = float(np.var(horizontal))
    v_var = float(np.var(vertical))
    # Upright text lines boost the horizontal projection variance.
    return h_var / (v_var + 1e-6)


def _order_corners(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()
    ordered[0] = pts[np.argmin(sums)]  # top-left
    ordered[2] = pts[np.argmax(sums)]  # bottom-right
    ordered[1] = pts[np.argmin(diffs)]  # top-right
    ordered[3] = pts[np.argmax(diffs)]  # bottom-left
    return ordered


def _quad_geometry_ok(ordered: np.ndarray, frame_shape: tuple[int, int]) -> bool:
    pts = np.asarray(ordered, dtype=np.float32).reshape(4, 2)
    for i in range(4):
        for j in range(i + 1, 4):
            if float(np.linalg.norm(pts[i] - pts[j])) < 12.0:
                return False
    area = abs(float(cv2.contourArea(pts.reshape(-1, 1, 2))))
    frame_area = float(frame_shape[0] * frame_shape[1])
    if area < 0.04 * frame_area or area > 0.92 * frame_area:
        return False
    # Reject self-intersecting / bow-tie quads (area collapses relative to bbox).
    xs = pts[:, 0]
    ys = pts[:, 1]
    bbox = max(1.0, float((xs.max() - xs.min()) * (ys.max() - ys.min())))
    if area < 0.35 * bbox:
        return False
    return True


def _stabilize_quad(quad: np.ndarray, frame_shape: tuple[int, int]) -> np.ndarray | None:
    """Order corners and fall back to a min-area rectangle if ordering bows."""

    ordered = _order_corners(np.asarray(quad, dtype=np.float32))
    if _quad_geometry_ok(ordered, frame_shape):
        return ordered
    # Re-fit a convex rectangle through the same points.
    rect = cv2.minAreaRect(ordered.reshape(-1, 1, 2))
    box = _order_corners(np.asarray(cv2.boxPoints(rect), dtype=np.float32))
    if _quad_geometry_ok(box, frame_shape):
        return box
    return None


def _document_ink_score(gray: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of darker ink-like pixels inside a candidate screen mask."""

    pixels = gray[mask > 0]
    if pixels.size < 64:
        return 0.0
    # Dark strokes on a bright worksheet sit well below the local median.
    floor = float(np.percentile(pixels, 35))
    ink = pixels < min(floor, float(np.median(pixels)) - 12.0)
    return float(np.mean(ink))


def _frame_has_legible_document(image: np.ndarray) -> bool:
    """True when the frame contains a bright worksheet-like region with ink."""

    if image is None or image.size == 0:
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    bright = gray >= max(110.0, float(np.percentile(gray, 70)))
    if float(bright.mean()) < 0.04:
        return False
    mask = (bright.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    ink = _document_ink_score(gray, mask)
    # Also accept strong local contrast typical of equations / printed text.
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return ink >= 0.004 or (ink >= 0.002 and lap >= 20.0)


def _crop_frames_to_screen(frames: list[_Frame]) -> tuple[list[_Frame], int]:
    if not frames:
        return [], 0

    detections: list[tuple[_Frame, np.ndarray | None, np.ndarray | None]] = []
    last_quad: np.ndarray | None = None
    hits = 0
    for frame in tqdm(frames, desc="Cropping phone screen", unit="frame"):
        quad = detect_phone_screen_quad(frame.image)
        warped = None
        if quad is not None:
            last_quad = quad
            warped = warp_phone_screen(frame.image, quad=quad)
            if warped is not None:
                hits += 1
        detections.append((frame, quad, warped))

    # Second pass: reuse a stable quad for frames where detection flickered.
    anchor = last_quad
    if anchor is None:
        for _frame, quad, warped in detections:
            if quad is not None:
                anchor = quad
                break

    cropped: list[_Frame] = []
    for frame, quad, warped in detections:
        if warped is None and anchor is not None:
            warped = warp_phone_screen(frame.image, quad=anchor)
            if warped is not None and quad is None:
                hits += 1
        if warped is None:
            logger.debug(
                "Dropping frame #%d at %.3fs; phone screen was not detected.",
                frame.index,
                frame.timestamp,
            )
            continue
        cropped.append(
            _Frame(
                index=frame.index,
                timestamp=frame.timestamp,
                sharpness=frame.sharpness,
                image=warped,
            )
        )

    if not cropped:
        logger.warning(
            "Phone screen detection failed on every frame. "
            "Falling back to full-frame images so restoration can still run."
        )
        return [
            _Frame(
                index=frame.index,
                timestamp=frame.timestamp,
                sharpness=frame.sharpness,
                image=frame.image.copy(),
            )
            for frame in frames
        ], 0

    return cropped, hits



def _scroll_motion_score(frames: list[_Frame]) -> float:
    if len(frames) < 2:
        return 0.0
    ordered = sorted(frames, key=lambda item: item.timestamp)
    diffs: list[float] = []
    previous: np.ndarray | None = None
    for item in ordered:
        gray = cv2.cvtColor(item.image, cv2.COLOR_BGR2GRAY) if item.image.ndim == 3 else item.image
        # Ignore a thin border that still carries desk/hand after an imperfect crop.
        h, w = gray.shape[:2]
        inset_y = max(1, h // 12)
        inset_x = max(1, w // 12)
        inner = gray[inset_y : h - inset_y, inset_x : w - inset_x]
        if previous is not None:
            if previous.shape != inner.shape:
                current = cv2.resize(inner, (previous.shape[1], previous.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                current = inner
            diffs.append(float(cv2.absdiff(previous, current).mean()))
        previous = inner
    if not diffs:
        return 0.0
    return float(np.median(diffs))


def _pick_spaced_sharp(frames: list[_Frame], count: int) -> list[_Frame]:
    """Prefer local Laplacian peaks so motion-smeared scroll frames are skipped."""

    if count < 1:
        raise RestorationError("Sharp-frame count must be at least 1.")
    if len(frames) <= count:
        return sorted(frames, key=lambda item: item.timestamp)

    peaks = _local_sharpness_peaks(frames, radius=SHARPNESS_PEAK_RADIUS)
    pool = peaks if peaks else frames
    by_sharp = sorted(pool, key=lambda item: item.sharpness, reverse=True)
    timestamps = [item.timestamp for item in frames]
    span = max(timestamps) - min(timestamps)
    min_gap = (span / count) * 0.55 if span > 1e-6 else 0.0
    picked: list[_Frame] = []
    for candidate in by_sharp:
        if all(abs(candidate.timestamp - other.timestamp) >= min_gap for other in picked):
            picked.append(candidate)
        if len(picked) >= count:
            break
    if len(picked) < count:
        leftovers = sorted(frames, key=lambda item: item.sharpness, reverse=True)
        for candidate in leftovers:
            if candidate in picked:
                continue
            if picked and min_gap > 0 and any(
                abs(candidate.timestamp - other.timestamp) < min_gap * 0.35 for other in picked
            ):
                continue
            picked.append(candidate)
            if len(picked) >= count:
                break
    return sorted(picked[:count], key=lambda item: item.timestamp)


def _validate_settings(
    video_path: Path,
    output_dir: Path,
    start: float | None,
    end: float | None,
    top_n: int,
    percentile: float,
    min_sharpness_ratio: float,
    file_prefix: str,
) -> None:
    if not video_path.is_file():
        raise RestorationError(f"Video file not found: {video_path}")
    if output_dir.exists() and not output_dir.is_dir():
        raise RestorationError(f"Output path is a file, not a directory: {output_dir}")
    for label, value in (("--start", start), ("--end", end)):
        if value is None:
            continue
        if not math.isfinite(value) or value < 0:
            raise RestorationError(f"{label} must be a number of seconds greater than or equal to 0.")
    if start is not None and end is not None and start >= end:
        raise RestorationError("--start must be earlier than --end.")
    if top_n < 1:
        raise RestorationError("--top-n must be at least 1.")
    if not math.isfinite(percentile) or not 0.0 <= float(percentile) <= 100.0:
        raise RestorationError("--percentile must be a number from 0 to 100.")
    if not math.isfinite(min_sharpness_ratio) or not 0.0 <= float(min_sharpness_ratio) <= 1.0:
        raise RestorationError("--min-sharpness-ratio must be a number from 0 to 1.")
    if any(sep in file_prefix for sep in ("/", "\\")) or file_prefix in {".", ".."}:
        raise RestorationError("Output file prefix must be a plain filename prefix.")


def _normalize_prefix(file_prefix: str | None) -> str:
    prefix = "" if file_prefix is None else str(file_prefix)
    return prefix.replace("\\", "/").split("/")[-1]


def _output_names(file_prefix: str) -> tuple[str, str, str, str]:
    """Map a prefix onto the four PNG roles written by ``restore``."""

    if not file_prefix:
        return SHARPEST_NAME, SECOND_SHARPEST_NAME, STACKED_NAME, ENHANCED_NAME
    # Chunk mode uses short role names: chunk_01_sharpest_raw.png, chunk_01_enhanced.png.
    return (
        f"{file_prefix}sharpest_raw.png",
        f"{file_prefix}second_sharpest_raw.png",
        f"{file_prefix}stacked_glare_reduced.png",
        f"{file_prefix}enhanced.png",
    )


def _sharp_frame_name(file_prefix: str, index: int) -> str:
    if not file_prefix:
        return f"sharp_{index}.png"
    return f"{file_prefix}sharp_{index}.png"


def _select_sharp_frames(
    video_path: Path,
    start: float | None,
    end: float | None,
    top_n: int,
    min_sharpness_ratio: float,
) -> tuple[list[_Frame], int, int, float, float]:
    """Score every frame, keep local Laplacian peaks, then the sharpest ``top_n``."""

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RestorationError(
            f"Could not open video: {video_path}. "
            "The file may be locked or stored in a codec this OpenCV build cannot decode."
        )
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps < 1e-3:
            logger.warning("The container did not report a usable frame rate. Assuming 30 fps for timestamps.")
            fps = 30.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count < 0:
            frame_count = 0
        duration = frame_count / fps if frame_count else 0.0
        if frame_count and start is not None and start >= duration:
            raise RestorationError(
                f"--start {start:.3f}s is past the end of the video ({duration:.3f}s)."
            )
        if frame_count and end is not None and end > duration + (1.0 / fps):
            logger.warning(
                "--end %.3fs is past the video duration %.3fs. Reading through the last frame.",
                end,
                duration,
            )
        start_idx, end_idx = _segment_bounds(fps, frame_count, start, end)
        if end_idx is not None and start_idx >= end_idx:
            raise RestorationError(
                "The requested segment is shorter than one frame. Widen --start and --end."
            )
        expected = None if end_idx is None else end_idx - start_idx
        if expected is not None and expected > 3000:
            logger.warning(
                "This segment is about %d frames. Scoring every frame can take a while. "
                "A shorter --start/--end window is faster and is usually enough.",
                expected,
            )

        _seek(capture, start_idx)
        scored: list[_Frame] = []
        extracted = 0
        index = start_idx
        progress = tqdm(total=expected, desc="Scoring frames", unit="frame")
        try:
            while end_idx is None or index < end_idx:
                ok, frame = capture.read()
                if not ok or frame is None or frame.size == 0:
                    break
                frame = _as_bgr(frame)
                score = _sharpness_screen_biased(frame)
                timestamp = index / fps
                scored.append(
                    _Frame(index=index, timestamp=timestamp, sharpness=score, image=frame.copy())
                )
                extracted += 1
                index += 1
                progress.update(1)
        finally:
            progress.close()
    finally:
        capture.release()

    if expected is not None and extracted < expected:
        logger.warning(
            "Decoded %d frame(s); the container reported %d frame(s) in this segment.",
            extracted,
            expected,
        )

    # Prefer local Laplacian maxima so transition/smear frames lose to nearby peaks.
    peaks = _local_sharpness_peaks(scored, radius=SHARPNESS_PEAK_RADIUS)
    pool = peaks if peaks else scored
    ranked = sorted(pool, key=lambda item: item.sharpness, reverse=True)[:top_n]
    if len(ranked) < top_n:
        selected_ids = {frame.index for frame in ranked}
        for frame in sorted(scored, key=lambda item: item.sharpness, reverse=True):
            if frame.index in selected_ids:
                continue
            ranked.append(frame)
            selected_ids.add(frame.index)
            if len(ranked) >= top_n:
                break
        ranked = sorted(ranked, key=lambda item: item.sharpness, reverse=True)
    kept, discarded = _drop_blurred(ranked, min_sharpness_ratio)
    return kept, extracted, discarded, fps, duration


def _segment_bounds(
    fps: float,
    frame_count: int,
    start: float | None,
    end: float | None,
) -> tuple[int, int | None]:
    """Map seconds to a half-open frame range using the container frame rate."""

    start_idx = 0 if start is None else max(0, int(round(start * fps)))
    if end is None and frame_count <= 0:
        return start_idx, None
    end_idx = frame_count if end is None else max(0, int(round(end * fps)))
    if frame_count > 0:
        start_idx = min(start_idx, frame_count)
        end_idx = min(end_idx, frame_count)
    return start_idx, end_idx


def _seek(capture: cv2.VideoCapture, start_idx: int) -> None:
    """Move to ``start_idx``, then grab through a keyframe undershoot.

    Some decoders land on the previous keyframe. Grabbing forward avoids
    scoring frames from before ``--start``. If the backend does not report
    a frame index at all, the seek is trusted as requested.
    """

    if start_idx <= 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return
    before = int(round(float(capture.get(cv2.CAP_PROP_POS_FRAMES) or 0)))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    positioned = int(round(float(capture.get(cv2.CAP_PROP_POS_FRAMES) or 0)))
    if positioned == before and start_idx > 0:
        logger.debug("Frame index did not update after seek. Trusting the seek to frame %d.", start_idx)
        return
    if positioned > start_idx:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        positioned = int(round(float(capture.get(cv2.CAP_PROP_POS_FRAMES) or 0)))
    while positioned < start_idx:
        if not capture.grab():
            break
        positioned += 1


def _as_bgr(frame: np.ndarray) -> np.ndarray:
    """OpenCV alignment and the red-channel stack both expect a 3-channel BGR image."""

    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def _sharpness(frame: np.ndarray) -> float:
    """Laplacian variance. Motion blur flattens the response, so the score falls."""

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _sharpness_screen_biased(frame: np.ndarray) -> float:
    """Prefer sharpness on the bright phone screen rather than the dark desk."""

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    threshold = max(120.0, float(np.percentile(gray, 70)))
    mask = gray >= threshold
    if float(mask.mean()) < 0.05:
        return _sharpness(frame)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    values = laplacian[mask]
    if values.size < 64:
        return _sharpness(frame)
    return float(values.var())


def _drop_blurred(
    ranked: list[_Frame],
    min_sharpness_ratio: float = DEFAULT_MIN_SHARPNESS_RATIO,
) -> tuple[list[_Frame], int]:
    if not ranked:
        return [], 0
    best = ranked[0].sharpness
    if best <= 1e-6:
        return ranked[:1], max(0, len(ranked) - 1)
    floor = float(min_sharpness_ratio) * best
    kept = [frame for frame in ranked if frame.sharpness >= floor]
    if not kept:
        kept = ranked[:1]
    return kept, len(ranked) - len(kept)


def _local_sharpness_peaks(
    frames: list[_Frame],
    radius: int = SHARPNESS_PEAK_RADIUS,
) -> list[_Frame]:
    """Keep frames whose Laplacian score is a local maximum in time order.

    Fast scrolling produces mid-window smear frames that can still rank in the
    global top-N. Local peaks prefer the brief sharp dwells between gestures.
    """

    if not frames:
        return []
    if len(frames) == 1 or radius < 1:
        return list(frames)

    ordered = sorted(frames, key=lambda item: (item.timestamp, item.index))
    peaks: list[_Frame] = []
    for index, frame in enumerate(ordered):
        left = max(0, index - radius)
        right = min(len(ordered), index + radius + 1)
        neighborhood = ordered[left:right]
        peak_score = max(item.sharpness for item in neighborhood)
        # Strict peak, or tied peak that is the earliest index in the plateau.
        if frame.sharpness < peak_score - 1e-9:
            continue
        tied = [item for item in neighborhood if abs(item.sharpness - peak_score) <= 1e-9]
        if tied and frame.index != min(tied, key=lambda item: item.index).index:
            continue
        peaks.append(frame)
    return peaks if peaks else list(frames)


def _align_frames(reference: np.ndarray, candidates: list[np.ndarray]) -> _Alignment:
    height, width = reference.shape[:2]
    full_mask = np.full((height, width), 255, np.uint8)
    images = [reference]
    masks = [full_mask]
    if not candidates:
        return _Alignment(images=images, masks=masks, accepted_candidates=0, rejected_candidates=0, detector_name="none")

    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY) if reference.ndim == 3 else reference
    if reference.ndim == 2:
        reference = cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR)
        images = [reference]
    detector, detector_name, ref_keypoints, ref_descriptors, ref_scale = _lock_detector(reference_gray)
    logger.info(
        "Reference features: %d (%s).",
        0 if ref_keypoints is None else len(ref_keypoints),
        detector_name,
    )
    reasons: dict[str, int] = {}
    if not _feature_set_usable(ref_keypoints, ref_descriptors, minimum=8):
        reasons["reference has too few features"] = len(candidates)
        logger.warning(
            "The reference frame has too little texture for a stable homography. "
            "Other frames were skipped so they cannot ghost the stack."
        )
        return _Alignment(
            images=images,
            masks=masks,
            accepted_candidates=0,
            rejected_candidates=len(candidates),
            reasons=reasons,
            detector_name=detector_name,
        )

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    accepted = 0
    for frame in tqdm(candidates, desc="Aligning frames", unit="frame"):
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[0] != height or frame.shape[1] != width:
            # Independent perspective crops can differ by a few pixels.
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        warped, mask, code, detail = _warp_onto_reference(
            frame,
            detector,
            matcher,
            ref_keypoints,
            ref_descriptors,
            ref_scale,
            width,
            height,
        )
        if warped is None or mask is None:
            reasons[code] = reasons.get(code, 0) + 1
            logger.debug("Rejected a candidate (%s): %s", code, detail)
            continue
        images.append(warped)
        masks.append(mask)
        accepted += 1

    return _Alignment(
        images=images,
        masks=masks,
        accepted_candidates=accepted,
        rejected_candidates=len(candidates) - accepted,
        reasons=reasons,
        detector_name=detector_name,
    )


def _warp_onto_reference(
    frame: np.ndarray,
    detector: cv2.Feature2D,
    matcher: cv2.BFMatcher,
    ref_keypoints: list,
    ref_descriptors: np.ndarray,
    ref_scale: float,
    width: int,
    height: int,
) -> tuple[np.ndarray | None, np.ndarray | None, str, str]:
    if frame.shape[0] != height or frame.shape[1] != width:
        return None, None, "resolution changed", f"{frame.shape[1]}x{frame.shape[0]}"

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors, scale = _detect(detector, gray)
    if not _feature_set_usable(keypoints, descriptors, minimum=2):
        return None, None, "feature detection failed", "not enough keypoints on the candidate"

    try:
        pairs = matcher.knnMatch(descriptors, ref_descriptors, k=2)
    except cv2.error as exc:
        return None, None, "feature detection failed", str(exc)

    good = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        primary, secondary = pair
        if primary.distance < LOWE_RATIO * secondary.distance:
            good.append(primary)
    if len(good) < MIN_GOOD_MATCHES:
        return None, None, "too few matches", f"{len(good)} good matches"

    source_points = _keypoint_array(keypoints, good, "queryIdx", scale)
    reference_points = _keypoint_array(ref_keypoints, good, "trainIdx", ref_scale)
    try:
        homography, inlier_mask = cv2.findHomography(
            source_points,
            reference_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=5.0,
            maxIters=5000,
            confidence=0.995,
        )
    except cv2.error as exc:
        return None, None, "unstable homography", str(exc)
    if homography is None or inlier_mask is None:
        return None, None, "unstable homography", "RANSAC returned no model"

    inliers = int(inlier_mask.ravel().sum())
    if inliers < MIN_INLIERS or (inliers / float(len(good))) < MIN_INLIER_RATIO:
        return None, None, "too few inliers", f"{inliers} inliers from {len(good)} matches"
    if not _inliers_are_spread(source_points, inlier_mask, width, height):
        return None, None, "inliers clustered in one region", f"{inliers} inliers"

    stable, _code, detail = _homography_is_stable(homography, width, height)
    if not stable:
        return None, None, "unstable homography", detail

    try:
        warped = cv2.warpPerspective(
            frame,
            homography,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        raw_mask = np.full((height, width), 255, np.uint8)
        mask = cv2.warpPerspective(
            raw_mask,
            homography,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    except cv2.error as exc:
        return None, None, "unstable homography", str(exc)

    # White borders stay out of the percentile. A black border would be kept
    # by a low percentile and would read as false ink. Erode the fringe where
    # interpolation mixes real pixels with that white fill.
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    overlap = cv2.countNonZero(mask) / float(width * height)
    if overlap < MIN_OVERLAP:
        return None, None, "insufficient overlap", f"{overlap:.0%} of the reference"
    return warped, mask, "aligned", "ok"


def _lock_detector(
    reference_gray: np.ndarray,
) -> tuple[cv2.Feature2D, str, list, np.ndarray | None, float]:
    """Use one detector for every frame. ORB and AKAZE descriptors are not interchangeable."""

    orb = _orb()
    keypoints, descriptors, scale = _detect(orb, reference_gray)
    if _feature_set_usable(keypoints, descriptors, minimum=80):
        return orb, "ORB", keypoints, descriptors, scale
    akaze = _akaze()
    if akaze is None:
        logger.info(
            "ORB found %d reference keypoints. AKAZE is not in this OpenCV build, so ORB remains the detector.",
            0 if keypoints is None else len(keypoints),
        )
        return orb, "ORB", keypoints, descriptors, scale
    akaze_keypoints, akaze_descriptors, akaze_scale = _detect(akaze, reference_gray)
    if _feature_set_usable(akaze_keypoints, akaze_descriptors, minimum=8) and (
        not _feature_set_usable(keypoints, descriptors, minimum=8)
        or len(akaze_keypoints) > len(keypoints)
    ):
        return akaze, "AKAZE", akaze_keypoints, akaze_descriptors, akaze_scale
    return orb, "ORB", keypoints, descriptors, scale


def _akaze() -> cv2.Feature2D | None:
    """AKAZE ships with OpenCV 4. Some OpenCV 5 wheels omit it; ORB covers that case."""

    create = getattr(cv2, "AKAZE_create", None)
    if create is None:
        return None
    descriptor = getattr(cv2, "AKAZE_DESCRIPTOR_MLDB", None)
    try:
        if descriptor is None:
            return create(threshold=0.0005)
        return create(descriptor_type=descriptor, threshold=0.0005)
    except (cv2.error, TypeError):
        return None


def _orb() -> cv2.ORB:
    return cv2.ORB_create(
        nfeatures=ORB_FEATURES,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        patchSize=31,
        fastThreshold=12,
    )


def _detect(
    detector: cv2.Feature2D,
    gray: np.ndarray,
) -> tuple[list, np.ndarray | None, float]:
    view, scale = _detection_view(gray)
    keypoints, descriptors = detector.detectAndCompute(view, None)
    if keypoints is None or descriptors is None or len(keypoints) == 0:
        return [], None, scale
    if descriptors.dtype != np.uint8:
        return [], None, scale
    return keypoints, descriptors, scale


def _detection_view(gray: np.ndarray, max_dim: int = FEATURE_MAX_DIM) -> tuple[np.ndarray, float]:
    """Shrink huge frames for detection and stretch local contrast so glare does not hide corners."""

    height, width = gray.shape[:2]
    scale = min(1.0, max_dim / float(max(height, width)))
    if scale < 1.0:
        view = cv2.resize(
            gray,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        view = gray
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(view), scale


def _feature_set_usable(keypoints: list | None, descriptors: np.ndarray | None, minimum: int) -> bool:
    return (
        keypoints is not None
        and descriptors is not None
        and len(keypoints) >= minimum
        and descriptors.shape[0] >= minimum
    )


def _keypoint_array(keypoints: list, matches: list, index_attr: str, scale: float) -> np.ndarray:
    points = np.float32([keypoints[getattr(match, index_attr)].pt for match in matches])
    points /= float(scale)
    return points.reshape(-1, 1, 2)


def _inliers_are_spread(points: np.ndarray, inlier_mask: np.ndarray, width: int, height: int) -> bool:
    flags = inlier_mask.ravel().astype(bool)
    chosen = points.reshape(-1, 2)
    if flags.shape[0] != chosen.shape[0]:
        return False
    chosen = chosen[flags]
    if chosen.shape[0] < 4:
        return False
    span_x = float(chosen[:, 0].max() - chosen[:, 0].min())
    span_y = float(chosen[:, 1].max() - chosen[:, 1].min())
    return span_x >= 0.20 * width and span_y >= 0.20 * height


def _homography_is_stable(homography: np.ndarray, width: int, height: int) -> tuple[bool, str, str]:
    """Reject reflections, extreme zoom, and ill-conditioned warps.

    The determinant and condition number are measured on the 2x2 linear part
    after normalizing ``H[2, 2]`` to 1. That is the part that encodes scale,
    rotation, and shear. The perspective terms and the mapped image corners
    catch warps that would fold the page.
    """

    if homography is None or homography.shape != (3, 3) or not np.isfinite(homography).all():
        return False, "unstable homography", "non-finite homography"
    if abs(float(homography[2, 2])) < 1e-9:
        return False, "unstable homography", "degenerate homography"
    normalized = homography.astype(np.float64) / float(homography[2, 2])
    linear = normalized[:2, :2]
    determinant = float(np.linalg.det(linear))
    if determinant <= 0.2 or determinant >= 3.0:
        return False, "unstable homography", f"extreme determinant {determinant:.3f}"
    condition = float(np.linalg.cond(linear))
    if not math.isfinite(condition) or condition > 40.0:
        return False, "unstable homography", f"ill-conditioned matrix (cond={condition:.1f})"
    if abs(float(normalized[2, 0])) * width > 0.8 or abs(float(normalized[2, 1])) * height > 0.8:
        return False, "unstable homography", "extreme perspective"

    corners = np.array(
        [[0, 0, 1], [width - 1, 0, 1], [width - 1, height - 1, 1], [0, height - 1, 1]],
        dtype=np.float64,
    )
    mapped = (normalized @ corners.T).T
    if np.any(np.abs(mapped[:, 2]) < 1e-8) or not np.isfinite(mapped).all():
        return False, "unstable homography", "a corner maps through infinity"
    xy = mapped[:, :2] / mapped[:, 2:3]
    if not np.isfinite(xy).all():
        return False, "unstable homography", "non-finite mapped corners"
    area = abs(float(cv2.contourArea(xy.reshape(-1, 1, 2).astype(np.float32))))
    original = float(width * height)
    if original <= 0 or area < 0.35 * original or area > 2.5 * original:
        ratio = 0.0 if original <= 0 else area / original
        return False, "unstable homography", f"warped area ratio {ratio:.2f}"
    margin_x = 0.35 * width
    margin_y = 0.35 * height
    if (
        np.any(xy[:, 0] < -margin_x)
        or np.any(xy[:, 0] > width - 1 + margin_x)
        or np.any(xy[:, 1] < -margin_y)
        or np.any(xy[:, 1] > height - 1 + margin_y)
    ):
        return False, "unstable homography", "warped corners leave the frame"
    return True, "ok", "ok"


def _stack_glare_reduced(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    percentile: float,
) -> np.ndarray:
    """Fuse a low percentile of luminance with the same percentile of red.

    Glare is a bright spike that moves between frames, so a low percentile
    keeps the darker text pigment. OpenCV stores BGR, and channel 2 is red.
    Very low percentiles are blended back toward a gentler projection on
    high-frequency stroke edges so thin digits are not eaten.
    """

    gray_stack = np.stack(
        [
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            for image in images
        ],
        axis=0,
    )
    red_stack = np.stack(
        [image[:, :, 2] if image.ndim == 3 else image for image in images],
        axis=0,
    )
    valid = np.stack([(mask > 0) for mask in masks], axis=0)
    logger.info("Stack shape: %s (N, H, W).", tuple(gray_stack.shape))
    # Floor extremely aggressive settings; edge blend still protects strokes.
    effective = float(max(percentile, 8.0))
    gentle = float(max(effective, 35.0))
    gray_harsh, red_harsh = _project_channels(gray_stack, red_stack, valid, effective)
    fused_harsh = np.minimum(gray_harsh, red_harsh)
    if abs(gentle - effective) < 1e-6:
        fused = fused_harsh
    else:
        gray_soft, red_soft = _project_channels(gray_stack, red_stack, valid, gentle)
        fused_soft = np.minimum(gray_soft, red_soft)
        edge = _stroke_edge_mask(fused_soft)
        # On stroke edges, prefer the gentler projection; elsewhere keep glare cut.
        fused = fused_harsh * (1.0 - edge) + fused_soft * edge
    return np.clip(np.rint(fused), 0, 255).astype(np.uint8)


def _project_channels(
    gray_stack: np.ndarray,
    red_stack: np.ndarray,
    valid: np.ndarray,
    percentile: float,
) -> tuple[np.ndarray, np.ndarray]:
    count, height, width = gray_stack.shape
    if count == 1:
        return gray_stack[0].astype(np.float32), red_stack[0].astype(np.float32)

    gray_out = np.empty((height, width), np.float32)
    red_out = np.empty((height, width), np.float32)
    block = 128
    starts = range(0, height, block)
    for y0 in tqdm(
        starts,
        total=math.ceil(height / block),
        desc="Suppressing glare",
        unit="band",
        leave=False,
    ):
        y1 = min(height, y0 + block)
        mask = valid[:, y0:y1, :]
        gray_out[y0:y1] = _percentile_block(gray_stack[:, y0:y1, :], mask, percentile)
        red_out[y0:y1] = _percentile_block(red_stack[:, y0:y1, :], mask, percentile)
    return gray_out, red_out


def _percentile_block(values: np.ndarray, valid: np.ndarray, percentile: float) -> np.ndarray:
    """Low percentile along time. Invalid warp pixels are left out of the sort.

    ``nanpercentile`` walks Python for every masked pixel and is far too slow
    on a full frame. Sorting the valid samples and interpolating matches
    NumPy's linear percentile, and pixels no frame covers stay white.
    """

    chunk = values.astype(np.float32, copy=False)
    if valid.all():
        return np.percentile(chunk, percentile, axis=0).astype(np.float32)

    ordered = np.sort(np.where(valid, chunk, np.inf), axis=0)
    counts = valid.sum(axis=0)
    ranked = np.maximum(counts - 1, 0).astype(np.float32)
    position = (float(percentile) / 100.0) * ranked
    low = np.clip(np.floor(position).astype(np.intp), 0, ordered.shape[0] - 1)
    high = np.clip(np.ceil(position).astype(np.intp), 0, ordered.shape[0] - 1)
    weight = (position - np.floor(position)).astype(np.float32)
    low_values = np.take_along_axis(ordered, low[None, ...], axis=0)[0]
    high_values = np.take_along_axis(ordered, high[None, ...], axis=0)[0]
    mixed = low_values * (1.0 - weight) + high_values * weight
    mixed = np.where(counts > 0, mixed, 255.0)
    return np.where(np.isfinite(mixed), mixed, 255.0).astype(np.float32)


def _soften_specular_highlights(
    image: np.ndarray,
    clip_percentile: float = SPECULAR_CLIP_PERCENTILE,
) -> np.ndarray:
    """Compress only the brightest specular tail (~top 2–5%) toward local page tone.

    Unlike a harsh temporal low-percentile, this leaves ordinary bright page
    pixels and thin dark strokes alone.
    """

    gray = image.astype(np.float32)
    hi = float(np.percentile(gray, clip_percentile))
    if not math.isfinite(hi) or hi >= 254.5:
        return image
    # Soft ceiling just under the specular peak.
    ceiling = float(np.percentile(gray, max(90.0, clip_percentile - 3.0)))
    if hi - ceiling < 1.0:
        return image
    softened = gray.copy()
    hot = gray > hi
    if not np.any(hot):
        return image
    # Pull specular blooms down to the local non-glare ceiling.
    softened[hot] = ceiling + (gray[hot] - hi) * 0.15
    # Feather the transition so digit edges are not posterized.
    blend = np.clip((gray - ceiling) / max(1.0, hi - ceiling), 0.0, 1.0)
    out = gray * (1.0 - 0.85 * blend) + softened * (0.85 * blend)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _stroke_edge_mask(image: np.ndarray) -> np.ndarray:
    """Soft mask of high-frequency dark stroke edges in ``[0, 1]``."""

    gray = image.astype(np.float32)
    if gray.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    mag = cv2.convertScaleAbs(lap)
    mag = mag.astype(np.float32)
    # Emphasize dark-side edges (ink) over bright glare boundaries.
    dark = gray < float(np.percentile(gray, 55))
    mag = np.where(dark, mag * 1.5, mag * 0.35)
    if float(mag.max()) < 1e-3:
        return np.zeros_like(gray, dtype=np.float32)
    norm = mag / float(np.percentile(mag, 98) + 1e-3)
    mask = np.clip(norm, 0.0, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.8)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def _preserve_stroke_edges(source: np.ndarray, enhanced: np.ndarray) -> np.ndarray:
    """Blend source stroke detail back into the CLAHE result where ink edges exist."""

    src = source.astype(np.float32)
    dst = enhanced.astype(np.float32)
    edge = _stroke_edge_mask(source)
    # Where strokes exist, keep the darker of source/enhanced (ink) while
    # still allowing CLAHE to lift faint midtones elsewhere.
    darker = np.minimum(src, dst)
    mixed = dst * (1.0 - 0.65 * edge) + darker * (0.65 * edge)
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def _flatten_illumination(image: np.ndarray) -> np.ndarray:
    """Divide out the slow backlight and normalize back to 0–255.

    Morphological closing removes thin dark strokes, so it tracks the screen
    rather than the ink. A wide Gaussian tracks broad glare. The brighter of
    the two is the background map. Both are estimated at reduced resolution
    because the backlight varies slowly.
    """

    original = image.astype(np.float32)
    background = np.maximum(_background_map(original), 1.0)
    median = float(np.median(background))
    background = np.maximum(background, max(1.0, 0.25 * median))
    ratio = original / background
    ratio = np.nan_to_num(ratio, nan=1.0, posinf=1.0, neginf=0.0)
    # Wider high percentile keeps thin light-gray strokes from clipping away.
    low = float(np.percentile(ratio, 0.5))
    high = float(np.percentile(ratio, 99.8))
    if not math.isfinite(low) or not math.isfinite(high) or high - low < 1e-4:
        normalized = cv2.normalize(original, None, 0, 255, cv2.NORM_MINMAX)
        return normalized.astype(np.uint8)
    scaled = (ratio - low) / (high - low)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def _background_map(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    small_w = max(16, width // 4)
    small_h = max(16, height // 4)
    small = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
    kernel_size = _odd(max(min(small_h, small_w) // 6, 15))
    blurred = cv2.GaussianBlur(small, (kernel_size, kernel_size), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    background = np.maximum(blurred, closed)
    return cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)


def _unsharp_mask(image: np.ndarray, amount: float, sigma: float) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def _odd(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 else value + 1


def _save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.dtype != np.uint8:
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    image = np.ascontiguousarray(image)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RestorationError(f"Could not encode image: {path.name}")
    try:
        path.write_bytes(encoded.tobytes())
    except OSError as exc:
        raise RestorationError(f"Could not write {path}: {exc}") from exc


def _format_reasons(reasons: dict[str, int]) -> str:
    if not reasons:
        return "none"
    ordered = sorted(reasons.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{count} {name}" for name, count in ordered)


def _log_output(
    sharpest_path: Path,
    second_sharpest_path: Path | None,
    stacked_path: Path | None,
    enhanced_path: Path,
) -> None:
    logger.info("Wrote %s", sharpest_path)
    if second_sharpest_path is not None:
        logger.info("Wrote %s", second_sharpest_path)
    if stacked_path is not None:
        logger.info("Wrote %s", stacked_path)
    logger.info("Wrote %s", enhanced_path)
