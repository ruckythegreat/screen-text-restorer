"""Restore text in a shaky, glare-struck screen recording.

The pipeline scores frames by Laplacian variance, keeps the sharpest few,
locks them to the sharpest frame with a RANSAC homography, and suppresses
moving glare with a low temporal percentile. A red-channel projection is
fused in because screen glare usually hits blue and green harder than red.
Illumination flattening and CLAHE then lift faint strokes.
"""

from __future__ import annotations

import heapq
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
BLUR_FLOOR_RATIO = 0.15
ORB_FEATURES = 3000
LOWE_RATIO = 0.75
MIN_GOOD_MATCHES = 12
MIN_INLIERS = 20
MIN_INLIER_RATIO = 0.25
MIN_OVERLAP = 0.50
FEATURE_MAX_DIM = 1600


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
    sharpest_path: Path
    second_sharpest_path: Path | None
    stacked_path: Path
    enhanced_path: Path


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
    percentile: float = 25.0,
) -> RestorationResult:
    """Run extraction, alignment, glare suppression, and contrast enhancement.

    ``start`` and ``end`` are seconds. The end time is exclusive. ``percentile``
    is the lower temporal percentile used to drop bright glare (25 is a strong
    default; 15–20 is harsher, 30–40 is gentler).
    """

    video_path = Path(video_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    _validate_settings(video_path, output_dir, start, end, top_n, percentile)
    if percentile > 50:
        logger.warning(
            "Percentile %.1f keeps brighter pixels. Values from 15 to 30 suppress glare more strongly.",
            percentile,
        )

    selected, extracted, discarded_blur, fps, duration = _select_sharp_frames(
        video_path, start, end, top_n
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
        "Sharpest frame is #%d at %.3fs (Laplacian variance %.1f). "
        "Kept %d of the top candidates and discarded %d heavily blurred one(s).",
        reference.index,
        reference.timestamp,
        reference.sharpness,
        len(selected),
        discarded_blur,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    sharpest_path = output_dir / SHARPEST_NAME
    _save_png(sharpest_path, reference.image)
    second_sharpest_path: Path | None = None
    if len(selected) > 1:
        second_sharpest_path = output_dir / SECOND_SHARPEST_NAME
        _save_png(second_sharpest_path, selected[1].image)

    alignment = _align_frames(reference.image, [item.image for item in selected[1:]])
    aligned_count = alignment.accepted_candidates + 1
    logger.info(
        "Homography alignment passed for %d of %d candidate frame(s) using %s. "
        "The stack has %d frame(s), including the reference. Rejected: %s.",
        alignment.accepted_candidates,
        alignment.rejected_candidates + alignment.accepted_candidates,
        alignment.detector_name or "n/a",
        aligned_count,
        _format_reasons(alignment.reasons),
    )
    if alignment.accepted_candidates == 0 and alignment.rejected_candidates > 0:
        logger.warning(
            "No candidate frame produced a stable homography. "
            "The enhanced image is the sharpest frame only. "
            "A steadier moment, or a slightly wider time slice, usually gives the matcher more texture."
        )

    stacked = _stack_glare_reduced(alignment.images, alignment.masks, percentile)
    stacked_path = output_dir / STACKED_NAME
    _save_png(stacked_path, stacked)

    logger.info("Enhancing contrast.")
    enhanced = enhance(stacked)
    enhanced_path = output_dir / ENHANCED_NAME
    _save_png(enhanced_path, enhanced)

    _log_output(sharpest_path, second_sharpest_path, stacked_path, enhanced_path)
    return RestorationResult(
        output_dir=output_dir,
        video_path=video_path,
        fps=fps,
        duration_sec=duration,
        requested_start=start,
        requested_end=end,
        frames_extracted=extracted,
        frames_selected=len(selected),
        frames_discarded_blur=discarded_blur,
        frames_aligned=aligned_count,
        frames_rejected=alignment.rejected_candidates,
        rejection_reasons=dict(alignment.reasons),
        best_sharpness=reference.sharpness,
        percentile=percentile,
        sharpest_path=sharpest_path,
        second_sharpest_path=second_sharpest_path,
        stacked_path=stacked_path,
        enhanced_path=enhanced_path,
    )


def enhance(image: np.ndarray) -> np.ndarray:
    """Flatten backlight, then recover faint strokes without boosting noise."""

    if image.ndim != 2:
        raise RestorationError("Enhancement expects a single-channel image.")
    flattened = _flatten_illumination(image)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(flattened)
    # Denoise before sharpening. The reverse order would blur the edges just added.
    denoised = cv2.bilateralFilter(contrasted, d=5, sigmaColor=28, sigmaSpace=28)
    return _unsharp_mask(denoised, amount=0.45, sigma=1.0)


def _validate_settings(
    video_path: Path,
    output_dir: Path,
    start: float | None,
    end: float | None,
    top_n: int,
    percentile: float,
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


def _select_sharp_frames(
    video_path: Path,
    start: float | None,
    end: float | None,
    top_n: int,
) -> tuple[list[_Frame], int, int, float, float]:
    """Score every frame in the slice and keep the sharpest ``top_n`` in memory."""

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
        # Min-heap of the sharpest frames seen so far: (score, index, timestamp, image).
        # The index tie-break keeps heapq from ever comparing the ndarray itself.
        best: list[tuple[float, int, float, np.ndarray]] = []
        extracted = 0
        index = start_idx
        progress = tqdm(total=expected, desc="Scoring frames", unit="frame")
        try:
            while end_idx is None or index < end_idx:
                ok, frame = capture.read()
                if not ok or frame is None or frame.size == 0:
                    break
                frame = _as_bgr(frame)
                score = _sharpness(frame)
                timestamp = index / fps
                if len(best) < top_n:
                    heapq.heappush(best, (score, index, timestamp, frame.copy()))
                elif score > best[0][0]:
                    heapq.heapreplace(best, (score, index, timestamp, frame.copy()))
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

    ranked = [
        _Frame(index=item[1], timestamp=item[2], sharpness=item[0], image=item[3])
        for item in sorted(best, key=lambda item: item[0], reverse=True)
    ]
    kept, discarded = _drop_blurred(ranked)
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

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _drop_blurred(ranked: list[_Frame]) -> tuple[list[_Frame], int]:
    if not ranked:
        return [], 0
    best = ranked[0].sharpness
    if best <= 1e-6:
        return ranked[:1], max(0, len(ranked) - 1)
    floor = BLUR_FLOOR_RATIO * best
    kept = [frame for frame in ranked if frame.sharpness >= floor]
    if not kept:
        kept = ranked[:1]
    return kept, len(ranked) - len(kept)


def _align_frames(reference: np.ndarray, candidates: list[np.ndarray]) -> _Alignment:
    height, width = reference.shape[:2]
    full_mask = np.full((height, width), 255, np.uint8)
    images = [reference]
    masks = [full_mask]
    if not candidates:
        return _Alignment(images=images, masks=masks, accepted_candidates=0, rejected_candidates=0, detector_name="none")

    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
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
    """

    gray_stack = np.stack([cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images], axis=0)
    red_stack = np.stack([image[:, :, 2] for image in images], axis=0)
    valid = np.stack([(mask > 0) for mask in masks], axis=0)
    logger.info("Stack shape: %s (N, H, W).", tuple(gray_stack.shape))
    gray_projection, red_projection = _project_channels(gray_stack, red_stack, valid, percentile)
    # The darker pixel is the one glare lifted less. Text is dark in both.
    fused = np.minimum(gray_projection, red_projection)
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
    low = float(np.percentile(ratio, 1.0))
    high = float(np.percentile(ratio, 99.5))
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
    stacked_path: Path,
    enhanced_path: Path,
) -> None:
    logger.info("Wrote %s", sharpest_path)
    if second_sharpest_path is not None:
        logger.info("Wrote %s", second_sharpest_path)
    logger.info("Wrote %s", stacked_path)
    logger.info("Wrote %s", enhanced_path)
