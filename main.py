#!/usr/bin/env python3
"""CLI for restoring and transcribing screen text from a handheld video."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tqdm import tqdm

from restorer import (
    DEFAULT_ALL_SECTIONS_CHUNK_SECONDS,
    DEFAULT_ALL_SECTIONS_OVERLAP,
    DEFAULT_GLARE_PERCENTILE,
    DEFAULT_MIN_SHARPNESS_RATIO,
    RestorationError,
    RestorationResult,
    apply_orientation_to_paths,
    chunk_prefix,
    probe_video,
    restore,
    sliding_windows,
)

TRANSCRIPTION_NAME = "transcription.md"


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Show argument defaults and keep the example block unwrapped."""


class _TqdmHandler(logging.Handler):
    """Send logs to stderr without breaking an active tqdm bar."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record), file=sys.stderr)
        except Exception:
            self.handleError(record)


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    _configure_logging()
    parser = _build_parser()
    args = parser.parse_args(argv)
    log = logging.getLogger("screenrestorer")

    try:
        if args.all_sections:
            results = _restore_all_sections(args, log)
        else:
            results = [
                restore(
                    video_path=args.video,
                    output_dir=args.output_dir,
                    start=args.start,
                    end=args.end,
                    top_n=args.top_n,
                    percentile=args.percentile,
                    min_sharpness_ratio=args.min_sharpness_ratio,
                    orientation=args.orientation,
                )
            ]
            results = [_maybe_confirm_orientation(results, args, log)]
    except RestorationError as exc:
        log.error("%s", exc)
        return 1

    if args.skip_ocr:
        log.info("OCR skipped. Restored images are in %s", results[0].output_dir)
        return 0

    try:
        from ocr_reader import MERGE_MODEL, OCRError, transcribe, transcribe_chunks
    except ImportError as exc:
        log.error("OCR dependencies are missing (%s). Restore-only mode is --skip-ocr.", exc)
        log.error("Restored images were kept in %s", results[0].output_dir)
        return 1

    try:
        if len(results) == 1 and results[0].chunk_label is None:
            body = transcribe(
                enhanced_path=results[0].enhanced_path,
                sharpest_path=results[0].sharpest_path,
                second_sharpest_path=results[0].second_sharpest_path,
                sharp_paths=results[0].sharp_paths,
                model=args.model,
            )
            per_chunk: list[tuple[str, str]] | None = None
            merge_model = None
        else:
            chunks = [
                {
                    "label": result.chunk_label
                    or f"chunk_{index:02d} ({_segment_label(result)})",
                    "enhanced_path": result.enhanced_path,
                    "sharpest_path": result.sharpest_path,
                    "second_sharpest_path": result.second_sharpest_path,
                    "sharp_paths": result.sharp_paths,
                    "start": result.requested_start,
                    "end": result.requested_end,
                }
                for index, result in enumerate(results, start=1)
            ]
            merge_model = MERGE_MODEL
            body, per_chunk = transcribe_chunks(
                chunks,
                model=args.model,
                merge_model=merge_model,
            )
    except OCRError as exc:
        log.error("%s", exc)
        log.error("Restored images were kept in %s", results[0].output_dir)
        return 1

    markdown = _markdown(results, args.model, body, per_chunk=per_chunk, merge_model=merge_model)
    destination = results[0].output_dir / TRANSCRIPTION_NAME
    try:
        destination.write_text(markdown, encoding="utf-8")
    except OSError as exc:
        log.error("Could not write %s: %s", destination, exc)
        return 1

    log.info("Transcription saved to %s", destination)
    print(markdown)
    return 0


def _restore_all_sections(args: argparse.Namespace, log: logging.Logger) -> list[RestorationResult]:
    fps, duration, _frame_count = probe_video(args.video)
    windows = sliding_windows(
        duration_sec=duration,
        chunk_seconds=args.chunk_seconds,
        overlap=args.overlap,
        start=args.start,
        end=args.end,
    )
    log.info(
        "Sliding-window mode: %d chunk(s) over %.3fs (chunk=%.3fs, overlap=%.3fs, %.3f fps).",
        len(windows),
        duration,
        args.chunk_seconds,
        args.overlap,
        fps,
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[RestorationResult] = []
    locked_orientation: int | str = args.orientation

    for index, (start, end) in enumerate(windows, start=1):
        prefix = chunk_prefix(index)
        label = f"chunk_{index:02d} ({start:.3f}s – {end:.3f}s)"
        log.info("Restoring %s.", label)
        result = restore(
            video_path=args.video,
            output_dir=output_dir,
            start=start,
            end=end,
            top_n=args.top_n,
            percentile=args.percentile,
            min_sharpness_ratio=args.min_sharpness_ratio,
            file_prefix=prefix,
            chunk_label=label,
            orientation=locked_orientation,
        )
        results.append(result)

        if index == 1 and str(args.orientation).lower() == "auto":
            confirmed = _confirm_first_chunk_orientation(result, args, log)
            locked_orientation = confirmed.orientation
            results[0] = confirmed
            log.info(
                "Locking orientation at %d° for the remaining %d chunk(s).",
                locked_orientation,
                len(windows) - 1,
            )

    return results


def _confirm_first_chunk_orientation(
    result: RestorationResult,
    args: argparse.Namespace,
    log: logging.Logger,
) -> RestorationResult:
    """Optionally ask Grok to verify upright text on chunk 1 when orientation is auto."""

    if args.skip_ocr:
        return result
    if not result.sharpest_path.is_file():
        return result

    try:
        from ocr_reader import OCRError, detect_orientation_grok
    except ImportError:
        return result

    try:
        grok_delta = detect_orientation_grok(result.sharpest_path, model=args.model)
    except OCRError as exc:
        log.warning("Grok orientation check skipped: %s", exc)
        return result

    if grok_delta % 360 == 0:
        return result

    log.info(
        "Grok reports the cropped screen is still upside-down. Applying an extra %d° rotation.",
        grok_delta,
    )
    paths = _result_image_paths(result)
    apply_orientation_to_paths(paths, grok_delta)
    result.orientation = (result.orientation + grok_delta) % 360
    return result


def _maybe_confirm_orientation(
    results: list[RestorationResult],
    args: argparse.Namespace,
    log: logging.Logger,
) -> RestorationResult:
    if not results:
        raise RestorationError("No restoration result to confirm orientation for.")
    if str(args.orientation).lower() != "auto":
        return results[0]
    return _confirm_first_chunk_orientation(results[0], args, log)


def _result_image_paths(result: RestorationResult) -> list[Path]:
    paths: list[Path] = []
    for path in (
        result.sharpest_path,
        result.second_sharpest_path,
        result.stacked_path,
        result.enhanced_path,
        *result.sharp_paths,
    ):
        if path is not None and path not in paths:
            paths.append(path)
    return paths


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Restore text and equations from a shaky, overexposed screen video, "
            "then transcribe the result with xAI Grok Vision."
        ),
        formatter_class=_HelpFormatter,
        epilog=(
            "examples:\n"
            "  python main.py --video lecture.mp4 --start 6.5 --end 8.5\n"
            "  python main.py --video lecture.mp4 --top-n 40 --percentile 20 --model grok-4.3\n"
            "  python main.py --video lecture.mp4 --all-sections --orientation 180\n"
            "  python main.py --video lecture.mp4 --all-sections --chunk-seconds 0.8 --overlap 0.3\n"
            "  python main.py --video lecture.mp4 --skip-ocr --output-dir restored\n"
        ),
    )
    parser.add_argument("--video", required=True, type=Path, help="Input video of a phone or monitor screen.")
    parser.add_argument("--start", type=float, default=None, help="Segment start in seconds (inclusive).")
    parser.add_argument("--end", type=float, default=None, help="Segment end in seconds (exclusive).")
    parser.add_argument("--top-n", type=int, default=25, help="How many of the sharpest frames to keep.")
    parser.add_argument(
        "--percentile",
        type=float,
        default=DEFAULT_GLARE_PERCENTILE,
        help=(
            "Lower temporal percentile used to suppress glare. "
            "30–40 preserves thin math strokes; 15–20 is harsher and can erase digits."
        ),
    )
    parser.add_argument(
        "--min-sharpness-ratio",
        type=float,
        default=DEFAULT_MIN_SHARPNESS_RATIO,
        help=(
            "Keep frames at least this fraction as sharp as the best frame in the window. "
            "Higher values reject motion-smeared scroll frames; local Laplacian peaks are preferred."
        ),
    )
    parser.add_argument(
        "--orientation",
        choices=["auto", "0", "90", "180", "270"],
        default="auto",
        help=(
            "Clockwise rotation applied to the cropped phone screen before OCR. "
            "auto uses text-line projection / Tesseract OSD when available, then a Grok "
            "upright check on the first chunk when OCR is enabled."
        ),
    )
    parser.add_argument(
        "--all-sections",
        action="store_true",
        help=(
            "Process the whole video (or --start/--end range) as overlapping time windows "
            "so panning and scrolling content is restored from start to finish."
        ),
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=DEFAULT_ALL_SECTIONS_CHUNK_SECONDS,
        help="Window length in seconds when --all-sections is set.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=DEFAULT_ALL_SECTIONS_OVERLAP,
        help="Overlap between consecutive windows when --all-sections is set.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Directory for images and transcription.md.")
    parser.add_argument(
        "--model",
        default="grok-4.7",
        help=(
            "xAI Grok vision model id. grok-4.7 is the default; "
            "pass any vision-capable id available to your key."
        ),
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="Restore the images and skip the Grok API. Nothing is uploaded.",
    )
    return parser


def _segment_label(result: RestorationResult) -> str:
    if result.requested_start is None and result.requested_end is None:
        return f"full video ({result.duration_sec:.3f}s)"
    start = "0s" if result.requested_start is None else f"{result.requested_start:.3f}s"
    end = "end of video" if result.requested_end is None else f"{result.requested_end:.3f}s"
    return f"{start} – {end}"


def _markdown(
    results: list[RestorationResult],
    model: str,
    body: str,
    per_chunk: list[tuple[str, str]] | None = None,
    merge_model: str | None = None,
) -> str:
    primary = results[0]
    if len(results) == 1 and primary.chunk_label is None:
        segment = _segment_label(primary)
        lines = [
            "# Transcription",
            "",
            f"- Video: `{primary.video_path}`",
            f"- Segment: {segment}",
            f"- Model: `{model}`",
            f"- Orientation: {primary.orientation}°",
            f"- Screen detected: {'yes' if primary.screen_detected else 'no'}",
            f"- Scroll-aware frames: {'yes' if primary.scroll_detected else 'no'}",
            f"- Frames extracted: {primary.frames_extracted}",
            f"- Sharp frames selected: {primary.frames_selected}",
            f"- Heavily blurred frames discarded: {primary.frames_discarded_blur}",
            f"- Frames aligned into the stack: {primary.frames_aligned}",
            f"- Glare percentile: {primary.percentile:g}",
            f"- Min sharpness ratio: {primary.min_sharpness_ratio:g}",
            "",
            "---",
            "",
            body.rstrip(),
            "",
        ]
        return "\n".join(lines)

    lines = [
        "# Transcription",
        "",
        f"- Video: `{primary.video_path}`",
        f"- Mode: sliding-window (`--all-sections`)",
        f"- Chunks: {len(results)}",
        f"- Model: `{model}`",
        f"- Orientation: {primary.orientation}°",
    ]
    if merge_model:
        lines.append(f"- Merge model: `{merge_model}`")
    lines.extend(
        [
            f"- Glare percentile: {primary.percentile:g}",
            f"- Min sharpness ratio: {primary.min_sharpness_ratio:g}",
            "",
            "## Chunks",
            "",
        ]
    )
    for result in results:
        label = result.chunk_label or _segment_label(result)
        mode = "scroll-sharp" if result.scroll_detected else "stack"
        lines.append(
            f"- {label}: extracted {result.frames_extracted}, "
            f"selected {result.frames_selected}, aligned {result.frames_aligned}, "
            f"blur-discarded {result.frames_discarded_blur}, mode={mode}, "
            f"screen={'yes' if result.screen_detected else 'no'}"
        )
    lines.extend(["", "---", "", "## Combined", "", body.rstrip(), ""])
    if per_chunk:
        lines.extend(["", "## Per-chunk transcriptions", ""])
        for label, text in per_chunk:
            lines.extend([f"### {label}", "", text.rstrip(), ""])
    return "\n".join(lines)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue


def _configure_logging() -> None:
    handler = _TqdmHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    root.addHandler(handler)


if __name__ == "__main__":
    raise SystemExit(main())
