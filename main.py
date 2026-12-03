#!/usr/bin/env python3
"""CLI for restoring and transcribing screen text from a handheld video."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tqdm import tqdm

from restorer import RestorationError, RestorationResult, restore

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
        result = restore(
            video_path=args.video,
            output_dir=args.output_dir,
            start=args.start,
            end=args.end,
            top_n=args.top_n,
            percentile=args.percentile,
        )
    except RestorationError as exc:
        log.error("%s", exc)
        return 1

    if args.skip_ocr:
        log.info("OCR skipped. Restored images are in %s", result.output_dir)
        return 0

    try:
        from ocr_reader import OCRError, transcribe
    except ImportError as exc:
        log.error("OCR dependencies are missing (%s). Restore-only mode is --skip-ocr.", exc)
        log.error("Restored images were kept in %s", result.output_dir)
        return 1

    try:
        body = transcribe(
            enhanced_path=result.enhanced_path,
            sharpest_path=result.sharpest_path,
            second_sharpest_path=result.second_sharpest_path,
            model=args.model,
        )
    except OCRError as exc:
        log.error("%s", exc)
        log.error("Restored images were kept in %s", result.output_dir)
        return 1

    markdown = _markdown(result, args.model, body)
    destination = result.output_dir / TRANSCRIPTION_NAME
    try:
        destination.write_text(markdown, encoding="utf-8")
    except OSError as exc:
        log.error("Could not write %s: %s", destination, exc)
        return 1

    log.info("Transcription saved to %s", destination)
    print(markdown)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Restore text and equations from a shaky, overexposed screen video, "
            "then transcribe the result with Gemini."
        ),
        formatter_class=_HelpFormatter,
        epilog=(
            "examples:\n"
            "  python main.py --video lecture.mp4 --start 6.5 --end 8.5\n"
            "  python main.py --video lecture.mp4 --top-n 40 --percentile 20 --model gemini-2.5-pro\n"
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
        default=25.0,
        help="Lower temporal percentile used to suppress glare. 15–30 is the useful range.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Directory for images and transcription.md.")
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Gemini model id. gemini-2.5-flash is the default; use gemini-2.5-pro for a slower, more careful read.",
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="Restore the images and skip the Gemini API. Nothing is uploaded.",
    )
    return parser


def _markdown(result: RestorationResult, model: str, body: str) -> str:
    if result.requested_start is None and result.requested_end is None:
        segment = f"full video ({result.duration_sec:.3f}s)"
    else:
        start = "0s" if result.requested_start is None else f"{result.requested_start:.3f}s"
        end = "end of video" if result.requested_end is None else f"{result.requested_end:.3f}s"
        segment = f"{start} – {end}"
    lines = [
        "# Transcription",
        "",
        f"- Video: `{result.video_path}`",
        f"- Segment: {segment}",
        f"- Model: `{model}`",
        f"- Frames extracted: {result.frames_extracted}",
        f"- Sharp frames selected: {result.frames_selected}",
        f"- Heavily blurred frames discarded: {result.frames_discarded_blur}",
        f"- Frames aligned into the stack: {result.frames_aligned}",
        f"- Glare percentile: {result.percentile:g}",
        "",
        "---",
        "",
        body.rstrip(),
        "",
    ]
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
