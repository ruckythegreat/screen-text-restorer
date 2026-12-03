# Screen Text Restorer

Restore and transcribe text and equations from a handheld video of a smartphone or monitor. The clip can be shaky, motion-blurred, and washed out by screen glare.

The tool keeps the sharpest frames, aligns them to cancel shake and tilt, suppresses glare that moves between frames, and writes a contrast-enhanced still. With an xAI API key it then transcribes that still with Grok Vision, cross-checking it against the sharpest unaltered frame(s). Math is returned as LaTeX. Uncertain tokens are marked with `[?]`.

For videos that pan, scroll, or otherwise change what is on screen, `--all-sections` walks the full timeline in overlapping windows, restores each window independently, transcribes each chunk with Grok, and merges the overlapping readings into one continuous Markdown document.

OCR uploads the restored image and the raw frames to the xAI Grok API. Use `--skip-ocr` when the footage should stay on this machine.

## Setup

Python 3.10 or newer.

```powershell
cd screen-text-restorer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

Set an xAI API key in the environment. The key is read from `XAI_API_KEY` so it does not have to appear on the command line.

```powershell
$env:XAI_API_KEY = "your-key"
```

```bash
export XAI_API_KEY="your-key"
```

Get a key from [xAI Console](https://console.x.ai/). The client talks to `https://api.x.ai/v1` through the OpenAI-compatible SDK.

## Examples

Restore a two-second moment and transcribe it with the default vision model, `grok-4.7`:

```powershell
python main.py --video .\lecture.mp4 --start 6.5 --end 8.5 --output-dir .\output
```

Harsher glare suppression, a larger frame stack, and another vision-capable Grok model:

```powershell
python main.py --video .\lecture.mp4 --start 6.5 --end 8.5 --top-n 40 --percentile 20 --model grok-4.3
```

Restore and transcribe an entire panning or scrolling recording with overlapping 1.5s windows:

```powershell
python main.py --video .\lecture.mp4 --all-sections --chunk-seconds 1.5 --overlap 0.5 --output-dir .\output
```

Limit sliding-window mode to part of the file, keep slightly blurrier frames, and skip OCR:

```powershell
python main.py --video .\lecture.mp4 --all-sections --start 10 --end 40 --min-sharpness-ratio 0.05 --skip-ocr --output-dir .\restored
```

Images only, with nothing uploaded:

```powershell
python main.py --video .\lecture.mp4 --skip-ocr --output-dir .\restored
```

`--end` is exclusive. Both times are seconds. The cut is `round(seconds * fps)` using the frame rate reported by the container. On a variable-frame-rate phone video that boundary can drift by a few frames, so leave a little margin around the moment you care about.

## CLI

| Argument | Default | Meaning |
| --- | --- | --- |
| `--video` | required | Input video. |
| `--start` | start of the file | Segment start in seconds, inclusive. With `--all-sections`, bounds the overall range. |
| `--end` | end of the file | Segment end in seconds, exclusive. With `--all-sections`, bounds the overall range. |
| `--top-n` | `25` | Sharpest frames to keep. Frames much softer than the best one are still dropped. |
| `--percentile` | `25` | Lower temporal percentile. Lower values suppress glare more aggressively. |
| `--min-sharpness-ratio` | `0.05` | Keep frames at least this fraction as sharp as the best frame. Lower values retain slightly motion-blurred frames. |
| `--all-sections` | off | Process overlapping time windows across the video (or `--start`/`--end` range). |
| `--chunk-seconds` | `1.5` | Window length in seconds when `--all-sections` is set. |
| `--overlap` | `0.5` | Overlap between consecutive windows so text near edges is not cut off. |
| `--output-dir` | `output` | Where images and `transcription.md` are written. |
| `--model` | `grok-4.7` | Any vision-capable Grok model id available to your key (for example `grok-4.3`). |
| `--skip-ocr` | off | Skip the API call. |

Progress is written to stderr. The transcription is printed to stdout and saved to `transcription.md`. When multiple chunks are transcribed, a final text-only merge uses `grok-4.3`.

## Output

Single-segment mode:

| File | Contents |
| --- | --- |
| `01_sharpest_raw.png` | Sharpest decoded frame, unaltered. Baseline for comparison. |
| `01b_second_sharpest_raw.png` | Second-sharpest usable frame. Written when at least two frames survive blur rejection. |
| `02_stacked_glare_reduced.png` | Low-percentile fusion of the aligned luminance stack and the red channel, before contrast enhancement. |
| `03_final_enhanced.png` | Illumination-flattened, CLAHE-enhanced, denoised, and lightly sharpened still. Primary OCR image. |
| `transcription.md` | Run metadata plus the transcription. Omitted when `--skip-ocr` is set. |

`--all-sections` mode writes numbered chunk files into the same `--output-dir`:

| File | Contents |
| --- | --- |
| `chunk_01_sharpest_raw.png` | Sharpest raw frame for window 1. |
| `chunk_01_enhanced.png` | Enhanced stack for window 1. |
| `chunk_02_sharpest_raw.png` | Sharpest raw frame for window 2. |
| `chunk_02_enhanced.png` | Enhanced stack for window 2. |
| `…` | Continuing through the last window. |
| `transcription.md` | Combined merge, plus per-chunk sections for reference. |

Each window also writes `chunk_XX_second_sharpest_raw.png` and `chunk_XX_stacked_glare_reduced.png` when those stages produce output.

## Pipeline

1. **Ingest.** OpenCV reads only the requested time slice (or each sliding window). Sharpness is the variance of a Laplacian on the grayscale frame. The sharpest frame is the alignment reference.
2. **Rank.** The top `--top-n` frames stay in memory. A frame softer than `--min-sharpness-ratio` of the best score is treated as heavily motion-blurred and discarded. The sharpest frame is always kept.
3. **Align.** ORB with 3000 features matches the reference. When ORB finds little texture and the installed OpenCV includes AKAZE (OpenCV 4 does; some OpenCV 5 wheels do not), AKAZE is used instead. Lowe's ratio test keeps unambiguous pairs. `findHomography` uses RANSAC with a 5 pixel threshold. A frame is skipped when it has too few inliers, when those inliers sit in one corner, or when the homography is distorted (determinant, condition number, perspective, mapped area, and overlap). Surviving frames are warped onto the reference. Borders are filled white so a low percentile cannot turn them into false text.
4. **Stack.** Aligned frames form an `(N, H, W)` luminance volume and a second volume from the red channel (`BGR[:, :, 2]`). A lower percentile along time drops bright glare spikes. The darker of the two projections is kept.
5. **Enhance.** A wide Gaussian and a morphological closing estimate the backlight. Dividing by that map flattens uneven illumination. CLAHE (`clipLimit=4.0`, `8x8` tiles) lifts faint strokes. A bilateral filter quiets noise, then a light unsharp mask (`addWeighted`) restores edges.
6. **Transcribe.** One Grok Vision request per restored window receives the enhanced image and the sharpest raw frame as base64 `data:image/png;base64,...` `image_url` parts. The prompt asks for Markdown, LaTeX (`$...$` and `$$...$$`), context reconstructions of washed-out symbols, and `[?]` on low-confidence tokens. Transient API errors are retried.
7. **Merge (`--all-sections`).** After every chunk is transcribed, a text-only Grok call (`grok-4.3`) merges the chronological readings and removes duplicate lines caused by window overlap.

## Tuning

- Glare still covering the letters: lower `--percentile` toward 15 or 20, and use a slice where the bright spot moves. A static glare spot is handled by illumination flattening, not by the percentile.
- Speckled or broken letters: raise `--percentile` toward 30 or 40. A very low percentile starts keeping dark sensor noise.
- Ghosting or doubled text: the clip likely contains a cut or a large pan. Narrow `--start` and `--end`, or use `--all-sections` so each window covers a steadier moment.
- Only one frame in the stack: the other frames were too blurred to match, or the screen was too blown out for features. Lower `--min-sharpness-ratio` a little, or pick a steadier moment. The enhancer still runs on the sharpest frame.
- Scrolling or panning content cut off at window edges: raise `--overlap` (for example `0.75`) or shorten `--chunk-seconds`.

## Troubleshooting

- **Video file not found / could not open.** Check the path. Install `opencv-python` on its own. Installing `opencv-python` and `opencv-python-headless` together makes OpenCV fail to import.
- **XAI_API_KEY is not set.** Export the key, or run with `--skip-ocr`. A failed OCR call leaves the restored images in `--output-dir`.
- **Empty or blocked transcription.** The model sometimes refuses a request. The error is printed and the images remain for another attempt with a different `--model`.
- **Model 404 / not available.** Older ids such as `grok-2-vision-1212` may be retired for your key. Use a current vision-capable model (`grok-4.7` is the default) or list models with your key against `https://api.x.ai/v1/models`.
- **`--overlap` must be smaller than `--chunk-seconds`.** The step between windows is `chunk_seconds - overlap` and must stay positive.
