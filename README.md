# Screen Text Restorer

Restore and transcribe text and equations from a handheld video of a smartphone or monitor. The clip can be shaky, motion-blurred, and washed out by screen glare.

The tool keeps the sharpest frames, aligns them to cancel shake and tilt, suppresses glare that moves between frames, and writes a contrast-enhanced still. With a Gemini API key it then transcribes that still, cross-checking it against the two sharpest unaltered frames. Math is returned as LaTeX. Uncertain tokens are marked with `[?]`.

OCR uploads the restored image and the raw frames to the Gemini API. Use `--skip-ocr` when the footage should stay on this machine.

## Setup

Python 3.10 or newer.

```powershell
cd screen-text-restorer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

Set a Gemini API key in the environment. The key is read from the environment so it does not have to appear on the command line.

```powershell
$env:GEMINI_API_KEY = "your-key"
```

```bash
export GEMINI_API_KEY="your-key"
```

`GOOGLE_API_KEY` is accepted as a fallback. Get a key from [Google AI Studio](https://aistudio.google.com/apikey).

## Examples

Restore a two-second moment and transcribe it with the default model, `gemini-2.5-flash`:

```powershell
python main.py --video .\lecture.mp4 --start 6.5 --end 8.5 --output-dir .\output
```

Harsher glare suppression, a larger frame stack, and the slower `gemini-2.5-pro` model:

```powershell
python main.py --video .\lecture.mp4 --start 6.5 --end 8.5 --top-n 40 --percentile 20 --model gemini-2.5-pro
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
| `--start` | start of the file | Segment start in seconds, inclusive. |
| `--end` | end of the file | Segment end in seconds, exclusive. |
| `--top-n` | `25` | Sharpest frames to keep. Frames much softer than the best one are still dropped. |
| `--percentile` | `25` | Lower temporal percentile. Lower values suppress glare more aggressively. |
| `--output-dir` | `output` | Where images and `transcription.md` are written. |
| `--model` | `gemini-2.5-flash` | Also supports `gemini-2.5-pro`, or another Gemini vision model id. |
| `--skip-ocr` | off | Skip the API call. |

Progress is written to stderr. The transcription is printed to stdout and saved to `transcription.md`.

## Output

| File | Contents |
| --- | --- |
| `01_sharpest_raw.png` | Sharpest decoded frame, unaltered. Baseline for comparison. |
| `01b_second_sharpest_raw.png` | Second-sharpest usable frame. Written when at least two frames survive blur rejection. Sent to Gemini with the sharpest frame. |
| `02_stacked_glare_reduced.png` | Low-percentile fusion of the aligned luminance stack and the red channel, before contrast enhancement. |
| `03_final_enhanced.png` | Illumination-flattened, CLAHE-enhanced, denoised, and lightly sharpened still. Primary OCR image. |
| `transcription.md` | Run metadata plus the transcription. Omitted when `--skip-ocr` is set. |

The console reports how many frames were decoded, how many passed homography alignment, and the path of `transcription.md`.

## Pipeline

1. **Ingest.** OpenCV reads only the requested time slice. Sharpness is the variance of a Laplacian on the grayscale frame. The sharpest frame is the alignment reference.
2. **Rank.** The top `--top-n` frames stay in memory. A frame softer than 15% of the best score is treated as heavily motion-blurred and discarded. The sharpest frame is always kept.
3. **Align.** ORB with 3000 features matches the reference. When ORB finds little texture and the installed OpenCV includes AKAZE (OpenCV 4 does; some OpenCV 5 wheels do not), AKAZE is used instead. Lowe's ratio test keeps unambiguous pairs. `findHomography` uses RANSAC with a 5 pixel threshold. A frame is skipped when it has too few inliers, when those inliers sit in one corner, or when the homography is distorted (determinant, condition number, perspective, mapped area, and overlap). Surviving frames are warped onto the reference. Borders are filled white so a low percentile cannot turn them into false text.
4. **Stack.** Aligned frames form an `(N, H, W)` luminance volume and a second volume from the red channel (`BGR[:, :, 2]`). A lower percentile along time drops bright glare spikes. The darker of the two projections is kept.
5. **Enhance.** A wide Gaussian and a morphological closing estimate the backlight. Dividing by that map flattens uneven illumination. CLAHE (`clipLimit=4.0`, `8x8` tiles) lifts faint strokes. A bilateral filter quiets noise, then a light unsharp mask (`addWeighted`) restores edges.
6. **Transcribe.** One Gemini request receives the enhanced image and the top two sharp raw frames. The prompt asks for Markdown, LaTeX (`$...$` and `$$...$$`), context reconstructions of washed-out symbols, and `[?]` on low-confidence tokens. Transient API errors are retried.

## Tuning

- Glare still covering the letters: lower `--percentile` toward 15 or 20, and use a slice where the bright spot moves. A static glare spot is handled by illumination flattening, not by the percentile.
- Speckled or broken letters: raise `--percentile` toward 30 or 40. A very low percentile starts keeping dark sensor noise.
- Ghosting or doubled text: the clip likely contains a cut or a large pan. Narrow `--start` and `--end` to the moment the same screen is visible.
- Only one frame in the stack: the other frames were too blurred to match, or the screen was too blown out for features. The enhancer still runs on the sharpest frame.

## Troubleshooting

- **Video file not found / could not open.** Check the path. Install `opencv-python` on its own. Installing `opencv-python` and `opencv-python-headless` together makes OpenCV fail to import.
- **GEMINI_API_KEY is not set.** Export the key, or run with `--skip-ocr`. A failed OCR call leaves the restored images in `--output-dir`.
- **Empty or blocked transcription.** The model sometimes refuses a request. The error is printed and the images remain for another attempt with `--model gemini-2.5-pro`.
