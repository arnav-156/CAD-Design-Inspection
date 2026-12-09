# CAD vs Real - Part Presence Inspection

Given a photo of a physical assembly and its CAD model, this project checks which CAD parts are present in the photo and which are missing (Problem Statement 1). It also proposes an architecture for checking whether present parts are in the correct position and have the correct dimensions (Problem Statement 2).

The full write-up, with every output and the architecture diagrams, is in **[Submission.pdf](Submission.pdf)**.

## Folder contents

| Path | What it is |
|---|---|
| `inspect_parts.py` | The presence checker (Problem Statement 1) |
| `test_inspect.py` | Checks the detector against the expected result for all 5 test images |
| `results/` | One report image (`*_report.png`) and one JSON file per test image |
| `Submission.pdf` | Final submission document: Part 1 results, Part 2 architecture (12 pages, under 1 MB) |
| `docs/` | HTML source of `Submission.pdf` and the images it uses |
| `data/` | The provided dataset. Not included in this repo; download it from the link below |

## Data

The dataset comes from the [assignment's Google Drive folder](https://drive.google.com/drive/folders/1Jp_nGoG2EEFBWZ1fMJTdEDb9Kz5BJzCa). The file names differ from the ones in the brief, so this is what each file is:

| File | Meaning |
|---|---|
| `BG_00.png` | Real photo of the assembly |
| `BG_00_TestImage*.png` | Edited copies of the real photo with parts removed or moved |
| `FG_00.png` | CAD render, in the same camera pose as the photo |
| `Mask_00_00.bmp` | Part mask. The **red channel** holds each pixel's part number (`StencilValue`) |
| `0000.json` | Part list, mapping `Name` to `StencilValue` |

There are two test cases:
- **Test case 1** (folder root): a box seen from the front, with 1 original photo and 3 edited photos.
- **Test case 2** (`TestCase2/`): a different box seen from the side, with 1 photo.

## How to run

Requires Python 3 with OpenCV and NumPy.

```
pip install opencv-python numpy
```

Run the checker on one image. The arguments are: real photo, CAD render, mask, JSON.

```
python inspect_parts.py data/BG_00_TestImage.png data/FG_00.png data/Mask_00_00.bmp data/0000.json --out results
```

```
python inspect_parts.py data/TestCase2/BG_00.png data/TestCase2/FG_00.png data/TestCase2/Mask_00_00.bmp data/TestCase2/0000.json --out results
```

Check all five test images against their expected results:

```
python test_inspect.py
```

Each run prints a present/absent list and writes two files to `results/`:

- `<name>_report.png`: CAD render | real photo | part list. Present parts are outlined in green on both images. Parts missing from the real photo are filled in red.
- `<name>_report.json`: one entry per part, with `id`, `name`, `status` (`present`, `absent` or `not_visible`), `score` and `offset`.

## How it works

The mask is lined up pixel-for-pixel with the photo, so it shows exactly where each part's outline should appear.

1. **Clean the mask.** The renderer leaves 1-pixel lines of stray part numbers along part borders. A small morphological opening removes them.
2. **Separate out hidden parts.** A part with almost no pixels left is hidden from this camera angle. It is reported as `not_visible`, not as missing, because one photo can't show it.
3. **Score each visible part.** Find edges in the photo, along with the direction each edge runs. The score is the fraction of the part's CAD outline that has a matching edge within 1 pixel, running the same way. The outline may slide up to ±4 pixels (8 px at full resolution) to absorb small alignment errors.
4. **Decide.** A score of **0.62 or more** means present; anything lower means missing.

This handles each kind of "missing" in the data:
- **Painted-over area:** no edge at all.
- **Empty bolt hole:** a circle that only touches the hexagonal bolt outline at six points.
- **Scribble:** edges running in random directions.

I tried colour, HOG and pretrained CNN comparisons first, but each failed on at least one case. The main reason is that the CAD colours don't match reality: the CAD bolts are yellow, the real ones grey.

## Results

All five test images give the expected result (`python test_inspect.py` passes).
- **Present parts** score between **0.71 and 0.84**.
- **Missing parts** score **0.54 or lower**.

| Real image | What was changed | Detected as missing | Score | Correct |
|---|---|---|---|---|
| `BG_00.png` | Nothing (original) | none | – | Yes |
| `BG_00_TestImage.png` | Top-right bolt and washer painted out | `large_washer_1`, `hex nut ... .021` | 0.02, 0.00 | Yes |
| `BG_00_TestImage2.png` | Top-right bolt moved, still present | none | – | Yes |
| `BG_00_TestImage3.png` | Top-left bolt head scribbled out | `hex nut ... .017` | 0.54 | Yes |
| `TestCase2/BG_00.png` | Top two plate bolts missing (empty holes) | `Bolts_M8_2`, `Bolts_M8_1` | 0.51, 0.44 | Yes |

Visible parts per test case:
- **Test case 1:** 14 of 32 parts visible. The other 18 are behind the box or hidden.
- **Test case 2:** 8 of 32 parts visible. The other 24 are hidden.

### Output 1: `BG_00.png`, all 14 visible parts present
![BG_00 report](results/data_BG_00_report.png)

### Output 2: `BG_00_TestImage.png`, top-right bolt and washer missing
![BG_00_TestImage report](results/data_BG_00_TestImage_report.png)

### Output 3: `BG_00_TestImage2.png`, bolt moved but present
![BG_00_TestImage2 report](results/data_BG_00_TestImage2_report.png)

### Output 4: `BG_00_TestImage3.png`, top-left bolt head missing
![BG_00_TestImage3 report](results/data_BG_00_TestImage3_report.png)

### Output 5: `TestCase2/BG_00.png`, top two plate bolts missing
![TestCase2 report](results/TestCase2_BG_00_report.png)

## Problem Statement 2: position and dimensions

The architecture is described in full, with diagrams, in pages 7–12 of [Submission.pdf](Submission.pdf). In short:

1. **Calibrate the camera**, so pixel measurements can be turned into millimetres.
2. **Estimate the assembly's 6-DoF pose** (its position and rotation), using only the large, stiff structure such as the box walls and edges.
3. **Render the CAD at that pose**, to get each part's expected outline, depth and key points.
4. **Run the presence check** (this project). Only present parts go on to be measured.
5. **Locate each present part near its expected position.** Use shape fitting (circle, hexagon, rectangle) or a segmentation model trained on CAD renders.
6. **Measure the difference in millimetres**, using `Δmm = Δpixels × Z / f`, where Z is the part's distance from the camera and f is the focal length in pixels.
7. **Compare with the part's tolerance** and report one status: OK, MISSING, MISPLACED (with Δx, Δy, Δθ) or WRONG SIZE (with Δ mm).

The sample data already shows the main challenge. Even on the correctly assembled box, the provided CAD outline is slightly off the real washer. So a location check has to separate true placement errors from alignment error, which is why the pipeline estimates and refines the pose itself.

## Limitations

- **Threshold set on little data.** The 0.62 threshold was chosen on these five images. It should be recalibrated on a larger labelled set.
- **Relies on the provided alignment.** The checker assumes the mask is within a few pixels of the photo. Larger misalignment needs the pose-estimation step from Problem Statement 2.
- **Hidden parts are only listed.** Parts hidden from the camera can't be checked from a single photo; they are listed, not judged.
- **Small parts are less reliable.** Very small or thin parts have short outlines, so their scores are noisier.
