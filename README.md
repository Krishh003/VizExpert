# CAD assembly inspection

Compare a photo of an assembly with its CAD render to check which parts are installed. The program saves an annotated comparison and a CSV with one row per part ID.

## Setup

Use Python 3.10 or later. Run these commands in PowerShell from the repository root.

```powershell
python -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Download the [supplied images and part maps](https://drive.google.com/drive/folders/1Jp_nGoG2EEFBWZ1fMJTdEDb9Kz5BJzCa?usp=sharing). Copy the files at the top level of Drive into `data/case1` and the contents of `TestCase2` into `data/case2`. Each directory already has an `inspection.json` file that tells the program which checks to run.

| File | Contents |
| --- | --- |
| `BG_00.png` | Photo of the assembly. Case 1 also uses this as its reference photo. |
| `FG_00.png` | CAD render from the corresponding viewpoint. |
| `Mask_00_00.bmp` | Part IDs in the red channel. |
| `0000.json` | Names for the part IDs. |

## Run an inspection

```powershell
& ./.venv/Scripts/python.exe inspect_parts.py ./data/case1 --photo BG_00_TestImage.png --output ./outputs/case1
& ./.venv/Scripts/python.exe inspect_parts.py ./data/case2 --output ./outputs/case2
```

Omit `--photo` to inspect `BG_00.png`. Use a different `--output` directory to keep each report.

- `overlay.jpg` puts the CAD render and photo side by side. Green marks installed parts, dashed red marks where missing parts should appear in the photo, and amber marks regions that need review.
- `parts.csv` gives each part's name, status, score, and reason. Read the score alongside the reason, since the checks use different scales.

## Results

| Photo | Present | Absent | Uncertain | Not inspectable |
| --- | ---: | ---: | ---: | ---: |
| Case 1, `BG_00.png` | 13 | 1 | 0 | 18 |
| Case 1, `BG_00_TestImage.png` | 11 | 3 | 0 | 18 |
| Case 1, `BG_00_TestImage2.png` | 13 | 1 | 0 | 18 |
| Case 1, `BG_00_TestImage3.png` | 12 | 1 | 1 | 18 |
| Case 2, `BG_00.png` | 6 | 2 | 0 | 24 |

The results were checked against [labels assigned by inspecting the photos and CAD regions](tests/ground_truth.json). The left-side fastener (ID 27) is missing in all four Case 1 photos. In the first variant, the upper-right fastener and washer are missing too. In Case 2, both side bolts and both lower front bolts are visible. The two upper holes are empty.

Parts with no usable mask region are marked `not inspectable`. The CSV distinguishes IDs with no mask pixels from IDs represented only by thin boundary fragments. One edited fastener head in Case 1 is marked `uncertain` because the photo evidence is inconclusive.

## How it works

The program checks the enclosure outline before inspecting individual parts. In Case 1, it compares edges with the reference photo and searches a small area around each expected location. For side fasteners, it checks whether the part's silhouette extends out from and connects to the enclosure. For the front bolts in Case 2, a small classifier uses the brightness around the rim, the contrast of the recess, and texture inside the region.

The included model was trained on 10 labeled crops from nine mounting locations. It matched 10 of 10 labels when holding out one location at a time, and 8 of 10 when holding out an entire case. The two supplied views show how the checks work. Performance on other assemblies, camera angles, and lighting remains unverified.

To retrain the classifier from the [labeled examples](data/training_examples.json), run `& ./.venv/Scripts/python.exe train_fastener.py`. This writes `fastener_model.json`.
