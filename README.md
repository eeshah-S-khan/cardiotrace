# CardioTrace

> **Experimental computer vision prototype for fluorescent object detection and spatial image analysis.**
> Not validated. Not for clinical or diagnostic use.

CardioTrace loads a fluorescence microscopy image, preprocesses it, detects *candidate fluorescent objects* with classical computer vision, and reports their number, size and position in pixels, with grid-based and ROI summaries. Every setting is visible and exported so an analysis can be repeated.

![Workspace](assets/workspace.png)


## Research motivation

This project is inspired by published rat myocardial-infarction studies that tracked fluorescently labelled transplanted stem cells in tissue sections (see [References](#references)). The image-analysis step (finding labelled objects, measuring them, comparing regions) is a computer vision problem, and this prototype explores whether a transparent, repeatable software workflow could support it.

CardioTrace is an **independent student project**. It is not affiliated with, or endorsed by, the authors of those studies or their institutions, and it uses none of their data. Whether researchers need such a tool has **not** been established.

## Features

- Upload PNG, JPG or TIFF (including 16-bit) and see size, data type and channels
- Preprocessing: channel selection, noise reduction, background subtraction, contrast enhancement
- Detection: Otsu or manual threshold, morphological opening, size and circularity filters, optional watershed splitting of touching objects
- Overlay with contours, centroids and object IDs; original/processed view
- Per-object measurements in pixels: area, centroid, bounding box, perimeter, circularity, eccentricity, intensity
- Summary and size distribution; optional calibration (units appear only if you enter one)
- Grid heatmap and manual rectangular ROI counts
- Preliminary image-quality warnings
- Export: CSV, annotated PNG, settings and summary text

| Results | Spatial analysis |
|---|---|
| ![Results](assets/results.png) | ![Spatial](assets/spatial.png) |

## Technologies

Python 3.12, Streamlit, OpenCV, scikit-image, SciPy, NumPy, pandas, Matplotlib, Pillow, tifffile, pytest.

## Architecture

```
upload -> load_image -> select_channel -> to_uint8 -> quality_checks
                                              |
                                  preprocess (denoise, top-hat, CLAHE)
                                              |
                       detect_objects (threshold, open, label, filter)
                                              |
            measurements_table -> summarize -> grid_counts / rect_roi_stats
                                              |
                     draw_overlay -> UI   |   CSV / PNG / summary export
```

All processing lives in the `cardiotrace/` package; `app.py` is the only file that uses Streamlit.

## Run locally

Windows PowerShell:

```powershell
git clone https://github.com/eeshah-S-khan/cardiotrace.git
cd cardiotrace
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m cardiotrace.synthetic     # creates a synthetic test image
streamlit run app.py
pytest -q                           # run the unit tests
```

## Methodology

| Step | What it does | Can hurt results when |
|---|---|---|
| Channel selection / 8-bit scaling | Picks one channel; scales 16-bit data by percentiles | The wrong channel is chosen; fine intensity differences are lost |
| Gaussian blur | Reduces noise | Close objects merge or small ones shrink |
| Top-hat background subtraction | Removes slow background gradients | Radius is smaller than the objects |
| CLAHE | Local contrast stretch | Noise or haze is amplified |
| Otsu / manual threshold | Splits foreground from background | Very few bright pixels (Otsu); wrong manual value |
| Morphological opening | Removes specks | Real small objects are removed |
| Connected components + filters | Labels objects; keeps those in the area/shape range | Touching objects merge; elongated real objects are filtered out |
| Watershed (optional) | Splits touching objects | Over- or under-splitting |

## Datasets

| Type | Source | Use |
|---|---|---|
| Synthetic | `python -m cardiotrace.synthetic` | Software tests only; never used to report accuracy |
| Public real | [BBBC039](https://bbbc.broadinstitute.org/BBBC039) (CC0): nuclei of U2OS cells | Pipeline testing. These are **not** cardiac images |
| Experimental | None | |

Datasets are not stored in this repository. Download them into `data/` (git-ignored).

## Limitations

- Detections are **candidate fluorescent objects**, not confirmed cells.
- The software makes **no claim** about cell survival, differentiation, regeneration or integration. Fluorescent signal alone does not establish these.
- Grid cells are geometric. They are **not** infarct, peri-infarct or remote myocardium regions.
- Measurements are in pixels unless a calibration is entered (and it is then labelled unverified).
- Intensity values come from the 8-bit image the detector used, for relative comparison within one image only.
- Thresholding struggles with uneven background, dense or overlapping objects, and autofluorescence.
- Quality warnings are preliminary heuristics, not validated microscopy QC.
- Several images from one animal are not independent biological replicates.

## Validation status

**Not validated.** Tested on synthetic and public images only. See [docs/sensitivity.md](docs/sensitivity.md) for threshold-sensitivity notes. Proper evaluation would need manually annotated reference images and metrics such as precision, recall, F1, IoU and Dice.

## Future improvements

Manual correction of detections, polygon ROIs, calibration from image metadata, an annotated reference set, a Cellpose baseline, and benchmarking against Fiji and CellProfiler.

## Documentation

- [Research notes](docs/research-notes.md)
- [Datasets](docs/datasets.md)
- [Threshold sensitivity](docs/sensitivity.md)

## Licence

Code: MIT (see `LICENSE`). Datasets keep their own licences.

## References

**Inspiring research**
- Ali SR, Ahmad W, Salim A, Durrieu MC, Khan I. Xenogeneic stem cell-induced cardiac progenitor cells regenerated infarcted myocardium in rat model. *Regen Eng Transl Med* 2024;10:110-125. https://doi.org/10.1007/s40883-023-00311-3
- Muneer R, Qazi REM, Fatima A, Ahmad W, Salim A, Dini L, Khan I. Wnt signaling pathway inhibitor promotes mesenchymal stem cells differentiation into cardiac progenitor cells in vitro and improves cardiomyopathy in vivo. *World J Stem Cells* 2023;15(8):821-841. https://doi.org/10.4252/wjsc.v15.i8.821
- Lin CS, Xin ZC, Dai J, Lue TF. Commonly used mesenchymal stem cell markers and tracking labels: limitations and challenges. *Histol Histopathol* 2013;28:1109-1116. https://pmc.ncbi.nlm.nih.gov/articles/PMC3839663/

**Related tools**
- Fiji: Schindelin J et al. *Nat Methods* 2012;9:676-682. https://imagej.net/software/fiji/
- CellProfiler: https://cellprofiler.org/
- Cellpose: Stringer C et al. *Nat Methods* 2021;18:100-106. https://www.cellpose.org/
- TRACES: *Bio-protocol* 2022;12(15):e4479. https://doi.org/10.21769/BioProtoc.4479

**Data**
- Caicedo JC et al. Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl. *Nat Methods* 2019. https://doi.org/10.1038/s41592-019-0612-7
- BBBC039: https://bbbc.broadinstitute.org/BBBC039
