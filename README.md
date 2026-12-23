# GeoDetect

GeoDetect finds vehicles in large aerial images and turns them into map data. Give it a
GeoTIFF, and it returns a GeoJSON layer with each vehicle's position, length, width and area.

![Vehicles detected in a car park](docs/detections.jpg)

*Small vehicles in cyan, large vehicles in orange. A few mistakes are visible too: some rooftop
units and hedges are boxed as vehicles.*

## Results

I drew 105 vehicles by hand in four randomly placed zones and compared them with the
pipeline's output. A detection counts as correct when its IoU with a drawn box is at least 0.5.

| Zone | Found | False | Missed | Precision | Recall |
|---|---|---|---|---|---|
| Car park | 67 | 3 | 0 | 95.7% | 100% |
| Residential north | 12 | 0 | 0 | 100% | 100% |
| Residential south | 8 | 0 | 3 | 100% | 72.7% |
| Main road | 15 | 0 | 0 | 100% | 100% |
| **Overall** | **102** | **3** | **3** | **97.1%** | **97.1%** |

- **95% confidence interval:** about 92-99% for both precision and recall.
- **Size:** the median absolute difference from the hand-drawn boxes is 0.21 m in length and 0.16 m in width.
- **Speed:** 11 seconds for a 10,560 x 10,560 px image (49 tiles) on a laptop CPU (Ryzen 5 5500U), with a peak memory of about 600 MB.
- **Without tiling:** shrinking the whole image into one 1024 px pass found 0 of the 105 vehicles, because each car was only about 6 px long.

### What it gets wrong

![The six mistakes](docs/mistakes.jpg)

*Hand-drawn boxes in magenta, detections in cyan. Top: false detections. Bottom: missed vehicles.*

- All three missed cars were under tree branches or in shade.
- Two false detections were empty disabled parking bays.
- The third was a motorcycle. It was labelled "unsure" and meant to be ignored, but the two boxes overlapped too little to be paired.

### Limitations

- The evaluation covers one image of one town, and most of the labels are in one car park.
- No zone landed on a large commercial roof, where the pipeline sometimes mistakes rooftop units for vehicles. Precision across the whole image is therefore probably lower than 97%.
- I chose the 15 cm/px setting after a trial on that same car park. The three street zones alone give 100% precision and 92% recall (35 of 38).
- The labels were drawn by one person, with a second look for missed vehicles before scoring.
- Sizes describe the detected box, not the vehicle's exact outline.
- Positions are only as accurate as the GeoTIFF's own geo-referencing.

## How it works

```text
GeoTIFF -> tile -> detect -> merge -> geo-reference -> measure -> GeoJSON -> map viewer
```

| Step | File | What it does |
|---|---|---|
| Tile | `tiling.py` | Reads the image in overlapping windows, resampled to 15 cm/px |
| Detect | `detect.py` | Finds vehicles in each tile with YOLOv8 oriented bounding boxes |
| Merge | `merge.py` | Removes duplicates of vehicles seen in more than one tile |
| Geo-reference | `georef.py` | Converts pixels to map coordinates in the local UTM zone |
| Measure | `measure.py` | Calculates length, width and area in metres |

The model is a pretrained YOLOv8n-OBB, trained on the DOTA aerial dataset. I did not train or
fine-tune it. The work here is the pipeline around it and the evaluation.

### Design decisions

- **Tiles overlap by 30 m,** more than the longest vehicle, so every vehicle fits whole in at least one tile unless the photo itself cuts it off.
- **Whole boxes beat cut-off ones when merging,** even at lower confidence, because half a car would give the wrong length.
- **Overlap is compared with the smaller box,** not the union. A cut-off box inside a whole one has a low IoU but is still the same vehicle.
- **Pixel size is measured on the ground,** not read from the file's units. The test image is in US survey feet, and treating those as metres would make every car over three times too long.
- **Measurements are made in UTM.** Coordinates become longitude/latitude only for export, because a degree is not a fixed distance.

## Setup

Needs Python 3.11 or newer. The commands below are for Windows PowerShell.

```powershell
git clone https://github.com/OmkarShekharRaut/geodetect.git
cd geodetect
python -m venv venv
.\venv\Scripts\activate
pip install -e ".[dev]"
```

Download the model weights into the project folder:

```powershell
python -c "from ultralytics import YOLO; YOLO('yolov8n-obb.pt')"
```

## Usage

Any GeoTIFF with a coordinate system and 8-bit RGB bands should work. The model needs enough
detail to see cars, so 30 cm/px or finer is best.

```powershell
geodetect data/sample.tif
```

This writes `outputs/sample.geojson`, plus a summary of the settings, timing and memory use.
Run `geodetect --help` for the options.

Open the map viewer:

```powershell
streamlit run app/viewer.py
```

Run the tests:

```powershell
pytest
```

## Evaluation

The zones and hand labels are in `eval/`. Zone positions were picked at random with a fixed
seed, and the labels were finished before any scoring.

```powershell
python eval/evaluate.py outputs/sample.geojson
```

This prints the scores and saves each mistake to a GeoPackage that opens in QGIS.

## Data and credits

- **Image:** [Denver Regional Aerial Photography Project - 2016 - 3in - Block 1a](https://map.openaerialmap.org/#/-105.07736,39.81803,15/square/02310103010203132/5bcf857ce5203200052aebfb) by the Denver Regional Council of Governments, from [OpenAerialMap](https://map.openaerialmap.org), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([download, 397 MB](https://oin-hotosm-temp.s3.amazonaws.com/5bcf687e91037900144c370e/0/5bcf687e91037900144c3722.tif)). The images in this README are cropped and resized, with boxes added.
- **Model:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0), trained on [DOTA](https://captain-whu.github.io/DOTA/).
