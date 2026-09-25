# Trash Object Detection

A computer-vision project that detects common recyclable trash in images and from a live camera feed. The included trained YOLO model identifies three material categories:

| Class | Description |
| --- | --- |
| `metal` | Metal waste, such as cans and other metal items |
| `paper` | Paper-based waste |
| `plastic` | Plastic waste |

The project is built with [Ultralytics YOLO](https://docs.ultralytics.com/) and OpenCV. It includes a ready-to-use model (`best.pt`), a real-time detection script, training data archives, sample negative images, and a Google Colab training notebook.

## Features

- Real-time trash detection from a webcam or DroidCam feed.
- Bounding boxes, predicted class labels, and confidence scores drawn on each frame.
- Pre-trained weights included for immediate inference.
- A notebook for dataset preparation, training, and validation with YOLO.
- Three recyclable-material classes: metal, paper, and plastic.

## Project Structure

```text
Object_detection/
├── best.pt                 # Trained YOLO weights
├── camera_detect.py        # Live camera inference script
├── YOLO_Models.ipynb       # Google Colab training and evaluation workflow
├── data.zip                # Labeled training dataset archive
├── test.zip                # Unlabeled negative-image archive
└── test/                   # Extracted sample negative images
```

`data.zip` contains `images/`, YOLO-format `labels/`, `classes.txt`, and dataset metadata. The class order in `classes.txt` is:

```text
0: metal
1: paper
2: plastic
```

## Requirements

- Python 3.9 or newer
- A webcam, DroidCam virtual camera, or another camera source

Install the required packages:

```bash
pip install ultralytics opencv-python
```

For CUDA/GPU inference or training, install a PyTorch build compatible with your CUDA version. See the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Run Live Detection

Keep `best.pt` and `camera_detect.py` in the same folder, then run:

```bash
python camera_detect.py
```

The script opens camera device `0`, resizes frames to `460 × 460`, and runs inference at a confidence threshold of `0.5`. Press **Esc** to close the window.

If your camera is connected on a different device index, update this line in `camera_detect.py`:

```python
cap = cv2.VideoCapture(0)
```

For example, use `1` or `2` if your external/virtual camera is not the default device.

## Run Inference on an Image Folder

Ultralytics can also run the included model on a folder of images:

```bash
yolo detect predict model=best.pt source=test save=True
```

Annotated images are saved by Ultralytics under `runs/detect/`.

## Training Workflow

Open `YOLO_Models.ipynb` in Google Colab to reproduce or adapt the training pipeline. At a high level, the notebook:

1. Mounts Google Drive and extracts `data.zip`.
2. Splits the labeled dataset into 90% training and 10% validation data.
3. Adds the images from `test.zip` as negative examples (images with no objects to label).
4. Generates `data.yaml` with the three trash classes.
5. Initializes a YOLO model and trains it with image augmentation.
6. Runs predictions on validation images for visual inspection.

Before running the notebook, update its Google Drive paths to match where you stored `data.zip` and `test.zip`. The notebook currently contains a few legacy comments and output-folder names referring to a tennis experiment; they do not change the trash dataset classes, but should be renamed when retraining to keep results organized.

### Example Dataset Configuration

```yaml
path: /content/data
train: train/images
val: validation/images
nc: 3
names:
  - metal
  - paper
  - plastic
```

## Customization

- **Confidence threshold:** Change `conf=0.5` in `camera_detect.py`. Lower values may detect more objects but can introduce false positives.
- **Camera resolution:** Adjust `cv2.resize(frame, (460, 460))` to balance speed and image detail.
- **Camera source:** Replace `0` in `cv2.VideoCapture(0)` with the correct camera index or a supported video stream URL.
- **New classes:** Add labels and class names, regenerate `data.yaml`, and train a new model before deployment.

## Notes

- The supplied `test/` images are negative examples used to help the model learn scenes without target trash objects.
- Detection quality depends on lighting, camera angle, object size, and how closely real-world items resemble the training data.
- Confirm the model’s suitability with data from the intended deployment environment before using it in an automated waste-sorting workflow.

## License

No license is included in this repository. Add a license file before redistributing the project or its model weights.
