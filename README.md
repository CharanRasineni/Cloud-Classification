# Cloud-Classification

**CloudNet** is a deep-learning image classifier that looks at a photo of the sky and tells you what kind of cloud is in it.

It uses a fine-tuned **ResNet50** (via PyTorch/torchvision) trained on cloud photos sorted into folders by cloud type. Given a new sky image, it predicts the cloud class and shows you the confidence for each of the 12 classes.

## What it does

| Step | File | What happens |
|------|------|--------------|
| Train | `train.py` | Loads your cloud dataset, fine-tunes ResNet50, validates each epoch, and saves the best model weights. |
| Predict | `predict.py` | Runs inference on images in `testing/`, prints the predicted cloud class + per-class probabilities, and skips low-confidence predictions. |
| Evaluate | `evaluate.py` | Evaluates the trained model on the full dataset, printing accuracy, a classification report, and a confusion-matrix plot. |
| Config | `config.py` | All hyperparameters, paths, image size, class names, and device (GPU/CPU) settings live here. |

## The 12 cloud classes

The model classifies sky images into these 12 categories (the abbreviations are standard cloud genera):

| Code | Cloud type | Code | Cloud type |
|------|------------|------|------------|
| Ac | Altocumulus | Ci | Cirrus |
| As | Altostratus | Cl | Cirrostratus* |
| Cb | Cumulonimbus | Cs | Cirrostratus |
| Cc | Cirrocumulus | Ct | — |
| Cu | Cumulus | Ns | Nimbostratus |
| Sc | Stratocumulus | St | Stratus |

> \* Note: the dataset folder is named `Clr` while `config.py` lists the class as `Cl`. They refer to the same class index (5), but keep the names consistent if you add more data.

## Project layout

```
CloudNet/
├── config.py              # Hyperparameters, paths, class names, device
├── model.py               # ResNet50 + custom classification head
├── train.py               # Training script (saves best weights to .pth)
├── predict.py             # Inference on a folder of images
├── evaluate.py            # Full evaluation: metrics + confusion matrix plot
├── requirements.txt       # Python dependencies
├── .gitignore
├── resnet50_cloud_finetuned.pth   # Trained model weights (94 MB)
├── HPXCloud.zip           # Original dataset archive
├── data2/                 # Training dataset (one folder per cloud class)
│   ├── Ac/
│   ├── As/
│   ├── Cb/
│   ├── Cc/
│   ├── Ci/
│   ├── Clr/
│   ├── Cs/
│   ├── Ct/
│   ├── Cu/
│   ├── Ns/
│   ├── Sc/
│   └── St/
└── testing/               # Sample images to run prediction on
    ├── 001.jpg
    ├── sample.jpg
    ├── ST.jpg
    └── ...
```

## Get started

### 1. Clone / open the project

```bash
cd /home/charan/Documents/CloudNet
```

### 2. Install dependencies

Python 3.8+ is recommended. Create a virtual environment (optional but recommended) and install the requirements:

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

This installs:
- `torch` and `torchvision` (the model)
- `tqdm` (progress bars)
- `scikit-learn` (metrics)
- `pillow` (image loading)
- `matplotlib` (confusion-matrix plot)
- `numpy` (array math)

### 3. Train the model

If you want to train from scratch (or retrain with your own data):

```bash
python train.py
```

This will:
- Load images from `data2/` (80% train / 20% validation split)
- Apply resizing, flips, rotation, and color jitter for data augmentation
- Fine-tune a ResNet50 for up to 40 epochs
- Save the best weights to `resnet50_cloud_finetuned.pth`

Training runs on GPU automatically if one is available; otherwise it falls back to CPU.

### 4. Run predictions on test images

```bash
python predict.py
```

This loads `resnet50_cloud_finetuned.pth`, runs inference on every image in `testing/`, and prints something like:

```
Image: 001.jpg → Predicted: Cb
  Ac: 0.0012
  As: 0.0004
  Cb: 0.9876
  ...
```

Predictions below a confidence threshold (default `0.4`) are rejected with a "Low confidence" message. If a `labels.txt` file exists in the project root, it also prints a classification report and confusion matrix for the tested images.

### 5. Evaluate on the full dataset

```bash
python evaluate.py
```

This runs the trained model on all of `data2/`, prints the overall accuracy and per-class precision/recall/F1, and shows a labeled confusion-matrix plot.

## Configuration (`config.py`)

Edit `config.py` to tweak training without touching the other scripts:

```python
BATCH_SIZE = 32        # images per training step
NUM_CLASSES = 12       # number of cloud types
IMG_SIZE = 224         # input image resolution
EPOCHS = 40            # max training epochs
LEARNING_RATE = 1e-4   # Adam learning rate
DEVICE = "cuda" if available else "cpu"
DATA_DIR = "data2"     # training dataset folder
MODEL_PATH = "resnet50_cloud_finetuned.pth"
```

## Things to know

- **Class-name mismatch:** `config.py` lists class 5 as `Cl`, but the dataset folder is named `Clr`. If you reorganize data, keep the folder names and `CLASS_NAMES` in sync.
- **Model weights:** `resnet50_cloud_finetuned.pth` (~94 MB) is already included, so you can run `predict.py` and `evaluate.py` without training.
- **Threshold:** In `predict.py`, predictions under `0.4` confidence are skipped. Change the `threshold=` argument in `predict_folder(...)` if you want stricter or looser filtering.
- **Input size:** All images are resized to `224×224` and normalized with ImageNet statistics before being fed to the model.

## License

This project is provided as-is for educational and research purposes.

---

Made with ❤️ and PyTorch.