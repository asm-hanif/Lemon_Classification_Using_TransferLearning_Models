🍋 Lemon Type Classification using Transfer Learning

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Task](https://img.shields.io/badge/Task-Image%20Classification-2ea44f)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/asm-hanif/Lemon_Classification_Using_TransferLearning_Models/blob/main/Lemon_Classification.ipynb)

A deep-learning image classifier that identifies which of **three lemon varieties** is shown in a photo. Five pretrained CNN architectures (ResNet50, EfficientNetB0, MobileNetV2, DenseNet121, VGG16) are fine-tuned on a small 300-image dataset, compared fairly under identical conditions, and the best model is wrapped in an upload-and-predict demo.

> Final project for the **Machine Learning Laboratory** course, Department of CSE, Premier University, Chittagong.

📌 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Models](#-models)
- [Results](#-results)
- [Inference Demo](#-inference-demo)
- [Limitations & Future Work](#-limitations--future-work)
- [How to Run](#-how-to-run)
- [Repository Structure](#-repository-structure)
- [Tech Stack](#-tech-stack)
- [Author](#-author)

🔎 Overview

Lemon varieties look very similar to the untrained eye, which makes manual sorting slow and error-prone. This project builds a classifier that takes a lemon photo and returns:

- the predicted variety,
- the confidence for each of the 3 classes,
- a low-confidence warning when the photo is unclear or may not belong to a known type.

Highlights
- 5 transfer-learning models trained and evaluated with the same split, augmentation, callbacks and metrics
- Two-stage training: frozen backbone first, then low-learning-rate fine-tuning (BatchNorm layers kept frozen)
- Learning curves, confusion matrices and per-class reports for every model
- Leak-free stratified train/validation/test split (verified in code)
- Interactive Colab demo: upload any lemon image and get the predicted type

Dataset

| Property | Value |
|---|---|
| Classes | 3 |
| Images per class | 100 |
| Total images | 300 (no corrupted files found) |
| Original resolution | Large, varied (sampled range ≈ 900 × 900 to 8160 × 8160 px) |
| Model input size | 224 × 224 × 3 |
| Download | [**Lemon_Dataset** (GitHub Release)](https://github.com/asm-hanif/Lemon_Classification_Using_TransferLearning_Models/releases/latest) |

Classes

| Label | Folder name |
|---|---|
| Assam / Kaji Lemon | `Assam_or_Kaji_Lemon` |
| Colombo / Elachi Lemon | `Colombo_or_Elachi_Lemon` |
| Kagzi Lemon | `Kagzi_Lemon` |

Expected folder layout
Lemon_Dataset/
├── Assam_or_Kaji_Lemon/       # 100 images
├── Colombo_or_Elachi_Lemon/   # 100 images
└── Kagzi_Lemon/               # 100 images

Split (stratified, seed = 42)

| Split | Per class | Total |
|---|---|---|
| Train | 70 | 210 |
| Validation | 15 | 45 |
| Test | 15 | 45 |


⚙️ Methodology

**Pipeline:** environment setup → image validation → exploratory visualization → augmentation → stratified split → model training (×5) → test evaluation → comparison → inference demo.

1. Preprocessing
- Images resized to 224 × 224, batch size 32
- Each model uses its own `preprocess_input` function (ResNet50, EfficientNet, MobileNetV2, DenseNet, VGG16)

2. Data augmentation (training images only, applied on the fly)

| Transform | Setting |
|---|---|
| Rotation | ±25° |
| Width / height shift | 15% |
| Shear | 0.15 |
| Zoom | 0.2 |
| Brightness | 0.7 – 1.3 |
| Horizontal and vertical flip | enabled |
| Fill mode | reflect |

Validation and test images are only preprocessed, never augmented.

3. Two-stage transfer learning
1. Feature extraction: the ImageNet-pretrained backbone is frozen; only the new head is trained (Adam, lr = 1e-3).
2. Fine-tuning: the last *N* backbone layers are unfrozen and trained at lr = 1e-5. `BatchNormalization` layers stay frozen for stability on small data.

Classification head: `GlobalAveragePooling2D → Dropout → Dense(3, softmax)`, loss = categorical cross-entropy.

4. Training controls
- `EarlyStopping` on validation loss (restores best weights)
- `ReduceLROnPlateau` (factor 0.3, patience 2)
- `ModelCheckpoint` saving the best weights to `.keras`
- Fixed random seed (42) for reproducibility

**5. Evaluation:** accuracy, macro F1, per-class precision/recall/F1, confusion matrices, and training/validation learning curves for each model.

🧠 Models

| Model | Params (M) | Dropout | Layers unfrozen | Max epochs (head + fine-tune) |
|---|---|---|---|---|
| ResNet50 | 23.59 | 0.4 | 20 | 25 + 15 |
| EfficientNetB0 | 4.05 | 0.3 | 30 | 25 + 15 |
| MobileNetV2 | 2.26 | 0.3 | 30 | 25 + 15 |
| DenseNet121 | 7.04 | 0.3 | 40 | 25 + 15 |
| VGG16 | 14.72 | 0.3 | 4 | 15 + 8 |

📊 Results

Evaluated on the held-out 45-image test set (15 per class). Sorted by test macro F1.

| Model | Val Acc (%) | Val Macro F1 (%) | Test Acc (%) | Test Macro F1 (%) | Train Time (min) |
|---|---|---|---|---|---|
| ResNet50 | 95.56 | 95.54 | **100.00** | **100.00** | 91.0 |
| MobileNetV2 | 88.89 | 89.03 | **100.00** | **100.00** | 62.0 |
| EfficientNetB0 | 91.11 | 91.18 | 97.78 | 97.78 | 68.6 |
| DenseNet121 | 97.78 | 97.78 | 97.78 | 97.78 | 88.4 |
| VGG16 | 77.78 | 77.86 | 88.89 | 89.12 | 98.8 |

![Validation vs Test accuracy](asserts/chart_val_vs_test.png)

Key observations
- DenseNet121 had the best validation score (97.78%) and the most consistent behaviour, with identical validation and test accuracy.
- ResNet50 and MobileNetV2 scored 100% on the test set. MobileNetV2 does so with only 2.26M parameters, which makes it the most efficient option for lightweight or mobile deployment.
- EfficientNetB0 performed well (97.78% test) with a small footprint.
- VGG16 was the weakest and slowest. Its large dense features and shallow fine-tuning (4 layers) suit this small, fine-grained task less well.
- Fine-tuning at a low learning rate with frozen BatchNorm layers gave stable training curves on only 210 training images.

> ⚠️ The test set has only 45 images, so one image equals about 2.2 percentage points. Differences between the top models (97.8% vs 100%) correspond to a single image and should not be over-interpreted.

🖼 Inference Demo

The final notebook cell lets you upload any lemon photo in Colab:

1. Run the cell and choose an image file.
2. The model preprocesses it (RGB, 224 × 224, model-specific normalization).
3. The output shows the **predicted variety**, its **confidence**, and a **bar chart of all class probabilities**.
4. If confidence is below **60%**, a warning is printed: the photo may be unclear or may not be one of the 3 supported lemon types.

Example run (ResNet50):
```
test.jpg -> Kagzi_Lemon (99.2%)
```

> The classifier only knows 3 classes, so a non-lemon image will still receive a label. The confidence threshold is a simple safeguard, not a true "unknown" class.

🚧 Limitations & Future Work

- Small dataset: 300 images (100 per class) limits how well results generalize to new lighting, backgrounds and cameras.
- Single split: results come from one stratified train/val/test split. **Stratified k-fold cross-validation** would give mean ± std and a more reliable model ranking.
- Small test set: 45 test images make the scores sensitive to individual samples.
- Near-duplicates: a perceptual-hash check for near-identical photos across splits would further rule out leakage.
- No "unknown" class: non-lemon inputs are only caught by the confidence threshold.

Ideas for the next version**
- Stratified k-fold CV with confidence intervals
- Grad-CAM visualizations to show which regions the model uses
- Collect more images in varied real-world conditions
- Export the best light model (e.g. MobileNetV2) to TensorFlow Lite for an Android app
- Deploy the demo as a Streamlit or Gradio web app

🚀 How to Run

1. Get the dataset:** download `Lemon_Dataset` from the [Releases page](https://github.com/asm-hanif/Lemon_Classification_Using_TransferLearning_Models/releases/latest), unzip it, and upload it to Google Drive so the three class folders sit at:
   ```
   MyDrive/Lemon_Dataset/Lemon_Dataset/
   ```
   (or edit `DATASET_DIR` in the first code cell)
4. Open the notebook in Google Colab using the badge above.
5. Select a GPU runtime: Runtime → Change runtime type → GPU.
6. Run the cells in order. Phases 1-7 set up data and helpers; Phases 9-13 train the five models; Phase 14 saves them to `MyDrive/Lemon_Models/`.
7. Evaluate and predict: Phases 15-17 compare the models on the test set; Phase 18 runs the upload demo.

Trained models are saved as `.keras` files, and the comparison table is exported to `lemon_final_results.csv`.

📁 Repository Structure

.
├── Lemon_Classification.ipynb   # Full project notebook (training, evaluation, demo)
├── README.md
└── assets/
    └── chart_val_vs_test.png    # Validation vs test accuracy chart

🛠 Tech Stack

Python · TensorFlow / Keras · scikit-learn · NumPy · pandas · Matplotlib · Seaborn · Pillow · Google Colab


👤 Author

**Abu Sayed Muhammed Hanif** (ASM Hanif)
Department of Computer Science & Engineering, Premier University, Chittagong
GitHub: [@asm-hanif](https://github.com/asm-hanif)

⭐ If you found this project useful, consider giving the repository a star.
