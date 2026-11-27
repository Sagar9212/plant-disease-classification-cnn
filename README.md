# Plant Disease Classification using an Improved CNN

A lightweight convolutional neural network for **38-class plant disease classification** using the PlantVillage dataset.

This project reconstructs a published CNN baseline and systematically evaluates architectural and training improvements including additional convolutional depth, Batch Normalization, data augmentation, and class-weighted loss.

The final model achieves **98.49% test accuracy** and **97.84% Macro-F1** on a duplicate-safe held-out PlantVillage test set.

---

## Results

| Model | Modification | Parameters | Best Validation Accuracy |
|---|---|---:|---:|
| E0 | Baseline CNN | 2,423,290 | 95.91% |
| E1 | + Additional 128→128 convolution | 2,570,874 | 96.46% |
| **E2** | **E1 + Batch Normalization** | **2,571,578** | **98.66%** |
| E3 | E2 + Data Augmentation | 2,571,578 | 98.54% |
| E4 | E2 + Class-Weighted Loss | 2,571,578 | 98.43% |

E2 was selected using validation performance before final test evaluation.

### Final Held-Out Test Performance

| Metric | E0 Baseline | E2 Final Model | Improvement |
|---|---:|---:|---:|
| Accuracy | 95.36% | **98.49%** | **+3.13 pp** |
| Macro Precision | 93.80% | **97.93%** | +4.13 pp |
| Macro Recall | 92.74% | **97.79%** | +5.05 pp |
| Macro-F1 | 93.20% | **97.84%** | **+4.63 pp** |
| Weighted-F1 | 95.33% | **98.49%** | +3.16 pp |

---

## Dataset

The project uses the RGB version of the **PlantVillage Dataset**.

- **54,305 images**
- **38 classes**
- 14 crop species
- Training: **38,012**
- Validation: **10,864**
- Test: **5,429**

The raw dataset is not stored in this repository because of its size.

Detailed dataset setup instructions are available in [`data/README.md`](data/README.md).

---

## Data Integrity and Leakage Prevention

Before model training, the dataset was audited for:

- corrupt images
- image formats and color modes
- class distribution
- class imbalance
- exact duplicate images

SHA-256 hashing identified:

- **54,284 unique image hashes**
- **21 exact duplicate groups**
- **42 files belonging to duplicate groups**
- **0 cross-class duplicate groups**

A duplicate-aware stratified split was then created so that exact duplicate images could not appear across different dataset partitions.

Final leakage verification:

| Split Pair | Exact Duplicates |
|---|---:|
| Train ↔ Validation | 0 |
| Train ↔ Test | 0 |
| Validation ↔ Test | 0 |

The exact split manifests are included in `data/processed/splits/`.

---

## Model Development

### E0 — Baseline

The baseline CNN contains three convolutional layers followed by a compact fully connected classifier.

```text
Input: 3 × 224 × 224
        ↓
Conv 3 → 32, 5×5
ReLU
MaxPool
        ↓
Conv 32 → 64, 5×5
ReLU
MaxPool
        ↓
Conv 64 → 128, 3×3
ReLU
AvgPool
        ↓
AdaptiveAvgPool 4×4
        ↓
Flatten
        ↓
Linear 2048 → 1100
ReLU
Dropout 0.65
        ↓
Linear 1100 → 38
```

Trainable parameters: **2,423,290**

### E1 — Additional Convolution

E1 adds one additional:

```text
Conv 128 → 128, 3×3
```

This increases convolutional feature-extraction depth while keeping the classifier compact.

### E2 — Batch Normalization

E2 adds Batch Normalization after each convolution:

```text
Conv
 ↓
BatchNorm
 ↓
ReLU
```

Only **704 additional trainable parameters** are introduced compared with E1.

E2 produced the strongest validation performance and was therefore selected as the final model.

### E3 — Data Augmentation Ablation

E3 keeps the E2 architecture but adds training-only:

- horizontal flipping
- small rotations
- translation and scaling
- mild color jitter

It did not improve validation performance over E2.

### E4 — Class-Weighted Loss Ablation

E4 returns to the E2 preprocessing and uses class-weighted CrossEntropyLoss to address the approximately **36.23:1 class imbalance**.

It also did not outperform E2.

---

## Training Configuration

Core configuration:

```text
Image size      : 224 × 224
Batch size      : 32
Epochs          : 58
Optimizer       : SGD
Learning rate   : 0.001
Momentum        : 0.9
Weight decay    : 0.0005
Loss            : CrossEntropyLoss
Dropout         : 0.65
AMP             : Enabled
Random seed     : 42
```

The experiments were trained using PyTorch with CUDA acceleration.

---

## Evaluation

The final E0 and E2 checkpoints were evaluated on the same reserved **5,429-image test set**.

Evaluation includes:

- Accuracy
- Macro Precision
- Macro Recall
- Macro-F1
- Weighted-F1
- Per-class Precision/Recall/F1
- Confusion matrices
- Individual prediction records

Evaluation artifacts are available under:

```text
outputs/evaluation/
```

### E2 Confusion Matrix

![E2 Confusion Matrix](outputs/evaluation/E2/confusion_matrix.png)

---

## Inference GUI

The project includes a simple Tkinter inference interface.

The GUI allows a user to:

1. browse for a leaf image
2. preview the selected image
3. run inference using the trained E2 checkpoint
4. view the predicted crop/disease class
5. view the softmax confidence
6. view the top three predictions

Inference pipeline:

```text
Selected Image
      ↓
RGB Conversion
      ↓
Resize to 224×224
      ↓
Tensor Conversion
      ↓
E2 CNN
      ↓
38 Logits
      ↓
Softmax
      ↓
Top-3 Predictions
```

---

## Repository Structure

```text
Crop_Disease/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── prepare_data.py
│   ├── baseline_model.py
│   ├── improved_model.py
│   ├── train_baseline.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── data/
│   ├── README.md
│   └── processed/
│       └── splits/
│
└── outputs/
    ├── evaluation/
    ├── experiments/
    ├── figures/
    └── logs/
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Sagar9212/plant-disease-classification-cnn.git
cd plant-disease-classification-cnn
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell execution policy blocks activation, the environment's Python can also be called directly.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download PlantVillage

Download the RGB PlantVillage dataset and place it according to the structure described in:

[`data/README.md`](data/README.md)

---

## Usage

### Dataset preparation

```bash
python src/prepare_data.py
```

### Test the baseline architecture

```bash
python src/baseline_model.py
```

### Test the improved architecture

```bash
python src/improved_model.py
```

### Train the baseline

```bash
python src/train_baseline.py
```

### Run improvement experiments

```bash
python src/train.py
```

### Final evaluation

```bash
python src/evaluate.py
```

### Launch the prediction GUI

The final E2 checkpoint is included in this repository, so the GUI can perform inference without retraining.

```bash
python src/predict.py
```

Select an image using the file browser to obtain the predicted class, confidence, and top-three predictions.

---

## Final Model

The selected model is **E2**:

```text
E0 Baseline
     ↓
+ Additional 128→128 Convolution
     ↓
E1
     ↓
+ Batch Normalization
     ↓
E2 — Final Model
```

Final model:

- **2,571,578 trainable parameters**
- **98.66% validation accuracy**
- **98.49% held-out test accuracy**
- **97.84% test Macro-F1**

Compared with E0, E2 improves:

- Test accuracy by **3.13 percentage points**
- Macro-F1 by **4.63 percentage points**

---

## Limitations

The reported test results measure generalization to held-out images from the **PlantVillage distribution**.

PlantVillage contains relatively controlled leaf imagery. Performance on field images with complex backgrounds, different lighting conditions, occlusion, multiple leaves, or other distribution shifts may be lower.

External real-world datasets should therefore be used in future work to evaluate and improve cross-domain generalization.

---

## Technologies

- Python
- PyTorch
- Torchvision
- CUDA
- NumPy
- Pandas
- scikit-learn
- Matplotlib
- Pillow
- Tkinter
- tqdm

---

## Future Work

Potential extensions include:

- evaluation on independent field datasets
- stronger domain-generalization techniques
- confidence calibration
- model quantization
- mobile/web deployment
- explainability using Grad-CAM
- additional lightweight architecture experiments

---

## Author

**Sagar Saini**

B.Tech Computer Science & Engineering  
UPES