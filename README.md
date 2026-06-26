# Lumina Eye Disease Classifier

Edge-deployable ocular disease screening using MobileNetV3-Small.
Detects cataract, glaucoma, and diabetic retinopathy from fundus images.

[![Live Demo](https://img.shields.io/badge/🤗-Live%20Demo-yellow)](https://huggingface.co/spaces/Swastik0507/lumina-eye-classifier)
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-red)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Results

| Metric | Value |
|--------|-------|
| Accuracy | 90.2% |
| Recall | **97.3%** |
| Precision | 90.3% |
| F1 Score | 93.7% |
| False Negatives | 17 / 630 |
| Model Size | ~6.3 MB |

Decision threshold set at **0.20**, optimised for recall over precision.
In clinical screening, a missed disease case is more harmful than an
unnecessary referral. At threshold 0.20 the model misses 17 disease
cases vs 38 at the default 0.50.

---

## Live Demo

[huggingface.co/spaces/Swastik0507/lumina-eye-classifier](https://huggingface.co/spaces/Swastik0507/lumina-eye-classifier)

Upload any fundus (retinal) image to run inference. Standard phone
photographs will not produce valid results — this model requires
fundus camera images.

---

## Architecture

| Component | Detail |
|-----------|--------|
| Base model | MobileNetV3-Small |
| Pretraining | ImageNet |
| Fine-tuning | Last 3 feature blocks |
| Classifier | Binary (Normal / Disease) |
| Export | TorchScript (.pt) |
| Input size | 128 × 128 |

Transfer learning approach: ImageNet pretrained weights provide
generic feature extraction; only the last 3 feature blocks and
the classifier head were trained on fundus images.

---

## Dataset

[Eye Diseases Classification](https://kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification)
— 3,372 fundus images across 4 classes (Normal, Cataract, Glaucoma,
Diabetic Retinopathy). Converted to binary classification:
Normal (label 0) vs Disease (label 1, all three disease classes combined).

**Class imbalance handling:**
- WeightedRandomSampler during training (3:1 disease:normal ratio)
- Class-weighted CrossEntropyLoss
- 80/20 train/val split with fixed seed

---

## Dataset Label Quality

During validation diagnostics, approximately 19.5% of images labeled
"normal" in the source dataset received high disease probability scores
(> 0.50). Visual inspection of the top-scoring false positives revealed
visible pathological features including hard exudates, optic disc
abnormalities, and vascular irregularities — consistent with
mislabeling in the source dataset.

The model's median confidence on clean normal images was 2.3%,
indicating strong class separation despite label noise.
![Distribution](assets/distribution.png)
![False Positives](assets/false_positives.png)
---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/lumina-eye-classifier
cd lumina-eye-classifier
pip install -r requirements.txt
```

---

## Run Inference

```bash
python inference.py --image path/to/fundus_image.jpg
```

Expected output:
```
Image   : fundus.jpg
Result  : Eye Disease
Disease : 87.3%
Normal  : 12.7%
Threshold: 0.2

Recommendation: Refer to ophthalmologist for clinical review.
```

---

## Run Training

```bash
python train.py
```

Expects dataset structured as:
```
dataset/
├── train/
│   ├── normal/
│   └── white_eye/
└── val/
    ├── normal/
    └── white_eye/
```

---

## Deployment

The exported TorchScript model (`lumina_eye_classifier.pt`) runs
on any platform that supports PyTorch:

| Platform | Compatible |
|----------|-----------|
| Linux / macOS / Windows | Yes |
| Android (via PyTorch Mobile) | Yes |
| Raspberry Pi | Yes |
| Jetson Nano | Yes |
| Web browser | No |

For Android deployment, convert to `.ptl`:
```python
from torch.utils.mobile_optimizer import optimize_for_mobile
model    = torch.jit.load("lumina_eye_classifier.pt")
optimized = optimize_for_mobile(model)
optimized._save_for_lite_interpreter("lumina_mobile.ptl")
```

---

## Limitations

- Validated on a single dataset from one source
- Not tested across different fundus camera manufacturers
- Not validated across age groups, ethnicities, or comorbidities
- ~19.5% estimated label noise in training data
- No formal clinical trial conducted

---

## Medical Disclaimer

This is a research prototype for educational purposes only.
It is not a certified medical device and has not been approved
by any regulatory authority (FDA, CE, or equivalent).
Do not use for clinical diagnosis.
Always consult a qualified ophthalmologist for eye health concerns.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
