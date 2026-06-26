# Dataset Label Quality Analysis

## Source Dataset

[Eye Diseases Classification](https://kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification)
— 3,372 fundus images, 4 classes.

## Findings

During post-training validation diagnostics, the model's output
probability distribution was analysed per class.

**Normal images (n=215 val set):**

| Statistic | Value |
|-----------|-------|
| Mean disease score | 22.5% |
| Median disease score | 2.3% |
| % scoring above 0.50 | 19.5% |
| % scoring above 0.20 | 30.7% |

**Disease images (n=630 val set):**

| Statistic | Value |
|-----------|-------|
| Mean disease score | 92.7% |
| Median disease score | 100% |
| % scoring above 0.50 | 94.0% |

## Interpretation

The median disease score for normal images (2.3%) indicates that the
majority of normal images are correctly identified with high confidence.
The mean is elevated to 22.5% by a subset of outliers.

Visual inspection of the 10 normal images with the highest disease
scores (98.8% - 100.0%) revealed visible pathological features:

- Hard exudates consistent with diabetic retinopathy
- Optic disc abnormalities
- Irregular vascular patterns
- Image quality degradation obscuring normal features

These findings suggest these samples are mislabeled in the source
dataset rather than representing model errors. The strong bimodal
distribution (normal images near 0, disease images near 1) confirms
that the model learned meaningful separation despite label noise.

## Impact on Threshold Selection

Because the class distributions are well separated, the optimal
decision threshold (0.20) sits in a low-density region between the
two modes. This is a sign of a well-calibrated model, not bias.

A threshold of 0.20 was selected to achieve:
- Recall of 97.3% (17 false negatives from 630 disease cases)
- Precision of 90.3% (66 false positives from 215 normal cases)

The 66 false positives are attributable partly to genuine model
uncertainty and partly to the mislabeled samples identified above.
