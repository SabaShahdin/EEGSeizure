# Two-Stage EEG Seizure Detection and Classification using Random Forest

## Overview
This project implements a **two-stage machine learning pipeline** for automated seizure analysis using EEG signals.  
The system first **detects seizure vs. non-seizure segments**, and then **classifies detected seizures into specific seizure types** using a Random Forest classifier.

The approach is:
- Interpretable
- Computationally efficient
- Suitable for clinical EEG datasets

---

## Pipeline Architecture

### Stage 1: Seizure Detection
- **Input:** Raw EEG segments
- **Output:** Seizure / Non-seizure
- **Model:** Random Forest classifier

### Stage 2: Seizure Type Classification
- **Input:** Segments predicted as seizure
- **Output:** Seizure type labels (multi-class)
- **Model:** Random Forest classifier

---

## Features Used
Both time-domain and frequency-domain features are extracted:

### Time-domain
- Mean
- Standard deviation
- Energy
- Entropy
- Hjorth parameters

### Frequency-domain
Bandpower features:
- Delta
- Theta
- Alpha
- Beta
- Gamma

---

## Dataset
This project uses EEG data from:

**Temple University Hospital (TUH) Seizure Corpus v2.0.3**

The dataset includes:
- Multi-channel EEG recordings (EDF format)
- Seizure annotations
- Multiple seizure types

## Evaluation Metrics
The models were evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

---

## Stage 1: Seizure Detection Results

**Overall Performance (Random Forest):**
- **Accuracy:** 99.87%
- **Precision:** 99.67%
- **Recall:** 99.65%
- **F1-score:** 99.66%

### Class-wise Performance
| Class | F1 Score | Precision | Recall |
|------|----------|-----------|--------|
| BCKG (Normal) | 1.000 | 1.000 | 1.000 |
| SEIZ (Seizure) | 1.000 | 1.000 | 1.000 |

### Label Distribution (Detection Stage)
| Class | No. of Samples |
|------|----------------|
| BCKG (Normal) | 114,370 |
| SEIZ (Seizure) | 25,472 |

---

## Stage 2: Seizure Type Classification Results

**Overall Accuracy:** **99.51%**

The classifier demonstrates strong generalization across multiple seizure types.

### Class-wise Performance
| Class | F1 Score | Precision | Recall |
|------|----------|-----------|--------|
| GNSZ | 0.9984 | 0.9986 | 0.9982 |
| CPSZ | 0.9998 | 0.9997 | 1.0000 |
| FNSZ | 0.9990 | 0.9989 | 0.9992 |
| ABSZ | 1.0000 | 1.0000 | 1.0000 |
| TNSZ | 1.0000 | 1.0000 | 1.0000 |
| TCSZ | 1.0000 | 1.0000 | 1.0000 |
| MYSZ | 1.0000 | 1.0000 | 1.0000 |

### Label Distribution (Seizure Types)
| Class | Total Samples |
|------|---------------|
| GNSZ | 7,102 |
| CPSZ | 2,930 |
| FNSZ | 12,175 |
| ABSZ | 1,099 |
| TNSZ | 380 |
| TCSZ | 613 |
| MYSZ | 44 |

---

## Key Observations
- The **two-stage Random Forest pipeline** achieves extremely high performance.
- Stage 1 provides near-perfect separation between seizure and non-seizure segments.
- Stage 2 shows strong performance across both common and rare seizure types.
- The system achieves **99.51% overall accuracy** for seizure type classification.

---

## Applications
- Automated EEG seizure screening
- Clinical decision support
- Research in seizure type classification
