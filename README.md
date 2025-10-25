# Clustering Validation Project (CS412)

This project implements three clustering validation metrics.  
  - Confusion Matrix
  - Jaccard Similarity
  - Normalized Mutual Information (NMI)
in pure Python as part of the **CS412 Data Mining** coursework.


## Project Overview
- **Goal**: Evaluate clustering quality by comparing predicted labels with ground truth labels.

- **Metrics Implemented**: 
  - Confusion Matrix - Counts how many samples overlap between true and predicted clusters.
  - Jaccard Similarity - Measures pairwise agreement between clustering assignments.
  - Normalized Mutual Information (NMI) - Measures the amount of shared information between clusterings.

## Implementation Details
All functions are implemented in `submission.py` inside a single class.

```python
class Solution:
    def confusion_matrix(self, true_labels, pred_labels): ...
    def jaccard(self, true_labels, pred_labels): ...
    def nmi(self, true_labels, pred_labels): ...
```

1. Confusion Matrix
- Returns a dictionary: {(true_label, pred_label): count}
- PUsed internally by NMI to compute joint and marginal distributions.

2. Jaccard Similarity
- Based on pairwise cluster membership:  
  - a: same cluster in both  
  - b: same in true only  
  - c: same in predicted only  
  
  Jaccard = a / (a + b + c)   

3. Normalized Mutual Information (NMI)
- Computes:
  - MI = Σ p(i,j) * log₂( p(i,j) / (p(i)p(j)) )
  - H(true) = -Σ p(i) log₂ p(i)
  - H(pred) = -Σ p(j) log₂ p(j)
  - NMI = MI / sqrt(H(true) * H(pred))

- Includes small eps=1e-12 to prevent log(0) errors.


## Usage
```bash
python -m submission.py input00.txt 
```

© 2025 by KyoSook Shin
