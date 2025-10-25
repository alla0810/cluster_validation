# Submit this file to Gradescope
import math
from typing import Dict, List, Tuple
# you may use other Python standard libraries, but not data
# science libraries, such as numpy, scikit-learn, etc.

class Solution:

  def confusion_matrix(self, true_labels: List[int], pred_labels: List[int]) -> Dict[Tuple[int, int], int]:
    cm: Dict[Tuple[int, int], int] = {}
    for t, p in zip(true_labels, pred_labels):
        cm[(t, p)] = cm.get((t, p), 0) + 1
    return cm
  
  def jaccard(self, true_labels: List[int], pred_labels: List[int]) -> float:
    n = len(true_labels)
    a = b = c = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_true = (true_labels[i] == true_labels[j])
            same_pred = (pred_labels[i] == pred_labels[j])
            if same_true and same_pred:
                a += 1
            elif same_true and not same_pred:
                b += 1
            elif not same_true and same_pred:
                c += 1
    return 0.0 if (a + b + c) == 0 else a / (a + b + c)
  
  def nmi(self, true_labels: List[int], pred_labels: List[int]) -> float:
    n = len(true_labels)
    cm = self.confusion_matrix(true_labels, pred_labels)

    true_counts: Dict[int, int] = {}
    pred_counts: Dict[int, int] = {}
    for (t, p), v in cm.items():
        true_counts[t] = true_counts.get(t, 0) + v
        pred_counts[p] = pred_counts.get(p, 0) + v

    mi = 0.0
    eps = 1e-12
    for (t, p), v in cm.items():
        pij = v / n
        pi = true_counts[t] / n
        pj = pred_counts[p] / n
        mi += pij * math.log((pij / (pi * pj)) + eps, 2)

    h_true = -sum((c / n) * math.log((c / n) + eps, 2) for c in true_counts.values())
    h_pred = -sum((c / n) * math.log((c / n) + eps, 2) for c in pred_counts.values())

    if h_true == 0.0 or h_pred == 0.0:
        return 0.0
    return mi / math.sqrt(h_true * h_pred)