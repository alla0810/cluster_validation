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
    if n <= 1:
        return 0.0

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

    denom = a + b + c
    if denom == 0:
        return 0.0
    return a / denom
  
  def nmi(self, true_labels: List[int], pred_labels: List[int]) -> float:
    n = len(true_labels)
    if n == 0:
        return 0.0

    cm = self.confusion_matrix(true_labels, pred_labels)

    # Marginals
    true_counts: Dict[int, int] = {}
    pred_counts: Dict[int, int] = {}
    for (t, p), v in cm.items():
        true_counts[t] = true_counts.get(t, 0) + v
        pred_counts[p] = pred_counts.get(p, 0) + v

    # Entropies (skip zero-prob terms)
    h_true = 0.0
    for c in true_counts.values():
        if c > 0:
            p = c / n
            h_true -= p * math.log(p)

    h_pred = 0.0
    for c in pred_counts.values():
        if c > 0:
            p = c / n
            h_pred -= p * math.log(p)

    # If either side has zero entropy (all in one cluster), define NMI=0.0 to avoid div-by-zero
    if h_true == 0.0 or h_pred == 0.0:
        return 0.0

    # Mutual Information (only add when pij>0)
    mi = 0.0
    for (t, p), v in cm.items():
        if v > 0:
            pij = v / n
            pi = true_counts[t] / n  # >0 by construction
            pj = pred_counts[p] / n  # >0 by construction
            # pij/(pi*pj) > 0, safe for log
            mi += pij * math.log(pij / (pi * pj))

    return mi / math.sqrt(h_true * h_pred)