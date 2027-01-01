# A Dual-Lens Evaluation of Machine-Learning-Based IoV/CAN Intrusion Detection

Research implementation accompanying our paper presented at the **IEEE International Conference on Computer and Information Technology (ICCIT 2026)**.

## Publication
**A Dual-Lens Evaluation of Machine-Learning-Based IoV/CAN Intrusion Detection: Predictive Performance and Explanation Stability**  
M. F. H. Khan and M. M. Elahi  
IEEE International Conference on Computer and Information Technology (ICCIT 2026), Cox's Bazar, Bangladesh, December 18–20, 2026.  
**Status:** Oral presentation completed; awaiting IEEE Xplore indexing.

## Overview
This repository holds the research code and reproducibility notes for evaluating machine-learning-based intrusion detection in automotive Controller Area Network (CAN) communications, pairing predictive performance with explanation stability.

## Research Focus
- Machine-learning-based intrusion detection for automotive CAN communications
- Predictive performance evaluation across classification tasks
- SHAP-based feature importance analysis
- Explanation stability across random seeds
- Relationship between classification granularity and explanation consistency

## Technologies
- Python, NumPy, pandas, SciPy
- scikit-learn, XGBoost, SHAP, Matplotlib


## Repository Contents
- `src/preprocessing.py` — CICIoV2024 binary dataset loading, train/test split, and preprocessing pipeline
- `src/train_eval.py` — Logistic Regression, Random Forest, and XGBoost training and evaluation
- `src/shap_srss.py` — Multi-seed SHAP rankings, beeswarm plot export, and SRSS stability calculation
- `requirements.txt` — Python dependencies for the current binary pipeline
- Raw CAN/IoV datasets (`CICIoV2024`, `HCRL`, `AutoHack 2025`), local paths, and the IEEE camera-ready PDF are not redistributed here.

## Citation
```bibtex
@inproceedings{khan2026duallens,
  author    = {Khan, Md. Faiaz Hossain and Elahi, M. M.},
  title     = {A Dual-Lens Evaluation of Machine-Learning-Based {IoV/CAN} Intrusion Detection: Predictive Performance and Explanation Stability},
  booktitle = {2026 29th International Conference on Computer and Information Technology (ICCIT)},
  year      = {2026},
  note      = {Presented; awaiting IEEE Xplore indexing}
}
