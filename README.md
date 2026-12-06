# intelliproctor-ai
This project is about Cheating detection
# IntelliProctor: Real-Time Edge AI Exam Proctoring System

**Inha University in Tashkent (IUT) — Artificial Intelligence [202602-SOC4040], Fall 2026**  
**Instructor:** Dr. Oybek Eraliev | **Education Assistant:** Jasurbek Mamurov

IntelliProctor is a privacy-preserving, offline-capable AI exam proctoring system powered by a custom PyTorch Convolutional Neural Network (`ProctoringCNNv2`) engineered from scratch, combined with geometric pupil-centroid eye-gaze tracking and a dual-mode (Classroom / Remote) real-time interface.

---

## Key Features
- **Custom Deep Learning Core (`ProctoringCNNv2`):** 4-block CNN built from scratch in PyTorch (`BatchNorm2d`, `Dropout2d`, `AdaptiveAvgPool2d`), achieving **91.81% test accuracy** and **97.06% cheating recall** on 476 balanced test images.
- **Geometric Pupil-Centroid Gaze Tracking:** Pure OpenCV/NumPy moment-based iris tracking (`src/vision_utils.py`) with bilateral agreement and sustained-frame buffering (`5/8` frames) to resist blinks and glasses glare.
- **Dual-Mode Proctoring:**
  - **Classroom Mode:** Tracks multiple students simultaneously, tolerating looking down at notebooks while flagging lateral head turns.
  - **Remote Mode:** Enforces single-student presence and alerts on unauthorized room entrants.
- **Pure Mode Toggle (`[y]`):** Press `y` anytime in `app_webcam.py` to disable the auxiliary YOLOv8n phone/person localizer and run 100% on `ProctoringCNNv2` + OpenCV.

---

## Project Structure
```text
├── app_webcam.py                  # Desktop real-time OpenCV HUD application
├── app_streamlit.py               # Local Streamlit web dashboard
├── model_best.pth                 # Saved ProctoringCNNv2 weights
├── models/
│   └── proctoring_cnn.py          # Custom PyTorch CNN architecture & loader
├── src/
│   ├── data_pipeline.py           # Dataset inspection & preprocessing transforms
│   └── vision_utils.py            # Aspect-preserved cropping & pupil-gaze math
├── experiments/
│   └── benchmark.py               # Held-out test evaluation script
├── docs/
│   └── ETHICS_AND_POLICY.md       # Privacy, dual-mode policy & reuse disclosure
├── training_and_experiments.ipynb # Full training & 4-model comparison notebook
├── confusion_matrix.png           # Test set confusion matrix
├── learning_curves.png            # Training/validation loss & accuracy curves
└── requirements.txt               # Python dependencies
```

---

## Experimental Results (4-Model Comparison)
All models were evaluated on the identical held-out test set (476 images):

| # | Approach | Key Change | Test Accuracy | Cheating Recall | Selected |
| :- | :--- | :--- | :---: | :---: | :---: |
| 1 | Baseline (Majority Class) | — | 50.00% | — | |
| 2 | Linear SVM | Flattened pixel features | 78.99% | — | |
| 3 | Shallow CNN v1 | 2 Conv blocks (own PyTorch) | 94.33% | — | |
| 4 | **Deep `ProctoringCNNv2`** | **4 Conv blocks + BatchNorm + Dropout + AvgPool** | **91.81%** | **97.06%** | ✔ |

*Why `ProctoringCNNv2` was selected:* In exam proctoring, missing a real cheating event (false negative) is far costlier than a brief alert; `ProctoringCNNv2` delivers **97.06% cheating recall** with smooth temporal stability.

---

## Installation & Running Locally

### 1. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Live Desktop App (Recommended for Demo)
```bash
python app_webcam.py
```
**Keyboard Controls:**
- `[m]` — Toggle **Classroom** ↔ **Remote** mode
- `[y]` — Toggle auxiliary **YOLO** sensor **ON / OFF (PURE)**
- `[s]` — Save incident snapshot
- `[q]` — Quit

### 3. Run the Local Web Dashboard
```bash
streamlit run app_streamlit.py
```

### 4. Run Test Evaluation (if `dataset/test` is present locally)
```bash
python experiments/benchmark.py
```

---

## Team Members & Responsibilities
1. **Asalbek** — *Lead Machine Learning Engineer & Project Lead* (`models/proctoring_cnn.py`, `training_and_experiments.ipynb`, `model_best.pth`)
2. **Jamoliddin** — *Data Pipeline & Dataset Curator* (`src/data_pipeline.py`, dataset cleaning & augmentations)
3. **Sarvar** — *Experimental Research & Benchmark Analyst* (`experiments/benchmark.py`, `confusion_matrix.png`, `learning_curves.png`)
4. **Shoxrux** — *Computer Vision & Signal Processing Engineer* (`src/vision_utils.py`, aspect-preserved cropping & pupil-centroid gaze)
5. **Orasta** — *Deployment & Real-Time Systems Engineer* (`app_webcam.py`, `app_streamlit.py`, `requirements.txt`, MPS/EMA)
6. **Fotima** — *AI Ethics, System Policy & Technical Documentation Lead* (`docs/ETHICS_AND_POLICY.md`, `README.md`, `.gitignore`, eClass report)
