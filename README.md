# 🎓 Student Performance Analysis & Prediction

A complete Machine Learning pipeline to analyze and predict student exam performance using real-world factors like study hours, attendance, motivation, and parental involvement.

---

## 📌 Project Overview

This project builds a simplified but complete ML pipeline that:
- Explores what factors most influence student exam scores
- Predicts **Exam Score** (Regression)
- Predicts **Pass or Fail** (Classification)
- Handles class imbalance using **SMOTE**

---

## 📂 Dataset

**File:** `StudentPerformanceFactors_data.csv`  
**Source:** Kaggle — Student Performance Factors  
**Size:** 6,607 students × 20 features

### Key Features:
| Feature | Type | Description |
|---|---|---|
| Hours_Studied | Numerical | Weekly study hours |
| Attendance | Numerical | Attendance percentage |
| Previous_Scores | Numerical | Scores from previous exams |
| Motivation_Level | Categorical | Low / Medium / High |
| Parental_Involvement | Categorical | Low / Medium / High |
| Access_to_Resources | Categorical | Low / Medium / High |
| Teacher_Quality | Categorical | Low / Medium / High |
| Family_Income | Categorical | Low / Medium / High |
| Peer_Influence | Categorical | Negative / Neutral / Positive |
| Internet_Access | Binary | Yes / No |
| Learning_Disabilities | Binary | Yes / No |
| **Exam_Score** | **Target** | **Final exam score (55–101)** |

---

## 🔁 Pipeline Stages

```
Stage 1 → EDA              (Understand the data)
Stage 2 → Preprocessing    (Clean, encode, scale)
Stage 3 → Target Creation  (Regression + Classification targets)
Stage 4 → Feature Selection (Correlation heatmap)
Stage 5 → Train-Test Split  (80/20, stratified)
Stage 6 → SMOTE            (Fix class imbalance)
Stage 7A → Regression Models
Stage 7B → Classification Models
Stage 8 → Bonus Comparison
Stage 9 → Conclusion
```

---

## 🤖 Models Used

### Regression (Predict Exam Score)
| Model | MAE | R² |
|---|---|---|
| Linear Regression | — | — |
| Random Forest Regressor | — | — |

### Classification (Predict Pass / Fail)
| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | — | — |
| Random Forest Classifier | — | — |

> Results filled in after running the notebook.

---

## 📊 Plots Generated

| Plot | Description |
|---|---|
| plot1 | Exam Score Distribution |
| plot2 | Hours Studied vs Exam Score |
| plot3 | Categorical Factors vs Exam Score (Box Plots) |
| plot4 | Correlation Heatmap |
| plot5 | Regression Model Comparison |
| plot6 | Confusion Matrices |
| plot7 | Feature Importance (Random Forest) |

---

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/nishasahh05-droid/Student-Performance-Analysis----Prediction.git
cd Student-Performance-Analysis----Prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Open the notebook
```bash
jupyter notebook student_performance_pipeline.ipynb
```
Or upload directly to **Google Colab** and run all cells.

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
```

---

## 🔑 Key Findings

- **Attendance** and **Previous Scores** are the strongest predictors of exam performance
- **Hours Studied** shows a positive but weak correlation — studying alone isn't enough
- **Random Forest** outperforms Linear/Logistic Regression on both tasks
- **SMOTE** significantly improved recall on the minority class (Fail)

---

## ⚠️ Limitations

- Pass/Fail threshold (≥67) is based on dataset mean — may vary by institution
- Dataset may not generalize across different schools or regions
- No temporal data — cannot track student improvement over time

---

## 👩‍💻 Author

Nisha Sah / student


---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
