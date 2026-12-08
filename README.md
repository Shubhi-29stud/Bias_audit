# Case Study 5: Bias Audit of a Hiring Algorithm

**Course:** Machine Learning Engineering (AI201B) — Unit 5: Reinforcement Learning & Responsible AI  
**Institution:** KIET Group of Institutions, Ghaziabad  
**Author:** Shubhi Gupta  

---

## 📌 Project Overview
Automated hiring classifiers trained on historical recruitment data can inadvertently learn and amplify demographic disparities. This project conducts an end-to-end **algorithmic fairness audit** on a hiring classifier using **IBM AI Fairness 360 (AIF360)**, applies pre-processing and post-processing bias mitigation techniques, and uses **SHAP (SHapley Additive exPlanations)** to provide transparent, individual-level explanations to stakeholders.

---

## 🎯 Objectives
1. **Audit Baseline Bias:** Measure demographic disparities in a standard Logistic Regression hiring model using **Demographic Parity** and **Equalized Odds**.
2. **Mitigate Bias (Pre-Processing):** Apply **Reweighing** to adjust training sample weights prior to model fitting.
3. **Mitigate Bias (Post-Processing):** Apply **Equalized Odds Post-Processing** to calibrate model predictions after training.
4. **Explainability:** Generate **SHAP** feature attribution scores and waterfall plots to explain individual candidate decisions.

---

## 📊 Dataset Description (`hiring_bias_dataset.csv`)
The dataset contains **1,000 candidate records** with historical gender disparity (`61.6%` hiring rate for Male applicants vs. `27.2%` for Female applicants):

| Feature | Type | Description |
| :--- | :--- | :--- |
| `candidate_id` | String | Unique applicant identifier (`CAND_1001` – `CAND_2000`, dropped before training) |
| `gender` | Binary (Protected) | `1` = Male (Privileged Group), `0` = Female (Unprivileged Group) |
| `experience` | Integer | Years of relevant industry experience (`0` – `10`) |
| `test_score` | Integer | Technical/aptitude assessment score (`40` – `99`) |
| `education_level` | Categorical (Numeric) | `1` = Diploma, `2` = Bachelor's, `3` = Master's |
| `hired` | Binary (Target) | `1` = Hired, `0` = Rejected |

---

## 🛠️ Tech Stack
* **Language:** Python 3
* **Fairness Toolkit:** IBM AI Fairness 360 (`aif360`)
* **Explainability:** `shap`
* **ML & Data Processing:** `scikit-learn`, `pandas`, `numpy`

---

## ⚙️ Methodology & Pipeline

1. **Data Conversion (`BinaryLabelDataset`):** Encoded `hired` as the target label and `gender` as the protected attribute, followed by a 70/30 train-test split.
2. **Fairness Evaluation Metrics (`ClassificationMetric`):**
   * **Statistical Parity Difference (SPD):** Difference in positive hiring rates between unprivileged and privileged groups (Ideal: `0.0`).
   * **Disparate Impact (DI):** Ratio of unprivileged to privileged positive hiring rates (Ideal: `1.0`, Fair threshold: `>= 0.80`).
   * **Average Odds Difference (AOD):** Average difference in False Positive Rate (FPR) and True Positive Rate (TPR) between groups (Ideal: `0.0`).
3. **Bias Mitigation:**
   * **Reweighing:** Assigns higher `instance_weights` to underrepresented groups (e.g., qualified female applicants) before training Logistic Regression.
   * **EqOddsPostprocessing:** Flips a calibrated subset of test predictions to equalize TPR and FPR across gender groups.
4. **Stakeholder Explainability (`shap.Explainer`):** Computes Shapley values on the debiased model to show exact positive or negative feature contributions for individual applicants.

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
