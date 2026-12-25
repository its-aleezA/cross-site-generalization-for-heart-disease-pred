 
# Cross-Site Generalisation for Heart Disease Prediction

An explainable machine learning study investigating whether heart-disease prediction models generalise across hospitals, and whether their predictions, calibration, and feature explanations remain reliable when evaluated on an unseen clinical site.

Using the multi-centre **UCI Heart Disease dataset**, this project examines the limitations of conventional random cross-validation and evaluates models using **Leave-One-Hospital-Out (LOHO) validation**. The analysis also investigates hospital-specific dataset shift, missingness patterns, calibration, clinical utility, subgroup behaviour, and explanation stability using SHAP, LIME, and permutation importance.

**Key Findings:**
- **0.901 Random-CV Pooled AUC** – the primary model's pooled ROC-AUC under repeated random cross-validation.
- **0.811 LOHO Pooled AUC** – performance when predictions are evaluated on hospitals excluded from training.
- **0.828 LOHO Macro AUC** – average AUC across the three hospitals meeting the minimum class-count requirement.
- **0.717 Hospital-Only Pooled AUC** – a predictor using hospital prevalence alone, without clinical features, demonstrating how hospital identity can inflate pooled AUC.
- **0.633 Mean Cross-Hospital SHAP Rank Correlation** – feature rankings show only moderate agreement across hospitals.
- **Chest-Pain Type as the Most Consistent Feature** – `cp_asymptomatic` ranks as the leading explanatory feature across hospitals and explanation methods.

---

## Overview

Machine learning models for heart-disease prediction are commonly evaluated using random train-test splits or conventional cross-validation. However, clinical datasets collected from different hospitals can contain substantial differences in patient populations, disease prevalence, measurement practices, and missing-value patterns.

A model that performs well when training and testing on randomly mixed patients may not necessarily generalise to a hospital it has never encountered.

This project investigates that problem using the UCI Heart Disease collection, which combines patient records from four hospitals:

- Cleveland
- Hungary
- Switzerland
- VA Long Beach

The central research question is:

*Do heart-disease models trained at some hospitals hold up at another hospital, and are their explanations, calibration, and subgroup behaviour stable enough to trust?*

Rather than focusing exclusively on predictive performance, the study evaluates the reliability of machine learning models under cross-hospital distribution shift.

## Dataset

**Source:** [UCI Heart Disease Dataset – Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)

The project uses the combined UCI Heart Disease dataset, containing **920 patient records** collected across four hospitals.

| Dataset Characteristic | Description |
|---|---|
| Total observations | 920 patients |
| Hospitals | 4 |
| Input features | 13 clinical features |
| Original target | `num` |
| Prediction task | Binary classification |
| Target definition | `num > 0` indicates heart disease |
| Hospital identifier | `dataset` |

### Clinical Features

The 13 clinical input features include:

| Feature | Description |
|---|---|
| `age` | Patient age |
| `sex` | Patient sex |
| `cp` | Chest-pain type |
| `trestbps` | Resting blood pressure |
| `chol` | Serum cholesterol |
| `fbs` | Fasting blood sugar |
| `restecg` | Resting electrocardiographic results |
| `thalch` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak exercise ST segment |
| `ca` | Number of major vessels visualised by fluoroscopy |
| `thal` | Thalassemia-related test result |

The original `num` target represents angiographic disease severity. It is converted into a binary classification target:

- `0` – No heart disease
- `1` – Heart disease present (`num > 0`)

The hospital identifier is retained for data splitting and analysis, but **is never used as a model input feature**.

### Hospital Distribution

| Hospital | Patients | No Disease | Disease | Prevalence |
|---|---:|---:|---:|---:|
| Cleveland | 304 | 165 | 139 | 46% |
| Hungary | 293 | 187 | 106 | 36% |
| Switzerland | 123 | 8 | 115 | 94% |
| VA Long Beach | 200 | 51 | 149 | 75% |
| **Total** | **920** | **411** | **509** | — |

Switzerland contains only eight patients without disease, making its individual AUC estimate unstable. Consequently, it is excluded from macro-AUC calculations under the study's minimum requirement of 15 patients per class.

### Missing-Value Considerations

Missingness differs considerably between hospitals. In particular:
- `ca` is approximately 96–99% missing outside Cleveland.
- `thal` has substantial hospital-specific missingness.
- Cholesterol (`chol`) is recorded as zero for all Swiss patients.
- Physiologically impossible zero values in `chol` and `trestbps` are treated as missing.

Because missingness can reveal hospital identity, it is investigated as a potential source of dataset leakage and shortcut learning.

---

## Methodology

The project is organised into an original baseline analysis and an extended research analysis.

### 1. Baseline Machine Learning Pipeline

The original analysis establishes a conventional heart-disease prediction baseline using:
- Data loading and exploratory inspection.
- Categorical encoding and feature scaling.
- Train-test splitting.
- Random Forest classification.
- Cross-validation and hyperparameter tuning using GridSearchCV.
- SHAP global feature explanations.
- LIME local prediction explanations.

The original baseline reported an ROC-AUC of approximately **0.895**.

However, its preprocessing and evaluation strategy had important limitations. Dropping every record with missing `ca` retained only 303 of the original 920 patients, effectively restricting the analysis to Cleveland. Feature scaling was also performed before splitting the data.

These limitations motivated the extended research analysis.

### 2. Leak-Aware Preprocessing

The extended pipeline retains all 920 patient records.

Preprocessing is implemented using scikit-learn Pipelines and fitted on training folds only.

The preprocessing strategy includes:
- Treating impossible zero values as missing where appropriate.
- Median imputation for numerical features.
- Mode imputation for binary features.
- Explicit missing-value categories for categorical features.
- Missingness indicators.
- Standardisation of numerical features.
- One-hot encoding of categorical variables.

No patient records are removed solely because of missing feature values.

### 3. Model Comparison

Seven model configurations are evaluated:

1. Logistic Regression
2. RBF Support Vector Machine
3. Default Random Forest
4. Random Forest using baseline-tuned hyperparameters
5. XGBoost
6. LightGBM
7. Stacking Ensemble

Models are compared using **5×5 repeated stratified cross-validation**, with folds stratified by the combination of outcome and hospital.

Pairwise comparisons use:
- Nadeau–Bengio corrected resampled t-tests.
- Holm correction for multiple comparisons.

Random Forest and XGBoost are also evaluated using nested cross-validation for hyperparameter tuning.

### 4. Leave-One-Hospital-Out Validation

The central experiment is Leave-One-Hospital-Out (LOHO) validation.

For each hospital:
1. Three hospitals are used for model training.
2. The remaining hospital is completely held out.
3. Predictions are generated for the unseen hospital.
4. The process is repeated until every hospital has served as the held-out site.

The evaluation includes:
- Pooled ROC-AUC.
- Per-hospital ROC-AUC.
- Macro ROC-AUC across valid hospitals.
- Within-hospital cross-validation.
- A 4×4 train-on-one-hospital/test-on-another transfer matrix.
- Bootstrap confidence intervals.

This provides a more realistic assessment of cross-hospital generalisation than random cross-validation alone.

### 5. Calibration and Clinical Utility

Predictive performance is not limited to discrimination. The study also investigates whether predicted probabilities correspond to observed disease frequencies.

The calibration analysis includes:
- Brier score.
- Expected Calibration Error (ECE).
- Calibration slope and intercept.
- Platt scaling.
- Isotonic regression.
- Decision Curve Analysis.

Decision curves compare model net benefit against the treat-all and treat-none strategies across different risk thresholds.

### 6. Explainable AI and Explanation Stability

Three complementary approaches are used to investigate model explanations:

- **SHAP:** Global feature importance and feature contributions across hospitals.
- **LIME:** Local explanations for individual patient predictions.
- **Permutation Importance:** Feature importance based on the reduction in model performance after feature permutation.

Explanation reliability is examined through:
- Cross-hospital SHAP ranking comparisons.
- Bootstrap stability across 30 refits.
- SHAP–LIME agreement for 60 patients.
- Comparisons between SHAP, LIME, and permutation importance.

The objective is not simply to generate feature-importance plots, but to determine whether explanations remain consistent across hospitals and resampling conditions.

### 7. Subgroup and Fairness Analysis

Model behaviour is evaluated across:
- Sex-based subgroups.
- Age groups: 0–44, 45–54, 55–64, and 65+.

The analysis reports:
- ROC-AUC.
- True Positive Rate (TPR).
- False Positive Rate (FPR).
- Positive Predictive Value (PPV).
- Equalised-odds gaps.
- Wilson confidence intervals for subgroup proportions.

Classification-based subgroup metrics are evaluated at a probability threshold of 0.5.

### 8. Missingness Shortcuts and Mitigation

The study investigates whether missing-value patterns allow models to identify hospitals rather than learn transferable clinical relationships.

Experiments include:
- Predicting hospital identity using missingness alone.
- Predicting heart disease using missingness alone under LOHO.
- Removing missingness indicators.
- Removing high-missingness features.
- Per-hospital standardisation.
- Site-balanced sample weighting.
- Combined mitigation strategies.

Feature-group ablation is also performed to assess the contribution of different clinical feature groups to cross-hospital performance.

---

## Experimental Results

### 1. Model Comparison

The following table reports mean ROC-AUC across the 5×5 repeated cross-validation experiment.

| Model | Mean ROC-AUC |
|---|---:|
| Stacking Ensemble | **0.904** |
| Logistic Regression | **0.904** |
| RBF-SVM | 0.902 |
| Random Forest | 0.895 |
| XGBoost | 0.892 |
| LightGBM | 0.884 |

The models perform similarly under random cross-validation. After statistical correction, most pairwise differences are not significant.

Nested cross-validation produced:
- Random Forest: 0.897 AUC.
- XGBoost: 0.902 AUC.
- Default XGBoost: 0.891 AUC.

Tuned XGBoost, with `max_depth = 2` and 235 trees, was selected as the primary model.

### 2. Cross-Hospital Generalisation

| Model | LOHO Macro AUC |
|---|---:|
| Logistic Regression | **0.836** |
| Random Forest | 0.832 |
| Primary XGBoost | 0.828 |
| Default XGBoost | 0.808 |
| LightGBM | 0.807 |

The primary model achieved a pooled LOHO AUC of **0.811** and a macro LOHO AUC of **0.828**.

### 3. Pooled vs. Per-Hospital Performance

One of the central findings is the difference between pooled performance and performance averaged across hospitals.

| Predictor / Validation | Pooled AUC | Macro AUC |
|---|---:|---:|
| Hospital-only – Random CV | 0.717 | 0.493 |
| Logistic Regression – Random CV | 0.903 | 0.846 |
| Primary Model – Random CV | **0.901** | **0.845** |
| Primary Model – LOHO | 0.811 | 0.828 |

The pooled AUC of the primary model decreases from 0.901 under random CV to 0.811 under LOHO.

However, macro AUC decreases by a much smaller amount, from 0.845 to 0.828. The paired bootstrap estimates a macro difference of 0.020 (95% CI: 0.007–0.034).

A hospital-only predictor, using no clinical information, achieves a pooled AUC of 0.717 under random CV but a macro AUC of only 0.493.

This demonstrates how hospital identity and differences in disease prevalence can inflate pooled performance without providing meaningful transferable discrimination.

### 4. Calibration

On out-of-hospital predictions, the primary model achieved:

| Metric | Result |
|---|---:|
| Calibration Slope | 0.891 |
| Calibration Intercept | −0.134 |
| Expected Calibration Error | 0.050 |
| Isotonic ECE | 0.070 |

The calibration slope suggests some overconfidence. Isotonic recalibration did not improve ECE in this experiment.

Decision Curve Analysis showed net benefit above the treat-all strategy at threshold probabilities above approximately 0.4.

### 5. Explanation Stability

The most consistent explanatory feature was `cp_asymptomatic`, representing asymptomatic chest-pain type.

| Explanation Stability Measure | Result |
|---|---:|
| Cross-hospital SHAP mean Spearman correlation | 0.633 |
| Cross-hospital SHAP top-5 Jaccard | 0.286 |
| Within-hospital bootstrap SHAP correlation | 0.867 |
| Within-hospital bootstrap top-5 Jaccard | 0.445 |
| Patient-level SHAP–LIME mean correlation | 0.894 |
| Patient-level SHAP–LIME median correlation | 0.907 |
| Patient-level SHAP–LIME top-3 overlap | 0.572 |

The results indicate that explanations are more stable within a hospital than across hospitals. While the leading feature is consistent, lower-ranked features vary across sites and explanation methods.

### 6. Subgroup Behaviour

At a probability threshold of 0.5:

| Subgroup | AUC | TPR | FPR |
|---|---:|---:|---:|
| Female | 0.79 | 0.70 | 0.22 |
| Male | 0.79 | 0.82 | 0.41 |

Although both groups have similar AUC, their threshold-based operating characteristics differ.

The analysis also identifies reduced discrimination and increased false-positive rates in older age groups.

### 7. Missingness and Mitigation

Missingness alone identifies hospital identity with a balanced accuracy of **0.818**, compared with a chance level of 0.25.

However, missingness alone does not provide transferable disease-prediction performance under LOHO.

None of the evaluated mitigation strategies improved macro LOHO AUC over the baseline of 0.828. The tested variants achieved approximately 0.815–0.825.

### 8. Feature-Group Ablation

Removing chest-pain and angina-related features produces the largest performance reduction, decreasing macro AUC by 0.051.

These features alone achieve a macro AUC of 0.798, close to the full model's 0.828.

Removing vital-sign and laboratory features changes macro AUC by only +0.003, while removing invasive and imaging-related features changes it by approximately 0.000.

---

## Key Conclusions

The study highlights several important findings:

1. **Random cross-validation can overstate generalisation.** Pooled AUC is influenced by differences in hospital identity and disease prevalence.

2. **Per-hospital discrimination is more stable than pooled performance.** The primary model retains a macro LOHO AUC of 0.828, despite the reduction in pooled AUC.

3. **Model complexity does not guarantee better generalisation.** Logistic Regression performs comparably to more complex ensemble and boosting approaches.

4. **Explanations are not equally stable across hospitals.** Chest-pain type remains consistently important, but lower-ranked feature explanations vary.

5. **Missingness can act as a hospital fingerprint.** Missing-value patterns reveal substantial information about the data source, even when they do not provide transferable disease-prediction signal.

6. **Subgroup performance requires separate evaluation.** Similar AUC values do not necessarily imply similar sensitivity, false-positive rates, or operating characteristics.

Overall, the findings support the use of external, hospital-aware validation and per-site reporting when evaluating clinical prediction models.

---

## Limitations

The results should be interpreted in light of the following limitations:

- Only four historical hospitals are available, limiting the number of independent sites for generalisation claims.
- The dataset represents historical patient populations and may not reflect contemporary clinical practice.
- Switzerland has only eight negative cases and is excluded from macro-AUC calculations.
- Bootstrap confidence intervals based on out-of-fold predictions do not capture all training-model variability.
- The SHAP–LIME comparison uses a sample of 60 patients.
- Subgroup sizes are uneven, making some fairness estimates uncertain.
- The reasons behind hospital-level performance differences are not established; missingness, referral patterns, and case mix are plausible explanations rather than proven causes.

Future work should evaluate modern multi-centre datasets, site-adaptive calibration, hospital-specific base-rate handling, and prospective external validation.

---

## Reproducing the Results

The complete analysis is provided in the Jupyter notebook:

`notebook/cross-site-generalization-for-heart-disease-pred.ipynb`

### 1. Dataset Access

Download the dataset from Kaggle:

**[UCI Heart Disease Dataset – redwankarimsony](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)**

The notebook uses the file:

```text
heart_disease_uci.csv
```

The dataset is not duplicated in this repository. Download it from the original Kaggle source and make it available to the notebook environment before execution.

### 2. Environment and Dependencies

The project uses Python and the following core libraries:

- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- LightGBM
- SHAP
- LIME

Install the required packages in your Python environment:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm shap lime
```

A Kaggle Notebook environment can also be used to access the dataset directly through Kaggle's dataset integration.

### 3. Run the Notebook

Clone the repository:

```bash
git clone https://github.com/its-aleezA/cross-site-generalization-for-heart-disease-pred.git
cd cross-site-generalization-for-heart-disease-pred
```

Launch Jupyter:

```bash
jupyter notebook
```

Open:

```text
notebook/cross-site-generalization-for-heart-disease-pred.ipynb
```

Ensure that the dataset path in the notebook matches the location of `heart_disease_uci.csv`, then execute the notebook sequentially.

**Note:** Exact numerical reproduction may depend on the dataset version, package versions, random seeds, and execution environment.

---

## Project Structure

```text
cross-site-generalization-for-heart-disease-pred/
│
├── notebook/
│   └── cross-site-generalization-for-heart-disease-pred.ipynb
│
├── docs/
│   └── cross-site-generalization-for-heart-disease-pred_report.pdf
│
└── README.md
```

---

## Project Report

The accompanying report provides the complete research methodology, experimental design, results, statistical analysis, discussion, limitations, and references.

**[View the Project Report (PDF)](docs/cross-site-generalization-for-heart-disease-pred_report.pdf)**

For the implementation and detailed experimental workflow, refer to the Jupyter notebook.

---

## Authors

- **Muhammad Shaheer Afzal** | [GitHub](https://github.com/ShaheerAfzal)
- **Muhammad Ibrahim Abdullah** | [GitHub](https://github.com/Ibrahim5570)
- **Aleeza Rizwan** | [GitHub](https://github.com/its-aleezA)

**Institution:** National University of Sciences and Technology (NUST), Islamabad, Pakistan.

---

## Acknowledgements

The authors acknowledge the original contributors of the UCI Heart Disease collection and the Kaggle dataset publisher for making the combined dataset accessible for research and educational use.

---

## Disclaimer

This project is an academic machine learning research study based on retrospective, publicly available data. It is intended for educational and research purposes only.

The models developed in this project are **not validated clinical diagnostic tools** and must not be used to diagnose heart disease, guide treatment, or replace professional medical judgement. Independent validation using contemporary clinical datasets and appropriate clinical oversight would be required before any real-world application.