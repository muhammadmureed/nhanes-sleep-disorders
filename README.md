# Sleep Habits and Reported Sleep Disorders (NHANES 2007-08)

BS-V Machine Learning semester project at Sukkur IBA University (Fall 2026).

This project checks whether ten self-reported sleep-habit questions from the 2007-08 NHANES Sleep Disorders questionnaire (`SLQ_E.xpt`) help predict whether a respondent answered Yes to `SLQ060` (ever told by a doctor or health professional they have a sleep disorder).

**Live Streamlit App:** https://nhanes-sleep-disorders.streamlit.app/

## Team Division

| Team member | Share | Main tasks |
|---|---:|---|
| M. Mureed (lead, `023-24-0125`) | 45% | Data preparation, baseline, Logistic Regression, GitHub repository |
| Uzair | 30% | Training-split EDA, leakage audit, Decision Tree, error review |
| Saljoque | 25% | KNN, Streamlit app, notebook-to-app parity check |

## Project Structure

```text
nhanes-sleep-disorders/
├── data/
│   ├── raw/SLQ_E.xpt              (downloaded from CDC, ignored in .gitignore)
│   └── processed/
│       ├── train.csv
│       └── test.csv
├── outputs/
│   ├── figures/
│   ├── tables/
│   │   ├── error_review.csv
│   │   └── error_decision_paths.csv
│   └── models/selected_model.joblib
├── sleep_disorders_project.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Tested Environment

- Python: `3.14.4`
- Core packages (pinned in `requirements.txt`): `pandas 3.0.5`, `numpy 2.5.2`, `scikit-learn 1.9.0`, `matplotlib 3.11.1`, `seaborn 0.13.2`, `streamlit 1.65.0`, `joblib 1.6.0`, `scipy 1.18.1`, `nbformat 5.11.1`, `nbconvert 7.17.1`, `ipykernel 7.3.0`, `python-docx 1.2.0`.

## Virtual Environment Setup

Create and activate a virtual environment before installing dependencies:

Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproducibility Instructions

1. Download `SLQ_E.xpt` from CDC and save it at `data/raw/SLQ_E.xpt`:
   - Data page: https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Component=Questionnaire&Cycle=2007-2008
   - Codebook: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/SLQ_E.htm
   - Direct file: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/SLQ_E.xpt
2. All random operations use `random_state=42`:
   - Single stratified 80/20 split (`train_test_split`, `test_size=0.2`, `random_state=42`)
   - Shared 5-fold cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`)
   - `DecisionTreeClassifier(random_state=42)` and `LogisticRegression(random_state=42)`
3. Run the full notebook top-to-bottom:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace sleep_disorders_project.ipynb
   ```
   This regenerates `data/processed/train.csv`, `data/processed/test.csv`, all tables in `outputs/tables/` (including `error_review.csv` and `error_decision_paths.csv`), all plots in `outputs/figures/`, and `outputs/models/selected_model.joblib`.
4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
   The prediction page uses the corrected codebook wording for `SLQ090` and `SLQ100` and displays `"Model score for a reported sleep disorder"` along with a reminder that the score comes from a class-weighted model rather than an individual medical risk estimate.

## Data and Validation Summary

- Raw file: 6,546 rows, 28 columns. After dropping refused (`7`, 1 row) and unsure (`9`, 14 rows) answers on `SLQ060`, 6,531 labelled rows remain (`6,047` No / `92.59%`, `484` Yes / `7.41%`).
- Inputs: strictly the 10 Table 3 columns (`SLD010H`, `SLD020M`, `SLQ030`, `SLQ040`, `SLQ080`, `SLQ090`, `SLQ100`, `SLQ110`, `SLQ120`, `SLQ130`). `SEQN`, `SLQ060`, `SLQ070A-D`, `SLQ050`, `SLQ140`, and `SLQ150-SLQ240` stay out of model training.
- Preprocessing sits inside each model's scikit-learn pipeline (`SimpleImputer(strategy="median")` + `StandardScaler` on time fields for Logistic Regression and KNN only; median imputer only for Decision Tree; `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` on frequency fields).
- Selection rule: highest mean 5-fold CV macro F1, breaking ties by mean recall for class `1` (Yes). Winner selected before opening `test.csv`: **Decision tree** (`max_depth=5`, `min_samples_leaf=30`, `class_weight='balanced'`, mean CV macro F1 `0.5598`, mean CV recall `0.5402`).

## Held-Out Test Results (Table 5, n = 1,307)

| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Majority rule | 0.9258 | 0.0000 | 0.0000 | 0.0000 | 0.4807 |
| Logistic regression | 0.7605 | 0.1949 | 0.7113 | 0.3060 | 0.5806 |
| Decision tree | 0.7031 | 0.1640 | 0.7320 | 0.2679 | 0.5409 |
| KNN | 0.9243 | 0.4375 | 0.0722 | 0.1239 | 0.5422 |

## Findings and Conclusions

- Most respondents answered No to `SLQ060` (`92.59%` in the training split), which is why the majority-rule baseline reaches `92.58%` accuracy on test while missing every single Yes case (`0/97`, recall `0.0000`, macro F1 `0.4807`).
- In the training split, people who answered Yes had a lower median workday sleep duration (`6` vs `7` hours) and a higher median time to fall asleep (`30` vs `15` minutes), though both box plots overlap quite a bit. A noticeable share hit the `60+` minute cap (`914` rows overall, `17.58%`; `125` of `386` valid Yes answers, `32.38%`), while very few hit the `12+` hour cap (`26` rows, `0.50%`).
- Breathing pauses (`SLQ040`) showed a clear upward pattern in reported diagnoses on the training split: `5.26%` for Never (`n=3,879`), `10.03%` for Rarely (`n=379`), `14.71%` for Occasionally (`n=306`), and `28.29%` for Frequently (`n=251`). The Unknown group (`n=409`, `7.09%`) sat near the overall base rate, so keeping it separate from Never made sense.
- Class weighting mattered much more than fine parameter tweaks. Unweighted Logistic Regression, Decision Tree, and KNN all had very low recall for Yes because the No class dominates. Switching to `class_weight='balanced'` pushed recall up sharply in both Decision Tree (`0.7320` on test, `71/97`) and Logistic Regression (`0.7113`, `69/97`), at the cost of more false positives (`362` for Decision Tree, `285` for Logistic Regression).
- Decision Tree won 5-fold CV by a very small margin (`0.5598` vs Logistic Regression `0.5578`), so it stayed the saved model even though Logistic Regression scored higher on the held-out test set (`0.5806` vs `0.5409`). Picking models from CV without touching the test set avoids overfitting to one split.
- On the error review, several misclassified test respondents share up to `8` of `10` questionnaire answers with an opposite-label training respondent. Self-reported sleep habits alone cannot cleanly separate people who previously reported a diagnosis from those who did not.
- The course-week checks matched theory directly: increasing tree depth without class weighting barely moved recall, higher `C` in Logistic Regression increased coefficient sizes (`l2_coef_norm` rose from `1.9328` to `2.2121` for balanced models), manual recall matched scikit-learn (`71 / 97 = 0.731959`), and scaling time fields dropped `SLD020M`'s share of squared distance in the sample pair from `92.59%` to `3.44%`.
- Overall, these ten survey answers capture useful group-level patterns, especially around breathing interruptions and sleep latency, but they produce many false positives and are not strong enough for clinical use.

## Limitations

NHANES 2007-08 is an older US survey. Question `SLQ060` asks about a sleep disorder diagnosis at any time in the past, whereas the input questions ask about recent sleep habits or symptoms, which may have changed after treatment. Neither the notebook nor the Streamlit app can diagnose a disorder today or predict a future diagnosis.

## Sources and Citation

- CDC/NCHS, NHANES 2007-08 Sleep Disorders (`SLQ_E`) codebook: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/SLQ_E.htm
- Public-use data terms: https://www.cdc.gov/rdc/public-nchs-data/index.html
- CDC citation guidance: https://wwwn.cdc.gov/nchs/nhanes/NhanesCitation.aspx
