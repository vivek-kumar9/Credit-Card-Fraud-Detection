# Credit Card Fraud Detection using Machine Learning

Detecting fraudulent credit card transactions when only about 0.17% of them are fraud. On data like this a model can look very accurate and still catch nothing, so I looked at how much fraud it catches and how many false alarms it raises instead of accuracy.

## Dataset

The Credit Card Fraud Detection dataset from Kaggle:

- 284,807 transactions, ~0.17% of them fraud
- Features: `V1-V28` (already PCA-transformed) and `Amount`
- Target: `Class` (1 = fraud, 0 = legitimate)

It isn't included here because of its size and licence.

## Tools

Python, NumPy, pandas, scikit-learn, XGBoost, Matplotlib, Seaborn

## What I did

1. Loaded and inspected the data
2. Made a stratified train-test split
3. Balanced the training set with SMOTE
4. Trained a Random Forest as the baseline
5. Trained XGBoost as the main model
6. Compared them on ROC-AUC
7. Used the precision-recall curve to tune the decision threshold and cut false positives
8. Checked which features matter most

## Results

- ROC-AUC: ~0.95
- Threshold tuning: ~32% fewer false positives

## What I learned

- Accuracy tells you very little on data this imbalanced
- The default threshold is only a starting point. Where to set it depends on what a missed fraud costs compared with a false alarm
- XGBoost scaled better than Random Forest on this data

## Limitations

- The split ignores time, so there is no test on later transactions
- The PCA features can't be interpreted
- SMOTE trains the model on synthetic fraud cases, which can add bias

## Next steps

- Cost-sensitive learning
- Time-based validation
- Handling concept drift
