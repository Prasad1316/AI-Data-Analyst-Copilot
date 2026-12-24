# Modelling concepts

## Overfitting
Overfitting means a model memorises noise in the training data and performs much worse on new data. Signs: very high training score but low validation score. Fixes: more data, simpler models, regularisation, cross-validation, early stopping.

## Underfitting
Underfitting means the model is too simple to capture the pattern, so both training and validation scores are poor. Fixes: more expressive models, better features, less regularisation.

## Bias-variance tradeoff
Bias is error from overly simple assumptions; variance is error from sensitivity to the training sample. Simple models have high bias and low variance; complex models have low bias and high variance. Good modelling balances the two.

## Cross-validation
Cross-validation splits data into k folds, trains on k-1 folds and tests on the remaining one, rotating through all folds. The average score is a more reliable estimate than a single train/test split, and the standard deviation across folds shows how stable the result is.

## Class imbalance
Class imbalance means one class is much rarer than the other. Use metrics such as F1, precision, recall or PR-AUC instead of accuracy, use stratified splits, and consider class weights, resampling or threshold tuning.

## Data leakage
Data leakage happens when information from outside the training data, often from the future or from the target itself, sneaks into the features. It makes scores look excellent in testing and fail in production. Fit preprocessing steps such as imputers and scalers inside the cross-validation pipeline only.

## Why gradient boosting works well on tabular data
Gradient boosting models such as XGBoost build many small trees one after another, each fixing the errors of the previous ones. They handle mixed feature types, non-linear relationships and interactions with little preprocessing, which is why they often win on tabular data.

## Logistic regression
Logistic regression is a simple, fast and interpretable linear classifier. It is a good baseline and works well when the relationship between features and the outcome is roughly linear.

## Random forest
A random forest averages many decision trees trained on random subsets of rows and features. It reduces the variance of single trees, handles non-linear patterns and is robust, but is less interpretable and larger than linear models.
