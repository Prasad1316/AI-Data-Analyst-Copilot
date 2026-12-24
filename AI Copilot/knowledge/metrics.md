# Evaluation metrics

## Accuracy
Accuracy is the share of predictions that are correct. It is misleading on imbalanced data: if only 5% of customers churn, a model that always predicts "no churn" scores 95% accuracy while being useless.

## Precision
Precision answers: of everything the model flagged as positive, how much was truly positive? High precision means few false alarms. Prefer it when false positives are costly, for example blocking a legitimate payment.

## Recall
Recall (sensitivity) answers: of all truly positive cases, how many did the model find? High recall means few misses. Prefer it when missing a case is costly, for example failing to detect fraud, disease or a machine failure.

## F1 score
F1 is the harmonic mean of precision and recall. It is a single number that balances false alarms and misses and is the usual choice for imbalanced classification. A model cannot get a high F1 by being good at only one of the two.

## ROC-AUC
ROC-AUC measures how well the model ranks positives above negatives across all thresholds. 0.5 is random guessing and 1.0 is perfect. It does not depend on one chosen threshold, but it can look optimistic on heavily imbalanced data.

## RMSE and MAE
For regression, RMSE is the square root of the mean squared error and punishes large errors heavily. MAE is the mean absolute error and treats all errors equally. Both are in the same units as the target; lower is better.

## R-squared
R-squared (R2) is the share of variance in the target that the model explains. 1.0 is perfect, 0 means no better than predicting the mean, and negative values mean worse than the mean.
