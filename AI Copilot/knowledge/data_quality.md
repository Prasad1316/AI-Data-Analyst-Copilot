# Data quality concepts

## Missing values
Missing values can be handled by dropping rows, or by imputing with the median (numeric) or most frequent value (categorical). Check whether values are missing at random; high missing rates can make a column unreliable.

## Skewed features
A skewed feature has a long tail. Log or power transforms can help linear models; tree-based models are mostly unaffected by skew.

## Categorical encoding
Models need numbers. One-hot encoding creates a binary column per category and suits low-cardinality columns. High-cardinality columns such as IDs should be dropped or encoded differently, otherwise they cause overfitting.

## Feature scaling
Scaling puts numeric features on a similar range. It matters for distance-based and linear models such as KNN, SVM and logistic regression, but not for tree-based models.

## Outliers
Outliers are extreme values. They may be errors or real rare events. Check them before removing, since in fraud or failure detection the outliers may be exactly what you want to find.

## Correlation versus causation
Correlation shows that two variables move together; it does not show that one causes the other. A model can find predictive patterns without proving cause and effect.
