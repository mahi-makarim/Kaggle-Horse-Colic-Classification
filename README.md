
![](UTA-DataScience-Logo.png)

# Horse Colic Survival Prediction

* **One Sentence Summary:** This repository holds an attempt at predicting horse survival outcomes (lived, died, or euthanized) from clinical observations by training a Random Forest classifier on the Horse Survival Dataset from Kaggle (https://www.kaggle.com/datasets/yasserh/horse-survival-dataset).

## Overview

* **Defining the task / challenge:** The task involves taking 27 clinical features (a mix of numerical measurements like pulse and packed cell volume, and categorical observations like pain level and mucous membrane color) and using them for predicting the outcome of a horse presenting with colic symptoms. Having three classes in the target (lived, died, euthanized) makes this a multi-class classification problem.
* **Approaching the problem:** Approaching this in the repository involves formulating the problem as a multi-class classification task. After cleaning the data (dropping high-missing columns, imputing using mode/median, and one-hot encoding categoricals), training a Random Forest Classifier with balanced class weights happens on a 60/20/20 train/validation/test split. Standardizing numerical features uses a StandardScaler that is being fit only on the training set, avoiding data leakage.
* **Summarizing performance achieved:** Reaching around 73% accuracy on the validation set and around 70% on the test set, the model performs well above the majority-class baseline of about 60% (always predicting "lived").

## Summary of Workdone

### Data

* Data:
  * Type: CSV file containing clinical observations (27 features plus target outcome)
  * Size: 299 rows, around 30 KB
  * Instances (Train, Test, Validation Split): Splitting the data into 60% training (179 horses), 20% validation (60 horses), and 20% test (60 horses), all stratified by outcome class

#### Preprocessing / Clean up

* Dropping `hospital_number` (acting as a row identifier with no predictive value)
* Dropping `lesion_2` and `lesion_3` (being overwhelmingly zero, with near-zero variance)
* Dropping `nasogastric_reflux_ph`, `abdomo_protein`, and `abdomo_appearance` (containing more than 55% missing values, being too sparse for reliable imputing)
* Imputing remaining categorical features using the mode
* Imputing remaining numerical features using the median
* Encoding all categorical features using one-hot encoding
* Encoding the target labels: lived = 0, died = 1, euthanized = 2
* Applying StandardScaler to numerical features (fitting only on the training set)

#### Data Visualization

Including overlapping histograms for numerical features split by outcome class, and grouped count plots for categorical features. Observing the following key patterns:
* Showing clear class separation, `pulse` and `packed_cell_volume` reveal that higher values associate with `died` and `euthanized`
* Being highly informative, `pain` level shows that `extreme_pain` strongly associates with worse outcomes
* Indicating death or euthanasia strongly, `peristalsis = absent` and `abdominal_distention = severe` stand out
* Acting as a strong visual indicator, `mucous_membrane` color (pale or cyanotic vs. normal or pink) separates classes well
* Showing little class separation on its own, `rectal_temp` appears less useful

### Problem Formulation

* Input: A 59-dimensional feature vector after one-hot encoding (originating from 27 raw features)
* Output: One of three classes, namely lived (0), died (1), and euthanized (2)
* Models:
  * Choosing Random Forest Classifier for the following reasons: handling mixed data types well, being robust to outliers and missing patterns, providing feature importance for free, and performing well on small or moderately imbalanced datasets without much tuning
* Hyperparameters:
  * Setting n_estimators = 200
  * Setting max_depth = None (letting trees grow fully)
  * Using class_weight = 'balanced' (handling the moderate class imbalance)
  * Setting random_state = 42 (ensuring reproducibility)

### Training

* Training happens in a Jupyter Notebook on a personal laptop using scikit-learn
* Taking only a few seconds, training is negligible given the small dataset (179 training samples)
* Skipping iterative training and early stopping since Random Forest does not require them, meaning no training curves are being generated
* Encountering one main difficulty, namely handling the high rate of missing values across many features, which is being resolved through targeted dropping and imputing

### Performance Comparison

* Using overall accuracy and per-class precision, recall, and F1 as the key metrics
* Comparing results:

| Metric                          | Validation | Test  |
|---------------------------------|------------|-------|
| Overall Accuracy                | ~0.73      | ~0.70 |
| Lived (precision / recall)      | high / high | high / high |
| Died (precision / recall)       | medium / medium | medium / medium |
| Euthanized (precision / recall) | high / low | high / low |

* Including a confusion matrix on the validation set and a top-20 feature importance plot, the notebook shows that `pulse`, `packed_cell_volume`, `total_protein`, and `pain`-related dummies dominate the model's decisions.

### Conclusions

* Producing a non-trivial result well above baseline, Random Forest performs reasonably on this small imbalanced dataset.
* Handling the `lived` and `died` classes reasonably well, the model nevertheless struggles with `euthanized` (being the smallest class). This stays consistent with the limited number of training examples for that class.
* Acting as the strongest predictors of outcome, clinical signs of circulatory shock (high pulse, high packed cell volume, abnormal mucous membrane color) and pain level emerge from the feature importance.

### Future Work

* Trying gradient boosting models (XGBoost, LightGBM) for potential accuracy gains
* Applying SMOTE or other oversampling techniques for better balancing of the classes, especially `euthanized`
* Using more sophisticated imputing (KNN imputer or iterative imputer) instead of simple median or mode
* Including `nasogastric_reflux_ph` and `abdomo_protein` by adding a "missing-as-feature" indicator instead of dropping them
* Tuning hyperparameters using cross-validation

## How to reproduce results

1. Cloning this repository
2. Downloading `horse.csv` from the Kaggle dataset link in the Overview section
3. Placing `horse.csv` in the same folder as the notebook
4. Opening `Kaggle_Horse_Colic_Classification.ipynb` in Jupyter
5. Running all cells from top to bottom

### Overview of files in repository

* `Kaggle_Horse_Colic_Classification.ipynb`: Holding the entire pipeline, including loading data, exploring, cleaning, visualizing, training the Random Forest, evaluating on validation and test sets, and generating the submission file.
* `horse.csv`: Containing the input dataset from Kaggle (299 rows, 28 columns).
* `horse_submission.csv`: Holding predictions on the test set, being generated by the final cell of the notebook.
* `README.md`: This file.

### Software Setup

Required packages:
* Python 3.8 or higher
* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn

Installing with: pip install pandas numpy matplotlib seaborn scikit-learn

### Data

Downloading the dataset from Kaggle: https://www.kaggle.com/datasets/yasserh/horse-survival-dataset

After downloading, unzipping the archive and placing `horse.csv` in the same folder as the notebook.

### Training

Opening `Kaggle_Horse_Colic_Classification.ipynb` and running all cells. Being fully contained within the notebook, training finishes in a few seconds on a typical laptop.

#### Performance Evaluation

Evaluating performance on both the validation and test sets happens automatically after training. The evaluation cells print accuracy, a per-class classification report, and display a confusion matrix and a feature importance plot.

## Citations

* Yasser H., Horse Survival Dataset, Kaggle, https://www.kaggle.com/datasets/yasserh/horse-survival-dataset
* Original UCI source: https://archive.ics.uci.edu/dataset/47/horse+colic
