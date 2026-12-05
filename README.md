# Exoplanet Detection from Kepler Light Curves

Can a classical ML pipeline spot stars that host exoplanets from their brightness over time? This notebook takes NASA Kepler light curves (3,197 flux readings per star), cleans and reduces them, corrects a 136:1 class imbalance, and trains an RBF-kernel SVM to flag exoplanet candidates.

**[View the notebook with all outputs (nbviewer)](https://nbviewer.org/github/malakh727/kepler-exoplanet-detection/blob/main/exoplanet_assignment.ipynb)**

Built for the Big Data Analytics course, Computer Engineering, Hashemite University.

![Light curve of an exoplanet star vs a non-exoplanet star](viz2_light_curves.png)

## The data

[Kepler Labelled Time Series Data](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data) on Kaggle:

- 5,087 training stars and 570 test stars, each with 3,197 flux readings
- Only 37 training stars (0.7%) and 5 test stars host a confirmed exoplanet

![Class imbalance](viz1_class_imbalance.png)

## Pipeline

| Step | What was done | Why |
|---|---|---|
| Cleaning | Missing-value and duplicate checks (none found), with median imputation in place | Median is robust to extreme values |
| Outliers | Winsorized at ±5σ, not removed | Transit dips are real signal |
| Scaling | `StandardScaler` | Stars differ hugely in brightness |
| Features | Statistical summaries (mean, std, min, max, skewness, kurtosis) and 10 FFT components | Planet transits repeat, so they show up in the frequency domain |
| Dimensionality | PCA to 30 components (95% of variance, 99.1% fewer features) | 3,197 raw features is too many for 37 positives |
| Imbalance | SMOTE inside each cross-validation fold, plus `class_weight='balanced'` | Corrects the imbalance without leaking test data into training |
| Model | SVM, RBF kernel | A maximum-margin boundary can isolate a small minority cluster |
| Threshold | 0.3 instead of 0.5 | Missing a real planet costs more than a false alarm |

![PCA explained variance](viz5_pca_variance.png)

## Results

| Metric | Value |
|---|---|
| Recall on the test set (threshold 0.3) | **1.00**, all 5 exoplanets found |
| Precision on the test set | 0.01 |
| Stratified 3-fold CV ROC-AUC | 0.62 ± 0.08 |

At a threshold of 0.5, recall drops to 0.60 (2 of 5 planets missed) and precision rises to 0.04.

![Confusion matrix](viz3_confusion_matrix.png)
![Predicted probability distribution](viz4_probability_dist.png)

### Reading the results honestly

The model finds every real exoplanet, but it gets there by flagging 526 of the 570 test stars. With only 37 positive examples to learn from, it barely separates the two classes: a CV ROC-AUC of 0.62, where 0.5 is random. So far it only rules out 44 of the 565 non-planet stars. The notebook's main value is the preprocessing and the imbalance handling. A better model would be the next step, for example features designed around transit shape and period, or a 1D CNN on the raw light curves.

## Run it yourself

```bash
pip install -r requirements.txt
```

1. Download `exoTrain.csv` and `exoTest.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data). They are not in this repo because of their size.
2. Put both files next to `exoplanet_assignment.ipynb`.
3. Run `jupyter notebook exoplanet_assignment.ipynb` and run all cells.

Written and run with Python 3.10.

## Files

- `exoplanet_assignment.ipynb`: the full analysis with outputs
- `viz1_…png` to `viz5_…png`: the charts the notebook saves
- `requirements.txt`: the Python packages it imports
