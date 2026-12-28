# Math for ML Assignments

Jupyter notebooks implementing statistical learning, dimensionality reduction, clustering, and regularized linear models from scratch with NumPy/SciPy.

## Repository Contents

- [`MATH_ML_HW.ipynb`](MATH_ML_HW.ipynb) — Text classification, PCA, and GMM clustering on the 20 Newsgroups dataset.
- [`ridge_lin_reg.ipynb`](ridge_lin_reg.ipynb) — Ridge regression and ridge-based binary classification on UCI ML datasets.
- [`20news-bydate/matlab/`](20news-bydate/matlab/) — Local 20 Newsgroups sparse term-document data (`train.data`, `train.label`, `train.map`, `test.data`, `test.label`, `test.map`).

---

## Notebook Summaries

### 1. [`MATH_ML_HW.ipynb`](MATH_ML_HW.ipynb)

Works with the 20-class **20 Newsgroups** dataset (`11,269` training documents, `7,505` test documents).

1. **Preprocessing**
   - Loads sparse COO word-count matrices (`train.data`, `test.data`) and 0-indexed labels (`train.label`, `test.label`).
   - Filters the vocabulary (`53,975` training terms) to words with total training count `> 1000`, keeping `292` features (`(292, 11269)` train, `(292, 7505)` test).
2. **Multinomial Naive Bayes** (`classifier_output`)
   - Estimates log class priors and smoothed word probabilities (`alpha = 0.2`).
   - **Test Accuracy:** `0.39254` (`39.25%`).
3. **TF-IDF + Linear Discriminant Analysis** (`idf_tf`, `train_lda`)
   - Transforms pruned word counts into TF-IDF features.
   - Fits per-class means and a pooled, regularized covariance matrix (`sigma + 1e-5 * I`).
   - **Test Accuracy:** `0.39773` (`39.77%`).
4. **Principal Component Analysis** (`pca`)
   - Centers TF-IDF features and computes SVD projections:
     - **2D PCA** (`(2, 11269)`) plotted across all 20 classes.
     - **100D PCA** used as input for GMM clustering.
5. **Gaussian Mixture Model via EM** (`GMM`)
   - Fits a 20-component full-covariance GMM on the 100D PCA features (`epsilon = 1e-4`), projects centered cluster means back to word space, fetches the 20 Newsgroups `vocabulary.txt`, and prints the top 10 words per cluster.

---

### 2. [`ridge_lin_reg.ipynb`](ridge_lin_reg.ipynb)

Solves L2-regularized least squares (`np.linalg.lstsq`) by augmenting the design matrix with `sqrt(lambda) * I` (leaving the bias column unregularized) across `lambda in [0, 0.0001, 0.01, 0.1]`.

1. **Regression — Wine Quality (`ucimlrepo` ID `186`)**
   - Split: first `1,400` rows for training, last `199` rows for testing.
   - **Test MSE:**
     | `lambda` | MSE |
     | --- | --- |
     | `0` | `0.493214` |
     | `0.0001` | `0.494333` |
     | `0.01` | `0.503055` |
     | `0.1` | `0.504445` |

2. **Binary Classification — Ionosphere (`ucimlrepo` ID `52`)**
   - Split: first `300` rows for training, last `51` rows for testing (labels mapped `"g" -> +1`, `"b" -> -1`; predictions via `np.sign`).
   - **Test Accuracy:** `1.0` (`100%`) for all tested `lambda` values (note: the last 51 test rows all belong to class `"g"`).

---

## Requirements

- Python 3
- `numpy`, `scipy`, `matplotlib`, `scikit-learn`, `ucimlrepo`
- Network access when running [`ridge_lin_reg.ipynb`](ridge_lin_reg.ipynb) (to fetch UCI datasets) and the vocabulary lookup cell in [`MATH_ML_HW.ipynb`](MATH_ML_HW.ipynb) (fetches `vocabulary.txt` from `qwone.com`).
