# Study Pathway Hybrid Pipeline Documentation

Source analyzed: `C:\Users\hanaf\Downloads\study_pathway_hybrid_pipeline (2).py`

## 1. What this file is

This file is a very large Google Colab notebook export saved as a `.py` file. It is not organized like a normal Python package or a single clean training script. Instead, it contains:

- notebook markdown converted into Python triple-quoted strings
- many repeated environment setup cells
- several repeated versions of the same classes and functions
- multiple experiment branches for tuning, evaluation, fairness, and cross-validation
- notebook-only commands and helper calls

The research goal of the file is to predict a student's academic pathway or academic program using a hybrid model that combines:

- static tabular features
- temporal features represented as a short causal sequence
- a deep neural network that fuses both sources of information

In short: this file is a research notebook export for experimenting with a hybrid causal deep learning pipeline, not a finalized production script.

## 2. Main objective of the pipeline

The pipeline tries to solve a multi-class classification problem where the target is the student's academic program.

The core design is:

1. Load a CSV dataset from Google Drive.
2. Automatically detect the target column and useful metadata columns.
3. Split features into:
   - static features
   - temporal paired features using suffixes like `_S11` and `_PRO`
4. Engineer extra temporal features such as change and ratio.
5. Build:
   - a static encoder for tabular features
   - a temporal encoder using causal convolution plus a recurrent layer
6. Fuse static and temporal representations.
7. Train and evaluate the model.
8. Compare it with an XGBoost baseline.
9. Add fairness and interpretability analysis.
10. Run multiple tuning and optimization experiments.

## 3. High-level structure of the file

The file is best understood as a notebook history with several phases, not as one linear script.

### Early notebook cells

The first part contains summary and plotting cells for already-computed tuning results. These cells assume variables such as `best_metric`, `best_params`, `model_final_training`, `gts_test_final`, and others already exist in memory.

This means the file begins with result-reporting logic before the full training pipeline is defined.

### First complete end-to-end pipeline

The first reasonably complete and understandable version of the pipeline appears in the section around these headings:

- `## 1) Load Data & Detect Schema`
- `## 2) Split Data (Group-aware)`
- `## 3) Feature Engineering - Static vs Temporal`
- `## 4) Temporal Tensor Builder`
- `## 5) Hybrid Model`
- `## 6) Train the Hybrid Model`
- `## 7) Evaluation on Test Set`
- `## 8) Baseline: XGBoost on Static Features + SHAP Interpretability`
- `## 9) Fairness Evaluation`

This is the best section to read if you want the main workflow.

### Optimization and experiment history

Later sections repeatedly redefine the same pipeline while adding more experiments:

- hyperparameter tuning
- architecture tuning
- temporal feature engineering
- regularization changes
- training strategy tuning
- cross-validation
- retraining on combined train and validation data
- alternate train/test ratios
- minority-class handling

## 4. Expected runtime environment

The file is written for Google Colab, not a local Python runtime.

### Key assumptions

- The dataset is stored at:
  - `/content/drive/My Drive/Colab Notebooks/data.csv`
- Google Drive is mounted with:
  - `from google.colab import drive`
  - `drive.mount('/content/drive')`
- GPU support is optional through PyTorch:
  - `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`

### Main dependencies

- `pandas`
- `numpy`
- `scikit-learn`
- `torch`
- `matplotlib`
- `seaborn`
- optional: `xgboost`
- optional: `shap`
- optional: `fairlearn`

## 5. Data assumptions and schema detection

The notebook tries to infer the schema instead of hard-coding it.

### 5.1 Target column detection

It searches for a column representing the academic program using case-insensitive variants such as:

- `academic_program`
- `academicprogramme`
- `academic_programme`
- `program_akademik`
- `program`

It also accepts columns whose names contain both "academic" and "program".

If none of these are found, the pipeline raises an error.

### 5.2 Group or student ID detection

It tries to find a grouping column from names containing terms like:

- `student`
- `stud_id`
- `stu_id`
- `id`
- `matric`
- `cod`

If found, this column is used for group-aware splitting.

### 5.3 Sensitive attribute detection

It scans for fairness-related columns such as:

- `gender`
- `sex`
- `race`
- `ethnicity`
- `stratum`
- `sisben`

Later fairness analysis usually uses the first detected sensitive column.

### 5.4 Temporal feature detection

Temporal features are inferred by pairing columns that share the same base name but end with:

- `_S11`
- `_PRO`

For example, if the dataset contains:

- `score_math_S11`
- `score_math_PRO`

then the temporal base is `score_math`, and the model treats this as a two-step temporal sequence.

## 6. Data preparation workflow

### 6.1 Load and clean

The CSV is read into a DataFrame and unnamed columns are removed.

The target column is cleaned by:

- dropping rows with missing target values
- converting the target to string
- trimming whitespace

### 6.2 Minority class handling

In later reruns, the notebook adds a safety step to remove classes with fewer than 2 samples. This is done to avoid failures during stratified splitting and unstable training.

This is an important practical addition because multi-class stratified splits can fail when a class is too small.

### 6.3 Group-aware or standard splitting

The file supports two splitting strategies:

- `GroupKFold` when a group identifier exists
- `train_test_split(..., stratify=...)` when grouping is unavailable

The general idea is:

- preserve grouping when possible
- preserve class balance through stratification when not using groups

Later sections also add configurable train/validation/test ratios such as:

- `TRAIN_VAL_RATIO = 0.8`
- `TRAIN_VAL_RATIO = 0.7`

This shows the author was experimenting with different evaluation setups.

## 7. Feature engineering

The file separates features into static and temporal branches.

### 7.1 Static features

Static features are all non-target, non-ID columns that are not part of the original temporal suffix pairs and are not engineered temporal features.

These are preprocessed using a `ColumnTransformer`:

- numeric columns:
  - median imputation
  - standard scaling
- categorical columns:
  - most-frequent imputation
  - one-hot encoding with unknown values ignored

### 7.2 Engineered temporal features

For each temporal pair `(S11, PRO)`, the notebook creates:

- `base_change = PRO - S11`
- `base_ratio = PRO / (S11 + epsilon)`

This tries to capture both absolute progression and relative progression between the two time points.

### 7.3 Label encoding

The target labels are encoded using `LabelEncoder`.

The encoder is fit on the concatenation of train, validation, and test target values so that all known classes are present in the encoder mapping.

## 8. Temporal tensor construction

The function `build_temporal_tensor_with_engineered(frame)` is one of the core pieces of the notebook.

### What it does

It builds a tensor shaped like:

- `[N, T=2, F]`

where:

- `N` is number of samples
- `T=2` corresponds to the two temporal points `_S11` and `_PRO`
- `F` is the number of temporal features after combining original and engineered features

### Steps inside the function

1. Collect original `_S11` columns.
2. Collect original `_PRO` columns.
3. Convert them to numeric.
4. Impute missing values using medians.
5. Stack them into a 2-step sequence.
6. Collect engineered temporal columns.
7. Convert and impute engineered columns.
8. Repeat engineered columns across both time steps so they can be appended to the temporal tensor.
9. Concatenate original and engineered temporal features.
10. Standardize temporal features using mean and standard deviation computed on the training set only.

### Why this matters

This is the point where the raw tabular dataset becomes suitable for the temporal neural network branch.

## 9. Dataset and DataLoader layer

The class `SeqStaticDataset` stores:

- static input tensor
- optional temporal sequence tensor
- integer class labels

The custom `collate_fn` allows batches to be created even when temporal data is absent.

This makes the model flexible:

- if temporal data exists, the hybrid model uses both branches
- if temporal data is missing, the model falls back to the static branch only

## 10. Model architecture

The model design is the most important technical part of the notebook.

### 10.1 `CausalConv1d`

This is a custom 1D convolution layer that enforces causality.

It adds left-padding based on kernel size and dilation, then trims the future-looking part of the output so that the convolution does not leak future time information backward.

This is appropriate for temporal modeling where later time steps should not influence earlier ones.

### 10.2 `TCNBlock`

This block contains:

- causal convolution
- optional batch normalization
- ReLU activation
- dropout
- a second causal convolution
- optional residual projection
- residual addition followed by ReLU

This is a standard temporal convolutional block with residual behavior.

### 10.3 `TemporalEncoder`

This encoder processes the temporal sequence.

The structure is:

1. a stack of TCN blocks with increasing dilation
2. transpose back into sequence format
3. optional `LayerNorm`
4. a recurrent layer:
   - `LSTM` or
   - `GRU`
5. use the final hidden state as the temporal representation

Conceptually:

- TCN filters local and multi-scale temporal patterns
- LSTM/GRU accumulates information forward through time

This matches the notebook's stated research intention of combining temporal filtering with forward accumulation.

### 10.4 `StaticEncoder`

This is a feed-forward MLP for the static tabular branch.

It supports:

- configurable hidden size
- configurable output size
- configurable number of layers
- dropout
- optional batch normalization

### 10.5 `HybridModel`

This class combines the two branches.

Flow:

1. Encode static features with `StaticEncoder`.
2. If temporal data exists, encode sequence features with `TemporalEncoder`.
3. Concatenate static and temporal embeddings.
4. Pass the fused embedding through a classifier head.

The classifier head is itself configurable in width, depth, and optional batch normalization.

### Architectural intent

The model is trying to capture:

- stable student attributes and non-temporal signals through the static branch
- temporal change over two stages through the causal temporal branch
- joint decision-making through late fusion

## 11. Training logic

The notebook defines several training helpers, but the most common one is `train_and_evaluate_refined(...)`.

### Shared training pattern

Across the repeated training functions, the pattern is broadly:

1. Instantiate `HybridModel` from a parameter dictionary.
2. Choose an optimizer.
3. Use `CrossEntropyLoss`.
4. Train epoch by epoch.
5. Apply gradient clipping.
6. Evaluate on validation data after each epoch.
7. Track the best validation metric.
8. Optionally use early stopping and learning-rate scheduling.

### Supported optimizer options

- `Adam`
- `AdamW`
- `SGD`
- `RMSprop`

### Supported scheduler options

- `ReduceLROnPlateau`
- `CosineAnnealingLR`
- no scheduler

### Main metric being optimized

The primary tuning objective in most sections is validation accuracy. Macro-F1 is often reported during evaluation, but accuracy is the main search target.

## 12. Major experiment sections

This file is not only one model training run. It contains a sequence of research experiments.

### 12.1 Base hybrid model training

The first clean training section:

- builds the hybrid model
- trains for a small number of epochs
- saves the best model by validation accuracy
- evaluates on the test set
- prints classification report and confusion matrix

### 12.2 Hybrid-model interpretability attempt

The notebook attempts SHAP for the deep model using `shap.GradientExplainer`.

This is computationally heavier and more fragile than the tree-based SHAP baseline. The notebook itself notes that SHAP visualizations may fail or require approximations for feature naming.

### 12.3 XGBoost baseline

There is an explicit baseline section using XGBoost on the static features only.

This section:

- creates `DMatrix` objects
- trains a multi-class XGBoost model
- evaluates accuracy and macro-F1
- tries tree-based SHAP through `TreeExplainer`

This gives the notebook a classical machine learning baseline against the hybrid deep model.

### 12.4 Fairness evaluation

If `fairlearn` is available and a sensitive column is detected, the notebook computes:

- groupwise accuracy
- groupwise selection rate
- demographic parity difference
- equalized odds difference in a one-vs-rest style for each class

It also visualizes confusion matrices by sensitive subgroup.

### 12.5 Hyperparameter tuning

Several random search sections explore parameters such as:

- learning rate
- batch size
- hidden dimensions
- dropout rates
- number of TCN blocks
- kernel size
- recurrent type (`LSTM` or `GRU`)
- classifier head size
- optimizer choice
- scheduler choice
- early stopping patience

The searches are built with `ParameterSampler`.

### 12.6 Architecture exploration

Later cells expand the search space to include larger hidden layers, deeper static encoders, more TCN blocks, additional normalization options, and deeper classifier heads.

### 12.7 Temporal feature engineering

Some repeated sections focus on whether adding engineered change and ratio features improves the temporal representation.

### 12.8 Regularization experiments

There is a dedicated section for stronger regularization:

- higher dropout ranges
- batch normalization in static, temporal, and classifier branches
- layer normalization before the recurrent layer
- weight decay through `AdamW`

### 12.9 Training strategy tuning

Another tuning phase explores training-process choices rather than only architecture:

- optimizer family
- scheduler type
- scheduler parameters
- more epochs
- early stopping

### 12.10 Cross-validation

The notebook later adds a cross-validation section using:

- `GroupKFold` when grouping is available
- otherwise `KFold`

This is meant to reduce overconfidence caused by a single lucky train/validation/test split.

### 12.11 Retraining the final model

After choosing the best architectural parameters, the notebook combines training and validation data, retrains a final model, and evaluates it on the test set while also plotting:

- training loss
- training accuracy
- test accuracy
- test macro-F1
- confusion matrix

## 13. Important implementation details

### 13.1 Global-state dependence

Many sections assume variables from previous cells already exist. Examples include:

- `best_params_training`
- `train_ds`
- `val_ds`
- `test_ds`
- `temporal_mu`
- `temporal_sd`
- `le`
- `gts`
- `preds`

That means the file cannot be treated as a clean top-to-bottom script without carefully fixing execution order.

### 13.2 Many duplicated definitions

The same objects are redefined many times. Representative counts from this file:

- `HybridModel`: 15 definitions
- `TemporalEncoder`: 17 definitions
- `SeqStaticDataset`: 16 definitions
- `build_temporal_tensor_with_engineered`: 15 definitions
- `train_and_evaluate_refined`: 15 definitions

This is normal for notebook experimentation, but it makes the exported file hard to maintain.

### 13.3 Data leakage risks

There are places where evaluation logic is weaker than ideal:

- some later sections step schedulers using test accuracy
- some early stopping decisions are based on test performance
- cross-validation still evaluates on a separate fixed test set per fold

These choices can make the reported final performance look better than a strict evaluation protocol would allow.

### 13.4 Fairness scope is limited

The fairness evaluation usually picks only the first detected sensitive attribute. If multiple sensitive dimensions exist, the notebook does not systematically analyze all of them.

### 13.5 Interpretability is partial

Interpretability is stronger for the XGBoost baseline than for the hybrid neural model:

- tree SHAP is relatively standard
- neural SHAP here is exploratory and fragile

## 14. Why the exported file is not valid plain Python

Although the file has a `.py` extension, it is still notebook-shaped and does not compile cleanly as a normal Python script.

### Practical blockers found during analysis

- stray markdown fence content appears in code around line `11852`
- notebook shell command at line `15034`:
  - `!ls "/content/drive/My Drive/Colab Notebooks/"`
- repeated Colab-only calls such as:
  - `from google.colab import drive`
  - `drive.mount('/content/drive')`
- multiple `get_ipython().run_cell(...)` calls

Because of these notebook artifacts, the file should be treated as a Colab session export rather than a ready-to-run script.

## 15. Strengths of the notebook

- Good research intent: the modeling idea is coherent.
- Useful automatic schema detection.
- Clear separation of static and temporal branches.
- Sensible temporal feature engineering with change and ratio features.
- Multiple evaluation angles: accuracy, macro-F1, confusion matrix, fairness, SHAP, baseline comparison.
- Serious attempt at optimization through random search, regularization, and cross-validation.

## 16. Weaknesses and maintainability problems

- Extremely repetitive due to notebook reruns.
- Heavy dependence on execution order and global variables.
- Not runnable as plain Python without cleanup.
- Evaluation protocol is inconsistent in some later cells.
- The same concepts are implemented multiple times with slightly different behavior.
- Documentation inside the file is mixed with generated reasoning text and markdown artifacts.

## 17. Recommended cleanup plan

If this notebook needs to become a maintainable project, the best next step is to split it into modules.

Suggested structure:

1. `config.py`
   - paths
   - hyperparameters
   - split ratios

2. `data.py`
   - schema detection
   - target detection
   - group and sensitive column detection
   - splitting
   - preprocessing

3. `features.py`
   - temporal pairing
   - engineered feature creation
   - temporal tensor builder

4. `model.py`
   - `CausalConv1d`
   - `TCNBlock`
   - `TemporalEncoder`
   - `StaticEncoder`
   - `HybridModel`

5. `train.py`
   - train loop
   - validation loop
   - early stopping
   - scheduler setup

6. `evaluate.py`
   - metrics
   - confusion matrix
   - fairness
   - SHAP

7. `tune.py`
   - random search logic
   - parameter spaces

8. `main.ipynb` or `main.py`
   - a clean entry point

## 18. Concise explanation of the pipeline in plain language

If we explain the file in the simplest possible way:

- The dataset contains student information.
- Some columns describe one point in time, and some come in before/after pairs like `_S11` and `_PRO`.
- The notebook turns the paired columns into a 2-step sequence.
- It also calculates how much each paired variable changed.
- Static features go through an MLP.
- Temporal features go through a causal TCN followed by an LSTM or GRU.
- Both representations are fused together for final program prediction.
- The notebook then compares this model against XGBoost and tries to analyze fairness and interpretability.
- After that, it repeatedly reruns the whole pipeline with new tuning strategies to push performance higher.

## 19. Bottom line

This file contains a strong research prototype for academic program prediction using a hybrid static-plus-temporal model. The modeling idea is meaningful and the experimentation is extensive. However, the exported file itself is messy because it is a full Colab work history, not a clean software artifact.

The best way to use it is:

- read it as a research notebook
- rely on the first complete pipeline to understand the core method
- treat later sections as optimization experiments
- refactor it before trying to reuse it as a normal script

If you want, the next useful step would be to convert this notebook export into a clean, runnable Python project or a cleaner notebook with duplicated cells removed.
