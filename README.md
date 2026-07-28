# PyTorch Neural Network - Breast Cancer Classification

First neural network built from scratch in PyTorch. Full workflow: data prep, architecture design, training, hyperparameter tuning, and evaluation.

## Dataset
- sklearn's built-in Breast Cancer dataset
- 569 samples, 30 features, binary target (malignant/benign)
- No missing values, ~63/37 class balance

## Approach
- **Split:** 70% train / 15% validation / 15% test (stratified, `random_state=42`)
- **Preprocessing:** StandardScaler, fit on train only (avoids data leakage)
- **Architecture:** Fully connected network, ReLU activations, Sigmoid output for binary classification
- **Loss/Optimizer:** BCELoss, Adam

## Hyperparameter Tuning

Changed one variable at a time and tracked results:

| Experiment | Train Loss | Val Loss | Note |
|---|---|---|---|
| baseline (lr=0.001, 100 epochs) | 0.229 | 0.243 | Underfitting |
| lr=0.01 | 0.016 | 0.105 | Overfitting - large train/val gap |
| lr=0.0001 | 0.660 | 0.656 | Too slow, barely learns |
| epochs=300 | 0.056 | 0.064 | Good balance |
| lr=0.01 + dropout=0.3 | 0.057 | 0.097 | Dropout reduced gap, val loss still high |
| epochs=300 + dropout=0.2 | 0.095 | 0.062 | Good balance |
| epochs=300 + dropout=0.2 + batch=32 | 0.013 | 0.178 | Worst val loss - mini-batch hurt on this small dataset |
| epochs=300 + dropout=0.2 + smaller net (8,4) | 0.156 | 0.105 | Underfits - too little capacity |
| **epochs=300 + dropout=0.2 + larger net (32,16)** | 0.041 | **0.046** | **Best config** |

**Final config:** `lr=0.001, epochs=300, dropout=0.2, hidden layers=(32,16), full-batch`

### Key learnings
- Full-batch training was more stable than mini-batches (batch=32) on this small dataset (398 training samples)
- A larger network (32,16 neurons) significantly outperformed a smaller one (8,4) - this dataset needed more capacity than expected
- Dropout alone wasn't enough to fix overfitting from a high learning rate - it needed to be combined with more epochs and the right architecture size

## Final Evaluation (test set, evaluated once)

| Model | Accuracy | False Negatives | False Positives |
|---|---|---|---|
| Neural Network | 96.51% | 2 | 1 |
| Logistic Regression (baseline) | **98.84%** | **0** | 1 |

**Logistic Regression outperformed the neural network.** Likely explanation: the dataset is small (398 training samples) and fairly linearly separable, so a simple linear model generalizes better than a network with extra capacity. In a medical diagnosis context, false negatives (missing a malignant case) are especially costly - the baseline had zero, the neural network had two.

## What I'd try next
- Cross-validation instead of a single train/val/test split, to get more reliable estimates on this small dataset
- Regularization tuning (weight decay) as an alternative to dropout
- Feature selection, since Logistic Regression's strong performance suggests many features may be redundant

## Project Structure
```
src/
  data_loading.py     # Load and explore dataset
  split_data.py       # Train/val/test split
  preprocess.py       # Scaling/normalization
  model.py             # Network architecture
  train.py             # Training loop (reusable function)
  run_experiments.py  # Hyperparameter tuning experiments
  evaluate.py          # Final evaluation + baseline comparison
results/
  loss_*.png           # Loss curves per experiment
  confusion_matrix.png # Final model confusion matrix
```