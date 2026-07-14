# DECISION-TREE-IMPLEMENTATION

*COMPANY*: CODTECH IT SOLUTIONS

*NAME*: VAIBHAV SINGH

*INTERN ID*: CT06DK432

*DOMAIN*: MACHINE LEARNING

*DURATION*: 6 WEEKS

*MENTOR*: NEELA SANTOSH

## Description

This project implements a **Decision Tree classification model** using **scikit-learn** that learns to classify samples into categories and produces a fully **visualized, interpretable tree**. The deliverable is a Jupyter Notebook that loads a dataset, trains and tunes the model, evaluates it, and visualizes exactly how it makes decisions.

The notebook uses the classic **Iris** dataset (built into scikit-learn)—150 flower samples described by four measurements (sepal/petal length and width) across three species. A Decision Tree is trained, its hyper-parameters are tuned with cross-validation, and the resulting tree is rendered as a diagram so every split rule is visible. The same workflow generalizes to any tabular classification dataset by swapping in your own features and target.

The tree is a "white-box" model: unlike many machine-learning methods, you can read off the exact rules it uses, which makes it ideal for a visualization-and-analysis task.

## Features

* **Data Exploration**: pairplots, class balance, and summary statistics
* **Cross-Validated Tuning**: `GridSearchCV` over `criterion`, `max_depth`, and `min_samples_leaf`
* **Full Tree Visualization**: graphical `plot_tree` diagram plus a text export of the rules
* **Model Evaluation**: accuracy, classification report, and confusion matrix
* **Feature Importance & Decision Boundaries**: identify the most informative features and see how the feature space is partitioned

## Requirements

* Python 3.7+
* scikit-learn, pandas, NumPy, Matplotlib, Seaborn
* Jupyter Notebook — or run it directly in **Google Colab** with no local setup

## Setup & Run Instructions

Clone this repository:

```bash
git clone https://github.com/Student-of-coding/decision-tree-implementation.git
cd decision-tree-implementation
```

Install the dependencies and launch the notebook:

```bash
pip install -r requirements.txt
jupyter notebook decision_tree_classification.ipynb
```

Or open `decision_tree_classification.ipynb` in **Google Colab** and choose *Runtime → Run all*. The dataset is built in, so nothing needs to be downloaded.

## Usage

1. Open `decision_tree_classification.ipynb`.
2. Run all cells from top to bottom.
3. Inspect the rendered decision tree, feature-importance chart, and decision-boundary plot.
4. Read the final analysis cell for the interpretation of results.

## Code Overview

* **Data Loading & Exploration** — loads Iris into a DataFrame and visualizes feature separation with a pairplot.
* **Train/Test Split** — holds out 25% of the data (stratified) for unbiased evaluation.
* **Baseline Model** — trains a default `DecisionTreeClassifier` as a reference.
* **Hyper-parameter Tuning** — `GridSearchCV` (5-fold CV) searches `criterion` / `max_depth` / `min_samples_leaf` and selects the best tree.
* **Evaluation** — reports accuracy, a full `classification_report`, and a confusion-matrix heatmap.
* **Tree Visualization** — `plot_tree()` draws the tree and `export_text()` prints the equivalent rule set.
* **Feature Importance & Decision Boundary** — bar chart of Gini importances and a shaded 2-D region plot on the two most important features.

## Limitations & Future Work

* A single deep tree can overfit; ensembles such as **Random Forest** or **Gradient Boosting** usually generalize better.
* Decision Trees produce only axis-aligned (staircase-shaped) boundaries.
* Demonstrated on Iris—extend it to larger, real-world datasets and add k-fold validation curves.

## OUTPUT

![Feature pairplot](output/01_feature_pairplot.png)

Exploratory pairplot showing how the three species separate across the four features—petal measurements clearly divide the classes.

![Decision tree](output/03_decision_tree.png)

The trained Decision Tree rendered with `plot_tree`, showing each split rule, impurity, sample counts, and the majority class per node.

![Feature importance](output/04_feature_importance.png)

Feature-importance chart confirming that petal length and petal width drive almost all of the decisions.

![Decision boundary](output/05_decision_boundary.png)

The tree's class regions plotted over the two petal features, illustrating the axis-aligned decision boundaries.

![Confusion matrix](output/02_confusion_matrix.png)

Confusion matrix on the held-out test set, showing strong per-class accuracy.

---

📌 **Decision Tree Implementation** demonstrates the full workflow of training, tuning, evaluating, and—most importantly—**visualizing** an interpretable classification model with scikit-learn. Extend it with ensemble methods or your own dataset!
