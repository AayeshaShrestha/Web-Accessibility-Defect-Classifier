# WCAG Accessibility Classifier

This project explores how machine learning can classify HTML snippets associated with Web Content Accessibility Guidelines (WCAG) findings. The Streamlit demo lets you compare Random Forest and Logistic Regression predictions. The Jupyter notebooks train and evaluate models on the included accessibility dataset.

**The demo always assigns a category.** It has no pass or fail result. Even accessible HTML receives a label, so use the predictions to explore how the models behave, not to establish WCAG conformance.

## Run the demo

From the repository root, use Python 3 with a virtual environment. These commands work in macOS and Linux shells.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scikit-learn streamlit
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Select **Random Forest** or **Logistic Regression** and paste one HTML snippet per line. Try the prefilled examples or paste these two lines.

```html
<img src="photo.jpg">
<p style="color: #888888; background-color: #ffffff;">Low contrast</p>
```

The image illustrates **Syntax**, which covers markup patterns such as missing attributes. The paragraph illustrates **Layout**, which covers styling patterns such as foreground and background colors.

The app counts predictions by category and shows both class probabilities for each line. **Confidence** is the higher of the two probabilities. The app skips lines with fewer than three characters after trimming whitespace. It processes each line independently, so keep each element on one line.

## How the demo works

On first use, [app.py](app.py) trains both models on 18 hand-written examples repeated 120 times each. Streamlit caches the models and their TF-IDF vectorizer, which represents HTML as sequences of one to three characters with up to 5,000 features.

The demo runs independently of the CSV files and notebooks. Repeating examples adds no variety, so high confidence on familiar snippets tells you little about performance on new pages. Notebook evaluation scores apply only to the models trained there.

## Run the notebook experiments

With the same environment active, install the additional tools and start JupyterLab from the repository root.

```sh
python -m pip install jupyterlab matplotlib seaborn
python -m jupyter lab
```

Open the notebooks in order and run each from top to bottom. Their relative paths assume the working directory is `notebooks/`.

1. [Inspect the raw data](notebooks/01_data_inspection_and_baseline.ipynb) and plot the distribution of domains and WCAG rules.
2. [Clean and split the data](notebooks/02_data_cleaning_and_splitting.ipynb). Remove rows missing `AffectedHTMLElement(s)` or `category`, use the HTML to predict the category, and compare the two classifiers.
3. [Tune and evaluate the models](notebooks/03_tuning_model.ipynb) using cross-validation and grid search. Review the classification reports and confusion matrices.

The raw input is `data/raw/Original_full_data.csv`. The repository includes the cleaned dataset at `data/processed/cleaned_accessguru.csv`, so you can run the tuning notebook directly. Rerunning the cleaning notebook replaces that CSV. The notebooks also write figures to [plots/](plots/), including the [side-by-side confusion matrices](plots/side_by_side_confusion_matrices.png).
