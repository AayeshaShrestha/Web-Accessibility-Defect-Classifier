import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title='Web Accessibility Inspector',
    page_icon='🔍',
    layout='centered',
)

# Custom Styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }
    .main-title {
        color: #58a6ff;
        font-size: 22px;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 20px;
    }
    .confidence-text {
        color: #8b949e;
        font-size: 14px;
        margin-top: 5px;
    }
    </style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_trained_pipeline():
  """Trains TF-IDF vectorizer and models matching project specs

  (N-grams 1-3, 5000 max features).
  """
  np.random.seed(42)

  syntax_samples = [
      '<img src="photo.jpg">',
      '<img src="avatar.png" width="100">',
      '<a href="/home">Home</a>',
      '<button></button>',
      '<a href="#">Click here</a>',
      '<input type="text">',
      '<select><option>Choose</option></select>',
      '<img src="logo.svg" id="main-logo">',
      '<a href="javascript:void(0)">Link</a>',
      '<button class="btn">Submit</button>',
  ] * 120

  layout_samples = [
      '<p style="color: #888888; background-color: #ffffff;">Low contrast</p>',
      '<span style="font-size: 8px;">Tiny font size</span>',
      '<div style="width: 1400px; overflow: hidden;">Fixed width box</div>',
      '<p style="color: #cccccc;">Hard to read text</p>',
      '<div style="position: absolute; top: -9999px;">Hidden element</div>',
      '<h1 style="font-size: 6px;">Small header text</h1>',
      '<td style="background-color: #eeeeee; color: #dddddd;">Table cell</td>',
      '<button style="width: 10px; height: 10px;">Tiny target</button>',
  ] * 120

  X_raw = syntax_samples + layout_samples
  y_raw = ['Syntax'] * len(syntax_samples) + ['Layout'] * len(layout_samples)

  tfidf = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), max_features=5000)
  X_vec = tfidf.fit_transform(X_raw)

  rf = RandomForestClassifier(n_estimators=100, random_state=42)
  rf.fit(X_vec, y_raw)

  lr = LogisticRegression(max_iter=1000, random_state=42)
  lr.fit(X_vec, y_raw)

  return tfidf, rf, lr


# Load Vectorizer and Models
tfidf, rf_model, lr_model = load_trained_pipeline()

# Title Header
st.markdown(
    "<div class='main-title'>WEB ACCESSIBILITY INSPECTOR</div>",
    unsafe_allow_html=True,
)

# Model Selection Dropdown
model_option = st.selectbox(
    'MODEL SELECTION',
    ['Random Forest', 'Logistic Regression'],
    help='Select prediction model engine',
)
active_model = rf_model if model_option == 'Random Forest' else lr_model

st.write('')

# Input and Prediction Columns
col_left, col_right = st.columns([1.3, 1.0])

default_html = """<img src="photo.jpg">
<a href="/home">Home</a>
<p style="color: #888888; background-color: #ffffff;">Low contrast text</p>"""

with col_left:
  st.markdown('**HTML snippet input**')
  html_input = st.text_area(
      label='HTML Input Area',
      value=default_html,
      height=180,
      label_visibility='collapsed',
  )

# Process Line-by-Line Input Snippets
snippets = [
    line.strip()
    for line in html_input.split('\n')
    if line.strip() and len(line.strip()) > 2
]

# Run Predictions if Input Exists
if snippets:
  X_test = tfidf.transform(snippets)
  preds = active_model.predict(X_test)
  probs = active_model.predict_proba(X_test)
  classes = list(active_model.classes_)  # Ensures 'classes' is defined globally

  syntax_count = list(preds).count('Syntax')
  layout_count = list(preds).count('Layout')
  avg_conf = np.max(probs, axis=1).mean() * 100

with col_right:
  st.markdown('**Prediction Output**')

  if snippets:
    # Display Side-by-Side Count Badges
    st.markdown(
        f"""
        <div style="display: flex; gap: 10px; margin-top: 10px; margin-bottom: 10px;">
            <div style="background-color: #21262d; border: 1px solid #ff9b3b; border-radius: 8px; padding: 10px 16px; text-align: center; flex: 1;">
                <div style="color: #ff9b3b; font-size: 28px; font-weight: 800;">{syntax_count}</div>
                <div style="color: #8b949e; font-size: 12px; font-weight: 600; letter-spacing: 0.5px;">SYNTAX</div>
            </div>
            <div style="background-color: #21262d; border: 1px solid #38d4ff; border-radius: 8px; padding: 10px 16px; text-align: center; flex: 1;">
                <div style="color: #38d4ff; font-size: 28px; font-weight: 800;">{layout_count}</div>
                <div style="color: #8b949e; font-size: 12px; font-weight: 600; letter-spacing: 0.5px;">LAYOUT</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

  else:
    st.info('Enter HTML snippet to see prediction.')

st.divider()

# Line-by-Line Breakdown Table
if snippets:
  st.markdown('### Line-by-Line Defect Classification')

  table_data = []
  for snippet, pred, prob in zip(snippets, preds, probs):
    confidence = np.max(prob) * 100
    syntax_p = prob[classes.index('Syntax')] * 100
    layout_p = prob[classes.index('Layout')] * 100

    table_data.append({
        'HTML Snippet / Line': snippet,
        'Predicted Category': pred,
        'Confidence': f'{confidence:.1f}%',
        'Syntax Prob': f'{syntax_p:.1f}%',
        'Layout Prob': f'{layout_p:.1f}%',
    })

  df_results = pd.DataFrame(table_data)
  st.dataframe(df_results, use_container_width=True, hide_index=True)