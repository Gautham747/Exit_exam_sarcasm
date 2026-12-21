# # Headline Sarcasm Detection

A text-classification project that predicts whether a headline is sarcastic or not sarcastic. It includes a Colab notebook for analysis and model training, plus a Streamlit app for trying predictions.

## Project files

- `Exit_exam.ipynb` — dataset exploration, text preprocessing, model training, evaluation, and analysis.
- `app.py` — Streamlit interface with Home, Predict, Explain, and About pages.
- `preprocess.py` — text-cleaning function used by the app.
- `sarcasm_model.joblib` — fitted Logistic Regression model and TF-IDF vectorizer used by the app.
- `sarcasm_gru.keras` — optional GRU model from the bonus task, if included.
- `gru_artifacts.joblib` — optional GRU preprocessing artifacts, if created.

## Dataset

The notebook uses a sarcasm-headlines dataset. The dataset itself is not included in this repository. Update the dataset path in the notebook to wherever you store the dataset in your Colab or Google Drive.

## Run the Streamlit app in Google Colab

The app expects `app.py`, `preprocess.py`, and `sarcasm_model.joblib` to be in `/content`.

1. Open the notebook in Colab.
2. Make sure those three files are available in `/content`.
3. Install Streamlit in a notebook cell:
Start the app:
   ```python
   !pip install streamlit
!streamlit run /content/app.py --server.port 8502 --server.address 0.0.0.0 --server.enableCORS false --server.enableXsrfProtection false > /content/streamlit.log 2>&1 &
Display it in the notebook:

Python
from google.colab import output
output.serve_kernel_port_as_iframe(8502, height=800)
