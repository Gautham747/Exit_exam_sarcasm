import joblib
import numpy as np
import streamlit as st
from preprocess import preprocess_text

st.set_page_config(
    page_title="Headline Sarcasm Detector",
    page_icon="📰"
)

# Load the optimized model and vectorizer
artifacts = joblib.load("/content/sarcasm_model.joblib")
model = artifacts["model"]
vectorizer = artifacts["vectorizer"]

labels = {0: "Not sarcastic", 1: "Sarcastic"}
page = st.sidebar.radio("Navigation", ["Home", "Predict", "Explain", "About"])

st.title("Headline Sarcasm Detector")
st.header(page)

if page == "Home":
    st.write(
        "Enter a news headline to see whether the model classifies it as "
        "sarcastic or not sarcastic."
    )

elif page == "Predict":
    headline = st.text_input("Enter a headline")

    if st.button("Classify"):
        if not headline.strip():
            st.warning("Please enter a headline.")
        else:
            cleaned = preprocess_text(headline)
            features = vectorizer.transform([cleaned])
            prediction = int(model.predict(features)[0])
            probabilities = model.predict_proba(features)[0]
            probability_by_class = {
                int(class_label): probability
                for class_label, probability in zip(model.classes_, probabilities)
            }

            st.session_state["features"] = features
            st.session_state["prediction"] = prediction

            st.subheader(f"Prediction: {labels[prediction]}")
            st.metric("Model confidence", f"{probability_by_class[prediction]:.1%}")
            st.write(f"Not sarcastic probability: **{probability_by_class[0]:.1%}**")
            st.write(f"Sarcastic probability: **{probability_by_class[1]:.1%}**")

elif page == "Explain":
    features = st.session_state.get("features")
    prediction = st.session_state.get("prediction")

    if features is None:
        st.info("Go to Predict and classify a headline first to view feature importances.")
    else:
        coef_for_sarcasm = model.coef_[0]
        if int(model.classes_[1]) != 1:
            coef_for_sarcasm = -coef_for_sarcasm

        contributions = np.asarray(
            features.multiply(coef_for_sarcasm).toarray()
        ).ravel()

        if prediction == 0:
            contributions = -contributions

        feature_names = vectorizer.get_feature_names_out()
        active_indices = features.indices

        ranked_indices = sorted(
            active_indices,
            key=lambda index: contributions[index],
            reverse=True,
        )[:10]

        st.write(f"Words or phrases supporting **{labels[prediction]}**:")
        if ranked_indices:
            st.dataframe(
                [
                    {
                        "Word or phrase": feature_names[index],
                        "Contribution": round(float(contributions[index]), 4),
                    }
                    for index in ranked_indices
                ],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.write("No words in this headline matched the model vocabulary.")

        st.caption(
            "These are model feature contributions, not proof of why a "
            "headline is sarcastic."
        )

elif page == "About":
    st.write("### Dataset Statistics")
    st.write("- **Total Headlines:** 26,709")
    st.write("- **Not Sarcastic (Class 0):** 14,985 (56.10%)")
    st.write("- **Sarcastic (Class 1):** 11,724 (43.90%)")
    st.write("### Optimized Model Information")
    st.write("- **Classifier:** Logistic Regression (C=5.0, class_weight='balanced')")
    st.write("- **Feature Extractor:** TF-IDF with Word Unigrams + Bigrams")
    st.write("### Performance Results")
    st.write("- **Test Accuracy:** 79.80%")
    st.write("- **Macro F1-Score:** 79.52%")
    st.write("- **ROC-AUC Score:** 88.10%")
