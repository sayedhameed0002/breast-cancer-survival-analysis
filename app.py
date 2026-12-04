
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load saved machine learning model and preprocessor

@st.cache_resource
def load_model():

    model_path = Path("models/logistic_regression_model.pkl")
    preprocessor_path = Path("models/preprocessor.pkl")

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    return model, preprocessor


try:
    model, preprocessor = load_model()
    model_loaded = True

except Exception as e:
    model_loaded = False
    st.error(f"Model loading error: {e}")

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="wide"
)

# Sidebar navigation
st.sidebar.title("🎗️ Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Home",
        "Patient Information",
        "Prediction",
        "Model Performance",
        "About Project"
    ]
)

# Home page
if page == "Home":

    st.title("Breast Cancer Survival Analysis")

    st.subheader("10-Year Mortality Prediction")

    st.write(
        "Welcome to our Breast Cancer Survival Analysis "
        "and Machine Learning Capstone Project."
    )

    st.info(
        "Educational and research demonstration only. "
        "This application is not clinically validated "
        "and must not be used for medical decisions."
    )

    st.markdown("---")

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset", "METABRIC")
    col2.metric("Prediction Period", "10 Years")
    col3.metric("Final Model", "Logistic Regression")

# Other pages
elif page == "Patient Information":

    st.title("Patient Information")
    st.write("Enter sample data for the educational model demonstration.")

    st.warning(
        "Use fictional or sample values only. "
        "This model is not clinically validated."
    )

    with st.form("patient_form"):

        st.subheader("Basic Information")

        age = st.number_input(
            "Age at Diagnosis", 21.93, 96.29, 60.0
        )

        cancer_type = st.selectbox(
            "Cancer Type",
            ["Breast Cancer", "Breast Sarcoma"]
        )

        cancer_detail = st.selectbox(
            "Cancer Type Detailed",
            [
                "Breast Invasive Ductal Carcinoma",
                "Breast Mixed Ductal and Lobular Carcinoma",
                "Breast Invasive Lobular Carcinoma",
                "Invasive Breast Carcinoma",
                "Breast Invasive Mixed Mucinous Carcinoma",
                "Breast Angiosarcoma",
                "Breast",
                "Metaplastic Breast Cancer"
            ]
        )

        cellularity = st.selectbox(
            "Cellularity", ["High", "Moderate", "Low"]
        )

        pam50 = st.selectbox(
            "Pam50 + Claudin-low subtype",
            ["claudin-low", "LumA", "LumB", "Normal",
             "Her2", "Basal", "NC"]
        )

        er_ihc = st.selectbox(
            "ER status measured by IHC",
            ["Positve", "Negative"]
        )

        er_status = st.selectbox(
            "ER Status", ["Positive", "Negative"]
        )

        grade = st.selectbox(
            "Neoplasm Histologic Grade", [1, 2, 3]
        )

        her2_snp = st.selectbox(
            "HER2 status measured by SNP6",
            ["Neutral", "Loss", "Gain", "Undef"]
        )

        her2_status = st.selectbox(
            "HER2 Status", ["Negative", "Positive"]
        )

        histology = st.selectbox(
            "Tumor Other Histologic Subtype",
            [
                "Ductal/NST", "Mixed", "Lobular",
                "Tubular/ cribriform", "Mucinous",
                "Medullary", "Other", "Metaplastic"
            ]
        )

        menopause = st.selectbox(
            "Inferred Menopausal State", ["Post", "Pre"]
        )

        cluster = st.selectbox(
            "Integrative Cluster",
            ["1", "2", "3", "4ER+", "4ER-", "5",
             "6", "7", "8", "9", "10"]
        )

        laterality = st.selectbox(
            "Primary Tumor Laterality", ["Right", "Left"]
        )

        lymph_nodes = st.number_input(
            "Lymph nodes examined positive", 0, 45, 0
        )

        mutation_count = st.number_input(
            "Mutation Count", 1, 80, 5
        )

        npi = st.number_input(
            "Nottingham prognostic index",
            1.0, 6.36, 4.042
        )

        pr_status = st.selectbox(
            "PR Status", ["Negative", "Positive"]
        )

        sex = st.selectbox("Sex", ["Female"])

        gene = st.selectbox(
            "3-Gene classifier subtype",
            [
                "ER-/HER2-",
                "ER+/HER2- High Prolif",
                "ER+/HER2- Low Prolif",
                "HER2+"
            ]
        )

        tumor_size = st.number_input(
            "Tumor Size (mm)", 1.0, 182.0, 23.0
        )

        tumor_stage = st.selectbox(
            "Tumor Stage", [0, 1, 2, 3, 4]
        )

        submitted = st.form_submit_button(
            "Submit Information"
        )

        if submitted:

          input_data = {
        "Age at Diagnosis": age,
        "Cancer Type": cancer_type,
        "Cancer Type Detailed": cancer_detail,
        "Cellularity": cellularity,
        "Pam50 + Claudin-low subtype": pam50,
        "ER status measured by IHC": er_ihc,
        "ER Status": er_status,
        "Neoplasm Histologic Grade": grade,
        "HER2 status measured by SNP6": her2_snp,
        "HER2 Status": her2_status,
        "Tumor Other Histologic Subtype": histology,
        "Inferred Menopausal State": menopause,
        "Integrative Cluster": cluster,
        "Primary Tumor Laterality": laterality,
        "Lymph nodes examined positive": lymph_nodes,
        "Mutation Count": mutation_count,
        "Nottingham prognostic index": npi,
        "PR Status": pr_status,
        "Sex": sex,
        "3-Gene classifier subtype": gene,
        "Tumor Size": tumor_size,
        "Tumor Stage": tumor_stage
    }

          st.session_state["input_data"] = input_data

          st.success("Sample information saved successfully!")

elif page == "Prediction":
    st.title("10-Year Mortality Prediction")

    st.warning(
        "Educational demonstration only. "
        "This model is not clinically validated."
    )

    if not model_loaded:
        st.error("Model could not be loaded.")
    elif "input_data" not in st.session_state:
        st.info("Please complete the Patient Information form first.")
    else:
        if st.button("Generate Prediction"):
            input_df = pd.DataFrame(
                [st.session_state["input_data"]]
            )

            processed_data = preprocessor.transform(input_df)

            prediction = model.predict(processed_data)[0]
            probability = model.predict_proba(processed_data)[0][1]

            st.subheader("Model Output")
            st.write("Predicted class:", int(prediction))
            st.write(
                "Model-estimated probability:",
                f"{probability * 100:.2f}%"
            )

            st.caption(
                "This is an educational model output, "
                "not an individual's actual medical risk."
            )

elif page == "Model Performance":
    st.title("Model Performance")
    st.subheader("Logistic Regression - Test Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "66.47%")
    col2.metric("Precision", "62.00%")
    col3.metric("Recall", "63.16%")

    col4, col5 = st.columns(2)

    col4.metric("F1 Score", "62.54%")
    col5.metric("ROC-AUC", "72.63%")

    st.subheader("Additional Evaluation")

    st.metric("Brier Score", "0.2099")

    st.info(
            "Logistic Regression was selected based on its "
            "overall cross-validation performance and interpretability."
        )

    st.warning(
            "These results are for educational and research purposes only. "
            "The model is not clinically validated."
        )
elif page == "About Project":

    st.title("About Project")

    st.header("Breast Cancer Survival Analysis")
    st.subheader("10-Year Mortality Prediction")

    st.write("""
    This project focuses on analysing breast cancer survival
    patterns and developing a Machine Learning model to estimate
    10-year all-cause mortality outcomes using the METABRIC dataset.
    """)

    st.header("Project Objectives")

    st.write("""
    - Analyse breast cancer patient data.
    - Perform data cleaning and preprocessing.
    - Explore survival patterns.
    - Develop Machine Learning classification models.
    - Compare model performance.
    - Build an interactive prediction interface.
    """)

    st.header("Dataset")

    st.write("""
    Dataset: METABRIC Breast Cancer Dataset

    The dataset contains clinical and molecular information
    about breast cancer patients.
    """)

    st.header("Technologies Used")

    st.write("""
    - Python
    - Pandas and NumPy
    - Matplotlib and Seaborn
    - Scikit-learn
    - Streamlit
    - Power BI
    - Jupyter Notebook
    """)

    st.header("Machine Learning Models")

    st.write("""
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest

    Logistic Regression was selected as the final model.
    """)

    st.header("Project Limitation")

    st.warning("""
    This project is developed for educational and research
    purposes only. It is not clinically validated and must
    not be used for medical decisions.
    """)

    st.success("Thank you for exploring our project!")
