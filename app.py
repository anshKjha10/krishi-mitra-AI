import streamlit as st
import pandas as pd
import os
import numpy as np
import sklearn.compose._column_transformer as sklearn_column_transformer
from langchain_groq import ChatGroq
from langchain_community.chat_message_histories import ChatMessageHistory
from huggingface_hub import hf_hub_download
import pickle
from scipy import sparse
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

env_groq_api_key = os.getenv("GROQ_API_KEY")
hf_token = os.getenv("HF_TOKEN")

st.set_page_config(page_title='Agriculture Yield Advisor', page_icon='🌾')
st.title('KrishiMitra AI')

st.sidebar.header("API Configuration")
sidebar_groq_api_key = st.sidebar.text_input(
    "Groq API Key",
    value=st.session_state.get("groq_api_key", env_groq_api_key or ""),
    type="password",
    help="Enter your Groq API key to enable AI explanation and Q&A.",
)
st.session_state.groq_api_key = sidebar_groq_api_key.strip()

llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=st.session_state.groq_api_key) if st.session_state.groq_api_key else None

if "history" not in st.session_state:
    st.session_state.history = ChatMessageHistory()

if "predicted_yield" not in st.session_state:
    st.session_state.predicted_yield = None

if "llm_explanation" not in st.session_state:
    st.session_state.llm_explanation = None

if "yield_pred" not in st.session_state:
    st.session_state.yield_pred = None


def apply_sklearn_pickle_compatibility_patch():
    # Older serialized sklearn pipelines may reference this private class.
    if not hasattr(sklearn_column_transformer, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass

        sklearn_column_transformer._RemainderColsList = _RemainderColsList


@st.cache_resource
def load_pipeline_model():
    apply_sklearn_pickle_compatibility_patch()
    model_path = hf_hub_download(
        repo_id="anshkjha/crop-yield-model",
        filename="crop_yield.pkl",
        token=hf_token,
    )
    with open(model_path, "rb") as model_file:
        return pickle.load(model_file)


@st.cache_data
def load_dataset():
    return pd.read_csv("new_df.csv")

try:
    pipeline = load_pipeline_model()
except Exception as exc:
    st.error(f"Model could not be loaded: {exc}")
    st.info("Use Python 3.12 with scikit-learn 1.6.1 for strict model compatibility.")
    st.stop()

df = load_dataset()
crop_list = sorted(df["Crop"].dropna().unique())
state_list = sorted(df["State"].dropna().unique())
season_list = sorted(df["Season"].dropna().unique())

crop = st.selectbox("Select Crop", crop_list, key="crop")
season = st.selectbox("Select Season", season_list, key="season")
state = st.selectbox("Select State", state_list, key="state")
st.session_state.area = st.number_input("Enter Cultivated Area (in hectares)")
st.session_state.rainfall = st.number_input("Enter Annual Rainfall Received (in mm)")
st.session_state.fertilizer = st.number_input("Enter Fertilizer Used (in kg)")
st.session_state.pesticide = st.number_input("Enter Pesticides Used (in kg)")

def predict_yield():
    input_data = pd.DataFrame({
        "Season": [season],
        "State": [state],
        "Annual_Rainfall": [st.session_state.rainfall],
        "Fertilizer": [st.session_state.fertilizer],
        "Pesticide": [st.session_state.pesticide],
        "Crop": [crop],
        "Area": [st.session_state.area],
    })

    try:
        return pipeline.predict(input_data)[0]
    except ValueError as exc:
        # Compatibility fallback: some sklearn versions may drop passthrough numeric columns
        # for legacy serialized ColumnTransformer internals.
        estimator = pipeline.steps[-1][1]
        transformed = pipeline[:-1].transform(input_data)
        expected_features = getattr(estimator, "n_features_in_", None)
        got_features = transformed.shape[1]

        if expected_features is not None and got_features < expected_features:
            numeric_tail = input_data[["Annual_Rainfall", "Fertilizer", "Pesticide", "Area"]].to_numpy(dtype=float)
            missing = expected_features - got_features

            if missing == numeric_tail.shape[1]:
                if sparse.issparse(transformed):
                    transformed = sparse.hstack([transformed, numeric_tail], format="csr")
                else:
                    transformed = np.hstack([transformed, numeric_tail])

                st.info("Applied compatibility fallback for model preprocessing.")
                return estimator.predict(transformed)[0]

        raise ValueError(f"Prediction failed: {exc}") from exc

if st.button("Predict"):
    pred = predict_yield()
    st.session_state.yield_pred = pred
    st.session_state.predicted_yield = pred

    prompt = f"""
You are an agriculture expert.
The predicted yield for {st.session_state.crop} on {st.session_state.area} hectares in {st.session_state.state}
with {st.session_state.rainfall} mm rainfall, using {st.session_state.fertilizer} kg fertilizer and
{st.session_state.pesticide} kg pesticide is {st.session_state.predicted_yield:.2f} tonnes.

1. Explain why this yield is at this level based on the inputs.
2. Suggest actionable steps to improve the yield.
3. List relevant Indian government schemes for {st.session_state.crop} farmers in {st.session_state.state}.
4. Keep the tone friendly and conversational for a farmer.
After explaining everything, invite the farmer to ask follow-up questions.
"""
    if llm is None:
        st.warning("Prediction completed. Set GROQ_API_KEY to enable AI explanation.")
    else:
        try:
            response = llm.invoke(prompt)
            st.session_state.llm_explanation = response.content
            st.session_state.history.add_ai_message(response.content)
        except Exception as e:
            st.error(f"Failed to get explanation from LLM: {e}")

if st.session_state.llm_explanation:
    st.markdown(f"**Advisor :** {st.session_state.llm_explanation}")

user_input = st.text_input("General Q&A related to the Prediction: ")
if st.button("Go") and user_input:
    if llm is None:
        st.error("Set GROQ_API_KEY to use Q&A.")
        st.stop()

    st.session_state.history.add_user_message(user_input)
    chat_history_text = "\n".join(
        [f"User: {m.content}" if m.type == "human" else f"AI: {m.content}"
         for m in st.session_state.history.messages]
    )
    answer = llm.invoke(chat_history_text).content
    st.session_state.history.add_ai_message(answer)
    st.write(answer)
