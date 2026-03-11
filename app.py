import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import xgboost as xgb

from src.agent import chat_with_ai


# -------------------------
# Load model and features
# -------------------------

model = joblib.load("models/salary_xgb_model.pkl")
features = joblib.load("models/model_features.pkl")


# -------------------------
# Page config
# -------------------------

st.set_page_config(
    page_title="AI Salary Intelligence",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Salary Intelligence Platform")

st.markdown(
"""
Predict salaries for AI professionals and explore career insights
using machine learning and AI assistants.
"""
)

st.markdown("---")


# -------------------------
# Sidebar Navigation
# -------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Salary Predictor", "Model Insights", "AI Career Assistant"]
)


# =====================================================
# Salary Predictor
# =====================================================

if page == "Salary Predictor":

    st.header("💰 Salary Prediction")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Experience")

        years_experience = st.slider(
            "Years of Experience",
            0, 20, 2
        )

        st.subheader("Core Skills")

        python_skill = st.checkbox("Python")
        sql_skill = st.checkbox("SQL")
        ml_skill = st.checkbox("Machine Learning")

    with col2:

        st.subheader("Advanced Skills")

        dl_skill = st.checkbox("Deep Learning")
        cloud_skill = st.checkbox("Cloud")

        st.markdown("")

        predict_button = st.button("🚀 Predict Salary")

    # Prepare input dataframe
    input_df = pd.DataFrame(columns=features)
    input_df.loc[0] = 0

    input_df["years_experience"] = years_experience
    input_df["skills_python"] = int(python_skill)
    input_df["skills_sql"] = int(sql_skill)
    input_df["skills_ml"] = int(ml_skill)
    input_df["skills_deep_learning"] = int(dl_skill)
    input_df["skills_cloud"] = int(cloud_skill)

    if predict_button:

        prediction = model.predict(input_df)
        salary = prediction[0]

        st.success(f"Predicted Salary: ${salary:,.2f}")

        st.markdown("### 📊 Prediction Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Estimated Salary", f"${salary:,.0f}")

        with col2:
            st.metric("Experience", f"{years_experience} years")

        with col3:
            skills_count = sum([
                python_skill,
                sql_skill,
                ml_skill,
                dl_skill,
                cloud_skill
            ])
            st.metric("Skills Selected", skills_count)


# =====================================================
# Model Insights
# =====================================================

elif page == "Model Insights":

    st.header("📊 Model Insights")

    st.subheader("Top Feature Importance")

    fig, ax = plt.subplots(figsize=(8,5))

    xgb.plot_importance(
        model,
        max_num_features=10,
        ax=ax
    )

    st.pyplot(fig)

    st.markdown(
    """
### Key Insights

- **Years of experience** strongly influences salary.
- **Machine learning skills** significantly increase salary potential.
- **Cloud expertise** is highly valued in modern AI roles.
- Combining **ML + Cloud + Deep Learning** skills can increase compensation.
"""
    )


# =====================================================
# AI Career Assistant
# =====================================================

elif page == "AI Career Assistant":

    st.header("🤖 AI Career Assistant")

    st.write("Ask questions about AI careers, salaries, or skills.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    user_input = st.chat_input("Ask something...")

    if user_input:

        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        response = chat_with_ai(user_input)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):
            st.write(msg["content"])