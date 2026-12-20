
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import onnxruntime as ort

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Iris AI Studio",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0b1020, #111a30);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #101a2d;
    border-right: 1px solid #27344c;
}

.hero {
    padding: 30px;
    border-radius: 22px;
    background: linear-gradient(120deg, #172c4d, #263c69);
    border: 1px solid #3b527b;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    color: white;
    margin-bottom: 8px;
}

.hero p {
    color: #c3d4ee;
    font-size: 15px;
}

.metric-card {
    background: #17243a;
    border: 1px solid #2b3c58;
    border-radius: 16px;
    padding: 20px;
    min-height: 120px;
}

.metric-label {
    color: #9db0cb;
    font-size: 13px;
}

.metric-value {
    color: white;
    font-size: 27px;
    font-weight: 800;
    margin-top: 10px;
}

.result-card {
    background: linear-gradient(120deg, #173c3a, #164e63);
    border: 1px solid #31877e;
    border-radius: 18px;
    padding: 25px;
    margin-top: 15px;
}

.result-card h2 {
    color: #a7f3d0;
    font-size: 28px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    margin: 20px 0 12px;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 12px;
    height: 48px;
    font-weight: 700;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD ONNX MODEL ----------------
@st.cache_resource
def get_model():
    return ort.InferenceSession(
        "iris_model.onnx",
        providers=["CPUExecutionProvider"]
    )

try:
    session = get_model()

    # Automatically obtain model input name
    input_name = session.get_inputs()[0].name

    # Check model output name
    output_name = session.get_outputs()[0].name

except Exception as e:
    st.error(f"Unable to load ONNX model: {e}")
    st.stop()


# ---------------- CLASS INFORMATION ----------------
classes = ["Setosa", "Versicolor", "Virginica"]

flower_info = {
    "Setosa": "Known for its small petals and distinctive appearance.",
    "Versicolor": "Recognized by its intermediate petal and sepal measurements.",
    "Virginica": "Generally has larger flower measurements than the other two species."
}


# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.markdown("## 🌸 IRIS AI STUDIO")
    st.caption("Machine Learning Prediction System")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Prediction Dashboard", "About Project"]
    )

    st.divider()

    st.markdown("### Model Information")
    st.write("**Algorithm:** Neural Network")
    st.write("**Framework:** ONNX Runtime")
    st.write("**Classes:** 3 Iris species")

    st.divider()
    st.caption("Built with Python & Streamlit")


# ---------------- DASHBOARD ----------------
if page == "Prediction Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🌸 Iris Classification AI</h1>
        <p>Discover the Iris flower species using your trained deep learning model.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📊 Enter Flower Measurements</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        sepal_length = st.slider(
            "Sepal Length (cm)", 0.0, 10.0, 5.1, 0.1
        )
        sepal_width = st.slider(
            "Sepal Width (cm)", 0.0, 10.0, 3.5, 0.1
        )

    with col2:
        petal_length = st.slider(
            "Petal Length (cm)", 0.0, 10.0, 1.4, 0.1
        )
        petal_width = st.slider(
            "Petal Width (cm)", 0.0, 10.0, 0.2, 0.1
        )

    st.markdown("---")

    if st.button("✨ ANALYZE FLOWER"):

        input_data = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]], dtype=np.float32)

        # Apply the SAME preprocessing used during training,
        # if your original model requires it.

        with st.spinner("AI is analyzing the flower..."):

            # ONNX inference
            outputs = session.run(
                [output_name],
                {input_name: input_data}
            )

            probabilities = np.asarray(outputs[0])[0]

        # Ensure output has three class probabilities
        if probabilities.shape != (3,):
            st.error(
                f"Unexpected model output shape: {probabilities.shape}. "
                "Expected three class probabilities."
            )
            st.stop()

        predicted_index = int(np.argmax(probabilities))
        predicted_class = classes[predicted_index]
        confidence = float(probabilities[predicted_index]) * 100

        st.markdown(
            '<div class="section-title">🎯 Prediction Results</div>',
            unsafe_allow_html=True
        )

        st.markdown(f"""
        <div class="result-card">
            <p>Predicted Flower Species</p>
            <h2>🌺 {predicted_class}</h2>
            <h3>Confidence: {confidence:.2f}%</h3>
            <p>{flower_info[predicted_class]}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(
            '<div class="section-title">📈 Class Probabilities</div>',
            unsafe_allow_html=True
        )

        probability_df = pd.DataFrame({
            "Flower Species": classes,
            "Probability (%)": probabilities * 100
        })

        fig = px.bar(
            probability_df,
            x="Flower Species",
            y="Probability (%)",
            color="Flower Species",
            text_auto=".2f",
            template="plotly_dark",
            title="Prediction Probability Distribution"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            yaxis_range=[0, 100]
        )

        st.plotly_chart(fig, use_container_width=True)

        st.success("Prediction completed successfully!")


# ---------------- ABOUT PAGE ----------------
else:

    st.markdown("""
    <div class="hero">
        <h1>About Iris AI Studio</h1>
        <p>A deep learning application for classifying Iris flower species.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🌸 Project Overview")

    st.write("""
    This application uses a trained neural network to classify Iris flowers
    based on four numerical measurements.
    """)

    st.markdown("### Input Features")

    st.write("""
    - Sepal Length
    - Sepal Width
    - Petal Length
    - Petal Width
    """)

    st.markdown("### Prediction Classes")

    for flower in classes:
        st.markdown(
            f"🌺 **{flower}** — {flower_info[flower]}"
        )
