
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Climate Change Dashboard",
    page_icon="🌍",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F1F5F9;
    color: #172554;
}

/* Main headings */
h1, h2, h3, h4 {
    color: #12304A !important;
    font-weight: 700 !important;
}

/* General text */
p, label {
    color: #243B53;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #12304A;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: white !important;
}

/* Sidebar dropdowns */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: white;
    color: #12304A;
}

/* Dropdown text */
div[data-baseweb="select"] * {
    color: #12304A !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #D5E2EA;
    box-shadow: 0px 2px 6px rgba(0,0,0,0.05);
}

div[data-testid="stMetricLabel"] {
    color: #456278 !important;
}

div[data-testid="stMetricValue"] {
    color: #087F5B !important;
    font-weight: bold;
}

/* Buttons */
.stButton button {
    background-color: #168B70;
    color: white !important;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #106B58;
}

/* Dataframe */
div[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 10px;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Horizontal divider */
hr {
    border-color: #CBD5E1;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("🌍 Climate Change Analysis Dashboard")

st.markdown(
    "### Environmental Monitoring and Climate Data Visualization"
)

st.divider()


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("data (2).csv")

    df = df.drop_duplicates()

    df = df.replace([np.inf, -np.inf], np.nan)

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    categorical_cols = df.select_dtypes(
        include="object"
    ).columns

    for col in categorical_cols:
        if df[col].isnull().any():
            mode = df[col].mode()
            if not mode.empty:
                df[col] = df[col].fillna(mode[0])

    return df


try:
    df = load_data()

except FileNotFoundError:
    st.error(
        "data (2).csv not found. "
        "Place it inside your project folder."
    )
    st.stop()


# --------------------------------------------------
# SIDEBAR - DASHBOARD CONTROLS
# --------------------------------------------------

st.sidebar.title("⚙️ Dashboard Controls")

st.sidebar.markdown("### Dataset Information")

st.sidebar.success("Climate Dataset Loaded")

st.sidebar.write(
    f"Total Records: {len(df)}"
)

st.sidebar.write(
    f"Total Columns: {len(df.columns)}"
)

numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

if not numeric_cols:
    st.error("No numerical columns found in the dataset.")
    st.stop()

selected_variable = st.sidebar.selectbox(
    "Select Climate Variable",
    numeric_cols
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Visualization Settings")

chart_type = st.sidebar.selectbox(
    "Select Chart Type",
    ["Line Chart", "Bar Chart", "Histogram"]
)


# --------------------------------------------------
# ENVIRONMENTAL OVERVIEW
# --------------------------------------------------

st.header("🌱 Environmental Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Records",
    f"{len(df):,}"
)

col2.metric(
    "Climate Variables",
    len(numeric_cols)
)

col3.metric(
    "Average Value",
    f"{df[selected_variable].mean():.2f}"
)

col4.metric(
    "Maximum Value",
    f"{df[selected_variable].max():.2f}"
)

st.divider()


# --------------------------------------------------
# DATASET PREVIEW
# --------------------------------------------------

st.header("📊 Climate Dataset Overview")

st.dataframe(
    df,
    use_container_width=True
)

with st.expander("View Statistical Summary"):
    st.dataframe(
        df.describe(),
        use_container_width=True
    )


# --------------------------------------------------
# CLIMATE VARIABLE VISUALIZATION
# --------------------------------------------------

st.header("📈 Climate Variable Analysis")

st.subheader(f"Analysis of {selected_variable}")

if chart_type == "Line Chart":

    fig = px.line(
        df,
        y=selected_variable,
        title=f"{selected_variable} Trend Analysis",
        color_discrete_sequence=["#168B70"]
    )

elif chart_type == "Bar Chart":

    fig = px.bar(
        df,
        y=selected_variable,
        title=f"{selected_variable} Comparison",
        color_discrete_sequence=["#3498DB"]
    )

else:

    fig = px.histogram(
        df,
        x=selected_variable,
        title=f"{selected_variable} Distribution",
        color_discrete_sequence=["#16A085"]
    )

fig.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font_color="#12304A",
    title_font_color="#12304A",
    xaxis_title="Data Records",
    yaxis_title=selected_variable
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# --------------------------------------------------
# CORRELATION ANALYSIS
# --------------------------------------------------

st.header("🔗 Climate Correlation Analysis")

if len(numeric_cols) >= 2:

    correlation = df[numeric_cols].corr()

    corr_fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Climate Variables Correlation Heatmap",
        aspect="auto"
    )

    corr_fig.update_layout(
        paper_bgcolor="white",
        font_color="#12304A"
    )

    st.plotly_chart(
        corr_fig,
        use_container_width=True
    )

else:
    st.info("At least two numerical variables are required.")


# --------------------------------------------------
# PCA ANALYSIS
# --------------------------------------------------

st.header("🧠 Principal Component Analysis (PCA)")

if len(numeric_cols) >= 2:

    X = df[numeric_cols].dropna()

    if len(X) >= 2:

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(X)

        pca = PCA()

        pca_result = pca.fit_transform(X_scaled)

        variance = pca.explained_variance_ratio_

        pca_df = pd.DataFrame({
            "Principal Component": [
                f"PC{i+1}" for i in range(len(variance))
            ],
            "Explained Variance": variance,
            "Cumulative Variance": np.cumsum(variance)
        })

        pca_fig = px.bar(
            pca_df,
            x="Principal Component",
            y="Explained Variance",
            title="PCA Explained Variance",
            color_discrete_sequence=["#168B70"]
        )

        pca_fig.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#12304A"
        )

        st.plotly_chart(
            pca_fig,
            use_container_width=True
        )

        st.subheader("PCA Variance Details")

        st.dataframe(
            pca_df,
            use_container_width=True
        )

    else:
        st.info("Not enough valid rows for PCA.")

else:
    st.info("PCA requires at least two numerical variables.")


# --------------------------------------------------
# DOWNLOAD CLEANED DATASET
# --------------------------------------------------

st.header("⬇️ Download Climate Dataset")

csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Cleaned Dataset",
    data=csv,
    file_name="cleaned_climate_data.csv",
    mime="text/csv"
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center style='color:#456278;'>"
    "Climate Change Analysis Dashboard | "
    "Data Analytics Project"
    "</center>",
    unsafe_allow_html=True
)
