
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Climate Change Analysis Dashboard",
    page_icon="🌍",
    layout="wide"
)

# ==================================================
# PROFESSIONAL DASHBOARD THEME
# ==================================================

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background-color: #F3F6FA !important;
    color: #172B4D !important;
}

/* ALL MAIN HEADINGS */
h1, h2, h3, h4, h5, h6 {
    color: #102A43 !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

/* STREAMLIT MARKDOWN HEADINGS */
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 {
    color: #102A43 !important;
    opacity: 1 !important;
}

/* SUBHEADINGS */
[data-testid="stSubheader"] {
    color: #123B5D !important;
}

/* GENERAL TEXT */
.stApp p,
.stApp label,
.stApp li {
    color: #243B53 !important;
}

/* SIDEBAR BACKGROUND */
section[data-testid="stSidebar"] {
    background-color: #102A43 !important;
}

/* SIDEBAR HEADINGS AND TEXT */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

/* SIDEBAR DROPDOWNS */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] * {
    color: #102A43 !important;
}

/* METRIC CARDS */
div[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D1DCE8 !important;
    padding: 20px !important;
    border-radius: 12px !important;
    box-shadow: 0 3px 8px rgba(16,42,67,0.06);
}

/* METRIC LABELS */
div[data-testid="stMetricLabel"] {
    color: #334E68 !important;
}

/* METRIC VALUES */
div[data-testid="stMetricValue"] {
    color: #087F5B !important;
    font-weight: 800 !important;
}

/* CHART CONTAINERS */
div[data-testid="stPlotlyChart"] {
    background-color: #FFFFFF !important;
    border-radius: 12px !important;
    padding: 10px !important;
}

/* DATAFRAME */
div[data-testid="stDataFrame"] {
    background-color: #FFFFFF !important;
    border-radius: 10px !important;
}

/* BUTTONS */
.stButton button,
.stDownloadButton button {
    background-color: #087F5B !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: bold !important;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background-color: #065F46 !important;
}

/* EXPANDER */
div[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}

/* ALERTS */
div[data-testid="stAlert"] {
    border-radius: 10px !important;
}

/* DIVIDERS */
hr {
    border-color: #CBD5E1 !important;
}

/* LINKS */
.stApp a {
    color: #075985 !important;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# COMMON PLOTLY DESIGN
# ==================================================

def apply_chart_theme(fig):

    fig.update_layout(
        title_font=dict(
            size=24,
            color="#102A43",
            family="Arial"
        ),

        font=dict(
            size=14,
            color="#243B53",
            family="Arial"
        ),

        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",

        xaxis=dict(
            title_font=dict(color="#102A43", size=15),
            tickfont=dict(color="#243B53", size=12),
            showgrid=True,
            gridcolor="#E2E8F0"
        ),

        yaxis=dict(
            title_font=dict(color="#102A43", size=15),
            tickfont=dict(color="#243B53", size=12),
            showgrid=True,
            gridcolor="#E2E8F0"
        ),

        legend=dict(
            font=dict(color="#102A43")
        ),

        margin=dict(l=30, r=30, t=75, b=40)
    )

    return fig


# ==================================================
# DASHBOARD TITLE
# ==================================================

st.title("🌍 Climate Change Analysis Dashboard")

st.markdown("""
### Environmental Monitoring and Climate Data Visualization

Explore climate patterns, environmental indicators,
statistical analysis and principal component analysis.
""")

st.divider()


# ==================================================
# LOAD DATASET
# ==================================================

@st.cache_data
def load_data():

    df = pd.read_csv("data (2).csv")

    df = df.drop_duplicates()

    df = df.replace([np.inf, -np.inf], np.nan)

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns

    for col in numeric_cols:

        df[col] = df[col].fillna(
            df[col].median()
        )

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


# ==================================================
# SIDEBAR DASHBOARD CONTROLS
# ==================================================

st.sidebar.title("⚙️ Dashboard Controls")

st.sidebar.markdown("### Dataset Information")

st.sidebar.success("Climate Dataset Loaded")

st.sidebar.write(
    f"Total Records: {len(df):,}"
)

st.sidebar.write(
    f"Total Columns: {len(df.columns)}"
)

numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

if len(numeric_cols) == 0:

    st.error("No numerical columns found in the dataset.")

    st.stop()


st.sidebar.markdown("---")

st.sidebar.markdown("### Visualization Settings")

selected_variable = st.sidebar.selectbox(
    "Select Climate Variable",
    numeric_cols
)

chart_type = st.sidebar.selectbox(
    "Select Chart Type",
    ["Line Chart", "Bar Chart", "Histogram"]
)


# ==================================================
# ENVIRONMENTAL OVERVIEW
# ==================================================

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
    f"Average {selected_variable}",
    f"{df[selected_variable].mean():.2f}"
)

col4.metric(
    f"Maximum {selected_variable}",
    f"{df[selected_variable].max():.2f}"
)

st.divider()


# ==================================================
# DATASET OVERVIEW
# ==================================================

st.header("📊 Climate Dataset Overview")

st.markdown("### Dataset Preview")

st.dataframe(
    df,
    use_container_width=True
)

with st.expander("View Statistical Summary"):

    st.dataframe(
        df.describe(),
        use_container_width=True
    )


# ==================================================
# CLIMATE VARIABLE ANALYSIS
# ==================================================

st.header("📈 Climate Variable Analysis")

st.markdown(
    f"### Analysis of {selected_variable}"
)

if chart_type == "Line Chart":

    fig = px.line(
        df,
        y=selected_variable,
        title=f"{selected_variable} Trend Analysis",
        color_discrete_sequence=["#087F5B"]
    )

elif chart_type == "Bar Chart":

    fig = px.bar(
        df,
        y=selected_variable,
        title=f"{selected_variable} Comparison",
        color_discrete_sequence=["#2563EB"]
    )

else:

    fig = px.histogram(
        df,
        x=selected_variable,
        title=f"{selected_variable} Distribution",
        color_discrete_sequence=["#0F766E"]
    )

fig = apply_chart_theme(fig)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ==================================================
# CORRELATION ANALYSIS
# ==================================================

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

    corr_fig = apply_chart_theme(corr_fig)

    st.plotly_chart(
        corr_fig,
        use_container_width=True
    )

else:

    st.info(
        "At least two numerical variables "
        "are required for correlation analysis."
    )


# ==================================================
# PCA ANALYSIS
# ==================================================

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
                f"PC{i+1}"
                for i in range(len(variance))
            ],

            "Explained Variance": variance,

            "Cumulative Variance": np.cumsum(variance)

        })

        pca_fig = px.bar(
            pca_df,
            x="Principal Component",
            y="Explained Variance",
            title="PCA Explained Variance",
            color_discrete_sequence=["#087F5B"]
        )

        pca_fig = apply_chart_theme(pca_fig)

        st.plotly_chart(
            pca_fig,
            use_container_width=True
        )

        st.markdown("### PCA Variance Details")

        st.dataframe(
            pca_df,
            use_container_width=True
        )

    else:

        st.info("Not enough valid rows for PCA.")

else:

    st.info(
        "PCA requires at least two numerical variables."
    )


# ==================================================
# DOWNLOAD DATASET
# ==================================================

st.header("⬇️ Download Climate Dataset")

csv = df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Cleaned Dataset",
    data=csv,
    file_name="cleaned_climate_data.csv",
    mime="text/csv"
)


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="
        background-color:#102A43;
        padding:18px;
        border-radius:10px;
        text-align:center;
    ">
        <h4 style="color:#FFFFFF !important; margin:0;">
            Climate Change Analysis Dashboard
        </h4>
        <p style="color:#D9EAF7 !important; margin:6px 0 0 0;">
            Data Analytics and Environmental Monitoring Project
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
