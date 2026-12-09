
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Urban Climate Intelligence",
    page_icon="🌍",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}

h1 {
    color: #16324f;
}

h2, h3 {
    color: #244b68;
}

[data-testid="stSidebar"] {
    background-color: #eaf0f7;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    df = pd.read_csv("data (2).csv")

    df["date"] = pd.to_datetime(df["date"])

    return df


try:
    df = load_data()

except FileNotFoundError:
    st.error("data(2).csv not found. Place it inside your project folder.")
    st.stop()

# ==========================================
# HEADER
# ==========================================

st.title("🌍 Urban Climate & Air Quality Intelligence")

st.markdown("""
### India's City-Wise Environmental Analytics Dashboard

Analyze temperature, rainfall, humidity and air pollution
across eight major Indian cities.
""")

st.divider()

# ==========================================
# SIDEBAR FILTERS
# ==========================================

st.sidebar.title("🎛️ Dashboard Controls")

st.sidebar.subheader("Filter Data")

city_list = ["All Cities"] + sorted(df["city"].unique())

selected_city = st.sidebar.selectbox(
    "Select City",
    city_list
)

season_list = ["All Seasons"] + sorted(df["season"].unique())

selected_season = st.sidebar.selectbox(
    "Select Season",
    season_list
)

start_date = st.sidebar.date_input(
    "Start Date",
    value=df["date"].min().date()
)

end_date = st.sidebar.date_input(
    "End Date",
    value=df["date"].max().date()
)

if start_date > end_date:
    st.error("Start date cannot be after end date.")
    st.stop()

# ==========================================
# FILTER DATA
# ==========================================

data = df.copy()

if selected_city != "All Cities":

    data = data[data["city"] == selected_city]

if selected_season != "All Seasons":

    data = data[data["season"] == selected_season]

data = data[
    (data["date"] >= pd.Timestamp(start_date)) &
    (data["date"] <= pd.Timestamp(end_date))
]

if data.empty:

    st.warning("No data available for the selected filters.")
    st.stop()

# ==========================================
# KPI CARDS
# ==========================================

st.subheader("📊 Environmental Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Records",
    f"{len(data):,}"
)

col2.metric(
    "Average Temperature",
    f"{data['max_temperature_c'].mean():.1f} °C"
)

col3.metric(
    "Average AQI",
    f"{data['aqi'].mean():.0f}"
)

col4.metric(
    "Total Rainfall",
    f"{data['rainfall_mm'].sum():,.1f} mm"
)

st.divider()

# ==========================================
# DASHBOARD TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏠 Overview",
    "🌡️ Weather",
    "🌫️ Air Quality",
    "📈 Correlation",
    "🧠 PCA Analysis",
    "🚨 Outliers"
])

# ==========================================
# TAB 1 - OVERVIEW
# ==========================================

with tab1:

    st.subheader("City-Wise Air Quality Comparison")

    city_aqi = data.groupby(
        "city", as_index=False
    )["aqi"].mean()

    fig = px.bar(
        city_aqi,
        x="city",
        y="aqi",
        color="aqi",
        color_continuous_scale="RdYlGn_r",
        title="Average AQI Across Indian Cities"
    )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("AQI Category Distribution")

        category = data["aqi_category"].value_counts().reset_index()

        category.columns = ["Category", "Count"]

        fig = px.pie(
            category,
            names="Category",
            values="Count",
            hole=0.45
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("Season Distribution")

        season = data["season"].value_counts().reset_index()

        season.columns = ["Season", "Count"]

        fig = px.bar(
            season,
            x="Season",
            y="Count",
            color="Season"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")

    st.dataframe(data.head(15), use_container_width=True)

# ==========================================
# TAB 2 - WEATHER ANALYSIS
# ==========================================

with tab2:

    st.subheader("Temperature Analysis")

    temperature = data.groupby(
        "date", as_index=False
    )[
        ["max_temperature_c", "min_temperature_c"]
    ].mean()

    fig = px.line(
        temperature,
        x="date",
        y=["max_temperature_c", "min_temperature_c"],
        title="Maximum and Minimum Temperature Trends"
    )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Rainfall by Season")

        rainfall = data.groupby(
            "season", as_index=False
        )["rainfall_mm"].mean()

        fig = px.bar(
            rainfall,
            x="season",
            y="rainfall_mm",
            color="season",
            title="Average Rainfall"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("Humidity Analysis")

        fig = px.histogram(
            data,
            x="humidity_percent",
            nbins=25,
            title="Humidity Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Heatwave Statistics")

    heatwave_days = int(data["heatwave_day"].sum())

    st.metric("Total Heatwave Days", heatwave_days)

# ==========================================
# TAB 3 - AIR QUALITY ANALYSIS
# ==========================================

with tab3:

    st.subheader("Air Quality Index Analysis")

    fig = px.line(
        data,
        x="date",
        y="aqi",
        color="city" if selected_city == "All Cities" else None,
        title="AQI Trend Over Time"
    )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("PM2.5 Analysis")

        fig = px.histogram(
            data,
            x="pm25_ug_m3",
            nbins=30,
            title="PM2.5 Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("PM10 Analysis")

        fig = px.histogram(
            data,
            x="pm10_ug_m3",
            nbins=30,
            title="PM10 Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("PM2.5 vs PM10 Relationship")

    fig = px.scatter(
        data,
        x="pm25_ug_m3",
        y="pm10_ug_m3",
        color="aqi_category",
        hover_data=["city", "date"],
        title="Pollutant Relationship"
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# TAB 4 - CORRELATION ANALYSIS
# ==========================================

with tab4:

    st.subheader("Correlation Heatmap")

    features = [
        "max_temperature_c",
        "min_temperature_c",
        "humidity_percent",
        "rainfall_mm",
        "wind_speed_kmh",
        "pm25_ug_m3",
        "pm10_ug_m3",
        "aqi"
    ]

    correlation = data[features].corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Between Environmental Variables"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.write("""
    **Interpretation:**

    - +1 indicates a strong positive correlation.
    - -1 indicates a strong negative correlation.
    - 0 indicates little or no linear correlation.
    """)

# ==========================================
# TAB 5 - PCA ANALYSIS
# ==========================================

with tab5:

    st.subheader("Principal Component Analysis")

    st.write("""
    PCA reduces multiple environmental variables into
    two principal components for easier visualization.
    """)

    features = [
        "max_temperature_c",
        "min_temperature_c",
        "humidity_percent",
        "rainfall_mm",
        "wind_speed_kmh",
        "pm25_ug_m3",
        "pm10_ug_m3",
        "aqi"
    ]

    pca_data = data[features].dropna()

    if len(pca_data) >= 2:

        scaler = StandardScaler()

        scaled_data = scaler.fit_transform(pca_data)

        pca = PCA(n_components=2)

        components = pca.fit_transform(scaled_data)

        pca_df = pd.DataFrame(
            components,
            columns=["PC1", "PC2"]
        )

        pca_df["City"] = data.loc[
            pca_data.index, "city"
        ].values

        fig = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            color="City",
            title="PCA Visualization",
            opacity=0.65
        )

        st.plotly_chart(fig, use_container_width=True)

        variance = pca.explained_variance_ratio_

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "PC1 Variance",
            f"{variance[0] * 100:.2f}%"
        )

        col2.metric(
            "PC2 Variance",
            f"{variance[1] * 100:.2f}%"
        )

        col3.metric(
            "Total Variance",
            f"{sum(variance) * 100:.2f}%"
        )

        variance_df = pd.DataFrame({
            "Component": ["PC1", "PC2"],
            "Variance": variance
        })

        fig = px.bar(
            variance_df,
            x="Component",
            y="Variance",
            title="Explained Variance"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        st.warning("Not enough records for PCA.")

# ==========================================
# TAB 6 - OUTLIER DETECTION
# ==========================================

with tab6:

    st.subheader("Outlier Detection Using IQR")

    selected_feature = st.selectbox(
        "Select Variable",
        [
            "aqi",
            "max_temperature_c",
            "pm25_ug_m3",
            "pm10_ug_m3",
            "rainfall_mm",
            "humidity_percent"
        ]
    )

    values = data[selected_feature].dropna()

    q1 = values.quantile(0.25)

    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr

    upper_limit = q3 + 1.5 * iqr

    outliers = data[
        (data[selected_feature] < lower_limit) |
        (data[selected_feature] > upper_limit)
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric("Q1", round(q1, 2))

    col2.metric("Q3", round(q3, 2))

    col3.metric("IQR", round(iqr, 2))

    st.write("Lower Limit:", round(lower_limit, 2))

    st.write("Upper Limit:", round(upper_limit, 2))

    st.metric("Total Outliers", len(outliers))

    fig = px.box(
        data,
        y=selected_feature,
        points="outliers",
        title=f"Outlier Detection: {selected_feature}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Outlier Records")

    st.dataframe(
        outliers,
        use_container_width=True
    )

# ==========================================
# DOWNLOAD DATASET
# ==========================================

st.divider()

st.subheader("📥 Download Data")

csv = data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Dataset",
    data=csv,
    file_name="climate_filtered_data.csv",
    mime="text/csv"
)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<center>

**Urban Climate & Air Quality Intelligence Dashboard**

DAV Academic Project | Python | Streamlit | Plotly | Scikit-learn

</center>
""", unsafe_allow_html=True)
