import pandas as pd
pd.read_csv(r"C:\Users\admin\Desktop\Data_Eng_Project\countries_cleaned.csv")

import streamlit as st
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Page setup
st.set_page_config(page_title="World Countries Data Dashboard", layout="wide")
st.title("Global Countries Feature-Engineered Dashboard")
st.markdown("Interactive exploration for **DS14260 Data Engineering — Milestone 2**.")

# 1. Load your cleaned & feature-engineered dataset
@st.cache_data
def load_data():
    df = pd.read_csv("countries_feature_engineer.csv")
    # Ensure numeric columns don't cause plotting errors
    for col in ["population", "area_km", "population density", "border_counts",
                "number_of_languages", "cap_distance_from_equator", "average_pop_borders"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

df = load_data()

# Sidebar Filters
st.sidebar.header("Filters")
regions = sorted(df["region"].dropna().unique())
selected_regions = st.sidebar.multiselect("Select Region(s)", regions, default=regions)

landlocked_opt = st.sidebar.radio("Landlocked Status", ["All", "Landlocked Only", "Coastal Only"])

# Apply filters
filtered_df = df[df["region"].isin(selected_regions)].copy()
if landlocked_opt == "Landlocked Only":
    filtered_df = filtered_df[filtered_df["landlocked"] == True]
elif landlocked_opt == "Coastal Only":
    filtered_df = filtered_df[filtered_df["landlocked"] == False]

# Top KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Countries Shown", f"{len(filtered_df)}")
k2.metric("Total Population", f"{filtered_df['population'].sum():,.0f}")
k3.metric("Median Density (per km²)", f"{filtered_df['population density'].median():.2f}")
k4.metric("Avg Languages / Country", f"{filtered_df['number_of_languages'].mean():.2f}")

st.divider()

# ---------------------------------------------------------
# 2. Interactive Map & Filterable Table
# ---------------------------------------------------------
st.subheader("Interactive World Map & Country Table")
tab_map, tab_table = st.tabs(["World Map", "Filterable Table"])

with tab_map:
    map_metric = st.selectbox(
        "Color map by metric:",
        ["population density", "population", "border_counts",
         "number_of_languages", "cap_distance_from_equator", "average_pop_borders"]
    )
    if map_metric in filtered_df.columns and "iso3" in filtered_df.columns:
        fig_map = px.choropleth(
            filtered_df.dropna(subset=["iso3"]),
            locations="iso3",
            color=map_metric,
            hover_name="country_name",
            hover_data=["region", "population", "area_km"],
            color_continuous_scale="Viridis",
            title=f"Global {map_metric.replace('_', ' ').title()}"
        )
        fig_map.update_layout(height=480, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_map, width="stretch")

with tab_table:
    search = st.text_input("Search by country name:")
    table_df = filtered_df.copy()
    if search:
        table_df = table_df[table_df["country_name"].str.contains(search, case=False, na=False)]
    display_cols = [c for c in [
        "country_name", "iso3", "region", "population", "area_km",
        "population density", "border_counts", "number_of_languages",
        "cap_distance_from_equator", "average_pop_borders"
    ] if c in table_df.columns]
    st.dataframe(table_df[display_cols], use_container_width=True)

st.divider()

# ---------------------------------------------------------
# 3. Three Interactive Charts (Matching Your Analysis)
# ---------------------------------------------------------
st.subheader("Exploratory & Feature-Engineered Visuals")
c1, c2 = st.columns(2)

with c1:
    # Chart 1: Median Population Density by Region (Log Scale)
    region_med = (
        filtered_df.groupby("region")["population density"]
        .median()
        .reset_index()
        .sort_values("population density", ascending=False)
    )
    fig_bar = px.bar(
        region_med,
        x="region",
        y="population density",
        text_auto=".2f",
        log_y=True,
        color="region",
        title="Median Population Density by Region (Log Scale)"
    )
    fig_bar.update_layout(showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

with c2:
    # Chart 2: Boxplot of Languages by Border Count
    fig_box = px.box(
        filtered_df,
        x="border_counts",
        y="number_of_languages",
        points="all",
        hover_name="country_name",
        title="Distribution of Languages by Border Count"
    )
    st.plotly_chart(fig_box, use_container_width=True)

# Chart 3: Average Border Population vs. Country Population / Distance from Equator
c3, c4 = st.columns(2)
with c3:
    if "cap_distance_from_equator" in filtered_df.columns:
        fig_eq = px.scatter(
            filtered_df,
            x="cap_distance_from_equator",
            y="population density",
            color="region",
            size="area_km",
            hover_name="country_name",
            log_y=True,
            title="Distance from Equator vs. Population Density (Log Scale)"
        )
        st.plotly_chart(fig_eq, use_container_width=True)

with c4:
    # ---------------------------------------------------------
    # 4. Baseline Model Visual Output (Linear Regression)
    # ---------------------------------------------------------
    st.markdown("#### Baseline Model: Predicting Number of Languages")
    model_df = filtered_df[["border_counts", "number_of_languages"]].dropna()
    if len(model_df) > 2:
        X = model_df[["border_counts"]]
        y = model_df["number_of_languages"]
        model = LinearRegression()
        model.fit(X, y)
        model_df["predicted"] = model.predict(X)
        r2 = r2_score(y, model_df["predicted"])
        corr = model_df["border_counts"].corr(model_df["number_of_languages"])

        st.caption(f"Correlation (r) = **{corr:.3f}** | R² Score = **{r2:.3f}** | Slope = **{model.coef_[0]:.3f}**")

        fig_model = px.scatter(
            model_df,
            x="border_counts",
            y="number_of_languages",
            opacity=0.6,
            title="Actual vs. Linear Regression Trendline"
        )
        fig_model.add_scatter(
            x=model_df["border_counts"],
            y=model_df["predicted"],
            mode="lines",
            name="Regression Fit"
        )
        st.plotly_chart(fig_model, use_container_width=True)
    else:
        st.info("Not enough data points to fit the model with the current filters.")

st.divider()

# ---------------------------------------------------------
# 5. Ethics & Data Limitations Note
# ---------------------------------------------------------
st.subheader("Data Ethics & Limitations")
st.info(
    "**Note on Disputed Territories & Classifications:** The REST Countries dataset includes "
    "territories with varying international recognition and missing ISO3 codes (e.g., Abkhazia), "
    "which are excluded from choropleth map rendering and neighbor-population lookups. Additionally, "
    "broad `region` groupings and static population snapshots can obscure geopolitical nuances and "
    "reflect data staleness; analytical conclusions should therefore be interpreted with these "
    "source limitations in mind."
)
