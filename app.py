
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


def read_predictions(uploaded_file):
    df = pd.read_csv(uploaded_file)

    if "predicted_price" not in df.columns:
        raise ValueError("CSV must contain 'predicted_price' column")

    prices = pd.to_numeric(df["predicted_price"], errors="coerce")

    if prices.empty:
        raise ValueError("CSV contains no predictions")

    if prices.isna().any() or not np.isfinite(prices).all():
        raise ValueError("Predictions must contain only finite numeric values")

    return prices.to_numpy()


def get_summary(values):
    return {
        "Objects": len(values),
        "Mean": round(float(np.mean(values)), 2),
        "Median": round(float(np.median(values)), 2),
        "Std": round(float(np.std(values)), 2),
        "90th percentile": round(float(np.percentile(values, 90)), 2),
        "Min": round(float(np.min(values)), 2),
        "Max": round(float(np.max(values)), 2),
    }


st.set_page_config(
    page_title="Airbnb Price Monitor",
    page_icon="🏠",
    layout="wide"
)

st.title("Airbnb Price Monitor")
st.write("Compare predicted listing prices between two samples.")

col1, col2 = st.columns(2)

with col1:
    baseline_file = st.file_uploader(
        "Baseline sample",
        type="csv"
    )

with col2:
    new_file = st.file_uploader(
        "New sample",
        type="csv"
    )


if baseline_file is None or new_file is None:
    st.info("Upload both CSV files to start the analysis.")
    st.stop()


try:
    baseline = read_predictions(baseline_file)
    new_sample = read_predictions(new_file)
except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
    st.error(str(error))
    st.stop()


st.subheader("Summary statistics")

summary = pd.DataFrame([
    {"Sample": "Baseline", **get_summary(baseline)},
    {"Sample": "New sample", **get_summary(new_sample)},
])

st.dataframe(summary, hide_index=True)


st.subheader("Prediction distributions")

bins = np.histogram_bin_edges(
    np.concatenate([baseline, new_sample]),
    bins="auto"
)

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    baseline,
    bins=bins,
    alpha=0.5,
    density=True,
    label="Baseline"
)

ax.hist(
    new_sample,
    bins=bins,
    alpha=0.5,
    density=True,
    label="New sample"
)

ax.set_title("Distribution of predicted prices")
ax.set_xlabel("Predicted price")
ax.set_ylabel("Density")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
st.pyplot(fig, width="stretch")
plt.close(fig)


st.subheader("Boxplot comparison")

fig, ax = plt.subplots(figsize=(8, 4))

ax.boxplot(
    [baseline, new_sample],
    tick_labels=["Baseline", "New sample"],
    showmeans=True
)

ax.set_title("Predicted price comparison")
ax.set_ylabel("Predicted price")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
st.pyplot(fig, width="stretch")
plt.close(fig)
