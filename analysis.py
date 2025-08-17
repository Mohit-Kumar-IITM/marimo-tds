# marimo notebook
# Save as: interactive_analysis.py
# Author email: 23f2005559@ds.study.iitm.ac.in

import marimo as mo

app = mo.App()


# Cell 1: Imports & UI setup
# Data flow: Exposes numpy, pandas, and a slider widget (`noise_slider`) for downstream cells.
@app.cell
def _(mo):
    import numpy as np
    import pandas as pd

    # Interactive control: noise level (σ) affects synthetic target generation in Cell 4.
    noise_slider = mo.ui.slider(0.0, 2.0, value=0.5, step=0.1, label="Noise σ")

    noise_slider  # show the widget in the UI
    return np, pd, noise_slider


# Cell 2: Create a synthetic dataset
# Data flow: Provides `df` to modeling/visualization cells. Depends on numpy & pandas from Cell 1.
@app.cell
def _(np, pd):
    rng = np.random.default_rng(42)
    n = 250
    x = rng.uniform(-3, 3, size=n)
    z = rng.normal(0, 1, size=n)
    df = pd.DataFrame({"x": x, "z": z})
    # a binned version of z for coloring in plots
    df["z_bin"] = pd.qcut(df["z"], q=4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    df.head()  # preview in notebook
    return df


# Cell 3: Dynamic markdown reacting to the slider
# Data flow: Reads `noise_slider.value` and renders explanatory text for the current state.
@app.cell
def _(mo, noise_slider):
    mo.md(
        f"""
### Interactive Noise Control
Current noise level **σ = {noise_slider.value:.2f}**.

Use the slider above to adjust the stochastic noise added to the target `y`.  
This will **change the spread** of points around the regression line in the scatter plot below.
"""
    )


# Cell 4: Generate target variable y based on slider-controlled noise
# Data flow: Consumes `df` (Cell 2) and `noise_slider` (Cell 1); produces `df2` for plotting/stats.
@app.cell
def _(df, np, noise_slider):
    rng = np.random.default_rng(123)
    sigma = float(noise_slider.value)
    # Linear relation with controllable Gaussian noise
    y = 2.5 * df["x"] - 1.2 * df["z"] + rng.normal(0.0, sigma, size=len(df))
    df2 = df.assign(y=y)
    df2.head()
    return df2, sigma


# Cell 5: Visualization
# Data flow: Plots depend on `df2` from Cell 4 (which itself depends on `df` and `noise_slider`).
@app.cell
def _(df2, mo, sigma):
    import plotly.express as px

    fig = px.scatter(
        df2,
        x="x",
        y="y",
        color="z_bin",
        color_discrete_sequence=px.colors.sequential.Viridis,
        opacity=0.85,
        title=f"y vs x with noise σ = {sigma:.2f}",
        labels={"x": "Feature x", "y": "Target y", "z_bin": "z quartile"},
    )
    # Add an OLS trendline overlay using plotly's built-in functionality
    # (recompute to include a trendline figure)
    fig_trend = px.scatter(
        df2,
        x="x",
        y="y",
        color="z_bin",
        color_discrete_sequence=px.colors.sequential.Viridis,
        opacity=0.6,
        trendline="ols",
        labels={"x": "Feature x", "y": "Target y", "z_bin": "z quartile"},
        title=f"y vs x with OLS trendline (σ = {sigma:.2f})",
    )

    mo.hstack([fig, fig_trend])


# Cell 6: Summary stats that update with the slider
# Data flow: Reads `df2` from Cell 4 and renders live stats that change with noise.
@app.cell
def _(df2, mo, sigma):
    import numpy as np

    corr_x_y = float(np.corrcoef(df2["x"], df2["y"])[0, 1])
    corr_z_y = float(np.corrcoef(df2["z"], df2["y"])[0, 1])

    mo.md(
        f"""
**Live Summary (σ = {sigma:.2f})**

- Correlation **corr(x, y)**: `{corr_x_y:.3f}`
- Correlation **corr(z, y)**: `{corr_z_y:.3f}`

As σ increases, noise dominates and these correlations tend to **shrink in magnitude**.
"""
    )


# Cell 7: Documentation of data flow (self-documenting notebook)
# Data flow: Static markdown that documents dependencies between cells.
@app.cell
def _(mo):
    mo.md(
        """
## Data Flow Documentation

- **Cell 1** defines imports and the **`noise_slider`** widget.
- **Cell 2** creates the base DataFrame **`df`**.
- **Cell 3** renders **dynamic markdown** based on **`noise_slider.value`**.
- **Cell 4** uses **`df`** and **`noise_slider`** to compute **`df2`** (adds target `y`).
- **Cell 5** plots **`df2`**, reflecting the current noise level.
- **Cell 6** computes **live correlations** from **`df2`** and renders them as markdown.
- **Cell 7** (this cell) documents the **dependencies** and **data flow**.
"""
    )


if __name__ == "__main__":
    app.run()
