"""
TimesFM Browser GUI - Interactive time series forecasting.

Usage:
    python app.py

Opens a browser-based interface where you can:
- Upload CSV data or fetch live financial market data (Yahoo Finance)
- Run zero-shot forecasts with TimesFM 2.5
- View interactive charts with prediction intervals
- Ask questions about your data and forecasts
"""

import os
import sys
import json
import tempfile
import traceback
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Add project root to path so we can import timesfm
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# ---------------------------------------------------------------------------
# Globals – model loaded lazily on first forecast
# ---------------------------------------------------------------------------
_model = None
_model_status = "Not loaded"


def _load_model():
    """Load TimesFM model (lazy, first call only)."""
    global _model, _model_status
    if _model is not None:
        return _model

    _model_status = "Loading model... (this may take a minute on first run)"
    try:
        import torch
        import timesfm

        torch.set_float32_matmul_precision("high")
        _model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch"
        )
        _model_status = "Model loaded successfully"
        return _model
    except Exception as e:
        _model_status = f"Failed to load model: {e}"
        raise


def _compile_model(horizon, context):
    """Compile model with given forecast config."""
    import timesfm

    model = _load_model()
    model.compile(
        timesfm.ForecastConfig(
            max_context=context,
            max_horizon=horizon,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )
    return model


# ---------------------------------------------------------------------------
# Financial data fetching via yfinance
# ---------------------------------------------------------------------------
def fetch_financial_data(ticker, period, interval):
    """Fetch financial market data from Yahoo Finance."""
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError(
            "yfinance is not installed. Run: pip install yfinance"
        )

    tick = yf.Ticker(ticker.strip().upper())
    df = tick.history(period=period, interval=interval)
    if df.empty:
        raise ValueError(
            f"No data returned for '{ticker}'. Check the ticker symbol."
        )
    df = df.reset_index()
    # Normalize column name (Date or Datetime depending on interval)
    date_col = [c for c in df.columns if "date" in c.lower() or "datetime" in c.lower()]
    if date_col:
        df = df.rename(columns={date_col[0]: "Date"})
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    return df


def fetch_market_data(ticker, period, interval):
    """Gradio handler: fetch data and return preview + status."""
    try:
        df = fetch_financial_data(ticker, period, interval)
        summary = (
            f"Fetched **{len(df)} rows** for **{ticker.upper()}** "
            f"({period}, {interval} interval)\n\n"
            f"Columns: {', '.join(df.columns.tolist())}\n\n"
            f"Date range: {df['Date'].min()} to {df['Date'].max()}"
        )
        return df, df.head(20), summary
    except Exception as e:
        return None, None, f"Error: {e}"


# ---------------------------------------------------------------------------
# CSV upload handling
# ---------------------------------------------------------------------------
def load_csv(file):
    """Load uploaded CSV and return dataframe + preview."""
    if file is None:
        return None, None, "No file uploaded."
    try:
        df = pd.read_csv(file.name if hasattr(file, "name") else file)
        # Try to parse date columns
        for col in df.columns:
            if "date" in col.lower() or "time" in col.lower():
                try:
                    df[col] = pd.to_datetime(df[col])
                except Exception:
                    pass
        summary = (
            f"Loaded **{len(df)} rows**, **{len(df.columns)} columns**\n\n"
            f"Columns: {', '.join(df.columns.tolist())}"
        )
        return df, df.head(20), summary
    except Exception as e:
        return None, None, f"Error loading CSV: {e}"


# ---------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------
def run_forecast(
    df_state,
    value_column,
    date_column,
    horizon,
    context_length,
    source_label,
):
    """Run TimesFM forecast and return plotly chart + results summary."""
    if df_state is None or (isinstance(df_state, pd.DataFrame) and df_state.empty):
        return None, "No data loaded. Upload a CSV or fetch financial data first."

    df = df_state if isinstance(df_state, pd.DataFrame) else pd.DataFrame(df_state)
    horizon = int(horizon)
    context_length = int(context_length)

    if value_column not in df.columns:
        return None, f"Column '{value_column}' not found. Available: {', '.join(df.columns)}"

    series = df[value_column].dropna().values.astype(float)
    if len(series) < 10:
        return None, "Need at least 10 data points to forecast."

    # Use up to context_length most recent points
    input_series = series[-context_length:]

    try:
        model = _compile_model(horizon, context_length)
        point_forecast, quantile_forecast = model.forecast(
            horizon=horizon, inputs=[input_series]
        )
    except Exception as e:
        return None, f"Forecast error: {e}\n\n{traceback.format_exc()}"

    point = point_forecast[0]  # shape (horizon,)
    quantiles = quantile_forecast[0]  # shape (horizon, 10)
    q10 = quantiles[:, 1]
    q90 = quantiles[:, 9]

    # Build x-axis
    has_dates = False
    if date_column and date_column in df.columns:
        try:
            dates = pd.to_datetime(df[date_column])
            last_date = dates.iloc[-1]
            # Infer frequency
            if len(dates) > 1:
                freq = pd.infer_freq(dates[-20:]) or "D"
            else:
                freq = "D"
            future_dates = pd.date_range(
                start=last_date, periods=horizon + 1, freq=freq
            )[1:]
            x_hist = dates
            x_fore = future_dates
            has_dates = True
        except Exception:
            pass

    if not has_dates:
        x_hist = list(range(len(series)))
        x_fore = list(range(len(series), len(series) + horizon))

    # Build plotly chart
    fig = go.Figure()

    # Historical data
    fig.add_trace(go.Scatter(
        x=x_hist, y=series,
        mode="lines", name="Historical",
        line=dict(color="#3b82f6", width=2),
    ))

    # Forecast
    fig.add_trace(go.Scatter(
        x=x_fore, y=point,
        mode="lines+markers", name="Forecast (median)",
        line=dict(color="#f59e0b", width=2, dash="dash"),
        marker=dict(size=4),
    ))

    # Prediction interval (80%)
    fig.add_trace(go.Scatter(
        x=list(x_fore) + list(reversed(list(x_fore))),
        y=list(q90) + list(reversed(list(q10))),
        fill="toself",
        fillcolor="rgba(245, 158, 11, 0.15)",
        line=dict(color="rgba(245,158,11,0)"),
        name="80% Prediction Interval",
    ))

    fig.update_layout(
        title=f"TimesFM Forecast — {source_label}",
        xaxis_title="Date" if has_dates else "Time Step",
        yaxis_title=value_column,
        template="plotly_dark",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=50, r=30, t=60, b=50),
    )

    # Summary stats
    summary = (
        f"### Forecast Results\n\n"
        f"- **Data points used**: {len(input_series)}\n"
        f"- **Horizon**: {horizon} steps\n"
        f"- **Forecast mean**: {point.mean():.4f}\n"
        f"- **Forecast range**: {point.min():.4f} to {point.max():.4f}\n"
        f"- **80% PI width (avg)**: {(q90 - q10).mean():.4f}\n"
    )

    return fig, summary


# ---------------------------------------------------------------------------
# Q&A about the data
# ---------------------------------------------------------------------------
def answer_question(df_state, question, forecast_summary):
    """Answer questions about the loaded data and forecasts."""
    if df_state is None:
        return "No data loaded yet. Please upload a CSV or fetch financial data first."

    df = df_state if isinstance(df_state, pd.DataFrame) else pd.DataFrame(df_state)
    q = question.lower().strip()

    # Build a data profile for answering
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = df.columns.tolist()

    # Route to different analysis based on question keywords
    try:
        if any(w in q for w in ["columns", "column", "fields", "schema", "structure"]):
            info_lines = []
            for col in all_cols:
                dtype = str(df[col].dtype)
                nulls = df[col].isna().sum()
                info_lines.append(f"- **{col}** ({dtype}) — {nulls} missing values")
            return "### Dataset Columns\n\n" + "\n".join(info_lines)

        if any(w in q for w in ["describe", "summary", "statistics", "stats", "overview"]):
            desc = df[numeric_cols].describe().round(4).to_string()
            return f"### Summary Statistics\n\n```\n{desc}\n```"

        if any(w in q for w in ["missing", "null", "nan", "empty"]):
            missing = df.isna().sum()
            total = len(df)
            lines = [f"- **{col}**: {n} ({n/total*100:.1f}%)" for col, n in missing.items() if n > 0]
            if not lines:
                return "No missing values in the dataset."
            return "### Missing Values\n\n" + "\n".join(lines)

        if any(w in q for w in ["correlation", "correlate", "corr", "relationship"]):
            if len(numeric_cols) < 2:
                return "Need at least 2 numeric columns for correlation analysis."
            corr = df[numeric_cols].corr().round(3).to_string()
            return f"### Correlation Matrix\n\n```\n{corr}\n```"

        if any(w in q for w in ["trend", "direction", "going up", "going down", "increasing", "decreasing"]):
            results = []
            for col in numeric_cols[:5]:
                vals = df[col].dropna().values
                if len(vals) < 2:
                    continue
                first_half = vals[:len(vals)//2].mean()
                second_half = vals[len(vals)//2:].mean()
                change = ((second_half - first_half) / abs(first_half) * 100) if first_half != 0 else 0
                direction = "upward" if change > 1 else "downward" if change < -1 else "flat"
                results.append(f"- **{col}**: {direction} trend ({change:+.1f}%)")
            return "### Trend Analysis\n\n" + "\n".join(results) if results else "No numeric data to analyze trends."

        if any(w in q for w in ["volatile", "volatility", "risk", "std", "deviation"]):
            results = []
            for col in numeric_cols[:5]:
                vals = df[col].dropna().values
                if len(vals) < 2:
                    continue
                daily_returns = np.diff(vals) / vals[:-1]
                vol = np.std(daily_returns) * 100
                results.append(f"- **{col}**: volatility = {vol:.2f}% (per-step std of returns)")
            return "### Volatility Analysis\n\n" + "\n".join(results) if results else "No numeric data."

        if any(w in q for w in ["min", "max", "high", "low", "peak", "bottom", "extreme"]):
            results = []
            for col in numeric_cols[:5]:
                vals = df[col].dropna()
                results.append(
                    f"- **{col}**: min={vals.min():.4f}, max={vals.max():.4f}, "
                    f"range={vals.max()-vals.min():.4f}"
                )
            return "### Extremes\n\n" + "\n".join(results)

        if any(w in q for w in ["rows", "size", "length", "count", "how many", "shape"]):
            return f"Dataset has **{len(df)} rows** and **{len(df.columns)} columns**."

        if any(w in q for w in ["forecast", "prediction", "predict"]) and forecast_summary:
            return f"### Latest Forecast Info\n\n{forecast_summary}"

        if any(w in q for w in ["latest", "recent", "last", "current", "now"]):
            last_row = df.iloc[-1]
            lines = [f"- **{col}**: {last_row[col]}" for col in all_cols]
            return "### Most Recent Data Point\n\n" + "\n".join(lines)

        if any(w in q for w in ["first", "earliest", "start", "beginning"]):
            first_row = df.iloc[0]
            lines = [f"- **{col}**: {first_row[col]}" for col in all_cols]
            return "### First Data Point\n\n" + "\n".join(lines)

        # Default: give a general overview
        desc = df[numeric_cols].describe().round(4).to_string() if numeric_cols else "No numeric columns."
        return (
            f"### Data Overview\n\n"
            f"- **Rows**: {len(df)}\n"
            f"- **Columns**: {', '.join(all_cols)}\n"
            f"- **Numeric columns**: {', '.join(numeric_cols)}\n\n"
            f"**Try asking about**: columns, summary stats, trends, volatility, "
            f"correlations, missing values, min/max, latest values, or forecast results.\n\n"
            f"```\n{desc}\n```"
        )

    except Exception as e:
        return f"Error analyzing data: {e}"


# ---------------------------------------------------------------------------
# Helper: get column choices from dataframe
# ---------------------------------------------------------------------------
def update_column_choices(df_state):
    """Return column lists for dropdowns when data changes."""
    if df_state is None:
        return gr.update(choices=[], value=None), gr.update(choices=[], value=None)

    df = df_state if isinstance(df_state, pd.DataFrame) else pd.DataFrame(df_state)
    all_cols = df.columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    date_cols = [c for c in all_cols if "date" in c.lower() or "time" in c.lower()]

    # Default value column: prefer Close for financial data, else first numeric
    default_value = "Close" if "Close" in numeric_cols else (numeric_cols[0] if numeric_cols else None)
    default_date = date_cols[0] if date_cols else None

    return (
        gr.update(choices=numeric_cols, value=default_value),
        gr.update(choices=all_cols, value=default_date),
    )


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
def create_app():
    """Build and return the Gradio app."""

    with gr.Blocks(
        title="TimesFM Forecaster",
        theme=gr.themes.Soft(
            primary_hue="amber",
            secondary_hue="blue",
        ),
        css="""
        .main-title { text-align: center; margin-bottom: 0.5em; }
        .subtitle { text-align: center; color: #888; margin-top: 0; }
        """,
    ) as app:

        # Shared state
        df_state = gr.State(None)
        forecast_summary_state = gr.State("")

        # Header
        gr.Markdown(
            "# TimesFM Forecaster",
            elem_classes=["main-title"],
        )
        gr.Markdown(
            "Zero-shot time series forecasting with Google's TimesFM 2.5 foundation model",
            elem_classes=["subtitle"],
        )

        with gr.Tabs():
            # ---- Tab 1: Data Source ----
            with gr.Tab("1. Load Data", id="data"):
                with gr.Tabs():
                    # Sub-tab: Financial data
                    with gr.Tab("Financial Markets (Yahoo Finance)"):
                        gr.Markdown("Fetch live market data — stocks, crypto, ETFs, indices, forex.")
                        with gr.Row():
                            ticker_input = gr.Textbox(
                                label="Ticker Symbol",
                                placeholder="e.g. AAPL, MSFT, BTC-USD, ^GSPC, EURUSD=X",
                                value="AAPL",
                                scale=2,
                            )
                            period_input = gr.Dropdown(
                                label="Period",
                                choices=["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"],
                                value="1y",
                                scale=1,
                            )
                            interval_input = gr.Dropdown(
                                label="Interval",
                                choices=["1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d", "1wk", "1mo", "3mo"],
                                value="1d",
                                scale=1,
                            )
                        fetch_btn = gr.Button("Fetch Market Data", variant="primary")
                        market_status = gr.Markdown("")

                    # Sub-tab: CSV upload
                    with gr.Tab("Upload CSV"):
                        gr.Markdown("Upload any CSV with a numeric column to forecast.")
                        csv_upload = gr.File(label="Upload CSV", file_types=[".csv"])
                        upload_btn = gr.Button("Load CSV", variant="primary")
                        upload_status = gr.Markdown("")

                # Data preview
                data_preview = gr.Dataframe(label="Data Preview", interactive=False)

            # ---- Tab 2: Forecast ----
            with gr.Tab("2. Forecast", id="forecast"):
                with gr.Row():
                    with gr.Column(scale=1):
                        value_col = gr.Dropdown(label="Value Column (to forecast)", choices=[], interactive=True)
                        date_col = gr.Dropdown(label="Date Column (optional, for x-axis)", choices=[], interactive=True)
                        horizon_slider = gr.Slider(
                            minimum=1, maximum=512, value=30, step=1,
                            label="Forecast Horizon (steps ahead)",
                        )
                        context_slider = gr.Slider(
                            minimum=32, maximum=4096, value=1024, step=32,
                            label="Context Window (historical points to use)",
                        )
                        source_label = gr.Textbox(label="Chart Title Label", value="", placeholder="e.g. AAPL Close Price")
                        forecast_btn = gr.Button("Run Forecast", variant="primary", size="lg")

                    with gr.Column(scale=3):
                        forecast_plot = gr.Plot(label="Forecast Chart")
                        forecast_info = gr.Markdown("")

            # ---- Tab 3: Ask Questions ----
            with gr.Tab("3. Ask Questions", id="qa"):
                gr.Markdown(
                    "Ask questions about your loaded data and forecast results. "
                    "Examples: *What are the trends?*, *Show volatility*, *What's the latest value?*, *Describe the data*"
                )
                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="e.g. What is the trend? Show me summary statistics. How volatile is this data?",
                    lines=2,
                )
                ask_btn = gr.Button("Ask", variant="primary")
                answer_output = gr.Markdown("")

                gr.Markdown("### Quick Questions")
                with gr.Row():
                    q_summary = gr.Button("Summary Stats")
                    q_trend = gr.Button("Trend Analysis")
                    q_volatility = gr.Button("Volatility")
                    q_correlation = gr.Button("Correlations")
                    q_missing = gr.Button("Missing Values")
                    q_latest = gr.Button("Latest Values")

        # ---- Wire up events ----

        # Fetch financial data
        def on_fetch(ticker, period, interval):
            df, preview, status = fetch_market_data(ticker, period, interval)
            return df, preview, status

        fetch_btn.click(
            fn=on_fetch,
            inputs=[ticker_input, period_input, interval_input],
            outputs=[df_state, data_preview, market_status],
        ).then(
            fn=update_column_choices,
            inputs=[df_state],
            outputs=[value_col, date_col],
        )

        # Upload CSV
        def on_upload(file):
            df, preview, status = load_csv(file)
            return df, preview, status

        upload_btn.click(
            fn=on_upload,
            inputs=[csv_upload],
            outputs=[df_state, data_preview, upload_status],
        ).then(
            fn=update_column_choices,
            inputs=[df_state],
            outputs=[value_col, date_col],
        )

        # Run forecast
        def on_forecast(df, val_col, dt_col, horizon, context, label):
            fig, summary = run_forecast(df, val_col, dt_col, horizon, context, label or val_col)
            return fig, summary, summary

        forecast_btn.click(
            fn=on_forecast,
            inputs=[df_state, value_col, date_col, horizon_slider, context_slider, source_label],
            outputs=[forecast_plot, forecast_info, forecast_summary_state],
        )

        # Ask questions
        def on_ask(df, question, fsummary):
            return answer_question(df, question, fsummary)

        ask_btn.click(
            fn=on_ask,
            inputs=[df_state, question_input, forecast_summary_state],
            outputs=[answer_output],
        )

        # Quick question buttons
        for btn, q_text in [
            (q_summary, "Show summary statistics"),
            (q_trend, "What are the trends?"),
            (q_volatility, "Show volatility analysis"),
            (q_correlation, "Show correlations"),
            (q_missing, "Are there missing values?"),
            (q_latest, "Show latest values"),
        ]:
            btn.click(
                fn=on_ask,
                inputs=[df_state, gr.State(q_text), forecast_summary_state],
                outputs=[answer_output],
            )

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  TimesFM Forecaster — Browser GUI")
    print("  Model will be downloaded on first forecast (~800 MB)")
    print("=" * 60)
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
    )
