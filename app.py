
import streamlit as st
import pandas as pd
from prophet import Prophet
import plotly.express as px
import numpy as np

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="AI Forecast Dashboard",
    layout="wide"
)

# -----------------------------------
# TITLE
# -----------------------------------

st.title("📈 AI Sales Forecast Dashboard")

st.write(
    "Upload any CSV or Excel dataset and forecast future trends."
)

# -----------------------------------
# FILE UPLOAD
# -----------------------------------

uploaded_file = st.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx"]
)

# -----------------------------------
# MAIN APP
# -----------------------------------

if uploaded_file is not None:

    try:

        # -----------------------------------
        # READ FILE
        # -----------------------------------

        if uploaded_file.name.endswith(".csv"):

            df = pd.read_csv(
                uploaded_file
            )

        else:

            df = pd.read_excel(
                uploaded_file
            )

        # -----------------------------------
        # SHOW ORIGINAL DATA
        # -----------------------------------

        st.subheader(
            "📄 Original Dataset"
        )

        st.dataframe(df)

        # -----------------------------------
        # CLEAN COLUMN NAMES
        # -----------------------------------

        df.columns = [
            str(col).strip().lower()
            for col in df.columns
        ]

        # -----------------------------------
        # AUTO DETECT DATE COLUMN
        # -----------------------------------

        date_col = None

        for col in df.columns:

            try:

                converted = pd.to_datetime(
                    df[col],
                    errors='coerce'
                )

                valid_dates = converted.notna().sum()

                if valid_dates > len(df) * 0.5:

                    date_col = col
                    break

            except:
                pass

        # -----------------------------------
        # HANDLE NO DATE COLUMN
        # -----------------------------------

        if date_col is None:

            st.warning(
                "No date column found. Using generated dates."
            )

            df['generated_date'] = pd.date_range(
                start='2023-01-01',
                periods=len(df),
                freq='D'
            )

            date_col = 'generated_date'

        # -----------------------------------
        # FIND NUMERIC COLUMNS
        # -----------------------------------

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        # -----------------------------------
        # VALIDATE NUMERIC COLUMNS
        # -----------------------------------

        if len(numeric_columns) == 0:

            st.error(
                "No numeric columns found."
            )

        else:

            # -----------------------------------
            # USER SELECT COLUMN
            # -----------------------------------

            target_col = st.selectbox(
                "📊 Select Column To Forecast",
                numeric_columns
            )

            st.write(
                "Detected Date Column:",
                date_col
            )

            st.write(
                "Selected Forecast Column:",
                target_col
            )

            # -----------------------------------
            # CREATE FORECAST DATAFRAME
            # -----------------------------------

            forecast_df = df[
                [date_col, target_col]
            ].copy()

            forecast_df.columns = [
                'ds',
                'y'
            ]

            # -----------------------------------
            # CONVERT DATE
            # -----------------------------------

            forecast_df['ds'] = pd.to_datetime(
                forecast_df['ds'],
                errors='coerce'
            )

            # -----------------------------------
            # CONVERT NUMERIC
            # -----------------------------------

            forecast_df['y'] = pd.to_numeric(
                forecast_df['y'],
                errors='coerce'
            )

            # -----------------------------------
            # REMOVE INVALID VALUES
            # -----------------------------------

            forecast_df = forecast_df.dropna()

            # Remove negative values
            forecast_df = forecast_df[
                forecast_df['y'] >= 0
            ]

            # Sort by date
            forecast_df = forecast_df.sort_values(
                'ds'
            )

            # -----------------------------------
            # GROUP MONTHLY
            # -----------------------------------

            forecast_df = forecast_df.groupby(
                pd.Grouper(
                    key='ds',
                    freq='ME'
                )
            )['y'].sum().reset_index()

            # -----------------------------------
            # SHOW CLEAN DATA
            # -----------------------------------

            st.subheader(
                "📊 Forecast Dataset"
            )

            st.dataframe(
                forecast_df
            )

            # -----------------------------------
            # CHECK DATA SIZE
            # -----------------------------------

            if len(forecast_df) < 2:

                st.error(
                    "Not enough valid data for forecasting."
                )

            else:

                # -----------------------------------
                # TRAIN MODEL
                # -----------------------------------

                model = Prophet(
                    yearly_seasonality=True,
                    weekly_seasonality=False,
                    daily_seasonality=False,
                    changepoint_prior_scale=0.1
                )

                model.fit(
                    forecast_df
                )

                # -----------------------------------
                # CREATE FUTURE DATES
                # -----------------------------------

                future = model.make_future_dataframe(
                    periods=6,
                    freq='ME'
                )

                # -----------------------------------
                # PREDICT
                # -----------------------------------

                forecast = model.predict(
                    future
                )

                # -----------------------------------
                # FORECAST CHART
                # -----------------------------------

                st.subheader(
                    "📈 Forecast Chart"
                )

                fig = px.line(
                    forecast,
                    x='ds',
                    y='yhat',
                    title='Future Forecast Prediction'
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # -----------------------------------
                # FUTURE PREDICTIONS
                # -----------------------------------

                st.subheader(
                    "📅 Future Predictions"
                )

                result = forecast[
                    ['ds', 'yhat']
                ].tail(6)

                result.columns = [
                    'Date',
                    'Predicted Value'
                ]

                st.dataframe(
                    result
                )

                # -----------------------------------
                # PREDICTED GROWTH
                # -----------------------------------

                st.subheader(
                    "💡 Predicted Growth"
                )

                current_value = float(
                    abs(
                        forecast['yhat'].iloc[-7]
                    )
                )

                future_value = float(
                    abs(
                        forecast['yhat'].iloc[-1]
                    )
                )

                # Prevent divide by zero
                if current_value <= 0:

                    growth = 0

                else:

                    growth = (
                        (
                            future_value
                            - current_value
                        )
                        / current_value
                    ) * 100

                # -----------------------------------
                # SHOW METRICS
                # -----------------------------------

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Current Value",
                    f"{current_value:.2f}"
                )

                col2.metric(
                    "Future Value",
                    f"{future_value:.2f}"
                )

                col3.metric(
                    "Growth %",
                    f"{growth:.2f}%"
                )

                # -----------------------------------
                # SHOW MESSAGE
                # -----------------------------------

                if growth > 0:

                    st.success(
                        f"📈 Expected Growth: {growth:.2f}%"
                    )

                elif growth < 0:

                    st.error(
                        f"📉 Expected Decline: {growth:.2f}%"
                    )

                else:

                    st.info(
                        "No major growth predicted."
                    )

    except Exception as e:

        st.error(
            f"Error: {e}"
        )

else:

    st.info(
        "Please upload CSV or Excel dataset."
    )
