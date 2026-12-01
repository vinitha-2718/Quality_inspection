import os
import pandas as pd
import streamlit as st

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Automated Inspection Telemetry",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PATHS SETUP
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "inspection_logs", "quality_report.csv")

# Sidebar Controls
st.sidebar.header("Dashboard Settings")
auto_refresh = st.sidebar.checkbox("Enable Live Auto-Refresh", value=True)
refresh_rate = st.sidebar.slider("Refresh Interval (seconds)", min_value=1, max_value=10, value=2)

if st.sidebar.button("Manual Refresh"):
    st.rerun()

# ==========================================
# 3. DATA LOADING
# ==========================================
def load_inspection_data():
    if not os.path.exists(CSV_FILE):
        return pd.DataFrame(columns=[
            "Timestamp", "Item_ID", "Classification", 
            "Confidence", "Solidity", "Defect_Override", "Image_Path"
        ])
    try:
        df = pd.read_csv(CSV_FILE)
        return df
    except Exception as e:
        st.sidebar.error(f"Error reading CSV: {e}")
        return pd.DataFrame()

df = load_inspection_data()

# ==========================================
# 4. MAIN INTERFACE & METRICS
# ==========================================
st.title("🎯 Real-Time Quality Inspection & Defect Dashboard")
st.markdown("Live defect logging, geometric solidity metrics, and physical diverter telemetry.")

if df.empty or len(df) == 0:
    st.warning("⚠️ No inspection records detected in `inspection_logs/quality_report.csv` yet.")
    st.info("Keep `live_sorting.py` running and present an object to the camera.")
else:
    # Metric Calculations
    total_inspected = len(df)
    color_defects = df["Classification"].astype(str).str.contains("color|colour", case=False, na=False).sum()
    shape_defects = df["Classification"].astype(str).str.contains("shape", case=False, na=False).sum()
    approved_items = total_inspected - (color_defects + shape_defects)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Inspected", f"{total_inspected}")
    col2.metric("Approved (Passed)", f"{approved_items}")
    col3.metric("Color Defects", f"{color_defects}")
    col4.metric("Shape Defects", f"{shape_defects}")

    st.markdown("---")

    # ==========================================
    # 5. CHARTS & RECENT CAPTURES
    # ==========================================
    chart_col1, chart_col2 = st.columns([1, 2])

    with chart_col1:
        st.subheader("Classification Distribution")
        class_counts = df["Classification"].value_counts()
        st.bar_chart(class_counts)

    with chart_col2:
        st.subheader("Confidence Score Trends")
        if "Confidence" in df.columns:
            df["Confidence_Numeric"] = pd.to_numeric(df["Confidence"], errors="coerce")
            st.line_chart(df[["Confidence_Numeric"]].dropna())

    st.markdown("---")

    st.subheader("Latest Defect Captures & Records")
    log_col, img_col = st.columns([3, 2])

    with log_col:
        st.markdown("##### Recent Inspection Table (Latest First)")
        st.dataframe(df.iloc[::-1].head(15))

    with img_col:
        st.markdown("##### Most Recent Defect Capture")
        latest_record = df.iloc[-1]
        img_path = latest_record.get("Image_Path", None)

        if img_path and os.path.exists(str(img_path)):
            st.image(str(img_path), caption=f"Item #{latest_record.get('Item_ID')} | {latest_record.get('Classification')}")
        else:
            st.info("No defect capture image available.")

# ==========================================
# 6. AUTO-REFRESH TRIGGER (AT THE VERY END)
# ==========================================
# Rendering happens first; sleep and rerun only after the whole page is drawn
if auto_refresh:
    import time
    time.sleep(refresh_rate)
    st.rerun()