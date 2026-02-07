import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from fpdf import FPDF
import tempfile
import os

# -----------------------------
# Helpers
# -----------------------------
def safe_text(text):
    return str(text).encode("latin-1", "ignore").decode("latin-1")

def simulate_role(user_id: str) -> str:
    user_id = str(user_id)
    if user_id.endswith(("1", "2")):
        return "HR"
    elif user_id.endswith(("3", "4")):
        return "Finance"
    elif user_id.endswith(("5", "6")):
        return "IT"
    else:
        return "Engineering"

def validate_columns(df: pd.DataFrame, required_cols: list[str], name: str) -> bool:
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(f"{name} is missing required columns: {missing}")
        return False
    return True

def parse_dates(df: pd.DataFrame, col="date", shift_years=15) -> pd.DataFrame:
    df = df.copy()
    df[col] = pd.to_datetime(df[col], errors="coerce")
    df = df.dropna(subset=[col])
    df[col] = df[col] + pd.DateOffset(years=shift_years)
    return df

def read_uploaded_csv(uploaded_file, name: str) -> pd.DataFrame:
    try:
        return pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Failed to read {name}: {e}")
        st.stop()

def try_reduce_file_df(file_df: pd.DataFrame) -> pd.DataFrame:
    """
    If file.csv contains huge text/content columns, we only keep metadata columns
    that are needed for behaviour analysis + user investigation.
    """
    # Common useful columns (keep what exists)
    keep_priority = ["date", "user", "pc", "filename", "file", "path", "activity", "action"]
    existing = [c for c in keep_priority if c in file_df.columns]

    # Must keep at least date+user
    if "date" in file_df.columns and "user" in file_df.columns:
        if len(existing) >= 2:
            return file_df[existing].copy()
        else:
            return file_df[["date", "user"]].copy()

    return file_df.copy()

# -----------------------------
# App config
# -----------------------------
st.set_page_config(page_title="Insider Threat Detection", layout="wide")

# -----------------------------
# Simple Login (Session-Based)
# -----------------------------
AUTH_USERS = {
    "analyst": "analyst123",
    "admin": "admin123",
}

def do_logout():
    for k in ["authenticated", "auth_user"]:
        if k in st.session_state:
            del st.session_state[k]
    st.rerun()

def login_gate():
    # Already logged in
    if st.session_state.get("authenticated", False):
        return True

    # Login screen (centered)
    st.markdown("## 🔐 Secure Access Login")
    st.caption("Please sign in before uploading datasets or viewing the dashboard.")

    # Center the login form
    left, mid, right = st.columns([1, 1.2, 1])
    with mid:
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username").strip().lower()
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", type="primary")

        if submitted:
            if username in AUTH_USERS and password == AUTH_USERS[username]:
                st.session_state["authenticated"] = True
                st.session_state["auth_user"] = username
                st.success("Login successful.")
                st.rerun()
            else:
                st.error("Invalid username or password.")

    # Stop the app here until logged in
    st.stop()

# Gate everything
login_gate()

# Optional: show logged-in status + logout
with st.sidebar:
    st.success(f"Logged in as: {st.session_state.get('auth_user','user')}")
    if st.button("Logout"):
        do_logout()


st.title("Insider Threat Detection System")
st.markdown(
    "This dashboard analyzes insider threat behavior using **rule-based scoring** and "
    "**machine learning anomaly detection (Isolation Forest)**."
)
st.caption("Company working hours: 9:00 AM – 6:00 PM (Mon–Fri)")

# -----------------------------
# Main Page: Data ingestion (CENTER)
# -----------------------------
st.subheader("Data Ingestion (Upload CSV)")
st.caption("Upload all 3 datasets, then click **Load Data**. (File access can be file.csv or file_clean.csv)")

up1, up2, up3 = st.columns(3)
with up1:
    uploaded_logon = st.file_uploader("Logon Dataset", type=["csv"], key="up_logon")
with up2:
    uploaded_device = st.file_uploader("Device Dataset", type=["csv"], key="up_device")
with up3:
    uploaded_file = st.file_uploader("File Dataset (file.csv / file_clean.csv)", type=["csv"], key="up_file")

b1, b2, _ = st.columns([1, 1, 6])
with b1:
    load_clicked = st.button("Load Data", type="primary")
with b2:
    reset_clicked = st.button("Reset")

if reset_clicked:
    for k in ["data_ready", "logon_df", "device_df", "file_df"]:
        if k in st.session_state:
            del st.session_state[k]
    st.rerun()

if load_clicked:
    if not (uploaded_logon and uploaded_device and uploaded_file):
        st.error("Please upload all 3 datasets (Logon, Device, File).")
        st.stop()

    logon_df = read_uploaded_csv(uploaded_logon, "Logon dataset")
    device_df = read_uploaded_csv(uploaded_device, "Device dataset")
    file_df = read_uploaded_csv(uploaded_file, "File dataset")

    if logon_df.empty or device_df.empty or file_df.empty:
        st.error("One or more uploaded datasets are empty. Please upload valid CSV files.")
        st.stop()

    if not validate_columns(logon_df, ["user", "date"], "Logon dataset"):
        st.stop()
    if not validate_columns(device_df, ["user", "date"], "Device dataset"):
        st.stop()
    if not validate_columns(file_df, ["user", "date"], "File dataset"):
        st.stop()

    file_df = try_reduce_file_df(file_df)

    st.session_state["logon_df"] = logon_df
    st.session_state["device_df"] = device_df
    st.session_state["file_df"] = file_df
    st.session_state["data_ready"] = True

    st.success("Datasets loaded successfully. Dashboard is ready.")
    st.rerun()

if "data_ready" not in st.session_state:
    st.info("Upload the 3 CSV datasets above and click **Load Data** to begin.")
    st.stop()

# -----------------------------
# Load data from session
# -----------------------------
logon = st.session_state["logon_df"].copy()
device = st.session_state["device_df"].copy()
file = st.session_state["file_df"].copy()

# Parse dates + shift for presentation consistency
logon = parse_dates(logon, "date", shift_years=15)
device = parse_dates(device, "date", shift_years=15)
file = parse_dates(file, "date", shift_years=15)

# Add role (simulated)
logon["role"] = logon["user"].apply(simulate_role)

# -----------------------------
# Sidebar: Filters
# -----------------------------
st.sidebar.header("Filters")
selected_role = st.sidebar.selectbox("Filter by user role (simulated):", ["All", "HR", "Finance", "IT", "Engineering"])
search_user = st.sidebar.text_input("Search specific user ID (optional)")

def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if selected_role != "All" and "role" in out.columns:
        out = out[out["role"] == selected_role]
    if search_user:
        out = out[out["user"].astype(str).str.contains(search_user.upper(), na=False)]
    return out

# -----------------------------
# Pre-compute (so tab order doesn't break final_df)
# -----------------------------
# --- Rule-based scoring ---
logon["hour"] = logon["date"].dt.hour
logon["day"] = logon["date"].dt.dayofweek

after_hours = logon[(logon["hour"] < 9) | (logon["hour"] > 18)]
weekend_logins = logon[logon["day"] >= 5]

usb_activity = device.groupby(["user", device["date"].dt.date]).size()
frequent_usb_users = usb_activity[usb_activity > 3].reset_index().groupby("user").size() * 30

file_activity = file.groupby(["user", file["date"].dt.date]).size()
frequent_file_copy = file_activity[file_activity > 10].reset_index().groupby("user").size() * 40

after_hours_score = after_hours.groupby("user").size() * 20
weekend_score = weekend_logins.groupby("user").size() * 30

scoring_df = pd.DataFrame({
    "after_hours_score": after_hours_score,
    "weekend_score": weekend_score,
    "usb_score": frequent_usb_users,
    "file_score": frequent_file_copy
}).fillna(0)

scoring_df["total_score"] = scoring_df.sum(axis=1)
scoring_df = scoring_df[scoring_df["total_score"] > 0]

# Severity (dynamic thresholds)
if not scoring_df.empty:
    q75 = scoring_df["total_score"].quantile(0.75)
    q50 = scoring_df["total_score"].quantile(0.50)
else:
    q75, q50 = 0, 0

def assign_severity(score):
    if score >= q75:
        return "High"
    elif score >= q50:
        return "Medium"
    else:
        return "Low"

scoring_df["severity"] = scoring_df["total_score"].apply(assign_severity)
scoring_df = scoring_df.reset_index().rename(columns={"index": "user"})
scoring_df["role"] = scoring_df["user"].apply(simulate_role)

# --- ML anomaly detection (Isolation Forest) ---
# A) Logon anomalies (per event)
le1 = LabelEncoder()
logon["user_encoded"] = le1.fit_transform(logon["user"].astype(str))
X_logon = logon[["user_encoded", "hour", "day"]]
logon["logon_anomaly"] = IsolationForest(contamination=0.01, random_state=42).fit_predict(X_logon)

logon_anomaly_summary = logon[logon["logon_anomaly"] == -1]["user"].value_counts().reset_index()
logon_anomaly_summary.columns = ["user", "logon_anomaly_count"]

# B) USB/File anomalies (per user)
usb_counts = device.groupby("user").size().reset_index(name="usb_count")
file_counts = file.groupby("user").size().reset_index(name="file_count")

features_df = pd.DataFrame(logon[["user"]].drop_duplicates())
features_df = features_df.merge(usb_counts, on="user", how="left")
features_df = features_df.merge(file_counts, on="user", how="left")
features_df = features_df.fillna(0)

le2 = LabelEncoder()
features_df["user_encoded"] = le2.fit_transform(features_df["user"].astype(str))
X_features = features_df[["user_encoded", "usb_count", "file_count"]]
features_df["usbfile_anomaly"] = IsolationForest(contamination=0.01, random_state=42).fit_predict(X_features)

usbfile_anomaly_summary = features_df[features_df["usbfile_anomaly"] == -1]["user"].value_counts().reset_index()
usbfile_anomaly_summary.columns = ["user", "usbfile_anomaly_flag"]

anomaly_summary = pd.merge(logon_anomaly_summary, usbfile_anomaly_summary, on="user", how="outer").fillna(0)
anomaly_summary["logon_anomaly_count"] = anomaly_summary["logon_anomaly_count"].astype(int)
anomaly_summary["usbfile_anomaly_flag"] = anomaly_summary["usbfile_anomaly_flag"].astype(int)

# --- Combined risk ---
combined = pd.merge(scoring_df, anomaly_summary, on="user", how="left").fillna(0)
combined["logon_anomaly_count"] = combined["logon_anomaly_count"].astype(int)
combined["usbfile_anomaly_flag"] = combined["usbfile_anomaly_flag"].astype(int)

final_df_all = combined.sort_values(
    by=["logon_anomaly_count", "usbfile_anomaly_flag", "total_score"],
    ascending=False
)

# Apply sidebar filters to final view
final_df = final_df_all.copy()
if selected_role != "All":
    final_df = final_df[final_df["role"] == selected_role]
if search_user:
    final_df = final_df[final_df["user"].astype(str).str.contains(search_user.upper(), na=False)]

# Metrics
users_logon_anom = int(logon_anomaly_summary.shape[0])
users_usbfile_anom = int(usbfile_anomaly_summary.shape[0])
users_scored = int(scoring_df.shape[0])

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Data Preview + Visual Summary",
    "Rule-Based Scoring",
    "ML Anomaly Detection",
    "Combined Risk View",
    "User Investigation Report"
])

with tab1:
    st.header("Data Preview + Visual Summary")

    logon_unique = logon["user"].nunique()
    device_unique = device["user"].nunique()
    file_unique = file["user"].nunique()

    st.write(f"Logon rows: {logon.shape[0]} | Unique users: {logon_unique}")
    st.write(f"Device rows: {device.shape[0]} | Unique users: {device_unique}")
    st.write(f"File rows: {file.shape[0]} | Unique users: {file_unique}")

    user_sources = ["Logon", "Device", "File"]
    unique_counts = [logon_unique, device_unique, file_unique]

    c1, c2 = st.columns(2)
    with c1:
        fig1, ax1 = plt.subplots()
        ax1.pie(unique_counts, labels=user_sources, autopct="%1.1f%%", startangle=90)
        ax1.axis("equal")
        st.pyplot(fig1)

    with c2:
        fig2, ax2 = plt.subplots()
        ax2.bar(user_sources, unique_counts)
        ax2.set_title("Unique Users per Data Source")
        st.pyplot(fig2)

    with st.expander("Logon Data (Preview)"):
        st.dataframe(logon.head(300).reset_index(drop=True).assign(No=lambda x: x.index + 1).set_index("No"))
    with st.expander("Device Data (Preview)"):
        st.dataframe(device.head(300).reset_index(drop=True).assign(No=lambda x: x.index + 1).set_index("No"))
    with st.expander("File Data (Preview)"):
        st.dataframe(file.head(300).reset_index(drop=True).assign(No=lambda x: x.index + 1).set_index("No"))

with tab2:
    st.header("Rule-Based Scoring")

    filtered_df = scoring_df.copy()
    if selected_role != "All":
        filtered_df = filtered_df[filtered_df["role"] == selected_role]
    if search_user:
        filtered_df = filtered_df[filtered_df["user"].astype(str).str.contains(search_user.upper(), na=False)]

    # Table view (all filtered users)
    display_df = filtered_df[["user", "role", "total_score", "severity"]] \
        .sort_values(by="total_score", ascending=False) \
        .reset_index(drop=True).assign(No=lambda x: x.index + 1).set_index("No")

    st.dataframe(display_df)

    # ✅ Top N chart (readable + analyst-friendly)
    top_n = st.selectbox("Show Top N users (Rule-Based)", [10, 15], index=0)

    if not filtered_df.empty:
        top_df = filtered_df.sort_values(by="total_score", ascending=False).head(top_n)
        st.subheader(f"Top {top_n} Highest Risk Users (Rule-Based)")
        st.bar_chart(top_df.set_index("user")["total_score"])
    else:
        st.warning("No users match the current filters.")

    st.info(f"Users with rule-based behavior (after filters): {filtered_df.shape[0]}")

with tab3:
    st.header("ML Anomaly Detection (Isolation Forest)")
    st.caption("Isolation Forest flags users with unusual logon timing and abnormal USB/File activity volume.")

    # === TOP: MAIN ML OUTPUT ===
    st.subheader("Users Flagged by ML (Logon + USB/File)")

    st.dataframe(
        anomaly_summary.sort_values(
            by=["logon_anomaly_count", "usbfile_anomaly_flag"],
            ascending=False
        )
        .reset_index(drop=True)
        .assign(No=lambda x: x.index + 1)
        .set_index("No"),
        use_container_width=True,
        height=420
    )

    st.info(
        f"Users flagged (logon anomalies): {logon_anomaly_summary.shape[0]} | "
        f"USB/File anomalies: {usbfile_anomaly_summary.shape[0]}"
    )

    st.divider()

    # === BOTTOM: CONTEXT TABLES ===
    st.subheader("Activity Summary")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Top 5 Users by USB Activity**")
        top_usb = features_df.sort_values(by="usb_count", ascending=False)[["user", "usb_count"]].head(5)
        st.dataframe(
            top_usb.reset_index(drop=True)
            .assign(No=lambda x: x.index + 1)
            .set_index("No"),
            use_container_width=True,
            height=230
        )

    with c2:
        st.markdown("**Top 5 Users by File Access**")
        top_file = features_df.sort_values(by="file_count", ascending=False)[["user", "file_count"]].head(5)
        st.dataframe(
            top_file.reset_index(drop=True)
            .assign(No=lambda x: x.index + 1)
            .set_index("No"),
            use_container_width=True,
            height=230
        )


with tab4:
    st.header("Combined Risk View (Rule + ML)")

    # --- Metrics ---
    c1, c2, c3 = st.columns(3)
    c1.metric("Users Flagged (Logon Anomalies)", users_logon_anom)
    c2.metric("USB/File Anomaly Users", users_usbfile_anom)
    c3.metric("Scored Users (Rule-Based)", users_scored)

    # --- Full table (main analysis) ---
    st.subheader("Full Combined Risk Table")
    st.dataframe(
        final_df.reset_index(drop=True)
        .assign(No=lambda x: x.index + 1)
        .set_index("No"),
        use_container_width=True
    )

    # --- Focused visualization: Top N only ---
    st.subheader("Top High-Risk Users (Combined Prioritization)")

    top_n = st.selectbox("Show Top N users", [10, 15, 20], index=0)

    # Priority: Rule score first, then ML evidence
    top_combined = final_df.sort_values(
        by=["total_score", "logon_anomaly_count", "usbfile_anomaly_flag"],
        ascending=False
    ).head(top_n).copy()

    # -------------------------------
    # ONE COMBINED GROUPED BAR CHART
    # -------------------------------
    st.caption("Chart: Rule-Based Score vs ML Logon Anomaly Count (Top users)")

    import numpy as np

    if not top_combined.empty:
        labels = top_combined["user"].astype(str).tolist()

        # Scale ML counts to be visually comparable with rule_score
        rule_max = float(top_combined["total_score"].max()) if top_combined["total_score"].max() > 0 else 1.0
        ml_max = float(top_combined["logon_anomaly_count"].max()) if top_combined["logon_anomaly_count"].max() > 0 else 1.0
        scale_factor = rule_max / ml_max if ml_max > 0 else 1.0

        top_combined["ml_scaled"] = top_combined["logon_anomaly_count"] * scale_factor

        x = np.arange(len(labels))
        width = 0.42

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - width/2, top_combined["total_score"], width, label="Rule-Based Total Score")
        ax.bar(x + width/2, top_combined["ml_scaled"], width, label="ML Logon Anomaly Count (Scaled)")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Value (ML scaled for comparison)")
        ax.set_title("Top Users: Rule vs ML Evidence")
        ax.legend()

        st.pyplot(fig, use_container_width=True)
        st.caption(f"ML logon anomaly count is scaled by ~{scale_factor:.2f} for visual comparison (raw ML values remain unchanged).")
    else:
        st.info("No users available for Top N chart.")

    # --- Download combined CSV ---
    csv = final_df[
        ["user", "role", "total_score", "severity", "logon_anomaly_count", "usbfile_anomaly_flag"]
    ].to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Combined Report (CSV)",
        data=csv,
        file_name="combined_risk.csv"
    )

    # --- PDF download ---
    if st.button("Download PDF Report"):
        with tempfile.TemporaryDirectory() as tmpdir:
            pie_path = os.path.join(tmpdir, "pie_chart.png")
            bar_path = os.path.join(tmpdir, "bar_chart.png")

            # Charts
            fig1, ax1 = plt.subplots()
            ax1.pie(unique_counts, labels=user_sources, autopct="%1.1f%%", startangle=90)
            ax1.axis("equal")
            plt.savefig(pie_path)
            plt.close(fig1)

            fig2, ax2 = plt.subplots()
            ax2.bar(user_sources, unique_counts)
            ax2.set_title("Unique Users per Data Source")
            plt.savefig(bar_path)
            plt.close(fig2)

            # PDF
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", "B", 14)
            pdf.cell(0, 10, safe_text("Insider Threat Report"), ln=True, align="C")

            pdf.set_font("Arial", "", 12)
            pdf.ln(6)
            pdf.cell(0, 10, safe_text("Company working hours: 9:00 AM - 6:00 PM"), ln=True)

            pdf.ln(3)
            pdf.set_font("Arial", "B", 12)
            pdf.cell(0, 10, safe_text("Data Overview"), ln=True)
            pdf.image(pie_path, x=10, y=pdf.get_y(), w=90)
            pdf.image(bar_path, x=110, y=pdf.get_y(), w=90)
            pdf.ln(70)

            pdf.set_font("Arial", "B", 12)
            pdf.cell(0, 10, safe_text(f"Top {top_n} High-Risk Users (Combined Rule + ML)"), ln=True)
            pdf.set_font("Arial", "", 11)

            top_users_pdf = top_combined[
                ["user", "total_score", "severity", "logon_anomaly_count", "usbfile_anomaly_flag"]
            ].head(top_n)

            for _, row in top_users_pdf.iterrows():
                line = (
                    f"{row['user']} | Score: {row['total_score']} | {row['severity']} | "
                    f"Logon Anom: {row['logon_anomaly_count']} | USB/File Anom: {row['usbfile_anomaly_flag']}"
                )
                pdf.cell(0, 8, safe_text(line), ln=True)

            pdf_path = os.path.join(tmpdir, "insider_threat_report.pdf")
            pdf.output(pdf_path)

            with open(pdf_path, "rb") as f:
                st.download_button(
                    "Download Full Report (PDF)",
                    data=f.read(),
                    file_name="insider_threat_report.pdf",
                    mime="application/pdf"
                )


with tab5:
    st.header("User Investigation Report")

    selected_user = st.text_input("Enter User ID to View Report:")
    if selected_user:
        selected_user = selected_user.upper()

        # Use the same final table you show elsewhere
        user_risk = final_df_all[final_df_all["user"] == selected_user].copy()

        # User slices (limit for UI, but keep full for CSV export if you want)
        user_logon = logon[logon["user"] == selected_user].copy()
        user_device = device[device["user"] == selected_user].copy()
        user_file = file[file["user"] == selected_user].copy()

        if not user_risk.empty:
            # ---------------- UI DISPLAY ----------------
            st.subheader(f"Risk Summary for {selected_user}")
            st.dataframe(user_risk.reset_index(drop=True), use_container_width=True)

            st.subheader("Logon Records")
            st.dataframe(user_logon.reset_index(drop=True).head(500), use_container_width=True)

            st.subheader("Device Activity")
            st.dataframe(user_device.reset_index(drop=True).head(500), use_container_width=True)

            st.subheader("File Access Logs")
            cols = ["date"]
            if "filename" in user_file.columns:
                cols.append("filename")
            elif "file" in user_file.columns:
                cols.append("file")
            elif "path" in user_file.columns:
                cols.append("path")
            cols = [c for c in cols if c in user_file.columns]

            if cols and not user_file.empty:
                st.dataframe(user_file[cols].reset_index(drop=True).head(500), use_container_width=True)
            else:
                st.dataframe(user_file.reset_index(drop=True).head(500), use_container_width=True)

            # ---------------- DOWNLOADS ----------------
            st.markdown("### Download User Report")

            # 1) CSV download (single CSV with sections)
            import io

            csv_buffer = io.StringIO()

            csv_buffer.write("=== RISK SUMMARY ===\n")
            user_risk.reset_index(drop=True).to_csv(csv_buffer, index=False)

            csv_buffer.write("\n=== LOGON RECORDS ===\n")
            user_logon.reset_index(drop=True).to_csv(csv_buffer, index=False)

            csv_buffer.write("\n=== DEVICE ACTIVITY ===\n")
            user_device.reset_index(drop=True).to_csv(csv_buffer, index=False)

            csv_buffer.write("\n=== FILE ACCESS LOGS ===\n")
            user_file.reset_index(drop=True).to_csv(csv_buffer, index=False)

            st.download_button(
                "Download User Report (CSV)",
                data=csv_buffer.getvalue().encode("utf-8"),
                file_name=f"user_report_{selected_user}.csv",
                mime="text/csv"
            )

            # 2) PDF download (lightweight summary, avoids huge tables)
            if st.button("Generate PDF (User Report)"):
                import tempfile, os
                from fpdf import FPDF

                def safe_text(text):
                    return str(text).encode("latin-1", "ignore").decode("latin-1")

                with tempfile.TemporaryDirectory() as tmpdir:
                    pdf = FPDF()
                    pdf.add_page()
                    pdf.set_font("Arial", "B", 14)
                    pdf.cell(0, 10, safe_text(f"User Investigation Report: {selected_user}"), ln=True)

                    # Summary line
                    row = user_risk.iloc[0]
                    pdf.set_font("Arial", "", 11)
                    pdf.ln(2)
                    pdf.multi_cell(
                        0, 7,
                        safe_text(
                            f"Role: {row.get('role','-')} | Severity: {row.get('severity','-')} | "
                            f"Rule Score: {row.get('total_score','-')} | "
                            f"Logon Anomaly Count: {row.get('logon_anomaly_count','-')} | "
                            f"USB/File Anomaly Flag: {row.get('usbfile_anomaly_flag','-')}"
                        )
                    )

                    # Counts
                    pdf.ln(2)
                    pdf.set_font("Arial", "B", 11)
                    pdf.cell(0, 8, safe_text("Activity Counts"), ln=True)
                    pdf.set_font("Arial", "", 11)
                    pdf.cell(0, 7, safe_text(f"Logon rows: {len(user_logon)}"), ln=True)
                    pdf.cell(0, 7, safe_text(f"Device rows: {len(user_device)}"), ln=True)
                    pdf.cell(0, 7, safe_text(f"File rows: {len(user_file)}"), ln=True)

                    # Optional: show first 10 logon rows as evidence (small)
                    pdf.ln(2)
                    pdf.set_font("Arial", "B", 11)
                    pdf.cell(0, 8, safe_text("Sample Evidence (first 10 logon rows)"), ln=True)
                    pdf.set_font("Arial", "", 9)

                    sample_cols = [c for c in ["date", "pc", "activity", "hour", "day", "logon_anomaly"] if c in user_logon.columns]
                    sample = user_logon[sample_cols].head(10) if sample_cols else user_logon.head(10)

                    for _, r in sample.iterrows():
                        line = " | ".join([f"{col}: {r[col]}" for col in sample.columns])
                        pdf.multi_cell(0, 5, safe_text(line))

                    pdf_path = os.path.join(tmpdir, f"user_report_{selected_user}.pdf")
                    pdf.output(pdf_path)

                    with open(pdf_path, "rb") as f:
                        st.download_button(
                            "Download User Report (PDF)",
                            data=f.read(),
                            file_name=f"user_report_{selected_user}.pdf",
                            mime="application/pdf"
                        )

        else:
            st.warning("User ID not found in risk report.")

