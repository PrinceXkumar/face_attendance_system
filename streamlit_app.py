import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Face Attendance System", layout="centered")

st.title("🎯 Face Authentication Attendance System")

st.info("""
👉 To mark attendance:
1. Close this browser tab
2. Run: python attendance_system.py
3. Come back here to view attendance
""")

ATTENDANCE_FILE = "attendance.csv"

st.markdown("---")
st.subheader("📋 Attendance Records")

if os.path.exists(ATTENDANCE_FILE):
    df = pd.read_csv(ATTENDANCE_FILE)
    if df.empty:
        st.info("No attendance marked yet.")
    else:
        st.dataframe(df)
else:
    st.info("Attendance file not found yet.")
