import joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="Bike Demand Planner", page_icon="🚲")

@st.cache_resource
def load():
    return joblib.load("model/models.joblib")

b = load()
st.title("Hourly Bike Demand Planner")
st.write(f"For rental shift supervisors. An alert means demand may reach **{b['cutoff']} bicycles in one hour**, "
         "the assumed available capacity, so consider arranging extra bikes.")

# name: (label, low, high, whole number)
FIELDS = {
    "hr": ("Hour of day (0-23, 24h clock)", 0, 23, True),
    "mnth": ("Month (1-12)", 1, 12, True),
    "weekday": ("Weekday (0 = Sunday ... 6 = Saturday)", 0, 6, True),
    "holiday": ("Public holiday (0 = no, 1 = yes)", 0, 1, True),
    "temp_c": ("Forecast temperature (°C, 0 to 41)", 0, 41, False),
    "humidity": ("Forecast humidity (%, 1 to 100)", 1, 100, False),
}
with st.form("inputs"):
    raw = {k: st.text_input(v[0], key=k) for k, v in FIELDS.items()}
    go = st.form_submit_button("Predict")

if go:
    row, errors = {}, []
    for k, (label, lo, hi, whole) in FIELDS.items():
        try:
            x = float(raw[k])
            if not lo <= x <= hi or (whole and x != int(x)):
                raise ValueError
            row[k] = x
        except ValueError:
            errors.append(f"{label}: enter a {'whole ' if whole else ''}number from {lo} to {hi}.")
    if errors:
        for e in errors:
            st.error(e)
        st.stop()   # no prediction is shown
    # Mon-Fri and not a holiday
    row["workingday"] = int(1 <= row["weekday"] <= 5 and not row["holiday"])
    X = pd.DataFrame([row])[b["features"]]
    qty = max(0.0, float(b["reg"].predict(X)[0]))
    alert = int(b["clf"].predict(X)[0])
    st.metric("Estimated demand (Linear Regression)", f"{qty:.0f} {b['units']}")
    (st.warning if alert else st.success)(f"{b['labels'][alert]} ({b['clf_name']})")
    if (qty >= b["cutoff"]) != bool(alert):
        st.info("The two results disagree because one model estimates a quantity and the other was trained "
                "to detect cutoff crossings. Check current bookings, local events and stock before acting.")
    st.caption("Limitation: trained on Washington, D.C. data from 2011-2012. It does not know about events, "
               "growth in demand or your local market.")
