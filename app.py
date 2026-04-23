import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


REQUIRED_COLUMNS = [
    "record_id",
    "operator_name",
    "supervisor",
    "location",
    "track",
    "module_name",
    "module_type",
    "due_date",
    "completion_date",
    "status",
    "score_pct",
    "ride_along_required",
    "sop_version",
    "notes",
]

VALID_STATUSES = {"Not Started", "In Progress", "Completed", "Overdue"}
DEFAULT_DATA_PATH = "data/operator_training.csv"


@st.cache_data
def generate_training_data(rows: int = 180, seed: int = 42) -> pd.DataFrame:
    """Create a realistic sample dataset for operator training records."""
    rng = np.random.default_rng(seed)

    operators = [
        "O. Jackson",
        "M. Chen",
        "R. Diaz",
        "S. Brown",
        "K. Singh",
        "J. Thomas",
        "L. Rivera",
        "P. Ahmed",
    ]
    supervisors = ["A. Green", "B. Rivera", "C. Patel", "D. Kim"]
    locations = ["New York", "Los Angeles", "Austin", "Phoenix", "Miami"]
    tracks = [
        "Urban Density",
        "Night Validation",
        "Construction Route",
        "Highway Merge",
        "Airport Loop",
    ]
    modules = [
        ("Daily Pre-Trip Inspection", "Operations"),
        ("Clip Quality Standards", "Quality"),
        ("Incident Escalation Workflow", "Safety"),
        ("Route Coverage Procedure", "Operations"),
        ("Passenger / Pedestrian Edge Cases", "Scenario"),
        ("Disengagement Reporting", "Safety"),
        ("Metadata and Session Tagging", "Quality"),
        ("Ride-Along Coaching Review", "Coaching"),
    ]

    start_date = datetime.now() - timedelta(days=60)
    records = []

    for i in range(rows):
        module_name, module_type = modules[int(rng.integers(0, len(modules)))]
        due_date = start_date + timedelta(days=int(rng.integers(0, 75)))
        status = rng.choice(
            ["Not Started", "In Progress", "Completed", "Overdue"],
            p=[0.14, 0.22, 0.5, 0.14],
        )

        if status == "Completed":
            completion_date = due_date - timedelta(days=int(rng.integers(0, 6)))
            score_pct = round(float(rng.uniform(78, 100)), 1)
        elif status == "Overdue":
            completion_date = pd.NaT
            score_pct = round(float(rng.uniform(0, 70)), 1)
        elif status == "In Progress":
            completion_date = pd.NaT
            score_pct = round(float(rng.uniform(40, 85)), 1)
        else:
            completion_date = pd.NaT
            score_pct = 0.0

        ride_along_required = bool(rng.choice([True, False], p=[0.28, 0.72]))

        records.append(
            {
                "record_id": f"TR-{5000 + i}",
                "operator_name": rng.choice(operators),
                "supervisor": rng.choice(supervisors),
                "location": rng.choice(locations),
                "track": rng.choice(tracks),
                "module_name": module_name,
                "module_type": module_type,
                "due_date": due_date.date().isoformat(),
                "completion_date": completion_date.date().isoformat() if pd.notna(completion_date) else "",
                "status": status,
                "score_pct": score_pct,
                "ride_along_required": ride_along_required,
                "sop_version": f"v{int(rng.integers(1, 4))}.{int(rng.integers(0, 10))}",
                "notes": f"Training record for {module_name.lower()}.",
            }
        )

    return pd.DataFrame(records)


@st.cache_data
def generate_sop_library() -> pd.DataFrame:
    """Create a built-in SOP catalog for review in the app."""
    return pd.DataFrame(
        [
            {
                "sop_id": "SOP-101",
                "title": "Daily Pre-Trip Inspection",
                "category": "Operations",
                "version": "v2.3",
                "owner": "Vehicle Ops",
                "last_review_date": "2026-03-15",
                "status": "Active",
                "summary": "Required checks before every testing shift.",
                "key_steps": "Inspect vehicle exterior, confirm sensor cleanliness, verify devices, validate route assignment, confirm operator readiness.",
            },
            {
                "sop_id": "SOP-102",
                "title": "Clip Quality Standards",
                "category": "Quality",
                "version": "v1.8",
                "owner": "QA Lead",
                "last_review_date": "2026-03-22",
                "status": "Active",
                "summary": "Defines pass, review, and fail criteria for collected clips.",
                "key_steps": "Check video quality, metadata completeness, scenario usefulness, duplicate status, and recollection criteria.",
            },
            {
                "sop_id": "SOP-103",
                "title": "Incident Escalation Workflow",
                "category": "Safety",
                "version": "v3.1",
                "owner": "Supervisor",
                "last_review_date": "2026-04-02",
                "status": "Active",
                "summary": "Incident handling, escalation ownership, and response expectations.",
                "key_steps": "Log incident, assign severity, notify owner, document mitigation, confirm closure.",
            },
            {
                "sop_id": "SOP-104",
                "title": "Route Coverage Procedure",
                "category": "Operations",
                "version": "v2.0",
                "owner": "Training Team",
                "last_review_date": "2026-02-28",
                "status": "Under Review",
                "summary": "Defines how to hit route targets and verify scenario coverage.",
                "key_steps": "Confirm route plan, assign target scenarios, log completion, review gaps, schedule recollection if needed.",
            },
            {
                "sop_id": "SOP-105",
                "title": "Ride-Along Coaching Review",
                "category": "Coaching",
                "version": "v1.5",
                "owner": "Training Team",
                "last_review_date": "2026-03-30",
                "status": "Active",
                "summary": "Supervisor checklist for observing and coaching operators in the field.",
                "key_steps": "Observe checklist use, note quality gaps, review communication, give feedback, document action items.",
            },
        ]
    )


def validate_columns(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def coerce_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    validate_columns(df)
    cleaned = df.copy()

    cleaned["due_date"] = pd.to_datetime(cleaned["due_date"], errors="coerce")
    if cleaned["due_date"].isna().any():
        raise ValueError("Invalid due_date values found.")

    cleaned["completion_date"] = pd.to_datetime(cleaned["completion_date"], errors="coerce")
    cleaned["score_pct"] = pd.to_numeric(cleaned["score_pct"], errors="coerce")
    if cleaned["score_pct"].isna().any():
        raise ValueError("Invalid score_pct values found.")

    cleaned["ride_along_required"] = cleaned["ride_along_required"].astype(str).str.lower().map(
        {"true": True, "false": False}
    )
    if cleaned["ride_along_required"].isna().any():
        raise ValueError("Invalid ride_along_required values found.")

    invalid_status = set(cleaned["status"].astype(str)) - VALID_STATUSES
    if invalid_status:
        raise ValueError("Invalid status values found: " + ", ".join(sorted(invalid_status)))

    return cleaned


@st.cache_data
def load_data_from_path(csv_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = generate_training_data()
    return coerce_and_validate(df)


def load_uploaded_data(uploaded_file) -> pd.DataFrame:
    df = pd.read_csv(uploaded_file)
    return coerce_and_validate(df)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def filter_data(
    df: pd.DataFrame,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    operators: Optional[List[str]] = None,
    supervisors: Optional[List[str]] = None,
    locations: Optional[List[str]] = None,
    module_types: Optional[List[str]] = None,
    statuses: Optional[List[str]] = None,
) -> pd.DataFrame:
    filtered = df.copy()
    if start_date is not None:
        filtered = filtered[filtered["due_date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        filtered = filtered[filtered["due_date"] <= pd.to_datetime(end_date)]
    if operators:
        filtered = filtered[filtered["operator_name"].isin(operators)]
    if supervisors:
        filtered = filtered[filtered["supervisor"].isin(supervisors)]
    if locations:
        filtered = filtered[filtered["location"].isin(locations)]
    if module_types:
        filtered = filtered[filtered["module_type"].isin(module_types)]
    if statuses:
        filtered = filtered[filtered["status"].isin(statuses)]
    return filtered.copy()


def build_summary(df: pd.DataFrame) -> Dict[str, float]:
    if df.empty:
        return {
            "records": 0,
            "completion_rate": 0.0,
            "overdue_count": 0,
            "avg_score": 0.0,
            "ride_along_count": 0,
            "active_operators": 0,
        }

    return {
        "records": int(len(df)),
        "completion_rate": float((df["status"] == "Completed").mean() * 100),
        "overdue_count": int((df["status"] == "Overdue").sum()),
        "avg_score": float(df["score_pct"].mean()),
        "ride_along_count": int(df["ride_along_required"].sum()),
        "active_operators": int(df["operator_name"].nunique()),
    }


def build_module_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["module_name", "records", "completion_rate", "avg_score"])

    return (
        df.groupby("module_name")
        .agg(
            records=("record_id", "count"),
            completion_rate=("status", lambda x: (x == "Completed").mean() * 100),
            avg_score=("score_pct", "mean"),
        )
        .reset_index()
        .sort_values("records", ascending=False)
    )


def build_operator_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["operator_name", "records", "completion_rate", "avg_score", "ride_along_count"])

    return (
        df.groupby("operator_name")
        .agg(
            records=("record_id", "count"),
            completion_rate=("status", lambda x: (x == "Completed").mean() * 100),
            avg_score=("score_pct", "mean"),
            ride_along_count=("ride_along_required", "sum"),
        )
        .reset_index()
        .sort_values(["completion_rate", "records"], ascending=[False, False])
    )


def build_recommended_actions(df: pd.DataFrame) -> List[str]:
    if df.empty:
        return ["No training records match the current filters."]

    summary = build_summary(df)
    actions: List[str] = []
    if summary["overdue_count"] > 10:
        actions.append("Overdue training is elevated. Schedule catch-up sessions and review supervisor follow-through.")
    if summary["completion_rate"] < 70:
        actions.append("Completion rate is below target. Revisit onboarding cadence and training assignment workflow.")
    if summary["ride_along_count"] > 12:
        actions.append("Ride-along coaching demand is high. Prioritize supervisors for field observation blocks.")
    if summary["avg_score"] < 75:
        actions.append("Average assessment scores are low. Review weak modules and refresh SOP training content.")
    if not actions:
        actions.append("Training performance is stable. Continue monitoring overdue modules and SOP adoption.")
    return actions


def run_tests() -> None:
    sample = generate_training_data(rows=12, seed=1)
    assert len(sample) == 12
    assert list(sample.columns) == REQUIRED_COLUMNS

    cleaned = coerce_and_validate(sample)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["due_date"])

    filtered = filter_data(cleaned, operators=[cleaned["operator_name"].iloc[0]])
    assert not filtered.empty

    bad = sample.copy()
    bad.loc[0, "status"] = "Broken"
    try:
        coerce_and_validate(bad)
        raise AssertionError("Expected invalid status to raise ValueError")
    except ValueError:
        pass


def main() -> None:
    run_tests()

    st.set_page_config(page_title="Operator Training and SOP Repository", layout="wide")
    st.title("Operator Training and SOP Repository")
    st.caption(
        "Supervisor workflow for tracking operator training, monitoring overdue modules, and reviewing SOP guidance for self-driving operations."
    )

    with st.sidebar:
        st.header("Data Source")
        uploaded_file = st.file_uploader("Upload operator training CSV", type=["csv"])
        use_sample = st.checkbox("Use generated sample data", value=uploaded_file is None)

    try:
        if uploaded_file is not None and not use_sample:
            df = load_uploaded_data(uploaded_file)
            source_label = f"Uploaded file: {uploaded_file.name}"
        elif os.path.exists(DEFAULT_DATA_PATH) and not use_sample:
            df = load_data_from_path(DEFAULT_DATA_PATH)
            source_label = f"Local file: {DEFAULT_DATA_PATH}"
        else:
            df = coerce_and_validate(generate_training_data())
            source_label = "Generated sample data"
    except Exception as exc:
        st.error(f"Could not load data: {exc}")
        st.stop()

    sop_df = generate_sop_library()
    st.info(f"Current data source: {source_label}")

    st.subheader("Log a training update")
    with st.form("training_form"):
        form_col1, form_col2, form_col3 = st.columns(3)
        with form_col1:
            operator_name = st.selectbox("Operator", sorted(df["operator_name"].unique()))
            supervisor = st.selectbox("Supervisor", sorted(df["supervisor"].unique()))
            location = st.selectbox("Location", sorted(df["location"].unique()))
            track = st.selectbox("Track", sorted(df["track"].unique()))
        with form_col2:
            module_name = st.selectbox("Module", sorted(df["module_name"].unique()))
            module_type = st.selectbox("Module Type", sorted(df["module_type"].unique()))
            due_date = st.date_input("Due Date", value=df["due_date"].max().date())
            completion_status = st.selectbox("Status", ["Not Started", "In Progress", "Completed", "Overdue"])
        with form_col3:
            completion_date = st.date_input("Completion Date", value=df["due_date"].max().date())
            score_pct = st.number_input("Score %", min_value=0.0, max_value=100.0, value=85.0, step=1.0)
            ride_along_required = st.selectbox("Ride-Along Required", [False, True])
            sop_version = st.text_input("SOP Version", value="v2.0")
        notes = st.text_area("Notes", value="Add training observations or follow-up actions.")
        submitted = st.form_submit_button("Add training record")

    if submitted:
        completion_date_value = pd.to_datetime(completion_date) if completion_status == "Completed" else pd.NaT
        new_row = pd.DataFrame(
            [
                {
                    "record_id": f"TR-{5000 + len(df)}",
                    "operator_name": operator_name,
                    "supervisor": supervisor,
                    "location": location,
                    "track": track,
                    "module_name": module_name,
                    "module_type": module_type,
                    "due_date": pd.to_datetime(due_date),
                    "completion_date": completion_date_value,
                    "status": completion_status,
                    "score_pct": score_pct,
                    "ride_along_required": ride_along_required,
                    "sop_version": sop_version,
                    "notes": notes,
                }
            ]
        )
        df = pd.concat([df, new_row], ignore_index=True)
        st.success("Training record added to the current session.")

    min_date = df["due_date"].min().date()
    max_date = df["due_date"].max().date()

    with st.sidebar:
        st.header("Filters")
        date_range = st.date_input("Due date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        operator_filter = st.multiselect("Operator", sorted(df["operator_name"].unique()), default=list(sorted(df["operator_name"].unique())))
        supervisor_filter = st.multiselect("Supervisor", sorted(df["supervisor"].unique()), default=list(sorted(df["supervisor"].unique())))
        location_filter = st.multiselect("Location", sorted(df["location"].unique()), default=list(sorted(df["location"].unique())))
        module_type_filter = st.multiselect("Module Type", sorted(df["module_type"].unique()), default=list(sorted(df["module_type"].unique())))
        status_filter = st.multiselect("Status", sorted(df["status"].unique()), default=list(sorted(df["status"].unique())))

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    filtered = filter_data(
        df,
        start_date=start_date,
        end_date=end_date,
        operators=operator_filter,
        supervisors=supervisor_filter,
        locations=location_filter,
        module_types=module_type_filter,
        statuses=status_filter,
    )

    if filtered.empty:
        st.warning("No training records match the current filters.")
        st.stop()

    summary = build_summary(filtered)
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Records", f"{summary['records']}")
    m2.metric("Completion Rate", f"{summary['completion_rate']:.1f}%")
    m3.metric("Overdue", f"{summary['overdue_count']}")
    m4.metric("Avg Score", f"{summary['avg_score']:.1f}%")
    m5.metric("Ride-Alongs", f"{summary['ride_along_count']}")
    m6.metric("Active Operators", f"{summary['active_operators']}")

    st.divider()

    download_col1, download_col2, download_col3 = st.columns(3)
    with download_col1:
        st.download_button(
            label="Download filtered training CSV",
            data=to_csv_bytes(filtered.sort_values("due_date", ascending=False)),
            file_name="filtered_operator_training.csv",
            mime="text/csv",
        )
    with download_col2:
        st.download_button(
            label="Download sample operator_training.csv",
            data=to_csv_bytes(generate_training_data(rows=80, seed=99)),
            file_name="operator_training.csv",
            mime="text/csv",
        )
    with download_col3:
        st.download_button(
            label="Download sop_library.csv",
            data=to_csv_bytes(sop_df),
            file_name="sop_library.csv",
            mime="text/csv",
        )

    tab1, tab2, tab3 = st.tabs(["Training Overview", "Operator Tracker", "SOP Library"])

    with tab1:
        left, right = st.columns((1.15, 1))
        with left:
            daily = (
                filtered.assign(due_date=filtered["due_date"].dt.date)
                .groupby("due_date")
                .agg(records=("record_id", "count"))
                .reset_index()
            )
            daily["due_date"] = pd.to_datetime(daily["due_date"])
            daily_chart = (
                alt.Chart(daily)
                .mark_line(point=True)
                .encode(
                    x=alt.X("due_date:T", title="Due Date"),
                    y=alt.Y("records:Q", title="Training Records"),
                    tooltip=["due_date:T", "records:Q"],
                )
                .properties(title="Training Volume by Due Date", height=320)
            )
            st.altair_chart(daily_chart, use_container_width=True)

        with right:
            status_counts = filtered["status"].value_counts().reset_index()
            status_counts.columns = ["status", "count"]
            status_chart = (
                alt.Chart(status_counts)
                .mark_arc(innerRadius=60)
                .encode(
                    theta="count:Q",
                    color="status:N",
                    tooltip=["status:N", "count:Q"],
                )
                .properties(title="Training Status Breakdown", height=320)
            )
            st.altair_chart(status_chart, use_container_width=True)

        st.subheader("Recommended actions")
        for action in build_recommended_actions(filtered):
            st.write(f"- {action}")

    with tab2:
        left2, right2 = st.columns(2)
        with left2:
            module_summary = build_module_summary(filtered)
            module_chart = (
                alt.Chart(module_summary)
                .mark_bar()
                .encode(
                    x=alt.X("records:Q", title="Records"),
                    y=alt.Y("module_name:N", sort="-x", title="Module"),
                    tooltip=["module_name:N", "records:Q", alt.Tooltip("completion_rate:Q", format=".1f"), alt.Tooltip("avg_score:Q", format=".1f")],
                )
                .properties(title="Module Activity", height=320)
            )
            st.altair_chart(module_chart, use_container_width=True)

        with right2:
            operator_summary = build_operator_summary(filtered)
            operator_chart = (
                alt.Chart(operator_summary)
                .mark_bar()
                .encode(
                    x=alt.X("operator_name:N", sort="-y", title="Operator"),
                    y=alt.Y("completion_rate:Q", title="Completion Rate %"),
                    tooltip=["operator_name", "records", alt.Tooltip("avg_score", format=".1f"), "ride_along_count"],
                )
                .properties(title="Operator Completion Performance", height=320)
            )
            st.altair_chart(operator_chart, use_container_width=True)

        st.subheader("Training Records")
        priority_only = st.toggle("Show only overdue or ride-along-required records", value=True)
        review_df = filtered.copy()
        if priority_only:
            review_df = review_df[
                (review_df["status"] == "Overdue") | (review_df["ride_along_required"])
            ]

        st.dataframe(review_df.sort_values("due_date", ascending=False), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Standard Operating Procedure Library")
        selected_title = st.selectbox("Select SOP", sop_df["title"].tolist())
        selected_sop = sop_df[sop_df["title"] == selected_title].iloc[0]

        info_col1, info_col2, info_col3 = st.columns(3)
        info_col1.metric("Version", selected_sop["version"])
        info_col2.metric("Owner", selected_sop["owner"])
        info_col3.metric("Status", selected_sop["status"])

        st.write(f"**Category:** {selected_sop['category']}")
        st.write(f"**Last Review Date:** {selected_sop['last_review_date']}")
        st.write(f"**Summary:** {selected_sop['summary']}")
        st.write(f"**Key Steps:** {selected_sop['key_steps']}")

        st.subheader("SOP Catalog")
        st.dataframe(sop_df, use_container_width=True, hide_index=True)

    st.caption("Tip: save your real dataset as data/operator_training.csv or upload it from the sidebar.")


if __name__ == "__main__":
    main()
