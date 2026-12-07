"""Learning Outcomes for the MTech, xAPI and synthetic datasets. Charts only: no model is trained here."""
import pandas as pd
import plotly.express as px
import streamlit as st

MEASURES = {
    "raisedhands": "Raised hands", "VisITedResources": "Resources visited",
    "AnnouncementsView": "Announcements viewed", "Discussion": "Discussion posts",
    "Attendance_Percentage": "Attendance (%)", "Current_Semester_GPA": "Current semester GPA",
    "primary_score": "Average score", "CGPA(%)": "CGPA (%)", "Attendance": "Attendance",
    "AVG": "AVG", "QUIZ Attempt": "Quiz attempts",
}
ORDER = ["High", "Medium", "Low", "Excellent", "Good", "Average", "At-Risk"]


def render(A, page_header, plot, style_fig):
    page_header("Learning Outcomes", "How student indicators differ between the labels recorded in this file", A)
    df = A["df"]
    if A["kind"] == "mtech":
        # the app does not guess which column is the real result: the faculty member chooses it
        orig = A["orig"].reset_index(drop=True)
        df = df.reset_index(drop=True).copy()
        options = [c for c in orig.columns if c not in A["features"] and c != A["id_col"]
                   and 2 <= orig[c].nunique() <= 8]
        chosen = st.selectbox("Which column in your file holds the actual result?", options, index=None,
                              placeholder="Choose a column", key="lo_mtech_col") if options else None
        if chosen is None:
            st.info("Choose the result column to see the comparison." if options else
                    "Your file has no result column. Add one with each student's actual result "
                    "(for example Pass or Fail), then run the analysis again.")
            return
        df["_result"] = orig[chosen]
        labels = {chosen: "_result"}
    elif A["kind"] == "xapi":
        labels = {"Performance class": "actual_class"}
    else:
        labels = {"Performance category": "Actual_Performance_Category", "Dropout risk": "Actual_Dropout_Risk"}
        st.info("This is synthetic (generated) data. The patterns do not describe real students.")
    labels = {k: v for k, v in labels.items() if v in df.columns and df[v].notna().any()}
    measures = {name: col for col, name in MEASURES.items()
                if col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any()}
    if not labels:
        st.warning("This file has no outcome label column, so there is nothing to compare.")
        return

    c1, c2 = st.columns(2)
    label_name = c1.selectbox("Group students by", list(labels), key="lo_label")
    group = df[labels[label_name]].dropna().astype(str)
    counts = group.value_counts()
    order = [x for x in ORDER if x in counts.index] + [x for x in counts.index if x not in ORDER]
    measure = c2.selectbox("Compare", list(measures), key="lo_measure") if measures else None

    left, right = st.columns(2)
    with left:
        share = pd.DataFrame({label_name: order, "Students": [int(counts[x]) for x in order]})
        plot(style_fig(px.bar(share, x=label_name, y="Students", text="Students"), 360,
                       title="Students in each group"), "lo_counts")
    if measure:
        values = pd.to_numeric(df.loc[group.index, measures[measure]], errors="coerce")
        medians = values.groupby(group).median().reindex(order)
        with right:
            table = pd.DataFrame({label_name: order, measure: medians.round(2).values})
            plot(style_fig(px.bar(table, x=label_name, y=measure, text=measure), 360,
                           title=f"Median {measure.lower()}"), "lo_medians")
    st.caption(f"{len(group):,} of {len(df):,} students have this label. "
               "A difference between groups does not show that one thing causes the other.")
