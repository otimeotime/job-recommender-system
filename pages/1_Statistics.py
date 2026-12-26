"""The Statistics page of the website: charts about the collected jobs. Build the data warehouse
once with `python -m warehouse.dw`, then run `streamlit run app.py` and choose "Statistics" in the
sidebar.
"""
import altair as alt
import streamlit as st

from warehouse import dw, stats

st.set_page_config(page_title="Job statistics", page_icon="📊", layout="wide")

WORKPLACE = {  # workplace code -> name shown in the chart
    "remote": "Remote", "hybrid": "Hybrid", "onsite": "On-site", "unknown": "Not stated"}
DARK = st.context.theme.type == "dark"  # True in dark mode, used to pick the colors
BLUE = "#338ced" if DARK else "#257de0"  # main color of the charts
INK = "#9c9c9c" if DARK else "#666666"  # color of the numbers next to the bars
WORKPLACE_COLORS = [  # one color per WORKPLACE value, in the same order
    "#338ced", "#e76624", "#00a888", "#6b6b6b"] if DARK else ["#257de0", "#f47230", "#00b894", "#c4c4c4"]


@st.cache_data(show_spinner="Reading the data warehouse...", max_entries=2)
def load(built_at):
    """Usage: Read all tables of the page and cache them.
    Input: built_at (build time of the warehouse; a new value reloads the data).
    Output: a dict of name -> table.
    """
    engine = dw.open_warehouse()
    return {"overview": stats.overview(engine), "families": stats.count_by(engine, "family"),
            "countries": stats.count_by(engine, "country", limit=15), "companies": stats.top_companies(engine),
            "months": stats.by_month(engine), "workplace": stats.family_by_workplace(engine),
            "salary": stats.salary_by_family(engine)}


def y_axis(column, order):
    """Usage: Make the vertical axis of a bar chart.
    Input: column (its name), order (the values from top to bottom).
    Output: an Altair axis.
    """
    return alt.Y(f"{column}:N", sort=order, title=None, axis=alt.Axis(labelLimit=240, ticks=False, domain=False))


def bars(data, column, name):
    """Usage: Draw a horizontal bar chart of job counts.
    Input: data (table with a "jobs" column), column (what to count by), name (its title).
    Output: none.
    """
    base = alt.Chart(data).encode(
        x=alt.X("jobs:Q", title=None, axis=None, scale=alt.Scale(domain=[0, int(data["jobs"].max() * 1.15)])),
        y=y_axis(column, data[column].tolist()),
        tooltip=[alt.Tooltip(f"{column}:N", title=name), alt.Tooltip("jobs:Q", title="Jobs", format=",")])
    chart = base.mark_bar(color=BLUE, size=14, cornerRadiusEnd=4) + base.mark_text(
        align="left", dx=5, color=INK).encode(text=alt.Text("jobs:Q", format=","))
    st.altair_chart(chart.properties(height=24 * len(data) + 10))


def month_columns(data):
    """Usage: Draw the number of jobs per month.
    Input: data (table with "month" and "jobs").
    Output: none.
    """
    st.altair_chart(alt.Chart(data).mark_bar(color=BLUE, size=20, cornerRadiusEnd=4).encode(
        x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("jobs:Q", title="Jobs", axis=alt.Axis(format=",.0f", tickCount=5)),
        tooltip=[alt.Tooltip("month:O", title="Month"), alt.Tooltip("jobs:Q", title="Jobs", format=",")],
    ).properties(height=320))


def workplace_bars(data, families):
    """Usage: Draw the share of each workplace type per job family.
    Input: data (table from stats.family_by_workplace), families (the order of the bars).
    Output: none.
    """
    data = data.assign(type=data["workplace_type"].map(WORKPLACE),
                       order=data["workplace_type"].map(list(WORKPLACE).index))
    st.altair_chart(alt.Chart(data).mark_bar(size=16, stroke="#191919" if DARK else "#ffffff", strokeWidth=1).encode(
        x=alt.X("share:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5)),
        y=y_axis("family", families),
        color=alt.Color("type:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(WORKPLACE.values()), range=WORKPLACE_COLORS)),
        order="order:Q",
        tooltip=[alt.Tooltip("family:N", title="Family"), alt.Tooltip("type:N", title="Workplace"),
                 alt.Tooltip("share:Q", title="Share", format=".0%"), alt.Tooltip("jobs:Q", title="Jobs", format=",")],
    ).properties(height=26 * len(families) + 60))


def salary_ranges(data):
    """Usage: Draw the middle half of the salaries per family, with a dot at the median.
    Input: data (table from stats.salary_by_family).
    Output: none.
    """
    order = data["family"].tolist()
    money = dict(format="$,.0f")
    base = alt.Chart(data).encode(y=y_axis("family", order), tooltip=[
        alt.Tooltip("family:N", title="Family"), alt.Tooltip("median:Q", title="Median", **money),
        alt.Tooltip("p25:Q", title="25th percentile", **money), alt.Tooltip("p75:Q", title="75th percentile", **money),
        alt.Tooltip("jobs:Q", title="Jobs with a USD salary", format=",")])
    x_axis = alt.Axis(format="$~s", tickCount=6)
    chart = (base.mark_bar(color=BLUE, opacity=0.35, size=8, cornerRadius=4).encode(
                 x=alt.X("p25:Q", title=None, axis=x_axis, scale=alt.Scale(zero=True)), x2="p75:Q")
             + base.mark_circle(color=BLUE, size=110, opacity=1).encode(x="median:Q"))
    st.altair_chart(chart.properties(height=26 * len(data) + 40))


def main():
    """Usage: Draw the whole page. Input: none. Output: none."""
    st.title("Job statistics")
    try:
        built_at = dw.built_at()
        data = load(built_at)
    except FileNotFoundError:
        st.error(f"The data warehouse is missing from `{dw.DB_FILE}`. Build it once with "
                 "`python -m warehouse.dw`, then reload this page.")
        st.stop()

    o = data["overview"]
    st.write(f"Open job postings from Greenhouse, Lever and Ashby. The newest was posted on {o['newest'].day} {o['newest']:%B %Y}.")
    tiles = st.columns(4)
    tiles[0].metric("Jobs", f"{o['jobs']:,}")
    tiles[1].metric("Companies", f"{o['companies']:,}")
    tiles[2].metric("Remote", f"{o['remote'] / o['jobs']:.0%}", help="Share of all jobs marked as remote.")
    tiles[3].metric("With a salary", f"{o['with_salary'] / o['jobs']:.0%}", help="Share of all jobs that state one.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Jobs by family")
        st.caption("Jobs with no family label are left out.")
        bars(data["families"], "family", "Family")
    with right:
        st.subheader("Yearly salary by family")
        st.caption("US dollar salaries only. The dot is the median; the bar covers the middle half of jobs. "
                   "A job with a range counts as its midpoint.")
        salary_ranges(data["salary"])

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Top 15 countries")
        st.caption("Jobs with no known country are left out.")
        bars(data["countries"], "country", "Country")
    with right:
        st.subheader("Top 15 companies")
        st.caption("By the name on the job board.")
        bars(data["companies"], "company", "Company")

    st.subheader("Where people work, by family")
    st.caption("Share of each family's jobs.")
    workplace_bars(data["workplace"], data["families"]["family"].tolist())

    st.subheader("Jobs by month posted")
    st.caption("Only postings still open when we collected them are counted, so older months look small. "
               "This is not hiring growth. The last month is incomplete.")
    month_columns(data["months"])

    with st.expander("The numbers as tables"):
        for name, title in [("families", "Jobs by family"), ("salary", "Yearly salary by family (USD)"),
                            ("countries", "Top countries"), ("companies", "Top companies"),
                            ("workplace", "Workplace by family"), ("months", "Jobs by month posted")]:
            st.markdown(f"**{title}**")
            st.dataframe(data[name], hide_index=True)


main()
