"""5G Planner. Start with: python -m streamlit run app.py"""

import pandas as pd
import streamlit as st

from planner import charts, metrics, runs
from planner.placement import METHODS
from planner.scenario import ZONE_NAMES, add_traffic, build_scenario, demand_gb, load_cells, project

st.set_page_config(page_title="5G Planner", page_icon=":material/cell_tower:", layout="wide")

SCENARIO, TRAFFIC, PLANNING = (runs.DEFAULTS[name] for name in ("scenario", "traffic", "planning"))
PARAMETERS = {
    "real": SCENARIO["real"], "synthetic": SCENARIO["synthetic"],
    "min_distance_m": SCENARIO["min_distance_m"], "seed": SCENARIO["seed"],
    "mode": TRAFFIC["mode"], "office_threshold": TRAFFIC["office_threshold"],
    "residential": TRAFFIC["percentages"][0], "office": TRAFFIC["percentages"][1],
    "traffic_seed": TRAFFIC["seed"],
    "pool_counts": PLANNING["pool_counts"], "methods": PLANNING["methods"],
    "limit_0": PLANNING["limits_km"][0], "limit_1": PLANNING["limits_km"][1],
    "balance_weight": PLANNING["balance_weight"],
}
# Streamlit forgets a widget when its page is left; writing the value back keeps it.
for key, default in PARAMETERS.items():
    st.session_state[key] = st.session_state.get(key, default)

STATES = {"running": "Running", "done": "Done", "failed": "Failed", "cancelled": "Cancelled"}


@st.cache_data(show_spinner="Building the scenario…")
def cached_scenario(config):
    return build_scenario(**config)


@st.cache_data(show_spinner="Computing the traffic…")
def cached_traffic(scenario, traffic):
    sites = add_traffic(build_scenario(**scenario), **traffic)
    return sites, demand_gb(sites)


@st.cache_data(show_spinner="Loading results…")
def cached_run(folder):
    tables = runs.load(folder)
    return tables, demand_gb(tables["sites"])


@st.cache_resource
def processes():
    """Runs launched by this server, kept so they can be cancelled."""
    return {}


def current_config():
    s = st.session_state
    return {
        "scenario": {key: s[key] for key in ("real", "synthetic", "min_distance_m", "seed")},
        "traffic": {
            "mode": s.mode, "office_threshold": s.office_threshold,
            "percentages": [s.residential, s.office, 100 - s.residential - s.office], "seed": s.traffic_seed,
        },
        "planning": {
            "pool_counts": sorted(s.pool_counts), "methods": [m for m in METHODS if m in s.methods],
            "limits_km": [s.limit_0, s.limit_1], "balance_weight": s.balance_weight,
        },
    }


def number(value, decimals=0):
    return f"{value:,.{decimals}f}"


def indicators(items):
    for start in range(0, len(items), 4):
        for column, (label, value, *help_text) in zip(st.columns(4), items[start:start + 4]):
            column.metric(label, value, help=help_text[0] if help_text else None, border=True)


def show(figure):
    st.plotly_chart(figure, theme=None, config={"displaylogo": False, "scrollZoom": True})


def panel(map_figure, beside, below=()):
    """The layout shared by every step: map on the left, charts beside and below it."""
    left, right = st.columns(2)
    with left:
        show(map_figure)
    with right:
        for figure in beside:
            show(figure)
    if below:
        for column, figure in zip(st.columns(len(below)), below):
            with column:
                show(figure)


def guarded(function, *args):
    try:
        return function(*args)
    except ValueError as error:
        st.error(str(error), icon=":material/error:")
        st.stop()


# ---------------------------------------------------------------- steps

def scenario_page():
    st.title("1 · Scenario")
    st.caption("Choose how many real RRHs to take from the Infoantenas dataset and how many synthetic ones to add.")
    a, b, c, d = st.columns(4)
    a.number_input("Real RRHs", 1, 5000, step=10, key="real")
    b.number_input("Synthetic RRHs", 0, 5000, step=10, key="synthetic")
    c.number_input(
        "Minimum spacing (m)", 1.0, 10_000.0, step=50.0, key="min_distance_m",
        help="Minimum distance from each synthetic RRH to any other RRH.",
    )
    d.number_input("Seed", 0, step=1, key="seed", help="The same seed always gives the same scenario.")

    sites = guarded(cached_scenario, current_config()["scenario"])
    zones = sites["zone"].value_counts()
    indicators([
        ("Stations in the dataset", number(len(load_cells()))),
        ("RRHs in the scenario", number(len(sites))),
        (ZONE_NAMES[0], f"{zones.get(0, 0)} RRHs"),
        (ZONE_NAMES[1], f"{zones.get(1, 0)} RRHs"),
    ])
    panel(charts.scenario_map(sites), [charts.scenario_bars(sites), charts.neighbour_distance(project(sites))])
    with st.expander("RRH table"):
        st.dataframe(sites, hide_index=True)


def traffic_page():
    st.title("2 · Traffic")
    st.caption("Each RRH gets a traffic type and a capacity, which set its demand through the day.")
    a, b, c, d = st.columns([2, 1, 1, 1])
    labels = {"data": "From real data", "random": "Manual split"}
    a.radio(
        "How RRHs are classified", labels, format_func=labels.get, horizontal=True, key="mode",
        help="Real data means AMB residential density and OpenStreetMap offices.",
    )
    if st.session_state.mode == "data":
        b.number_input(
            "Minimum offices within 500 m", 1, 500, key="office_threshold",
            help="How many nearby offices make a location count as an office area.",
        )
    else:
        b.number_input("Residential (%)", 0, 100, key="residential")
        c.number_input("Office (%)", 0, 100, key="office")
        d.number_input("Split seed", 0, key="traffic_seed")
        st.caption(f"Mixed: {100 - st.session_state.residential - st.session_state.office}%")

    config = current_config()
    sites, demand = guarded(cached_traffic, config["scenario"], config["traffic"])
    total = demand.sum(axis=0)
    indicators([
        ("Peak time", charts.TIMES[total.argmax()]),
        ("Peak traffic", f"{number(total.max() / 1000, 1)} TB/10 min"),
        ("Daily traffic", f"{number(total.sum() / 1e6, 2)} PB"),
        ("4G / 5G RRHs", " / ".join(str((sites["technology"] == t).sum()) for t in ("4G", "5G")),
         "Synthetic RRHs are treated as 4G."),
    ])
    panel(charts.traffic_map(sites), [charts.demand_curve(sites, demand), charts.category_share(sites, demand)])
    with st.expander("RRH table"):
        st.dataframe(sites, hide_index=True)


def planning_page():
    st.title("3 · Planning")
    st.caption("Every combination of K and method is computed with the scenario and traffic from steps 1 and 2.")
    st.multiselect(
        "Numbers of pools (K) to try", range(1, 301), key="pool_counts",
        help="Type a number to find it in the list.",
    )
    st.multiselect("Methods", list(METHODS), format_func=METHODS.get, key="methods")
    with st.expander("What each method does"):
        st.markdown(
            "- **Nearest:** minimises distance; each RRH goes to its closest pool.\n"
            "- **RRH balance:** evens out the number of RRHs per pool.\n"
            "- **Traffic balance:** same pool sites as RRH balance, but evens out peak-time traffic.\n"
            "- **Traffic + relocation:** also moves pools to other RRHs in their zone to improve the balance. Slow.\n"
            "- **Multiplexing gain:** same pool sites as RRH balance, but groups RRHs that peak at different times. "
            "It does not try to balance the pools.\n"
            "- **Multiplexing + relocation:** also moves pools to raise the gain. "
            "The slowest one, about a minute per K with 500 RRHs."
        )
    a, b, c = st.columns(3)
    a.number_input(f"Maximum distance in {ZONE_NAMES[0]} (km)", 0.1, 100.0, step=0.5, key="limit_0")
    b.number_input(f"Maximum distance in the {ZONE_NAMES[1].lower()} (km)", 0.1, 100.0, step=0.5, key="limit_1")
    c.number_input(
        "Balance weight", 1.0, 100_000.0, step=50.0, key="balance_weight",
        help="Metres accepted per unit of imbalance when placing the pools. "
        "It does not affect the Nearest method.",
    )
    name = st.text_input("Run name (optional)", max_chars=40)

    if st.button("Run", type="primary", icon=":material/play_arrow:"):
        folder = guarded(runs.create, current_config(), name)
        processes()[folder.name] = runs.start(folder)
    st.subheader("Runs")
    run_list()


@st.fragment(run_every=2)
def run_list():
    folders = runs.folders()
    if not folders:
        st.info("No runs yet.")
    for folder in folders[:8]:
        status, process = runs.status(folder), processes().get(folder.name)
        if status["state"] == "running" and process and process.poll() is not None:
            status = runs.status(folder)  # it may have finished between both reads
            if status["state"] == "running":
                runs.set_status(folder, "failed", 0.0, "The run stopped.")
                status = runs.status(folder)
        with st.container(border=True):
            left, right = st.columns([5, 1])
            left.markdown(f"**{folder.name}** · {STATES[status['state']]}")
            if status["state"] == "running":
                left.progress(status["progress"], status["message"])
                if process and right.button("Cancel", key=f"cancel-{folder.name}"):
                    process.terminate()
                    process.wait(10)
                    runs.set_status(folder, "cancelled", status["progress"], "Cancelled")
                    st.rerun(scope="fragment")
            elif status["state"] == "failed":
                left.error(status["message"], icon=":material/error:")
            for reason in status["skipped"]:
                left.warning(reason, icon=":material/warning:")


# ---------------------------------------------------------------- results

def choose_run():
    done = [folder for folder in runs.folders() if runs.status(folder)["state"] == "done"]
    if not done:
        st.info("No results yet. Launch a run in step 3.")
        st.stop()
    names = [folder.name for folder in done]
    if st.session_state.get("run") not in names:
        st.session_state["run"] = names[0]
    st.session_state["run"] = st.session_state["run"]
    folder = done[names.index(st.selectbox("Run", names, key="run"))]
    config = runs.load_config(folder)
    scenario, planning = config["scenario"], config["planning"]
    st.caption(
        f"{scenario['real']} real and {scenario['synthetic']} synthetic RRHs · "
        f"limits {planning['limits_km'][0]:g} / {planning['limits_km'][1]:g} km · "
        f"balance weight {planning['balance_weight']:g}"
    )
    return folder, *cached_run(folder)


def result_page():
    st.title("4 · Result")
    st.caption("The same indicators and charts for any K and method.")
    _, tables, demand = choose_run()
    summary, sites = tables["summary"], tables["sites"]
    a, b = st.columns([1, 2])
    counts = sorted(summary["k"].unique())
    # Clicking the selected option clears it, hence the fallback.
    k = a.segmented_control("Number of pools (K)", counts, default=counts[0]) or counts[0]
    available = [m for m in METHODS if m in set(summary.loc[summary["k"] == k, "method"])]
    method = b.segmented_control("Method", available, default=available[0], format_func=METHODS.get) or available[0]

    row = summary[(summary["k"] == k) & (summary["method"] == method)].iloc[0]
    pools, assignments = (
        t[(t["k"] == k) & (t["method"] == method)] for t in (tables["pools"], tables["assignments"])
    )
    indicators([
        ("Mean distance (km)", number(row.mean_distance_km, 2)),
        ("Max distance (km)", number(row.max_distance_km, 2)),
        ("Traffic CV (%)", number(row.traffic_cv_pct, 1),
         f"Imbalance between pools at {row.peak_time}. 0% would be a perfect split."),
        ("Max / mean load", number(row.max_to_mean_load, 2), "Load of the busiest pool, as a multiple of the mean."),
        ("RRHs per pool", f"{row.rrh_min}–{row.rrh_max}"),
        ("RRHs with one option", row.single_option, "RRHs with a single pool within reach."),
        ("RRHs over the limit", row.over_limit),
        ("P95 distance (km)", number(row.p95_distance_km, 2), "95% of RRHs are within this distance."),
    ])
    day = {
        m: metrics.cv_through_day(
            tables["assignments"][(tables["assignments"]["k"] == k) & (tables["assignments"]["method"] == m)], demand
        )
        for m in available
    }
    panel(
        charts.solution_map(sites, pools, assignments), [charts.pool_loads(pools, method)],
        [charts.distance_cdf(assignments, sites), charts.cv_curve(day)],
    )
    st.subheader("Multiplexing gain")
    indicators([
        ("Multiplexing gain", number(row.mux_gain, 3),
         "Sum of the peaks of all RRHs, divided by the sum of the peaks of all pools. 1 means no gain."),
        ("Capacity saved (%)", number(row.capacity_saved_pct, 1),
         "Capacity avoided by sharing pools, compared with giving each RRH its own peak."),
        ("Sum of RRH peaks (TB/10 min)", number(pools["rrh_peaks_gb"].sum() / 1000, 1)),
        ("Sum of pool peaks (TB/10 min)", number(pools["own_peak_gb"].sum() / 1000, 1)),
    ])
    ranked = pools.sort_values("mux_gain", ascending=False).set_index("pool", drop=False)
    name = st.selectbox("Pool to show through the day", ranked.index)
    load = demand[(assignments["pool"] == name).to_numpy()].sum(axis=0)
    left, right = st.columns(2)
    with left:
        show(charts.pool_savings(pools, method))
    with right:
        show(charts.peak_shaving(ranked.loc[name], load, method))
    with st.expander("Tables"):
        st.dataframe(pools, hide_index=True)
        st.dataframe(assignments, hide_index=True)


def comparison_page():
    st.title("5 · Comparison")
    st.caption("To decide on K and method: how much balance or multiplexing gain each one gives, and its cost in distance.")
    folder, tables, _ = choose_run()
    show(charts.metrics_by_k(tables["summary"]))
    show(charts.mux_by_k(tables["summary"]))
    show(charts.tradeoff(tables["summary"]))

    others = [f.name for f in runs.folders() if f != folder and runs.status(f)["state"] == "done"]
    extra = st.multiselect("Add other runs to the table", others) if others else []
    rows = []
    for name in [folder.name, *extra]:
        limits = runs.load_config(runs.RUNS / name)["planning"]["limits_km"]
        table = pd.read_csv(runs.RUNS / name / "summary.csv")
        table.insert(0, "run", name)
        table.insert(1, "limits", " / ".join(f"{limit:g}" for limit in limits))
        rows.append(table)
    table = pd.concat(rows)
    table["method"] = table["method"].map(METHODS)
    decimal = st.column_config.NumberColumn
    st.dataframe(table, hide_index=True, column_config={
        "run": "Run", "limits": "Limits (km)", "k": "K", "method": "Method",
        "mean_distance_km": decimal("Mean dist. (km)", format="%.2f"),
        "p95_distance_km": decimal("P95 dist. (km)", format="%.2f"),
        "max_distance_km": decimal("Max dist. (km)", format="%.2f"),
        "traffic_cv_pct": decimal("Traffic CV (%)", format="%.1f"),
        "max_to_mean_load": decimal("Max/mean", format="%.2f"),
        "max_load_gb": decimal("Max load (GB/10 min)", format="%.0f"),
        "mux_gain": decimal("Mux. gain", format="%.3f"),
        "capacity_saved_pct": decimal("Capacity saved (%)", format="%.1f"),
        "rrh_std": decimal("RRH std. dev.", format="%.2f"),
        "rrh_min": "Min RRHs", "rrh_max": "Max RRHs", "over_limit": "Over the limit",
        "single_option": "One option", "peak_time": "Peak time",
    })
    st.download_button(
        "Download table (CSV)", table.to_csv(index=False).encode("utf-8-sig"), "comparison.csv", "text/csv",
        icon=":material/download:",
    )


st.navigation([
    st.Page(scenario_page, title="1 · Scenario", icon=":material/cell_tower:", url_path="scenario", default=True),
    st.Page(traffic_page, title="2 · Traffic", icon=":material/show_chart:", url_path="traffic"),
    st.Page(planning_page, title="3 · Planning", icon=":material/tune:", url_path="planning"),
    st.Page(result_page, title="4 · Result", icon=":material/map:", url_path="result"),
    st.Page(comparison_page, title="5 · Comparison", icon=":material/compare_arrows:", url_path="comparison"),
]).run()
