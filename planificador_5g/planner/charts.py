"""Every figure of the application. The same view always answers the same question."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .placement import METHODS
from .scenario import CATEGORIES, TIMES, ZONE_NAMES, load_polygons

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RED, NEUTRAL, PURPLE, MAGENTA = "#ec4647", "#efefef", "#8e44ad", "#d6409f"
METHOD_COLORS = dict(zip(METHODS, (BLUE, ORANGE, AQUA, YELLOW, PURPLE, MAGENTA)))
CATEGORY_COLORS = dict(zip(CATEGORIES, (BLUE, ORANGE, AQUA)))
CATEGORY_LABELS = {"Residential": "Residential", "Office": "Office", "Mixed": "Mixed"}
MARKERS = ("circle", "diamond", "square", "triangle-up", "star", "cross")


def _style(figure, title, height=360, **layout):
    figure.update_layout(
        title={
            "text": title, "font": {"size": 15, "color": INK}, "x": 0, "xanchor": "left",
            "y": 1 - 28 / height, "yref": "container", "yanchor": "bottom",
        },
        height=height, margin={"l": 10, "r": 10, "t": 70, "b": 10},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", separators=".,",
        font={"family": "system-ui, sans-serif", "size": 12, "color": MUTED},
        legend={"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "title": None},
        hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}},
    )
    figure.update_xaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, automargin=True)
    figure.update_yaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, automargin=True)
    return figure.update_layout(**layout)


def _clean_id(ids):
    return ids.astype(str).str.replace(r'[\[\]"]', "", regex=True)


# ---------------------------------------------------------------- maps

def _map(title):
    figure = go.Figure()
    for polygon, name in zip(load_polygons("zones.kml"), ZONE_NAMES):
        lon, lat = polygon.exterior.xy
        figure.add_scattermap(
            lon=list(lon), lat=list(lat), mode="lines", line={"color": INK, "width": 1.2},
            hoverinfo="skip", showlegend=False, name=name,
        )
    return _style(
        figure, title, height=600,
        map={"style": "carto-positron", "center": {"lat": 41.44, "lon": 2.03}, "zoom": 9.3},
    )


def _sites_map(sites, title, groups):
    figure = _map(title)
    for label, mask, color in groups:
        group = sites[mask]
        figure.add_scattermap(
            lon=group["longitude"], lat=group["latitude"], mode="markers", name=f"{label} ({len(group)})",
            marker={"size": 8, "color": color, "opacity": 0.85},
            customdata=np.column_stack((_clean_id(group["rrh_id"]), group["technology"], group["operator"])),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}<extra></extra>",
        )
    return figure


def scenario_map(sites):
    synthetic = sites["is_synthetic"]
    return _sites_map(
        sites, "Where the RRHs are", (("Real", ~synthetic, BLUE), ("Synthetic", synthetic, ORANGE))
    )


def traffic_map(sites):
    return _sites_map(sites, "Traffic type of each RRH", [
        (CATEGORY_LABELS[name], sites["traffic_category"] == name, CATEGORY_COLORS[name])
        for name in CATEGORIES
    ])


def solution_map(sites, pools, assignments):
    """Pools sized and coloured by peak load, linked to the RRHs they serve."""
    figure = _map("Pools and load relative to the mean")
    links = assignments.merge(sites[["rrh_id", "latitude", "longitude"]], on="rrh_id").merge(
        pools[["pool", "latitude", "longitude"]], on="pool", suffixes=("", "_pool")
    )
    gap = np.full(len(links), None)
    figure.add_scattermap(
        lon=np.column_stack((links["longitude"], links["longitude_pool"], gap)).ravel(),
        lat=np.column_stack((links["latitude"], links["latitude_pool"], gap)).ravel(),
        mode="lines", line={"color": "#9c9c9c", "width": 1}, hoverinfo="skip", showlegend=False,
    )
    figure.add_scattermap(
        lon=links["longitude"], lat=links["latitude"], mode="markers", showlegend=False,
        marker={"size": 5, "color": MUTED},
        customdata=np.column_stack((_clean_id(links["rrh_id"]), links["pool"], links["distance_km"], links["options"])),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} at %{customdata[2]:.2f} km"
        "<br>Pools within reach: %{customdata[3]}<extra></extra>",
    )
    relative = pools["peak_load_gb"] / pools["peak_load_gb"].mean() * 100
    size = 12 + 16 * np.sqrt(relative / relative.max())
    position = {"lon": pools["longitude"], "lat": pools["latitude"], "mode": "markers", "showlegend": False}
    figure.add_scattermap(**position, marker={"size": size + 3, "color": INK}, hoverinfo="skip")
    figure.add_scattermap(
        **position,
        marker={
            "size": size, "color": relative, "cmin": 0, "cmax": 200,
            "colorscale": [[0, BLUE], [0.5, NEUTRAL], [1, RED]],
            "colorbar": {
                # Below the map: Plotly pushes the title out of view when the bar is on top.
                "orientation": "h", "thickness": 8, "len": 0.75, "x": 0, "xanchor": "left", "y": 0, "yanchor": "top",
                "tickvals": [0, 50, 100, 150, 200], "ticktext": ["0%", "50%", "100%", "150%", "≥200%"],
            },
        },
        customdata=np.column_stack((pools["pool"], pools["peak_load_gb"], relative, pools["rrh_count"])),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]:,.0f} GB/10 min (%{customdata[2]:.0f}% of the mean)"
        "<br>%{customdata[3]} RRHs<extra></extra>",
    )
    return figure


# ---------------------------------------------------------------- scenario and traffic

def scenario_bars(sites):
    """RRHs per zone, split by technology."""
    figure = go.Figure()
    for technology, color in (("4G", BLUE), ("5G", ORANGE)):
        counts = sites.loc[sites["technology"] == technology, "zone"].value_counts().reindex([0, 1], fill_value=0)
        figure.add_bar(
            x=list(ZONE_NAMES), y=counts, name=technology, text=counts, textposition="outside",
            marker={"color": color, "cornerradius": 4}, hovertemplate="%{x}: %{y} RRHs<extra>" + technology + "</extra>",
        )
    return _style(
        figure, "RRHs by zone and technology", height=300, bargap=0.45, bargroupgap=0.06,
        yaxis={"title": "RRHs", "range": [0, 1.15 * sites.groupby(["zone", "technology"]).size().max()]},
    )


def neighbour_distance(xy):
    """How spread out the sites are: distance to the closest other RRH."""
    D = np.linalg.norm(xy[:, None] - xy[None], axis=2) / 1000
    np.fill_diagonal(D, np.inf)
    figure = go.Figure(go.Histogram(
        x=D.min(axis=1), nbinsx=40, marker={"color": BLUE, "line": {"color": "#ffffff", "width": 2}},
        hovertemplate="%{x} km: %{y} RRHs<extra></extra>",
    ))
    return _style(
        figure, "Distance to the closest RRH", height=300, xaxis_title="km", yaxis_title="RRHs", showlegend=False
    )


def demand_curve(sites, demand):
    """Network demand through the mean weekday, by traffic type."""
    figure = go.Figure()
    for name in CATEGORIES:
        figure.add_scatter(
            x=TIMES, y=demand[sites["traffic_category"] == name].sum(axis=0) / 1000, stackgroup="total",
            name=CATEGORY_LABELS[name], line={"color": "#ffffff", "width": 1}, fillcolor=CATEGORY_COLORS[name],
            hovertemplate="%{y:.1f} TB",
        )
    total = demand.sum(axis=0) / 1000
    peak = int(total.argmax())
    figure.add_annotation(x=TIMES[peak], y=total[peak], text=f"Peak {TIMES[peak]}", showarrow=True, ay=-22, font={"color": INK})
    return _style(
        figure, "Network demand on a weekday", height=300, hovermode="x unified",
        yaxis={"title": "TB per 10 min", "range": [0, total[peak] * 1.18]}, xaxis={"nticks": 9},
    )


def category_share(sites, demand):
    """Share of sites against share of peak traffic."""
    peak = demand[:, demand.sum(axis=0).argmax()]
    figure = go.Figure()
    for name in CATEGORIES:
        mask = (sites["traffic_category"] == name).to_numpy()
        values = [mask.mean() * 100, peak[mask].sum() / peak.sum() * 100]
        figure.add_bar(
            x=["Of RRHs", "Of peak traffic"], y=values, name=CATEGORY_LABELS[name],
            text=[f"{value:.0f}%" for value in values], textposition="outside",
            marker={"color": CATEGORY_COLORS[name], "cornerradius": 4}, hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
        )
    return _style(
        figure, "Share of each traffic type", height=300, bargap=0.35, bargroupgap=0.06,
        yaxis={"title": "%", "range": [0, 100]},
    )


# ---------------------------------------------------------------- one solution

def pool_loads(pools, method):
    """Traffic and RRHs of each pool, both ordered by traffic."""
    pools = pools.sort_values("peak_load_gb", ascending=False)
    figure = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.62, 0.38],
    )
    for row, (column, unit) in enumerate((("peak_load_gb", "GB/10 min"), ("rrh_count", "RRHs")), start=1):
        figure.add_bar(
            x=pools["pool"], y=pools[column], row=row, col=1,
            marker={"color": METHOD_COLORS[method], "cornerradius": 4},
            hovertemplate="<b>%{x}</b><br>%{y:,.0f} " + unit + "<extra></extra>",
        )
        mean = pools[column].mean()
        figure.add_hline(
            y=mean, row=row, col=1, line={"color": INK, "width": 1.5},
            annotation={"text": f"Mean {mean:,.0f}", "font": {"color": INK}},
            annotation_position="top right",
        )
        figure.update_yaxes(title_text=unit, row=row, col=1)
    figure.update_xaxes(tickangle=-90, tickfont={"size": 9}, row=2, col=1)
    figure = _style(figure, "Peak-time load of each pool", height=600, showlegend=False, bargap=0.25)
    return figure.update_xaxes(showgrid=False)


def distance_cdf(assignments, sites):
    """Share of RRHs within each distance, with the limit of their zone."""
    zone = assignments["rrh_id"].map(sites.set_index("rrh_id")["zone"])
    figure = go.Figure()
    for index, (name, color) in enumerate(zip(ZONE_NAMES, (BLUE, ORANGE))):
        rows = assignments[zone == index]
        if rows.empty:
            continue
        figure.add_scatter(
            x=np.sort(rows["distance_km"]), y=np.arange(1, len(rows) + 1) / len(rows) * 100, name=name,
            line={"color": color, "width": 2, "shape": "hv"},
            hovertemplate="%{y:.0f}% are within %{x:.2f} km<extra>" + name + "</extra>",
        )
        limit = rows["limit_km"].iloc[0]
        figure.add_vline(
            x=limit, line={"color": color, "width": 1.5, "dash": "dot"},
            annotation={"text": f"Limit {limit:g} km", "font": {"color": INK}, "textangle": -90},
            annotation_position="bottom left",
        )
    return _style(
        figure, "Distance from RRHs to their pool", height=400, xaxis={"title": "km", "rangemode": "tozero"},
        yaxis={"title": "% of RRHs", "range": [0, 102]},
    )


def cv_curve(series):
    """Imbalance between pools through the day; `series` maps method to 144 values."""
    figure = go.Figure()
    for method, values in series.items():
        figure.add_scatter(
            x=TIMES, y=values, name=METHODS[method], line={"color": METHOD_COLORS[method], "width": 2},
            hovertemplate="%{y:.1f}%",
        )
    return _style(
        figure, "Traffic imbalance between pools through the day", height=400, hovermode="x unified",
        xaxis={"nticks": 9}, yaxis={"title": "CV (%), lower is better", "rangemode": "tozero"},
        margin_t=115,
    )


def pool_savings(pools, method):
    """Capacity each pool saves because its RRHs do not all peak at once."""
    pools = pools.sort_values("mux_gain", ascending=False)
    figure = go.Figure(go.Bar(
        x=pools["pool"], y=(1 - 1 / pools["mux_gain"]) * 100, customdata=pools[["mux_gain", "rrh_count"]],
        marker={"color": METHOD_COLORS[method], "cornerradius": 4},
        hovertemplate="<b>%{x}</b><br>%{y:.1f}% saved (gain %{customdata[0]:.3f})<br>%{customdata[1]} RRHs<extra></extra>",
    ))
    figure = _style(
        figure, "Capacity saved in each pool", showlegend=False, bargap=0.25,
        yaxis={"title": "%", "rangemode": "tozero"},
    )
    return figure.update_xaxes(showgrid=False, tickangle=-90, tickfont={"size": 9})


def peak_shaving(pool, load, method):
    """Load of one pool through the day against the sum of the separate peaks of its RRHs."""
    figure = go.Figure(go.Scatter(
        x=TIMES, y=load, line={"color": METHOD_COLORS[method], "width": 2}, fill="tozeroy",
        hovertemplate="%{x}: %{y:,.0f} GB/10 min<extra></extra>",
    ))
    for value, label, dash, position in (
        (pool["rrh_peaks_gb"], "Sum of RRH peaks", "dash", "top left"),
        (pool["own_peak_gb"], "Pool peak", "dot", "bottom left"),
    ):
        figure.add_hline(
            y=value, line={"color": INK, "width": 1.5, "dash": dash}, annotation_position=position,
            annotation={"text": f"{label}: {value:,.0f}", "font": {"color": INK}},
        )
    return _style(
        figure, f"{pool['pool']} through the day", showlegend=False, xaxis={"nticks": 9},
        yaxis={"title": "GB/10 min", "range": [0, pool["rrh_peaks_gb"] * 1.15]},
    )


# ---------------------------------------------------------------- comparison

METRICS = {
    "mean_distance_km": ("Mean distance", "km"),
    "traffic_cv_pct": ("Traffic imbalance, CV", "%"),
    "max_to_mean_load": ("Busiest pool / mean", "times"),
    "rrh_std": ("Std. dev. of RRHs per pool", "RRHs"),
}


def _add_method_lines(figure, summary, column, decimals=2, **where):
    for method, marker in zip(METHODS, MARKERS):
        rows = summary[summary["method"] == method].sort_values("k")
        if rows.empty:
            continue
        figure.add_scatter(
            x=rows["k"], y=rows[column], name=METHODS[method], legendgroup=method,
            mode="lines+markers", line={"color": METHOD_COLORS[method], "width": 2},
            marker={"size": 9, "symbol": marker, "line": {"color": "#ffffff", "width": 1.5}},
            hovertemplate=f"K=%{{x}}: %{{y:.{decimals}f}}<extra>{METHODS[method]}</extra>", **where,
        )


def metrics_by_k(summary):
    """The four figures of merit against K. Lower is better in all of them."""
    figure = make_subplots(
        rows=2, cols=2, vertical_spacing=0.16, horizontal_spacing=0.09,
        subplot_titles=[f"{name} ({unit})" for name, unit in METRICS.values()],
    )
    for index, column in enumerate(METRICS):
        _add_method_lines(figure, summary, column, showlegend=index == 0, row=index // 2 + 1, col=index % 2 + 1)
    figure.update_xaxes(tickvals=sorted(summary["k"].unique()))
    figure.update_yaxes(rangemode="tozero")
    for col in (1, 2):
        figure.update_xaxes(title_text="Number of pools (K)", row=2, col=col)
    _style(figure, "What changes with K (lower is better in all four)", height=620)
    return figure.update_layout(legend_y=1.05, margin_t=100)


def mux_by_k(summary):
    """Multiplexing gain of the whole network against K."""
    figure = go.Figure()
    _add_method_lines(figure, summary, "mux_gain", decimals=3)
    return _style(
        figure, "Multiplexing gain (higher is better, 1 means no gain)",
        xaxis={"title": "Number of pools (K)", "tickvals": sorted(summary["k"].unique())},
        yaxis={"title": "Gain", "range": [1, 1 + (summary["mux_gain"].max() - 1) * 1.15]}, showlegend=True,
    )


def tradeoff(summary):
    """Distance against imbalance as K grows, one panel per method over the rest in grey."""
    methods = [method for method in METHODS if method in set(summary["method"])]
    cols = min(3, len(methods))
    rows_needed = -(-len(methods) // cols)
    figure = make_subplots(
        rows=rows_needed, cols=cols, shared_xaxes="all", shared_yaxes="all", horizontal_spacing=0.03,
        vertical_spacing=0.12, subplot_titles=[METHODS[method] for method in methods],
    )
    for index, method in enumerate(methods):
        cell = {"row": index // cols + 1, "col": index % cols + 1}
        own = summary["method"] == method
        rest, rows = summary[~own], summary[own].sort_values("k")
        figure.add_scatter(
            x=rest["mean_distance_km"], y=rest["traffic_cv_pct"], mode="markers", hoverinfo="skip",
            marker={"size": 7, "color": "#d0d0d0"}, **cell,
        )
        figure.add_scatter(
            x=rows["mean_distance_km"], y=rows["traffic_cv_pct"], mode="lines+markers+text",
            # Only the ends are named: points in between can sit on top of each other.
            text=[f"K={k}" if k in (rows["k"].min(), rows["k"].max()) else "" for k in rows["k"]],
            textposition="top center", textfont={"color": INK, "size": 11}, customdata=rows["k"],
            line={"color": METHOD_COLORS[method], "width": 1.5},
            marker={"size": 11, "color": METHOD_COLORS[method], "line": {"color": "#ffffff", "width": 2}},
            hovertemplate="K=%{customdata}<br>%{x:.2f} km · CV %{y:.1f}%<extra></extra>", **cell,
        )
    figure.update_xaxes(title_text="Mean distance (km)", row=rows_needed)
    figure.update_yaxes(title_text="Traffic CV (%)", col=1)
    return _style(
        figure, "Distance against imbalance (bottom left is best)", height=90 + 310 * rows_needed, showlegend=False
    )
