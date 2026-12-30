"""Build the project poster (A0 landscape): poster.html, then cran_poster.pdf and a PNG preview.

    python build.py

Every figure and number comes from one run of planificador_5g, so the poster never mixes sources.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
APP = HERE.parent / "planificador_5g"
sys.path.insert(0, str(APP))

from planner.metrics import cv_through_day  # noqa: E402
from planner.scenario import TIMES, _weekday_profiles, demand_gb, load_polygons, project  # noqa: E402

RUN = APP / "runs" / "20261230-140225_Reference"
K = 35
PLANS = {
    "nearest": ("Shortest fibre", "Pools placed by k-median. Sites join the nearest one."),
    "rrh_count": ("Equal site counts", "Pool locations and links also even out the number of sites per pool."),
    "relocated": ("Even traffic", "Pools move and sites switch pool to even out the load at the network peak."),
    "mux_relocated": ("Highest multiplexing gain", "Pools move and sites that peak at different times are grouped."),
}
BEST = "relocated"
TYPES = {"Residential": ("Homes", "#257de0"), "Mixed": ("Mixed", "#00b894"), "Office": ("Offices", "#f47230")}
INK, MUTED, HAIR, BLUE = "#14212b", "#4c5a66", "#cfd7dd", "#00629b"
RAMP = ["#dba3b9", "#cf6f95", "#b8386a", "#8a0f45", "#5c0330"]
GBPS = 8 / 600  # GB per 10 minutes to Gb/s


# ---------------------------------------------------------------- data

def load():
    if not RUN.is_dir():
        sys.exit(f"{RUN} is missing. Launch a run with the default parameters in planificador_5g and set RUN to it.")
    tables = {name: pd.read_csv(RUN / f"{name}.csv") for name in ("sites", "pools", "assignments", "summary")}
    base = json.loads((HERE / "basemap.json").read_text(encoding="utf-8"))
    tables["demand"] = demand_gb(tables["sites"]) * GBPS
    tables["xy"] = (project(tables["sites"]) - (base["west"], base["north"])) * (1e-3, -1e-3)
    return tables, base


def plan(data, method):
    pick = lambda t: t[(t["k"] == K) & (t["method"] == method)].reset_index(drop=True)
    pools, links = pick(data["pools"]), pick(data["assignments"])
    where = data["sites"].reset_index().set_index("rrh_id")["index"]
    pools["at"] = pools["site_id"].map(where)
    pools["load"] = pools["peak_load_gb"] * GBPS
    links["pool_at"] = links["pool"].map(pools.set_index("pool")["at"])
    return pick(data["summary"]).iloc[0], pools, links


def check_claims(data):
    """Statements written in the poster's text; the build stops if the data no longer backs them."""
    s, sites = data["summary"], data["sites"]
    for column, method, best in (
        ("mean_distance_km", "nearest", "min"), ("rrh_std", "rrh_count", "min"),
        ("traffic_cv_pct", "relocated", "min"), ("max_to_mean_load", "relocated", "min"),
        ("mux_gain", "mux_relocated", "max"),
    ):
        rows = s[s["method"].isin(PLANS)].pivot(index="k", columns="method", values=column)
        assert (getattr(rows, "idx" + best)(axis=1) == method).all(), column
    assert sorted(s["k"].unique()) == [25, 30, 35, 40, 45] and (s["over_limit"] == 0).all()
    assert (~sites["is_synthetic"]).sum() == 400 and len(sites) == 500
    assert sites["technology"].value_counts().to_dict() == {"4G": 280, "5G": 220}
    assert sites["zone"].value_counts().to_dict() == {0: 260, 1: 240}
    assert data["pools"].query("k == @K and method == 'relocated'")["zone"].value_counts().to_dict() == {0: 18, 1: 17}
    capacity = sites.groupby("technology")["capacity_mbps"].first().round()
    assert capacity.to_dict() == {"4G": 283, "5G": 1753}
    profiles = _weekday_profiles()
    assert [TIMES[profiles[n].argmax()] for n in ("Office", "Residential")] == ["10:50", "21:30"]
    assert profiles["Mixed"][60:91].min() > 0.95 * profiles["Mixed"].max()  # 10:00 to 15:00


# ---------------------------------------------------------------- drawing helpers (units: mm)

def text(x, y, content, size=6.4, anchor="start", fill=INK, weight=400, extra=""):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" '
            f'font-weight="{weight}" {extra}>{content}</text>')


def line(x1, y1, x2, y2, stroke=HAIR, width=0.35, extra=""):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{width}" {extra}/>'


def svg(width, height, body, extra=""):
    return f'<svg viewBox="0 0 {width} {height}" style="width:{width}mm;height:{height}mm" {extra}>{body}</svg>'


def halo(x, y, content, size, **kw):
    return text(x, y, content, size, extra='stroke="#fff" stroke-width="1.6" stroke-linejoin="round" paint-order="stroke"', **kw)


def curve(xs, ys):
    return "M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in zip(xs, ys))


def ramp(ratio):
    """Colour of a pool from its load over the mean load; 0 is lightest, 2.5 or more is darkest."""
    at = min(max(ratio, 0) / 2.5, 1) * (len(RAMP) - 1)
    low = min(int(at), len(RAMP) - 2)
    a, b = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in RAMP[low:low + 2])
    return "#" + "".join(f"{int(round(v)):02x}" for v in a + (b - a) * (at - low))


def base_symbol(base):
    p = base["paths"]
    zones = ""
    from planner.scenario import _to_metric
    for polygon in load_polygons("zones.kml"):
        e, n = _to_metric.transform(*np.array(polygon.exterior.coords)[:, :2].T)
        zones += curve((e - base["west"]) / 1000, (base["north"] - n) / 1000) + "Z"
    return (
        f'<svg width="0" height="0" style="position:absolute"><defs><symbol id="base" viewBox="0 0 {base["width_km"]} {base["height_km"]}">'
        f'<rect width="100" height="100" fill="#f6f5f1"/><path d="{p["wood"]}" fill="#e5ebdf"/><path d="{p["city"]}" fill="#dedbd4"/>'
        f'<path d="{p["sea"]}" fill="#cfe3ee"/><path d="{p["river"]}" stroke="#b4d1df" fill="none" stroke-width=".12"/>'
        f'<path d="{p["road"]}" stroke="#fff" fill="none" stroke-width=".18"/>'
        f'<path d="{zones}" fill="none" stroke="{INK}" stroke-width=".13" stroke-linejoin="round"/></symbol></defs></svg>'
    )


# ---------------------------------------------------------------- 1 scenario

def scenario_map(data, base, width):
    scale = width / base["width_km"]
    height = base["height_km"] * scale
    xy, sites = data["xy"] * scale, data["sites"]
    body = f'<use href="#base" width="{width}" height="{height:.2f}"/>'
    order = sites["traffic_category"].map({"Residential": 0, "Mixed": 1, "Office": 2}).argsort(kind="stable")
    for i in order:
        body += (f'<circle cx="{xy[i, 0]:.2f}" cy="{xy[i, 1]:.2f}" r="1.75" stroke="#fff" stroke-width=".45" '
                 f'fill="{TYPES[sites["traffic_category"][i]][1]}"/>')
    places = {"Terrassa": (2.0089, 41.5725), "Sabadell": (2.118, 41.553), "Barcelona": (2.215, 41.352),
              "Martorell": (1.925, 41.482), "Castelldefels": (1.965, 41.288)}
    frame = pd.DataFrame(places, index=["longitude", "latitude"]).T
    at = (project(frame) - (base["west"], base["north"])) * (1e-3, -1e-3) * scale
    for (name, (x, y)) in zip(places, at):
        body += halo(x, y, name, 6.6, anchor="middle", weight=600)
    for x, y, anchor, name, note in ((6, 157, "start", "Periphery", "240 sites, 17 pools"),
                                     (width - 4, 13, "end", "Urban core", "260 sites, 18 pools")):
        body += halo(x, y, name, 8, anchor=anchor, weight=700) + halo(x, y + 8, note, 6.6, anchor=anchor)
    body += line(width - 16, 24, width - 16, 92, INK, 0.6)
    x0, y0 = width - 10 - 10 * scale, height - 8
    body += line(x0, y0, x0 + 10 * scale, y0, INK, 0.9) + text(x0 + 5 * scale, y0 - 2.5, "10 km", 6, "middle")
    return svg(width, round(height, 2), body, 'class="map"')


def cran_diagram(width=176, height=70):
    def mast(x, y, s=1.0):
        return (f'<g transform="translate({x} {y}) scale({s})" fill="none" stroke="{INK}" stroke-width="1.1" stroke-linecap="round">'
                '<path d="M0 0L-4.6 18M0 0L4.6 18M-1.8 7H1.8M-3.2 12.5H3.2"/>'
                f'<path d="M-4.5 -4.2a6 6 0 0 0 0 7.4M4.5 -4.2a6 6 0 0 1 0 7.4M-8 -7a10 10 0 0 0 0 13M8 -7a10 10 0 0 1 0 13" stroke="{BLUE}"/>'
                f'<circle r="1.7" fill="{BLUE}" stroke="none"/></g>')
    body = "".join(f'<path d="M{x + 7} {y + 12}C{x + 45} {y + 12} 80 31 112 31" fill="none" stroke="#e0a100" stroke-width="1.5"/>'
                   for x, y in ((14, 8), (38, 24), (14, 40)))
    body += mast(14, 9) + mast(38, 25) + mast(14, 41)
    body += f'<rect x="112" y="10" width="34" height="42" rx="2" fill="{BLUE}"/>'
    body += "".join(f'<rect x="116" y="{y}" width="26" height="7" rx="1" fill="#fff"/><circle cx="120" cy="{y + 3.5}" r="1.3" fill="{BLUE}"/>'
                    f'<path d="M125 {y + 3.5}H138" stroke="{BLUE}" stroke-width="1"/>' for y in (15, 27.5, 40))
    body += text(26, 69, "Sites: radio only", 6.6, "middle", weight=600)
    body += text(82, 17, "Fibre", 6.6, "middle", weight=600)
    body += text(129, 63, "Pool: processing for", 6.6, "middle", weight=600) + text(129, 70.5, "all its sites", 6.6, "middle", weight=600)
    return svg(width, 73, body)


# ---------------------------------------------------------------- 2 traffic

def hours_axis(x, y, y0, size=6):
    return "".join(text(x(h), y0 + size + 2, f"{h:02d}:00", size, "middle", MUTED) for h in range(0, 25, 6))


def profile_chart(width, height):
    left, right, top, bottom = 15, 4, 12, 10
    x = lambda h: left + h / 24 * (width - left - right)
    y = lambda v: height - bottom - v * (height - top - bottom)
    body = ""
    for v in (0, 0.5, 1):
        body += line(left, y(v), width - right, y(v)) + text(left - 2, y(v) + 2.1, f"{v:.0%}", 6, "end", MUTED)
    hours = np.arange(144) / 6
    profiles = _weekday_profiles()
    for name, (label, color) in TYPES.items():
        body += f'<path d="{curve(x(hours), y(profiles[name]))}" fill="none" stroke="{color}" stroke-width="1.5" stroke-linejoin="round"/>'
    for name, h, dy, note in (("Office", 65 / 6, -4, "Offices, 10:50"), ("Residential", 129 / 6, -4, "Homes, 21:30")):
        v = profiles[name][round(h * 6)]
        body += f'<circle cx="{x(h):.2f}" cy="{y(v):.2f}" r="2.1" fill="{TYPES[name][1]}" stroke="#fff" stroke-width=".6"/>'
        body += text(x(h), y(v) + dy, note, 6.6, "middle", weight=600)
    body += text(x(12.5), y(0.86), "Mixed, 10:00 to 15:00", 6.6, "middle", weight=600)
    return svg(width, height, body + hours_axis(x, y, height - bottom))


def network_chart(data, width, height):
    left, right, top, bottom = 15, 4, 11, 10
    x = lambda h: left + h / 24 * (width - left - right)
    top_value = 400
    y = lambda v: height - bottom - v / top_value * (height - top - bottom)
    hours, floor, body = np.arange(144) / 6, np.zeros(144), ""
    for v in (0, 200, 400):
        body += line(left, y(v), width - right, y(v)) + text(left - 2, y(v) + 2.1, v, 6, "end", MUTED)
    for name, (label, color) in TYPES.items():
        roof = floor + data["demand"][(data["sites"]["traffic_category"] == name).to_numpy()].sum(axis=0)
        body += (f'<path d="{curve(x(hours), y(roof))}L{curve(x(hours[::-1]), y(floor[::-1]))[1:]}Z" fill="{color}" '
                 'stroke="#fff" stroke-width=".5"/>')
        if name == "Office":  # too thin to hold its name
            body += text(x(11.5), y(roof[69]) - 2.5, label, 6.6, "middle", weight=600)
        else:
            body += text(x(18.5), y((roof + floor)[111] / 2) + 2.2, label, 6.6, "middle", "#fff" if name == "Residential" else INK, 600)
        floor = roof
    peak = int(floor.argmax())
    body += line(x(peak / 6), y(floor[peak]) - 1, x(peak / 6), y(floor[peak]) - 4, INK, 0.5)
    body += text(x(peak / 6) + 6, y(floor[peak]) - 5.5, f"Network peak: {floor[peak]:.0f} Gb/s at {TIMES[peak]}", 6.6, "end", weight=600)
    return svg(width, height, body + hours_axis(x, y, height - bottom))


# ---------------------------------------------------------------- 3 pooling gain

def example_pool(data):
    _, pools, links = plan(data, BEST)
    return pools.loc[pools["mux_gain"].idxmax()], links


def pool_chart(data, width, height):
    pool, links = example_pool(data)
    own = (links["pool"] == pool["pool"]).to_numpy()
    demand, kinds = data["demand"][own], data["sites"]["traffic_category"][own]
    total, apart = demand.sum(axis=0), demand.max(axis=1).sum()
    left, right, top, bottom = 11, 4, 10, 10
    x = lambda h: left + h / 24 * (width - left - right)
    y = lambda v: height - bottom - v / (apart * 1.02) * (height - top - bottom)
    hours, floor, body = np.arange(144) / 6, np.zeros(144), ""
    for v in (0, 5, 10):
        body += line(left, y(v), width - right, y(v)) + text(left - 2, y(v) + 2.1, v, 6, "end", MUTED)
    body += f'<rect x="{left}" y="{y(apart):.2f}" width="{width - left - right}" height="{y(total.max()) - y(apart):.2f}" fill="#e4f1f9"/>'
    for name in ("Residential", "Mixed", "Office"):
        if not (kinds == name).any():
            continue
        label, color = TYPES[name]
        roof = floor + demand[(kinds == name).to_numpy()].sum(axis=0)
        body += (f'<path d="{curve(x(hours), y(roof))}L{curve(x(hours[::-1]), y(floor[::-1]))[1:]}Z" fill="{color}" '
                 'stroke="#fff" stroke-width=".5"/>')
        body += text(x(12.5), y((roof + floor)[75] / 2) + 2.2, f"{(kinds == name).sum()} {label.lower().rstrip("s")} sites", 6.6, "middle",
                     "#fff" if name == "Residential" else INK, 600)
        floor = roof
    dash = 'stroke-dasharray="2.6 1.7"'
    body += line(left, y(apart), width - right, y(apart), INK, 0.6, dash) + line(left, y(total.max()), width - right, y(total.max()), INK, 0.6, dash)
    body += text(left, y(apart) - 2.5, f"Peaks of the {own.sum()} sites added up: {apart:.1f} Gb/s", 6.6, weight=600)
    body += text(left + 2, y(total.max()) - 2.2, f"Peak of the shared pool: {total.max():.1f} Gb/s", 6.6, weight=600)
    saved = 1 - total.max() / apart
    body += text(width - right - 3, (y(apart) + y(total.max())) / 2 + 3.6, f"{saved:.0%} saved", 10.5, "end", BLUE, 700)
    return svg(width, height, body + hours_axis(x, y, height - bottom))


# ---------------------------------------------------------------- 4 comparison

def plan_map(data, base, pools, links, width):
    scale = width / base["width_km"]
    height = round(base["height_km"] * scale, 2)
    xy, mean = data["xy"] * scale, pools["load"].mean()
    body = f'<use href="#base" width="{width}" height="{height}"/>'
    wires = "".join(f"M{xy[i, 0]:.2f} {xy[i, 1]:.2f}L{xy[j, 0]:.2f} {xy[j, 1]:.2f}" for i, j in enumerate(links["pool_at"]) if i != j)
    body += f'<path d="{wires}" stroke="#5d6b76" stroke-width=".28" fill="none"/>'
    body += "".join(f'<circle cx="{px:.2f}" cy="{py:.2f}" r=".62" fill="{INK}"/>' for px, py in xy)
    for row in pools.sort_values("load", ascending=False).itertuples():
        body += (f'<circle cx="{xy[row.at, 0]:.2f}" cy="{xy[row.at, 1]:.2f}" r="{3.1 * math.sqrt(row.load / mean):.2f}" '
                 f'fill="{ramp(row.load / mean)}" stroke="#fff" stroke-width=".55"/>')
    return svg(width, height, body, 'class="map"')


def load_bars(pools, width, height, top_value):
    left, top, bottom = 9, 15.5, 9
    y = lambda v: height - bottom - v / top_value * (height - top - bottom)
    loads = pools["load"].sort_values(ascending=False).to_numpy()
    mean, step = loads.mean(), (width - left) / len(loads)
    body = "".join(line(left, y(v), width, y(v)) + text(left - 1.5, y(v) + 2, v, 5.8, "end", MUTED) for v in (0, 10, 20))
    for i, v in enumerate(loads):
        body += f'<rect x="{left + i * step + .25:.2f}" y="{y(v):.2f}" width="{step - .5:.2f}" height="{y(0) - y(v):.2f}" rx=".7" fill="{ramp(v / mean)}"/>'
    body += line(left, y(mean), width, y(mean), INK, 0.6, 'stroke-dasharray="2.6 1.7"')
    body += text(width, y(mean) - 2.2, f"mean {mean:.1f}", 6.2, "end")
    body += text(left, y(loads[0]) - 9.6, f"Busiest pool: {loads[0]:.1f} Gb/s", 6.2, weight=600)
    body += text(left, y(loads[0]) - 3, f"{loads[0] / mean:.1f} times the mean", 6.2)
    body += text(left + (width - left) / 2, height - 1.5, "35 pools, busiest first", 6, "middle", MUTED)
    return svg(width, height, body)


def comparison(data, base):
    plans = {method: plan(data, method) for method in PLANS}
    top_value = max(pools["load"].max() for _, pools, _ in plans.values())
    rows = (
        ("mean_distance_km", "Fibre per site", "Mean distance to the pool", lambda v: f"{v:.2f} km", min),
        ("rrh_std", "Spread in sites per pool", "Standard deviation", lambda v: f"{v:.1f} sites", min),
        ("traffic_cv_pct", "Load imbalance", "Variation of pool loads (CV)", lambda v: f"{v:.0f}%", min),
        ("capacity_saved_pct", "Capacity saved", "1 − 1 / multiplexing gain", lambda v: f"{v:.1f}%", max),
    )
    legend_w = 104
    steps = 40
    legend = "".join(f'<rect x="{i * legend_w / steps:.2f}" y="0" width="{legend_w / steps + .1:.2f}" height="5" fill="{ramp(i / steps * 2.5)}"/>' for i in range(steps))
    legend += "".join(text(legend_w * r / 2.5, 12, note, 6, anchor, MUTED) for r, note, anchor in ((0, "0", "start"), (1, "mean", "middle"), (2.5, "2.5 times", "end")))
    cells = ('<div class="side" style="grid-row:1;align-self:start"><h3>How each plan is made</h3><p>A step-by-step search improves each goal. Plans are not proven optimal.</p></div>'
             f'<div class="side" style="grid-row:2"><h3>Where the pools are and how hard they work</h3>'
             f'<p>Each circle is a pool, joined to its sites. Bigger and darker means more traffic at {TIMES[128]}.</p>'
             f'<p class="key">Load of the pool</p>{svg(legend_w, 14, legend)}</div>')
    for col, (method, (summary, pools, links)) in enumerate(plans.items(), start=2):
        name, rule = PLANS[method]
        best = " best" if method == BEST else ""
        tag = '<b class="tag">Our choice</b>' if best else ""
        cells += f'<div class="col{best}" style="grid-column:{col}"></div>'
        cells += f'<div class="head" style="grid-column:{col};grid-row:1"><h3>{name}{tag}</h3><p>{rule}</p></div>'
        cells += (f'<div class="view" style="grid-column:{col};grid-row:2">{plan_map(data, base, pools, links, 126)}'
                  f'{load_bars(pools, 98, 119.6, top_value)}</div>')
    for r, (column, label, note, show, pick) in enumerate(rows, start=3):
        values = {method: s[column] for method, (s, _, _) in plans.items()}
        winner = pick(values, key=values.get)
        cells += f'<div class="rule" style="grid-row:{r}"></div><div class="side" style="grid-row:{r}"><h3>{label}</h3><p>{note}</p></div>'
        for col, (method, value) in enumerate(values.items(), start=2):
            win = " win" if method == winner else ""
            cells += (f'<div class="cell{win}" style="grid-column:{col};grid-row:{r}"><span>{show(value)}</span>'
                      f'<i><u style="width:{value / max(values.values()) * 100:.1f}%"></u></i>{"<em>best</em>" if win else ""}</div>')
    return f'<div class="compare">{cells}</div>'


# ---------------------------------------------------------------- page

def page(data, base):
    near, best, mux = (plan(data, m)[0] for m in ("nearest", BEST, "mux_relocated"))
    demand, sites = data["demand"], data["sites"]
    ceiling = 1 - demand.sum(axis=0).max() / demand.max(axis=1).sum()
    example, _ = example_pool(data)
    day = cv_through_day(plan(data, BEST)[2], demand)
    counts = sites["traffic_category"].value_counts()
    key = "".join(f'<li><s style="background:{color}"></s>{label} <b>{counts[name]}</b></li>' for name, (label, color) in TYPES.items())
    fill = {
        "base": base_symbol(base), "map1": scenario_map(data, base, 214), "diagram": cran_diagram(), "key": key,
        "profiles": profile_chart(334, 84), "network": network_chart(data, 334, 62), "pool": pool_chart(data, 334, 118),
        "compare": comparison(data, base),
        "cv0": f"{near.traffic_cv_pct:.0f}%", "cv1": f"{best.traffic_cv_pct:.0f}%",
        "mx0": f"{near.max_to_mean_load:.1f}", "mx1": f"{best.max_to_mean_load:.1f}",
        "km0": f"{near.mean_distance_km:.1f}", "km1": f"{best.mean_distance_km:.1f}",
        "extra": f"{best.mean_distance_km - near.mean_distance_km:.2f}",
        "saved": f"{best.capacity_saved_pct:.1f}%", "saved_mux": f"{mux.capacity_saved_pct:.1f}%",
        "cv_mux": f"{mux.traffic_cv_pct:.0f}%", "mx_mux": f"{mux.max_to_mean_load:.1f}", "ceiling": f"{ceiling:.0%}",
        "cv_day": f"{day.max():.0f}%", "cv_day_at": TIMES[day.argmax()],
        "apart": f"{example.rrh_peaks_gb * GBPS:.2f}", "together": f"{example.own_peak_gb * GBPS:.2f}", "gain": f"{example.mux_gain:.2f}",
        "cut": f"{(1 - best.traffic_cv_pct / near.traffic_cv_pct) * 100:.0f}%",
    }
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for name, value in fill.items():
        assert "{{" + name + "}}" in html, f"{name} is not used in template.html"
        html = html.replace("{{" + name + "}}", str(value))
    assert "{{" not in html, html[html.index("{{"):][:40]
    (HERE / "poster.html").write_text(html, encoding="utf-8")


def chrome(*arguments):
    found = shutil.which("chrome") or next(
        (p for p in (Path(os.environ.get(v, "")) / "Google/Chrome/Application/chrome.exe" for v in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")) if p.is_file()), None)
    if not found:
        sys.exit("Chrome was not found: open poster.html in a browser and print it to PDF.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([str(found), "--headless", "--disable-gpu", f"--user-data-dir={profile}", *arguments,
                        (HERE / "poster.html").as_uri()], check=True, capture_output=True, timeout=120)


def main():
    data, base = load()
    check_claims(data)
    page(data, base)
    chrome("--no-pdf-header-footer", f"--print-to-pdf={HERE / 'cran_poster.pdf'}")
    chrome("--hide-scrollbars", "--window-size=4494,3179", f"--screenshot={HERE / 'cran_poster.png'}")


if __name__ == "__main__":
    main()
