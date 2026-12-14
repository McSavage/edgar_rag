"""Figures for post/follow_the_money.md.

Run from the repo root with the project virtualenv:  python post/follow_the_money_figures.py
Reads the edgar_rag database (financial_metrics / financial_facts_clean) and writes
post/figures/fm*.png. Figures quoted from filing text (NVIDIA supply commitments,
Anthropic's committed spend, contract dates) are typed in below with their source filing.
Same visual style as the first post's figures (edgar_rag_use_cases.ipynb).
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from sqlalchemy import text

from edgar_rag import db

OUT = Path(__file__).resolve().parent / "figures"

SURFACE, GRID, MUTED, INK = "#fcfcfb", "#e1e0d9", "#898781", "#0b0b0b"
mpl.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#c3c2b7", "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
    "ytick.left": False, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": MUTED, "text.color": INK, "font.size": 10, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 110,
})

# Layer colours (validated as a set: blue, green, yellow, violet). Yellow is below 3:1 on the
# surface, so every yellow mark carries a direct label.
HYPER, CHIPS, POWER, WIRES, LAB = "#2a78d6", "#008300", "#eda100", "#6250d6", "#e34948"
SEG = {"AWS": "#eb6834", "Intelligent Cloud": "#2a78d6", "Google Cloud": "#1baf7a"}
IPP_COL = {"CEG": "#eda100", "VST": "#e34948", "TLN": "#2a78d6"}
UTIL_COL = {"D": "#6250d6", "AEP": "#1baf7a", "EXC": "#2a78d6"}

BIG5 = ["MSFT", "AMZN", "GOOGL", "META", "ORCL"]
AI_INFRA = BIG5 + ["CRWV"]
IPP, UTIL = ["CEG", "VST", "TLN"], ["D", "AEP", "EXC"]
NAMES = {"CEG": "Constellation", "VST": "Vistra", "TLN": "Talen", "D": "Dominion", "AEP": "AEP", "EXC": "Exelon"}


def sql(query, **params):
    with db.get_engine().connect() as conn:
        return pd.read_sql(text(query), conn, params=params)


def metric(name, period="Q", tickers=None):
    df = sql("""SELECT ticker, period_start, period_end, fiscal_year, value::float AS value
                FROM financial_metrics WHERE metric = :m AND fiscal_period = :p""", m=name, p=period)
    if tickers:
        df = df[df["ticker"].isin(tickers)]
    df["period_end"] = pd.to_datetime(df["period_end"])
    df["cal_q"] = calendar_quarter(df)
    return df.sort_values(["ticker", "period_end"]).reset_index(drop=True)


def calendar_quarter(df):
    """Calendar quarter a fiscal quarter mostly falls in.

    The first post placed each quarter in the calendar quarter it ends in, which is right for
    Microsoft and Oracle (quarters end on calendar month-ends). NVIDIA's quarters end about four
    weeks after a calendar quarter (late Jan / Apr / Jul / Oct), so its Aug-Oct quarter would land
    in Q4. Shifting its end date back 45 days puts each NVIDIA quarter in the calendar quarter it
    overlaps most.
    """
    end = pd.to_datetime(df["period_end"])
    shift = df["ticker"].eq("NVDA").map({True: pd.Timedelta(days=45), False: pd.Timedelta(0)})
    return (end - shift).dt.to_period("Q")


def wide(df):
    return df.pivot_table(index="cal_q", columns="ticker", values="value").sort_index()


def year_ticks(ax, index):
    pos = [i for i, p in enumerate(index) if p.quarter == 1]
    ax.set_xticks(pos, [str(index[i].year) for i in pos])


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def nvidia_hyperscale():
    """NVIDIA's Hyperscale revenue by calendar quarter ($B), on its current customer grouping.

    In its 10-Q of August 2026 NVIDIA moved one company from AI Clouds into Hyperscale and recast
    prior periods, but the first quarter was only ever reported on its own before that. So first
    quarters are the recast half-year minus the recast second quarter. No filing gives the quarter
    to January 2026.
    """
    h = sql("""SELECT period_start, period_end, duration_days AS days, value::float / 1000 AS value
               FROM financial_facts_clean WHERE ticker = 'NVDA' AND label = 'Revenue by product: Hyperscale'""")
    h["period_start"], h["period_end"] = pd.to_datetime(h["period_start"]), pd.to_datetime(h["period_end"])
    quarters = h[h["days"] < 100].set_index("period_end")["value"].to_dict()
    for half in h[h["days"].between(150, 200)].itertuples():
        first = h[(h["days"] < 100) & (h["period_start"] == half.period_start)]["period_end"].iloc[0]
        quarters[first] = half.value - quarters[half.period_end]
    s = pd.DataFrame({"ticker": "NVDA", "period_end": list(quarters), "value": list(quarters.values())})
    return s.assign(cal_q=calendar_quarter(s)).set_index("cal_q")["value"].sort_index()


# --------------------------------------------------------------------------------------
# 1. NVIDIA revenue against hyperscaler + CoreWeave capex
# --------------------------------------------------------------------------------------
def fig_nvidia_share():
    cap = wide(metric("capex", tickers=AI_INFRA))
    rev = wide(metric("revenue", tickers=["NVDA"]))["NVDA"]
    complete = cap[BIG5].notna().all(axis=1)
    capex = cap[complete].sum(axis=1)
    d = pd.DataFrame({"capex": capex, "nvda": rev}).loc["2020Q1":].dropna() / 1000
    d["ratio"] = 100 * d["nvda"] / d["capex"]
    d["hyperscale"] = nvidia_hyperscale()
    d["hyperscale_ratio"] = 100 * d["hyperscale"] / d["capex"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    x = range(len(d))
    ax.bar([i - 0.2 for i in x], d["capex"], width=0.4, color=HYPER, label="Hyperscaler + CoreWeave capex")
    ax.bar([i + 0.2 for i in x], d["nvda"], width=0.4, color=CHIPS, label="NVIDIA revenue")
    for col, off in (("capex", -0.2), ("nvda", 0.2)):
        ax.annotate(f"${d[col].iloc[-1]:,.0f}B", (len(d) - 1 + off, d[col].iloc[-1]), ha="center", va="bottom", fontsize=9)
    year_ticks(ax, d.index)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Quarterly: what the buyers spend, and what NVIDIA sells ($B)")

    ax = axes[1]
    xs = d.index.to_timestamp(how="end")
    ax.plot(xs, d["ratio"], color=CHIPS)
    ax.plot(xs, d["hyperscale_ratio"], color=CHIPS, linestyle=(0, (2, 1)), marker="o", markersize=4)
    for col, name in (("ratio", "Total"), ("hyperscale_ratio", "Hyperscale\n customers only")):
        ax.annotate(f" {name} {d[col].iloc[-1]:.0f}%", (xs[-1], d[col].iloc[-1]), fontsize=9, va="center")
    ax.set_xlim(right=xs[-1] + pd.Timedelta(days=700))
    ax.set_ylim(0, 65)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
    ax.set_xticks([pd.Timestamp(y, 1, 1) for y in range(xs[0].year, xs[-1].year + 1)])  # none under the end labels
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
    ax.set_title("NVIDIA revenue as % of that capex")
    plt.tight_layout()
    save(fig, "fm01_nvidia_vs_capex.png")
    return d


# --------------------------------------------------------------------------------------
# 2. Operating income: NVIDIA's data-center segment against the three cloud segments
# --------------------------------------------------------------------------------------
def fig_margin_stack():
    s = sql("""SELECT ticker, segment, label, period_end, value::float / 1000 AS value
               FROM financial_facts_clean
               WHERE fiscal_period = 'Q' AND label IN ('Segment revenue', 'Segment operating income')
                 AND segment IN ('AWS', 'Intelligent Cloud', 'Google Cloud', 'Compute & Networking')""")
    s["period_end"] = pd.to_datetime(s["period_end"])
    s["cal_q"] = calendar_quarter(s)
    oi = s[s["label"] == "Segment operating income"].pivot_table(index="cal_q", columns="segment", values="value")
    rv = s[s["label"] == "Segment revenue"].pivot_table(index="cal_q", columns="segment", values="value")
    # Microsoft re-segmented from its September 2026 quarter, so the comparison ends in Q2 2026.
    oi, rv = oi.loc["2021Q1":"2026Q2"], rv.loc["2021Q1":"2026Q2"]
    clouds = ["AWS", "Intelligent Cloud", "Google Cloud"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    ax = axes[0]
    xs = oi.index.to_timestamp(how="end")
    ax.stackplot(xs, *[oi[c].fillna(0) for c in clouds], colors=[SEG[c] for c in clouds],
                 labels=["AWS", "Microsoft Intelligent Cloud", "Google Cloud"], edgecolor=SURFACE, linewidth=1)
    ax.plot(xs, oi["Compute & Networking"], color=CHIPS, label="NVIDIA Compute & Networking")
    total = oi[clouds].sum(axis=1)
    ax.annotate(f" Three clouds ${total.iloc[-1]:,.1f}B", (xs[-1], total.iloc[-1]), fontsize=9, va="top")
    ax.annotate(f" NVIDIA ${oi['Compute & Networking'].iloc[-1]:,.1f}B", (xs[-1], oi["Compute & Networking"].iloc[-1]), fontsize=9, va="center")
    ax.set_xlim(right=xs[-1] + pd.Timedelta(days=420))
    ax.xaxis.set_major_locator(mpl.dates.YearLocator())
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Quarterly segment operating income ($B)")

    ax = axes[1]
    margin = 100 * oi / rv
    for c, name, col in (("Compute & Networking", "NVIDIA C&N", CHIPS), ("AWS", "AWS", SEG["AWS"]),
                         ("Intelligent Cloud", "Intelligent Cloud", SEG["Intelligent Cloud"]),
                         ("Google Cloud", "Google Cloud", SEG["Google Cloud"])):
        m = margin[c].dropna()
        ax.plot(m.index.to_timestamp(how="end"), m.values, color=col, label=name)
        nudge = {"Intelligent Cloud": 4, "AWS": 0, "Google Cloud": -4}.get(c, 0)  # keep end labels apart
        ax.annotate(f" {name} {m.iloc[-1]:.0f}%", (m.index[-1].to_timestamp(how="end"), m.iloc[-1] + nudge), fontsize=9, va="center")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xlim(right=xs[-1] + pd.Timedelta(days=520))
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
    ax.xaxis.set_major_locator(mpl.dates.YearLocator())
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
    ax.set_title("Segment operating margin")
    plt.tight_layout()
    save(fig, "fm02_margin_stack.png")
    return oi, margin


# --------------------------------------------------------------------------------------
# 3. NVIDIA's supply and capacity commitments (from the text of its filings)
# --------------------------------------------------------------------------------------
NVDA_SUPPLY = [  # (quarter end, $B, filing) - "inventory purchase and long-term supply and capacity obligations"
    ("2023-04-30", 7.27, "10-Q 2023-05"), ("2023-07-30", 11.15, "10-Q 2023-08"), ("2023-10-29", 17.11, "10-Q 2023-11"),
    ("2024-01-28", 16.1, "10-K 2024-02"), ("2024-04-28", 18.8, "10-Q 2024-05"), ("2024-07-28", 27.8, "10-Q 2024-08"),
    ("2024-10-27", 28.9, "10-Q 2024-11"), ("2025-01-26", 30.8, "10-K 2025-02"), ("2025-04-27", 29.8, "10-Q 2025-05"),
    # 2025-07-27 is missing: that 10-Q gives only the total of all commitments (NVDA_JUL25_ALL).
    ("2025-10-26", 50.3, "10-Q 2025-11"),  # reworded: "manufacturing production, long-term supply and capacity ... commitments"
    ("2026-01-25", 95.2, "10-K 2026-02"), ("2026-04-26", 119.0, "10-Q 2026-08 (prior quarter)"),
    ("2026-07-26", 279.0, "10-Q 2026-08"), ("2026-10-25", 390.0, "10-Q 2026-12"),
]
NVDA_JUL25_ALL = 45.774  # 10-Q 2025-08, note 11: also cloud-service, investment and other commitments


def fig_nvidia_commitments():
    d = pd.DataFrame(NVDA_SUPPLY, columns=["date", "value", "src"])
    d["date"] = pd.to_datetime(d["date"])
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.bar(d["date"], d["value"], width=60, color=CHIPS)
    for r in d.itertuples():
        ax.annotate(f"${r.value:,.0f}B", (r.date, r.value), ha="center", va="bottom", fontsize=8.5)
    jul = pd.Timestamp("2025-07-27")
    ax.bar([jul], [NVDA_JUL25_ALL], width=60, facecolor="none", edgecolor=CHIPS, linewidth=1.2, linestyle="--")
    ax.annotate(f"${NVDA_JUL25_ALL:,.0f}B", (jul, NVDA_JUL25_ALL), ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.annotate("Jul 2025: all commitments,\nnot only supply and capacity", (jul, NVDA_JUL25_ALL + 18), xytext=(jul, 110),
                ha="center", fontsize=8.5, color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    ax.xaxis.set_major_locator(mpl.dates.YearLocator())
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
    ax.set_title("NVIDIA: supply and capacity commitments at each quarter end ($B)")
    save(fig, "fm03_nvidia_commitments.png")


# --------------------------------------------------------------------------------------
# 4. Anthropic: revenue, and committed spend by when it falls due (424B4, 2026-11-19)
# --------------------------------------------------------------------------------------
def fig_anthropic():
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    labels, vals = ["2023", "2024", "2025", "9 months\nto Sep 2026"], [0.041, 0.386, 4.6, 33.2]
    ax.bar(labels, vals, color=LAB, width=0.6)
    for i, v in enumerate(vals):
        ax.annotate(f"${v * 1000:,.0f}M" if v < 1 else f"${v:,.1f}B", (i, v), ha="center", va="bottom", fontsize=9)
    ax.set_title("Anthropic revenue ($B)")

    ax = axes[1]
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", length=0)
    parts = [("Due in the 12 months\nto Sep 2027", 70.7, 1.0), ("Rest of the period\nto end-2030", 451.6 - 70.7, 0.65),
             ("2031 to 2045", 900.9 - 451.6, 0.35)]
    left = 0
    for name, v, a in parts:
        ax.barh([0], [v], left=left, color=LAB, alpha=a, height=0.5, edgecolor=SURFACE, linewidth=2)
        ax.annotate(f"{name}\n${v:,.0f}B", (left + v / 2, 0.32), ha="center", va="bottom", fontsize=9)
        left += v
    ax.barh([-0.9], [33.2], color=LAB, height=0.5)
    ax.annotate("  Revenue, first nine months of 2026: $33.2B", (33.2, -0.9), va="center", fontsize=9)
    ax.set_yticks([0, -0.9], ["Committed spend\n$900.9B", "For scale"])
    ax.set_ylim(-1.4, 1.2)
    ax.set_xlim(0, 960)
    ax.set_title("Anthropic: purchase and lease commitments, by when they fall due ($B)")
    plt.tight_layout()
    save(fig, "fm04_anthropic.png")


# --------------------------------------------------------------------------------------
# 5. Power producers: contracted backlog (remaining performance obligations)
# --------------------------------------------------------------------------------------
def fig_power_backlog():
    rpo = metric("remaining_performance_obligations", "instant", IPP)
    w = rpo.pivot_table(index="period_end", columns="ticker", values="value") / 1000
    w = w.loc["2022-01-01":]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for t in IPP:
        s = w[t].dropna()
        ax.plot(s.index, s.values, color=IPP_COL[t], marker="o", markersize=5, label=NAMES[t])
        ax.annotate(f" {NAMES[t]} ${s.iloc[-1]:,.1f}B", (s.index[-1], s.iloc[-1]), fontsize=9, va="center")
    ax.set_xlim(right=ax.get_xlim()[1] + 230)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Power producers: contracted revenue not yet recognised ($B)")
    save(fig, "fm05_power_backlog.png")
    return w


# --------------------------------------------------------------------------------------
# 6. Who is building: capex relative to depreciation, trailing four quarters
# --------------------------------------------------------------------------------------
def fig_who_builds():
    tickers = AI_INFRA + ["NVDA"] + IPP + UTIL
    cap, dep = wide(metric("capex", tickers=tickers)), wide(metric("depreciation_amortization", tickers=tickers))
    ratio = {}
    for t in tickers:
        c, dd = cap[t].dropna(), dep[t].dropna()
        idx = c.index.intersection(dd.index)[-4:]
        if len(idx) == 4:
            ratio[t] = (c[idx].sum() / dd[idx].sum(), idx[-1])
    r = pd.DataFrame(ratio, index=["ratio", "to"]).T.sort_values("ratio")
    layer = {**{t: HYPER for t in AI_INFRA}, "NVDA": CHIPS, **{t: POWER for t in IPP}, **{t: WIRES for t in UTIL}}
    label = {"MSFT": "Microsoft", "AMZN": "Amazon", "GOOGL": "Alphabet", "META": "Meta", "ORCL": "Oracle",
             "CRWV": "CoreWeave", "NVDA": "NVIDIA", **NAMES}
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", length=0)
    y = range(len(r))
    ax.barh(y, r["ratio"].astype(float), color=[layer[t] for t in r.index], height=0.65)
    for i, (t, row) in enumerate(r.iterrows()):
        ax.annotate(f" {row['ratio']:.1f}x", (row["ratio"], i), va="center", fontsize=9)
    ax.set_yticks(list(y), [label[t] for t in r.index])
    ax.axvline(1, color=MUTED, linewidth=1, linestyle="--")
    handles = [mpl.patches.Patch(color=c, label=n) for c, n in
               ((HYPER, "Hyperscalers and CoreWeave"), (CHIPS, "Chips"), (WIRES, "Regulated utilities"), (POWER, "Power producers"))]
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    ax.set_title("Capex as a multiple of depreciation, latest four quarters")
    save(fig, "fm06_who_builds.png")
    return r


# --------------------------------------------------------------------------------------
# 7. Regulated utilities: capex and long-term debt
# --------------------------------------------------------------------------------------
def fig_utilities():
    cap = metric("capex", "FY", ["D", "AEP"]).pivot_table(index="fiscal_year", columns="ticker", values="value")
    # Exelon's consolidated capex includes Exelon Generation (now Constellation) until 2021; use the sum
    # of its four utility segments so the series is utilities only throughout.
    exc = sql("""SELECT fiscal_year, sum(value::float) AS value FROM financial_facts_clean
                 WHERE ticker = 'EXC' AND label = 'Segment capital expenditures' AND fiscal_period = 'FY'
                   AND segment IN ('Commonwealth Edison Co', 'PECO Energy Co', 'Baltimore Gas and Electric Company',
                                   'Pepco Holdings LLC')
                 GROUP BY 1""").set_index("fiscal_year")["value"]
    cap["EXC"] = exc
    cap = cap.loc[2019:2025] / 1000
    debt = metric("long_term_debt", "instant", UTIL).pivot_table(index="period_end", columns="ticker", values="value") / 1000
    debt = debt.loc["2022-12-31":]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    ax = axes[0]
    for t in UTIL:
        s = cap[t].dropna()
        ax.plot(s.index, s.values, color=UTIL_COL[t], marker="o", markersize=4)
        nudge = {"EXC": 0.25, "AEP": -0.25}.get(t, 0)
        ax.annotate(f" {NAMES[t]} ${s.iloc[-1]:,.1f}B", (s.index[-1], s.iloc[-1] + nudge), fontsize=9, va="center")
    ax.set_xlim(right=2026.4)
    ax.set_xticks(range(2019, 2026))
    ax.set_title("Capex per year ($B; Exelon: its four utilities)")
    ax = axes[1]
    for t in UTIL:
        s = debt[t].dropna()
        ax.plot(s.index, s.values, color=UTIL_COL[t], marker="o", markersize=3)
        ax.annotate(f" {NAMES[t]} ${s.iloc[-1]:,.1f}B", (s.index[-1], s.iloc[-1]), fontsize=9, va="center")
    ax.set_xlim(right=ax.get_xlim()[1] + 200)
    ax.xaxis.set_major_locator(mpl.dates.YearLocator())
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
    ax.set_title("Long-term debt ($B)")
    plt.tight_layout()
    save(fig, "fm07_utilities.png")
    return cap, debt


# --------------------------------------------------------------------------------------
# 8. The clocks: dated commitments quoted in the filings
# --------------------------------------------------------------------------------------
TIMELINE = [  # (label, start, end, colour, note)  - years as decimals
    ("Anthropic: compute commitments", 2026.75, 2030.99, LAB, "$452B by end-2030"),
    ("", 2031.0, 2045.99, LAB, "$449B 2031-2045"),
    ("NVIDIA: data center leases start", 2026.85, 2033.0, CHIPS, "leases begin late 2026 to FY2033; terms up to 20 years"),
    ("Talen → AWS (Susquehanna)", 2026.25, 2042.99, POWER, "up to 1,920 MW to 2042"),
    ("Constellation → Meta (Clinton)", 2027.42, 2047.42, POWER, "20 years from June 2027"),
    ("Vistra → AWS (Comanche Peak)", 2027.75, 2032.0, POWER, "ramp to 1,200 MW"),
    ("", 2032.0, 2047.75, POWER, "20 years"),
    ("AEP Texas: large-load letters", 2026.0, 2031.0, WIRES, "letters of agreement for ~49 GW of new load by 2031"),
]
MILESTONES = [  # (row label, year, text)
    ("AEP Ohio: 765 kV lines for 10.4 GW campus", [2028.99, 2029.99, 2030.99], "lines 1, 2, 3"),
    ("Constellation: Crane restart grid upgrades", [2030.99], "some upgrades as late as Dec 2030"),
]


def fig_timeline():
    rows = []
    for lab, *_ in TIMELINE:
        if lab and lab not in rows:
            rows.append(lab)
    rows += [m[0] for m in MILESTONES]
    ypos = {lab: len(rows) - 1 - i for i, lab in enumerate(rows)}
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", length=0)
    current = None
    for lab, start, end, col, note in TIMELINE:
        current = lab or current
        y = ypos[current]
        first = bool(lab)
        ax.barh(y, end - start, left=start, color=col, alpha=1.0 if first else 0.45, height=0.55,
                edgecolor=SURFACE, linewidth=2)
        ax.annotate(note, (start + 0.15, y + 0.33), fontsize=8.5, va="bottom")
    for lab, years, note in MILESTONES:
        y = ypos[lab]
        ax.plot(years, [y] * len(years), "D", color=WIRES if lab.startswith("AEP") else POWER, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(note, (years[0] + 0.15 - (0.0 if len(years) > 1 else 0), y + 0.3), fontsize=8.5, va="bottom")
    ax.axvline(2026.95, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("Dec 2026", (2026.95, -0.55), fontsize=8.5, color=MUTED, ha="left", va="bottom")
    ax.set_yticks(list(ypos.values()), list(ypos.keys()))
    ax.set_xlim(2025.8, 2048.5)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xticks(range(2026, 2049, 2))
    ax.set_title("Dates the filings put on the build-out")
    save(fig, "fm08_timeline.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    d = fig_nvidia_share()
    print(d.tail(14).round(2).to_string())
    oi, margin = fig_margin_stack()
    print(oi.tail(6).round(1).to_string()); print(margin.tail(4).round(0).to_string())
    fig_nvidia_commitments()
    fig_anthropic()
    print(fig_power_backlog().tail(8).round(2).to_string())
    print(fig_who_builds().to_string())
    cap, debt = fig_utilities()
    print(cap.round(2).to_string()); print(debt.round(1).to_string())
    fig_timeline()
