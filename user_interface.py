"""
Roller Coaster Energy Simulator - Streamlit web app (pure Python)

Run locally:   streamlit run user_interface.py
Deploy:        Streamlit Community Cloud (connect this GitHub repo, main file = user_interface.py)
"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from roller_coaster_math import (
    LIMITS, MS_TO_MPH, M_TO_FT, V_LIMIT_MS, V_LIMIT_MPH,
    simulate, autotune_mu, track_height, G, build_track,
)

PURPLE, GREEN, BLUE, RED, ORANGE = "#7b2cbf", "#1b998b", "#2563eb", "#e11d48", "#f59e0b"
NAVY, INK, MUTED = "#16213e", "#1e293b", "#64748b"

st.set_page_config(page_title="Roller Coaster Energy Simulator", page_icon="🎢", layout="wide")

st.markdown(
    f"""
    <style>
      .hero {{background:{NAVY};padding:16px 22px;border-radius:12px;margin-bottom:10px}}
      .hero h1 {{color:white;margin:0;font-size:1.9rem}}
      .hero span {{color:#a9b6d8}}
      div[data-testid="stMetric"] {{background:linear-gradient(135deg,#1e3a8a,#1d4ed8);border:1px solid #3b82f6;border-left:5px solid #ef4444;border-radius:10px;padding:10px 14px}} div[data-testid="stMetric"] * {{color:#ffffff !important}} div[data-testid="stMetricLabel"] * {{color:#bfdbfe !important}}
    </style>
    <div class="hero"><h1>🎢 Roller Coaster Energy Simulator</h1>
    <span>Potential → kinetic energy along a piece-wise track</span></div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ inputs
# The controls are limited so that no combination can break a project
# requirement (bumps > 5, track 300-1200 m, cart reaches the end, final
# speed < 10 m/s and < 25 mph). The friction range and the tallest allowed
# starting height are worked out from the other settings.
MU_GRID = np.round(np.arange(0, 301) * 0.001, 3)
H_MIN, H_MAX = 5.0, 120.0
MARGIN = 0.02  # m/s kept below the speed limits


@st.cache_data(show_spinner=False)
def passing_mus(height, bumps, length):
    """Boolean array: which friction values on MU_GRID give a passing ride."""
    p = dict(mass=1.0, height=height, bumps=bumps, length=length, mu=0.0)
    nx, ny, _ = build_track(p)
    x = np.linspace(0, length, 3000)
    y = track_height(x, nx, ny)
    s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    ke = height - y[None, :] - MU_GRID[:, None] * s[None, :]  # energy / (m*g)
    moving = ke > 1e-9
    first = moving.argmax(axis=1)
    after = np.arange(x.size)[None, :] >= first[:, None]
    stalls = (~moving.any(axis=1)) | ((ke < 0) & after).any(axis=1)
    v_end = np.sqrt(2 * G * np.clip(ke[:, -1], 0, None))
    fast_ok = (v_end < V_LIMIT_MS - MARGIN) & (v_end * MS_TO_MPH < V_LIMIT_MPH - MARGIN)
    return (~stalls) & (ke[:, -1] > 1e-6) & fast_ok


def mu_range(height, bumps, length):
    """(lowest, highest) friction that passes, or None if nothing passes."""
    ok = np.where(passing_mus(float(height), int(bumps), float(length)))[0]
    return (float(MU_GRID[ok[0]]), float(MU_GRID[ok[-1]])) if ok.size else None


@st.cache_data(show_spinner=False)
def tallest_height(bumps, length):
    """Tallest starting height (0.5 m steps) that still has a passing friction."""
    lo, hi = int(H_MIN * 2), int(H_MAX * 2)
    if mu_range(hi / 2, bumps, length) is not None: return hi / 2
    while hi - lo > 1: mid = (lo + hi) // 2; lo, hi = (lo, mid) if mu_range(mid / 2, bumps, length) is None else (mid, hi)
    return lo / 2


ss = st.session_state
for _k, _v in dict(mass=500, height=30.0, bumps=7, length=800).items(): ss.setdefault(_k, _v)
if "mu" not in ss: ss["mu"] = round(autotune_mu(dict(mass=500.0, height=30.0, bumps=7, length=800.0, mu=0.0)), 3)


def clamp_state():
    """Pull every setting back into the range that keeps the ride valid."""
    hmax = tallest_height(int(ss["bumps"]), float(ss["length"]))
    ss["height"] = float(min(max(ss["height"], H_MIN), hmax))
    lo, hi = mu_range(ss["height"], ss["bumps"], ss["length"])
    ss["mu"] = round(min(max(ss["mu"], lo), hi), 3)
    return hmax, lo, hi


def tune_friction():
    p = dict(mass=ss["mass"], height=ss["height"], bumps=ss["bumps"], length=ss["length"], mu=0.0)
    lo, hi = mu_range(ss["height"], ss["bumps"], ss["length"])
    ss["mu"] = round(min(max(autotune_mu(p, 8.0), lo), hi), 3)


hmax, mu_lo, mu_hi = clamp_state()

with st.sidebar:
    st.header("1 · Design your coaster")
    mass = st.slider("Cart mass (kg)", 50, 5000, step=10, key="mass")
    height = st.slider("Initial height (m)", H_MIN, max(hmax, H_MIN + 0.5), step=0.5, key="height")
    st.caption(f"Tallest height allowed for this track: {hmax:g} m")
    bumps = st.slider("Number of bumps", 6, 15, step=1, key="bumps")
    length = st.slider("Total track length (m)", 300, 1200, step=10, key="length")
    mu = st.slider("Friction coefficient", mu_lo, mu_hi, step=0.001, format="%.3f", key="mu") if mu_hi > mu_lo else mu_lo
    if mu_hi <= mu_lo: st.caption(f"Friction coefficient: {mu_lo:.3f} (the only value that works here)")
    st.button("Auto-tune friction (finish at 8 m/s)", on_click=tune_friction, use_container_width=True)
    st.caption(f"Track length: {length * M_TO_FT:,.0f} ft")

params = dict(mass=float(mass), height=float(height), bumps=int(bumps), length=float(length), mu=float(mu))

try:
    r = simulate(params)
except ValueError as err:  # same idea as the INPUT ERROR message
    st.error(f"INPUT ERROR: {err}")
    st.stop()

# ------------------------------------------------------------------ results
c1, c2, c3, c4 = st.columns(4)
c1.metric("MAX PE", f"{r['max_pe'] / 1000:,.1f} kJ", help="m · g · h at the top of bump 1")
c2.metric("FINAL KE", f"{r['final_ke'] / 1000:,.2f} kJ")
c3.metric("FINAL SPEED", f"{r['final_v']:.1f} m/s", f"{r['final_v_mph']:.1f} mph", delta_color="off")
c4.metric("LOST TO FRICTION", f"{r['total_loss'] / 1000:,.1f} kJ", f"{r['path_length']:,.0f} m of track", delta_color="off")


# ------------------------------------------------------------------ plots
def base_layout(fig, title, xlab, ylab):
    fig.update_layout(
        template="plotly_white", height=560, title=dict(text=title, font=dict(size=20, color=INK)),
        xaxis_title=xlab, yaxis_title=ylab, margin=dict(l=60, r=30, t=70, b=50),
        legend=dict(orientation="h", y=1.02, x=0.0, yanchor="bottom"),
        font=dict(color=MUTED),
    )
    return fig


def track_figure():
    L, h0 = params["length"], params["height"]
    fx = np.linspace(0, L, 800)
    fy = track_height(fx, r["node_x"], r["node_y"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fx, y=fy, mode="lines", fill="tozeroy", fillcolor="rgba(123,44,191,0.08)",
                             line=dict(color="#cbd5e1", width=3, dash="dash" if r["stalled"] else "solid"),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=r["x"], y=r["y"], mode="lines", line=dict(color=PURPLE, width=4),
                             name="Track (piece-wise function)", hovertemplate="x=%{x:.0f} m<br>y=%{y:.1f} m<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, L], y=[h0, h0], mode="lines", line=dict(color=BLUE, width=1.5, dash="dash"),
                             name="Initial energy level", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=r["x"], y=h0 - params["mu"] * r["s"], mode="lines",
                             line=dict(color=ORANGE, width=1.8, dash="dash"),
                             name="Energy left after friction", hoverinfo="skip"))
    ext = [(x, y) for x, y, k in zip(r["node_x"], r["node_y"], r["node_kind"]) if k in ("max", "min")]
    fig.add_trace(go.Scatter(x=[e[0] for e in ext], y=[e[1] for e in ext], mode="markers",
                             marker=dict(size=11, color=GREEN, line=dict(color="white", width=2)),
                             name="Min / max points", hovertemplate="x=%{x:.0f} m<br>y=%{y:.1f} m<extra></extra>"))
    fig.add_trace(go.Scatter(x=[r["x"][0]], y=[r["y"][0]], mode="markers", name="Cart",
                             marker=dict(size=18, symbol="square", color=NAVY, line=dict(color="white", width=2))))
    cart_idx = len(fig.data) - 1

    # animation frames (uniform in simulation time)
    total_t = float(r["t"][-1])
    n_frames = 120
    idx = np.unique(np.searchsorted(r["t"], np.linspace(0, total_t, n_frames)).clip(0, len(r["x"]) - 1))
    speed = max(1.0, total_t / 14.0)                      # never longer than ~14 s on screen
    dur = max(20, int(total_t / len(idx) * 1000 / speed))
    fig.frames = [
        go.Frame(name=str(k), traces=[cart_idx],
                 data=[go.Scatter(x=[r["x"][i]], y=[r["y"][i]])],
                 layout=go.Layout(title_text=f"t = {r['t'][i]:.1f} s    v = {r['v'][i]:.1f} m/s "
                                             f"({r['v'][i] * MS_TO_MPH:.1f} mph)    KE = {r['ke'][i] / 1000:.1f} kJ"))
        for k, i in enumerate(idx)
    ]
    fig.update_layout(updatemenus=[dict(
        type="buttons", direction="left", x=0.0, y=-0.12, xanchor="left", yanchor="top",
        buttons=[
            dict(label="▶  Ride!", method="animate",
                 args=[None, dict(frame=dict(duration=dur, redraw=True), fromcurrent=True,
                                  transition=dict(duration=0))]),
            dict(label="⏸  Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                    transition=dict(duration=0))]),
        ])])

    # annotations like the project sketch
    ann = lambda x, y, t, ax, ay, c=MUTED: dict(x=x, y=y, text=t, showarrow=True, arrowhead=2, arrowcolor=c,
                                                ax=ax, ay=ay, font=dict(color=c, size=13))
    anns = [
        ann(0, h0, "Max potential energy", 80, -40),
        ann(r["node_x"][1] * 0.45, float(track_height([r["node_x"][1] * 0.45], r["node_x"], r["node_y"])[0]),
            "Piece-wise function<br>for the track", 70, -30),
        ann(r["x"][-1], r["y"][-1], "Cart stalls here" if r["stalled"] else "Final kinetic energy",
            -50, -70, RED if r["stalled"] else MUTED),
        dict(xref="paper", yref="paper", x=0.985, y=0.97, xanchor="right", yanchor="top", showarrow=False,
             align="left", bordercolor=NAVY, borderwidth=2, borderpad=10, bgcolor="white",
             text=(f"<b><span style='color:{BLUE}'>MAX PE = {r['max_pe'] / 1000:,.1f} kJ</span><br>"
                   f"<span style='color:{RED}'>FINAL KE = {r['final_ke'] / 1000:,.2f} kJ<br>"
                   f"FINAL v = {r['final_v']:.1f} m/s ({r['final_v_mph']:.1f} mph)</span></b>"),
             font=dict(size=14)),
        dict(x=0, y=h0, xanchor="left", yanchor="bottom", showarrow=False, yshift=14,
             text=f"mass m = {params['mass']:.0f} kg", font=dict(color=INK, size=12)),
    ]
    if r["stalled"]:
        fig.add_trace(go.Scatter(x=[r["x"][-1]], y=[r["y"][-1]], mode="markers", showlegend=False,
                                 marker=dict(size=16, symbol="x", color=RED)))
    fig.update_layout(annotations=anns)
    base_layout(fig, "Roller coaster track and ride (press ▶ Ride!)", "Horizontal position x (m)", "Height y (m)")
    fig.update_yaxes(range=[-0.2 * h0, 1.5 * h0])
    fig.update_xaxes(range=[-0.03 * L, 1.03 * L])
    return fig


def energy_figure():
    k = 1000.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["x"], y=r["pe"] / k, name="Potential energy", line=dict(color=BLUE, width=3),
                             fill="tozeroy", fillcolor="rgba(37,99,235,0.10)"))
    fig.add_trace(go.Scatter(x=r["x"], y=r["total"] / k, name="PE + KE", line=dict(color=INK, width=1.5, dash="dash"),
                             fill="tonexty", fillcolor="rgba(225,29,72,0.10)"))
    fig.add_trace(go.Scatter(x=r["x"], y=r["ke"] / k, name="Kinetic energy", line=dict(color=RED, width=3)))
    fig.add_trace(go.Scatter(x=r["x"], y=r["loss"] / k, name="Energy lost to friction", line=dict(color=ORANGE, width=3)))
    fig.add_hline(y=r["max_pe"] / k, line=dict(color=MUTED, width=1, dash="dot"),
                  annotation_text="initial PE", annotation_position="top right")
    base_layout(fig, "Energy along the ride", "Distance along track x (m)", "Energy (kJ)")
    fig.update_yaxes(range=[0, r["max_pe"] / k * 1.15])
    return fig


def velocity_figure():
    ymax = max(float(r["v"].max()), V_LIMIT_MS) * 1.2
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["x"], y=r["v"], name="Speed", line=dict(color=GREEN, width=3),
                             fill="tozeroy", fillcolor="rgba(27,153,139,0.12)"))
    fig.add_hline(y=V_LIMIT_MS, line=dict(color=RED, width=2, dash="dash"),
                  annotation_text="10 m/s limit", annotation_position="top left")
    fig.add_trace(go.Scatter(x=[r["x"][-1]], y=[r["v"][-1]], mode="markers",
                             name=f"Final speed = {r['final_v']:.1f} m/s",
                             marker=dict(size=13, color=RED, line=dict(color="white", width=2))))
    fig.add_trace(go.Scatter(x=[0], y=[0], yaxis="y2", opacity=0, showlegend=False, hoverinfo="skip"))
    base_layout(fig, "Speed along the ride", "Distance along track x (m)", "Speed (m/s)")
    fig.update_layout(yaxis=dict(range=[0, ymax]),
                      yaxis2=dict(overlaying="y", side="right", range=[0, ymax * MS_TO_MPH],
                                  title="Speed (mph)", showgrid=False))
    return fig


METHOD = f"""
### 1. Track (piece-wise function)
The track is built from its minima and maxima (the green dots). Between two neighbouring nodes the height is a half-cosine:

`y(x) = y1 + (y2 − y1) · [1 − cos(π (x − x1)/(x2 − x1))] / 2`

It is smooth with zero slope at every node, so each node is a true peak or valley. Bump 1 is the tallest and sets the
maximum potential energy; later bumps shrink with distance and the track ends on a flat run-out at ground level.

### 2. Energy (cart released from rest at the top of bump 1)
- `Max PE = m·g·h0` — the initial PE drives the entire motion
- `PE(x) = m·g·y(x)`
- `Loss(x) = μ·m·g·s(x)` — s is the distance travelled along the track
- `KE(x) = Max PE − PE(x) − Loss(x)`
- `v(x) = √(2·KE / m)`

### 3. Stall check
If KE drops below zero before the end, the cart cannot climb the next bump. The ride stops there and is flagged as a FAIL.

### 4. Requirements enforced by the controls
Bumps > 5 · track length 300–1200 m (1000–4000 ft) · final speed < 10 m/s (≈ 22.4 mph, so also < 25 mph) · cart reaches the end. The sliders only allow settings that meet all of these, so the ride can never fail.

### 5. Auto-tune
Final speed has a closed form, `v_f² = 2·g·(h0 − μ·s_total)`, so the button solves for the friction coefficient that gives a finish speed of 8 m/s.

### Assumptions
Point-mass cart; constant rolling-resistance coefficient applied along the arc length (normal-force variation ignored);
no air drag. Mass cancels out of the velocity but scales every energy value.
"""

tab_track, tab_energy, tab_vel, tab_method = st.tabs(["Track", "Energy", "Velocity", "Method"])
with tab_track:
    st.plotly_chart(track_figure(), use_container_width=True)
with tab_energy:
    st.plotly_chart(energy_figure(), use_container_width=True)
with tab_vel:
    st.plotly_chart(velocity_figure(), use_container_width=True)
with tab_method:
    st.markdown(METHOD)
