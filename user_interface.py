"""
We used the prompt: create a user interface for [this] rollercoaster game, using the color pallate from [this image]. the coaster should take up the majority of
the screen, with a unset ombre effect from the color pallate. There should be sliders for user input on the left side and the game title on the top, also include stats 
about the roller coaster for the user to see. The cart shoukd look like a cart, rathee than just a square, and move smoothly across the track when the user clicks run.
Roller Coaster Energy Simulator - Streamlit web app (pure Python)

Run locally: streamlit run user_interface.py
Deploy: Streamlit Community Cloud (connect this GitHub repo, main file = user_interface.py)
"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from roller_coaster_math import (
    LIMITS, MS_TO_MPH, M_TO_FT, V_LIMIT_MS, V_LIMIT_MPH,
    simulate, arc_length, end_height_for_speed, track_height, G, build_track,
)

# twilight palette
PINK, SKYBLUE, MINT, AMBER = "#a99bff", "#8fd3ff", "#8ff0cf", "#ffc46b"
TEXT, GRID = "#f6eeff", "rgba(255,255,255,0.12)"
SILHOUETTE = "#140a24"
CAR = "#ffd166"

st.set_page_config(page_title="Roller Coaster Energy Simulator", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@200;300;400;500&family=Alfa+Slab+One&family=Pacifico&display=swap');

.stApp {
    background: linear-gradient(180deg, #5c67c0 0%, #8479cc 24%, #b58fd3 48%, #de93bf 70%, #7a4585 88%, #2a1240 100%);
    background-attachment: fixed;
    font-family: 'Outfit', sans-serif;
}
[data-testid="stHeader"], [data-testid="stDecoration"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; max-width: 1600px; }

.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
[data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {
    color: #f6eeff !important;
}
[data-testid="stCaptionContainer"] { opacity: 0.8; }

h1.site-title {
    display: inline-block; font-family: 'Alfa Slab One', serif; font-weight: 400; text-transform: uppercase; letter-spacing: 0.05em; font-size: 3rem; line-height: 1.1; margin: 0; padding: 0; -webkit-text-fill-color: #efeaff; text-shadow: 1px 1px 0 #5b4bd6, -1px -1px 0 #5b4bd6, 1px -1px 0 #5b4bd6, -1px 1px 0 #5b4bd6, 0 0 12px rgba(150,170,255,0.95), 0 0 30px rgba(140,100,255,0.8); border-bottom: 5px dotted #efeaff;
}
.site-script { font-family: 'Pacifico', cursive; font-size: 2.1rem; color: #e6deff; text-shadow: 0 0 12px rgba(169,155,255,0.85); margin-left: 0.7rem; display: inline-block; transform: rotate(-4deg); } p.site-sub { font-weight: 300; letter-spacing: 0.12em; text-transform: uppercase; font-size: 0.75rem; opacity: 0.75; margin: 0 0 0.6rem 0; }

[data-testid="stSidebar"] {
    background: rgba(24, 12, 48, 0.38);
    backdrop-filter: blur(14px);
    border-right: 1px solid rgba(255,255,255,0.12);
}
[data-testid="stSidebar"] h2 { font-weight: 300; letter-spacing: 0.05em; font-size: 1.3rem; }

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 14px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] { opacity: 0.8; font-weight: 300; letter-spacing: 0.04em; }
[data-testid="stMetricValue"] { font-weight: 300; font-size: 1.6rem; } [data-testid="stMetricValue"] div { text-overflow: clip; }

.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid rgba(255,255,255,0.18); }
.stTabs [data-baseweb="tab"] { color: #f6eeff; background: transparent; }
.stTabs [aria-selected="true"] { color: #ffffff; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #a99bff; }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="site-title">Roller Coaster</h1><span class="site-script">Energy Simulator</span>'
            '',
            unsafe_allow_html=True)

# ------------------------------------------------------------------ inputs
# The controls are limited so that no combination can break a project
# requirement (bumps > 5, track 300-1200 m, cart reaches the end, final
# speed < 10 m/s and < 25 mph). Friction is picked automatically for each
# track; the desired end speed then sets how high the track finishes.
MU_GRID = np.round(np.arange(0, 3001) * 0.0001, 4)
H_MIN, H_MAX = 5.0, 120.0
MARGIN = 0.02  # m/s kept below the speed limits
V_DESIGN = 9.95  # m/s: fastest finish the track is designed for (ground-level end)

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
    if mu_range(hi / 2, bumps, length) is not None:
        return hi / 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if mu_range(mid / 2, bumps, length) is None else (mid, hi)
    return lo / 2

def friction_and_top_speed(height, bumps, length, mu_lo, mu_hi):
    """
    Friction is fixed for a given track. It is chosen so a ground-level finish
    would be about V_DESIGN, and kept inside the range that never stalls the cart.
    Slower finishes are reached by ending the track higher up.
    """
    p = dict(mass=1.0, height=height, bumps=bumps, length=length, mu=0.0)
    s0 = arc_length(p)
    mu = (G * height - 0.5 * V_DESIGN ** 2) / (G * s0)
    mu = float(min(max(mu, mu_lo), mu_hi))
    v_ground = float(np.sqrt(max(2 * G * (height - mu * s0), 0.0)))
    v_top = min(v_ground, V_LIMIT_MS - 0.1, V_LIMIT_MPH / MS_TO_MPH - 0.1)
    return mu, v_top

ss = st.session_state
for _k, _v in dict(mass=500, height=30.0, bumps=7, length=800, speed=8.0).items():
    ss.setdefault(_k, _v)

def clamp_state():
    """Pull every setting back into the range that keeps the ride valid."""
    hmax = tallest_height(int(ss["bumps"]), float(ss["length"]))
    ss["height"] = float(min(max(ss["height"], H_MIN), hmax))
    lo, hi = mu_range(ss["height"], ss["bumps"], ss["length"])
    mu, v_top = friction_and_top_speed(ss["height"], int(ss["bumps"]), float(ss["length"]), lo, hi)
    v_hi = round(float(np.floor(v_top * 10) / 10), 1)
    v_lo = max(round(min(1.0, v_hi / 2), 1), 0.1)
    ss["speed"] = float(min(max(ss["speed"], v_lo), v_hi))
    return hmax, mu, v_lo, v_hi

hmax, mu, v_lo, v_hi = clamp_state()

with st.sidebar:
    st.header("Coaster settings")
    mass = st.slider("Cart mass (kg)", 50, 5000, step=10, key="mass")
    height = st.slider("Initial height (m)", H_MIN, max(hmax, H_MIN + 0.5), step=0.5, key="height")
    st.caption(f"Tallest height allowed for this track: {hmax:g} m")
    bumps = st.slider("Number of bumps", 6, 15, step=1, key="bumps")
    length = st.slider("Total track length (m)", 300, 1200, step=10, key="length")
    speed = st.slider("Desired end speed (m/s)", v_lo, v_hi, step=0.1, format="%.1f", key="speed") if v_hi > v_lo else v_lo
    st.caption(f"{speed * MS_TO_MPH:.1f} mph")

base = dict(mass=float(mass), height=float(height), bumps=int(bumps), length=float(length), mu=float(mu))
end_h = end_height_for_speed(base, mu, float(speed))
params = dict(base, end_height=end_h)

with st.sidebar:
    st.caption(f"Friction coefficient (set automatically): {mu:.3f}")
    st.caption(f"Track finishes {end_h:.1f} m above the ground")
    st.caption(f"Track length: {length * M_TO_FT:,.0f} ft")

try:
    r = simulate(params)
except ValueError as err:  # same idea as the INPUT ERROR message
    st.error(f"INPUT ERROR: {err}")
    st.stop()

# ------------------------------------------------------------------ plots
def track_figure():
    """Twilight silhouette scene with the coaster; one cart that rides the track."""
    L, H = float(length), float(height)
    nx, ny, _ = build_track(params)
    scale = max(H, 15.0)
    d = 0.045 * scale                      # gap between the two rails
    ymin, ymax = -0.14 * scale, 1.32 * H + 2 * d
    ymax = max(ymax, 1.2 * scale)
    fig = go.Figure()

    # stars
    rng = np.random.default_rng(7)
    fig.add_trace(go.Scatter(
        x=rng.uniform(0, L, 90), y=rng.uniform(0.62 * ymax, ymax, 90), mode="markers",
        marker=dict(size=rng.uniform(1.5, 3.6, 90), color="white", opacity=0.8),
        hoverinfo="skip", showlegend=False))

    # distant mountains
    mx = np.linspace(-0.1 * L, 1.1 * L, 500)
    far = 0.55 * scale * (0.5 + 0.25 * np.sin(mx / L * 9 + 1) + 0.2 * np.sin(mx / L * 23 + 2))
    near = 0.38 * scale * (0.5 + 0.28 * np.sin(mx / L * 6 + 4) + 0.2 * np.sin(mx / L * 17 + 0.5))
    fig.add_trace(go.Scatter(x=mx, y=far, mode="lines", line=dict(width=0), fill="tozeroy",
                             fillcolor="rgba(150,120,205,0.55)", hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=mx, y=near, mode="lines", line=dict(width=0), fill="tozeroy",
                             fillcolor="rgba(112,72,156,0.80)", hoverinfo="skip", showlegend=False))

    # ground
    fig.add_trace(go.Scatter(x=[-0.1 * L, 1.1 * L, 1.1 * L, -0.1 * L], y=[0, 0, ymin * 2, ymin * 2],
                             mode="lines", line=dict(width=0), fill="toself", fillcolor=SILHOUETTE,
                             hoverinfo="skip", showlegend=False))

    # support towers (A-frames with a cross brace)
    gx = np.linspace(0.03 * L, 0.97 * L, 15)
    gy = track_height(gx, nx, ny) - d / 2
    keep = gy > 0.05 * scale
    w = 0.012 * L
    sx, sy = [], []
    for xi, yi in zip(gx[keep], gy[keep]):
        sx += [xi - w, xi, xi + w, None, xi - w / 2, xi + w / 2, None]
        sy += [0, yi, 0, None, yi / 2, yi / 2, None]
    fig.add_trace(go.Scatter(x=sx, y=sy, mode="lines", line=dict(color=SILHOUETTE, width=2.2),
                             hoverinfo="skip", showlegend=False))

    # rungs between the two rails
    xr = np.linspace(0, L, max(int(L / 6), 60))
    yr = track_height(xr, nx, ny)
    gap = np.full_like(xr, np.nan)
    fig.add_trace(go.Scatter(
        x=np.column_stack([xr, xr, gap]).ravel(),
        y=np.column_stack([np.maximum(yr + d / 2, 0), np.maximum(yr - d / 2, 0), gap]).ravel(),
        mode="lines", line=dict(color=SILHOUETTE, width=1.3), hoverinfo="skip", showlegend=False))

    # rails
    xs = np.linspace(0, L, 1600)
    yc = track_height(xs, nx, ny)
    for off in (d / 2, -d / 2):
        fig.add_trace(go.Scatter(x=xs, y=np.maximum(yc + off, 0), mode="lines",
                                 line=dict(color=SILHOUETTE, width=3.6), hoverinfo="skip", showlegend=False))

    # the cart: sampled evenly in time so it speeds up and slows down like the real ride
    xa, va = np.asarray(r["x"], dtype=float), np.asarray(r["v"], dtype=float)
    ya = track_height(xa, nx, ny)
    ds = np.hypot(np.diff(xa), np.diff(ya))
    vm = np.maximum((va[:-1] + va[1:]) / 2, 0.5)
    t = np.concatenate(([0.0], np.cumsum(ds / vm)))
    fx = np.interp(np.linspace(0, t[-1], 160), t, xa)
    fy = track_height(fx, nx, ny)
    cart_body = np.array([[-18, 6], [19, 6], [22, 12], [17, 12], [17, 17], [-18, 17], [-18, 6]], float)
    cth = np.linspace(0, 2 * np.pi, 14)
    cart_dark = [np.column_stack([a0 + rr * np.cos(cth), b0 + rr * np.sin(cth)]) for a0, b0, rr in ((-11, 3.5, 3.5), (11, 3.5, 3.5), (-10, 21, 3), (0, 21, 3), (10, 21, 3))]
    ux = 1.04 * L / 1000.0
    uy = (ymax - ymin) / 590.0
    dv = d / uy / 2 - 7
    fang = np.arctan2(np.gradient(fy) / uy, np.gradient(fx) / ux)
    place = lambda cx, cy, a, polys: (np.concatenate([np.append(cx + (p[:, 0] * np.cos(a) - (p[:, 1] + dv) * np.sin(a)) * ux, np.nan) for p in polys]), np.concatenate([np.append(cy + (p[:, 0] * np.sin(a) + (p[:, 1] + dv) * np.cos(a)) * uy, np.nan) for p in polys]))
    fig.add_trace(go.Scatter(x=place(fx[0], fy[0], fang[0], [cart_body])[0], y=place(fx[0], fy[0], fang[0], [cart_body])[1], mode="lines", fill="toself", fillcolor=CAR, line=dict(color=SILHOUETTE, width=1.5), name="Cart", showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=place(fx[0], fy[0], fang[0], cart_dark)[0], y=place(fx[0], fy[0], fang[0], cart_dark)[1], mode="lines", fill="toself", fillcolor=SILHOUETTE, line=dict(color=SILHOUETTE, width=1), showlegend=False, hoverinfo="skip"))
    idx = len(fig.data) - 2
    fig.frames = [go.Frame(data=[go.Scatter(x=place(a, b, c, [cart_body])[0], y=place(a, b, c, [cart_body])[1]), go.Scatter(x=place(a, b, c, cart_dark)[0], y=place(a, b, c, cart_dark)[1])], traces=[idx, idx + 1]) for a, b, c in zip(fx, fy, fang)]

    fig.update_layout(
        height=590, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, hovermode=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Outfit, sans-serif"),
        updatemenus=[dict(
            type="buttons", direction="left", x=0.01, y=0.99, xanchor="left", yanchor="top",
            bgcolor="rgba(255,255,255,0.14)", bordercolor="rgba(255,255,255,0.35)",
            font=dict(color="#ffffff"), showactive=False,
            buttons=[
                dict(label="Ride", method="animate",
                     args=[None, dict(frame=dict(duration=45, redraw=False), transition=dict(duration=0),
                                      fromcurrent=False, mode="immediate")]),
                dict(label="Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), transition=dict(duration=0),
                                        mode="immediate")]),
            ])],
    )
    fig.update_xaxes(visible=False, range=[-0.02 * L, 1.02 * L], fixedrange=True)
    fig.update_yaxes(visible=False, range=[ymin, ymax], fixedrange=True)
    return fig

def base_layout(fig, title, xlab, ylab):
    fig.update_layout(
        template="plotly_dark", height=520,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Outfit, sans-serif"),
        title=dict(text=title, x=0.01, xanchor="left", y=0.97, yanchor="top", font=dict(size=18)),
        xaxis_title=xlab, yaxis_title=ylab, margin=dict(l=60, r=30, t=100, b=50),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom", bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)

def energy_figure():
    k = 1000.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["x"], y=r["pe"] / k, name="Potential energy", line=dict(color=SKYBLUE, width=3)))
    fig.add_trace(go.Scatter(x=r["x"], y=r["total"] / k, name="PE + KE", line=dict(color="#ffffff", width=1.5, dash="dash")))
    fig.add_trace(go.Scatter(x=r["x"], y=r["ke"] / k, name="Kinetic energy", line=dict(color=PINK, width=3)))
    fig.add_trace(go.Scatter(x=r["x"], y=r["loss"] / k, name="Energy lost to friction", line=dict(color=AMBER, width=3)))
    fig.add_hline(y=r["max_pe"] / k, line=dict(color="rgba(255,255,255,0.5)", width=1, dash="dot"),
                  annotation_text="initial PE", annotation_position="top right")
    base_layout(fig, "Energy along the ride", "Distance along track x (m)", "Energy (kJ)")
    fig.update_yaxes(range=[0, r["max_pe"] / k * 1.15])
    return fig

def velocity_figure():
    ymax = max(float(r["v"].max()), V_LIMIT_MS) * 1.2
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["x"], y=r["v"], name="Speed", line=dict(color=MINT, width=3)))
    fig.add_hline(y=V_LIMIT_MS, line=dict(color=PINK, width=2, dash="dash"),
                  annotation_text="10 m/s limit", annotation_position="top left")
    fig.add_trace(go.Scatter(x=[r["x"][-1]], y=[r["v"][-1]], mode="markers",
                             name=f"Final speed = {r['final_v']:.1f} m/s",
                             marker=dict(size=13, color=PINK, line=dict(color="white", width=2))))
    fig.add_trace(go.Scatter(x=[0], y=[0], yaxis="y2", opacity=0, showlegend=False, hoverinfo="skip"))
    base_layout(fig, "Speed along the ride", "Distance along track x (m)", "Speed (m/s)")
    fig.update_layout(yaxis=dict(range=[0, ymax]),
                      yaxis2=dict(overlaying="y", side="right", range=[0, ymax * MS_TO_MPH],
                                  title="Speed (mph)", showgrid=False))
    return fig

METHOD = """
### 1. Track (piece-wise function)
The track is built from its minima and maxima. Between two neighbouring nodes the height is a half-cosine:

`y(x) = y1 + (y2 − y1) · [1 − cos(π (x − x1)/(x2 − x1))] / 2`

It is smooth with zero slope at every node, so each node is a true peak or valley. Bump 1 is the tallest and sets the
maximum potential energy; later bumps shrink with distance. The last point of the track does not have to be at ground
level: its height is set by the desired end speed.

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

### 5. Desired end speed
The friction coefficient is picked automatically for each track. The final speed follows from energy conservation,
`v_f² = 2·g·(h0 − y_end − μ·s_total)`, so the app solves this for `y_end`, the height of the last track point that gives the chosen finish speed.

### Assumptions
Point-mass cart; constant rolling-resistance coefficient applied along the arc length (normal-force variation ignored);
no air drag. Mass cancels out of the velocity but scales every energy value.
"""

# ------------------------------------------------------------------ page
st.plotly_chart(track_figure(), use_container_width=True, theme=None,
                config=dict(displayModeBar=False, scrollZoom=False))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Max PE", f"{r['max_pe'] / 1000:,.1f} kJ", help="m · g · h at the top of bump 1")
c2.metric("Final KE", f"{r['final_ke'] / 1000:,.2f} kJ")
c3.metric("Final speed", f"{r['final_v']:.1f} m/s", f"{r['final_v_mph']:.1f} mph", delta_color="off")
c4.metric("Lost to friction", f"{r['total_loss'] / 1000:,.1f} kJ", f"{r['path_length']:,.0f} m of track", delta_color="off")

tab_energy, tab_vel = st.tabs(["Energy", "Velocity"])
with tab_energy:
    st.plotly_chart(energy_figure(), use_container_width=True, theme=None)
with tab_vel:
    st.plotly_chart(velocity_figure(), use_container_width=True, theme=None)

    
