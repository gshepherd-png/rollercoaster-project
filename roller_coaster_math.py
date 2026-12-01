"""
Physics for the roller coaster project (no GUI code in here).

build_track() - piece-wise track (half-cosine between each min / max)
simulate() - energy conservation with rolling friction
end_height_for_speed() - height of the last track point that gives a chosen final speed
autotune_mu() - friction coefficient that gives a chosen final speed (ground finish)
"""

import numpy as np

G = 9.81  # m/s^2
MS_TO_MPH = 2.23694  # 1 m/s in mph
V_LIMIT_MS = 10.0  # project limit (m/s)
V_LIMIT_MPH = 25.0  # project limit (mph)
M_TO_FT = 3.28084

# name: (label, unit, min, max, decimals)
LIMITS = {
    "mass": ("Cart mass", "kg", 50.0, 5000.0, 0),
    "height": ("Initial height", "m", 5.0, 120.0, 1),
    "bumps": ("Number of bumps", "", 6, 15, 0),
    "length": ("Total track length", "m", 300.0, 1200.0, 0),
    "mu": ("Friction coefficient", "", 0.0, 0.30, 3),
}


def validate(p):
    """Raise ValueError if the inputs break a project requirement."""
    for key, (label, _u, lo, hi, _d) in LIMITS.items():
        if not (lo <= p[key] <= hi):
            raise ValueError(f"{label} must be between {lo:g} and {hi:g}.")
    if int(p["bumps"]) != p["bumps"]:
        raise ValueError("Number of bumps must be a whole number.")
    if p["bumps"] <= 5:
        raise ValueError("Number of bumps must be greater than 5.")


def build_track(p):
    """
    Nodes are the minima / maxima of the track. Between two nodes the
    height follows a half-cosine (smooth, zero slope at every node).
    The last node sits at p["end_height"] (default 0, i.e. ground level).
    Returns (node_x, node_y, node_kind).
    """
    n = int(p["bumps"])
    L, h0 = p["length"], p["height"]
    rng = np.random.default_rng(100 + n)  # same inputs -> same track

    xs, ys, kinds = [], [], []
    peak_x = L * 0.85 * np.arange(n) / (n - 1)  # last bump at 85 % of track
    spacing = peak_x[1] - peak_x[0]

    peak_y = [h0]  # bump 1 = max PE
    for k in range(1, n):
        shrink = 1.0 - peak_x[k] / L  # bumps get lower along the track
        peak_y.append(h0 * shrink * rng.uniform(0.60, 0.88))

    for k in range(n):
        xs.append(peak_x[k]); ys.append(peak_y[k]); kinds.append("max")
        if k < n - 1:
            vx = peak_x[k] + spacing * rng.uniform(0.40, 0.60)
            vy = rng.uniform(0.12, 0.40) * min(peak_y[k], peak_y[k + 1])
            xs.append(vx); ys.append(vy); kinds.append("min")

    xs.append(L); ys.append(float(p.get("end_height", 0.0))); kinds.append("end")
    return np.array(xs), np.array(ys), kinds


def track_height(x, nx, ny):
    """Evaluate the piece-wise (half-cosine) track at positions x."""
    x = np.asarray(x, dtype=float)
    i = np.clip(np.searchsorted(nx, x, side="right") - 1, 0, len(nx) - 2)
    t = (x - nx[i]) / (nx[i + 1] - nx[i])
    return ny[i] + (ny[i + 1] - ny[i]) * (1 - np.cos(np.pi * t)) / 2


def arc_length(p, npts=3000):
    nx, ny, _ = build_track(p)
    x = np.linspace(0, p["length"], npts)
    y = track_height(x, nx, ny)
    return float(np.sum(np.hypot(np.diff(x), np.diff(y))))


def simulate(p, npts=3000):
    """Energy-conservation ride simulation (with rolling friction)."""
    validate(p)
    m, h0, mu, L = p["mass"], p["height"], p["mu"], p["length"]
    nx, ny, kinds = build_track(p)

    x = np.linspace(0, L, npts)
    y = track_height(x, nx, ny)
    ds = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate(([0.0], np.cumsum(ds)))  # distance along track

    e_total0 = m * G * h0  # initial PE drives everything
    pe = m * G * y
    loss = mu * m * G * s  # work done by friction
    ke = e_total0 - pe - loss

    # Cart is released from rest; ignore the first few mm where the slope
    # is ~0, then look for the first place KE drops below zero (= stall).
    moving = np.where(ke > 1e-9)[0]
    stalled, stall_x = False, None
    n = npts
    if moving.size == 0:
        stalled, stall_x, n = True, 0.0, 2
    else:
        bad = np.where(ke[moving[0]:] < 0)[0]
        if bad.size:
            n = moving[0] + bad[0]
            stalled, stall_x = True, float(x[max(n - 1, 0)])
            n = max(n, 2)

    x, y, s = x[:n], y[:n], s[:n]
    pe, loss = pe[:n], loss[:n]
    ke = np.clip(ke[:n], 0.0, None)
    v = np.sqrt(2 * ke / m)

    dt = np.clip(2 * ds[:n - 1] / (v[:-1] + v[1:] + 1e-9), 0, 0.5)
    t = np.concatenate(([0.0], np.cumsum(dt)))

    return dict(
        x=x, y=y, s=s, pe=pe, ke=ke, loss=loss, v=v, t=t,
        total=ke + pe,
        node_x=nx, node_y=ny, node_kind=kinds,
        max_pe=e_total0, final_ke=float(ke[-1]), final_v=float(v[-1]),
        final_v_mph=float(v[-1]) * MS_TO_MPH, total_loss=float(loss[-1]),
        stalled=stalled, stall_x=stall_x, path_length=float(s[-1]),
    )


def end_height_for_speed(p, mu, v_target):
    """
    Height of the last track point so the cart finishes at v_target (m/s):
    v_f^2 = 2 g (h0 - y_end - mu s_total). Moving the end point changes the
    path length a little, so the height is found by a few quick iterations.
    """
    q = dict(p)
    y_end = 0.0
    for _ in range(10):
        q["end_height"] = y_end
        s_total = arc_length(q)
        y_end = max(p["height"] - mu * s_total - v_target ** 2 / (2 * G), 0.0)
    return float(y_end)


def autotune_mu(p, target_v=8.0):
    """Friction coefficient that makes the cart finish at target_v (m/s)."""
    mu = (G * p["height"] - 0.5 * target_v ** 2) / (G * arc_length(p))
    return float(np.clip(mu, LIMITS["mu"][2], LIMITS["mu"][3]))
