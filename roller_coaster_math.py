
"""
Physics for the roller coaster project (no GUI code in here).

build_track() - creates the track using peaks and valleys
simulate() - calculates energy, velocity, and time with friction
end_height_for_speed() - calculates ending height for a target speed
autotune_mu() - calculates friction for a target final speed
"""

import numpy as np

G = 9.81
MS_TO_MPH = 2.23694
V_LIMIT_MS = 10.0
V_LIMIT_MPH = 25.0
M_TO_FT = 3.28084


# INPUT LIMITS

LIMITS = {
    "mass": ("Cart mass", "kg", 50.0, 5000.0, 0),
    "height": ("Initial height", "m", 5.0, 120.0, 1),
    "bumps": ("Number of bumps", "", 6, 15, 0),
    "length": ("Total track length", "m", 300.0, 1200.0, 0),
    "mu": ("Friction coefficient", "", 0.0, 0.30, 3)
}


# CHECK INPUTS

def validate(p):

    for key in LIMITS:

        label = LIMITS[key][0]
        low = LIMITS[key][2]
        high = LIMITS[key][3]

        if p[key] < low or p[key] > high:
            raise ValueError(
                f"{label} must be between {low:g} and {high:g}."
            )

    if p["bumps"] != int(p["bumps"]):
        raise ValueError("Number of bumps must be a whole number.")


# BUILD TRACK

def build_track(p):

    n = int(p["bumps"])
    L = p["length"]
    h0 = p["height"]

    # Make the same track every time for the same number of bumps
    np.random.seed(100 + n)

    # Create arrays for track points
    nx = np.zeros(2 * n)
    ny = np.zeros(2 * n)
    kinds = []

    peak_x = np.linspace(0, L * 0.85, n)

    spacing = peak_x[1] - peak_x[0]

    peak_y = np.zeros(n)
    peak_y[0] = h0

    # Calculate peak heights
    for k in range(1, n):

        shrink = 1.0 - peak_x[k] / L

        random_height = np.random.uniform(0.60, 0.88)

        peak_y[k] = h0 * shrink * random_height

    # Store peaks and valleys
    index = 0

    for k in range(n):

        # Peak
        nx[index] = peak_x[k]
        ny[index] = peak_y[k]
        kinds.append("max")

        index = index + 1

        # Valley
        if k < n - 1:

            valley_x = peak_x[k] + spacing * np.random.uniform(0.40, 0.60)

            valley_y = np.random.uniform(0.12, 0.40) * min(
                peak_y[k], peak_y[k + 1]
            )

            nx[index] = valley_x
            ny[index] = valley_y
            kinds.append("min")

            index = index + 1

    # End of track
    nx[index] = L
    ny[index] = float(p.get("end_height", 0.0))
    kinds.append("end")

    return nx, ny, kinds


# TRACK HEIGHT

def track_height(x, nx, ny):

    y = np.zeros(len(x))

    for j in range(len(x)):

        for i in range(len(nx) - 1):

            if nx[i] <= x[j] <= nx[i + 1]:

                x1 = nx[i]
                x2 = nx[i + 1]

                y1 = ny[i]
                y2 = ny[i + 1]

                t = (x[j] - x1) / (x2 - x1)

                # Half-cosine track
                y[j] = y1 + (y2 - y1) * (1 - np.cos(np.pi * t)) / 2

                break

    return y


# TRACK LENGTH

def arc_length(p, npts=3000):

    nx, ny, kinds = build_track(p)

    x = np.linspace(0, p["length"], npts)

    y = track_height(x, nx, ny)

    total_length = 0

    for i in range(1, npts):

        dx = x[i] - x[i - 1]
        dy = y[i] - y[i - 1]

        distance = np.sqrt(dx**2 + dy**2)

        total_length = total_length + distance

    return total_length


# SIMULATION

def simulate(p, npts=3000):

    validate(p)

    m = p["mass"]
    h0 = p["height"]
    mu = p["mu"]
    L = p["length"]

    nx, ny, kinds = build_track(p)

    x = np.linspace(0, L, npts)

    y = track_height(x, nx, ny)

    # Distance along track
    s = np.zeros(npts)

    for i in range(1, npts):

        dx = x[i] - x[i - 1]
        dy = y[i] - y[i - 1]

        distance = np.sqrt(dx**2 + dy**2)

        s[i] = s[i - 1] + distance

    # Energy calculations
    initial_energy = m * G * h0

    pe = m * G * y

    loss = mu * m * G * s

    ke = initial_energy - pe - loss

    # Check for stall
    stalled = False
    stall_x = None
    end_index = npts

    moving_index = -1

    # Find the first point where the cart starts moving
    for i in range(npts):

        if ke[i] > 1e-9:
            moving_index = i
            break

    if moving_index == -1:

        stalled = True
        stall_x = 0.0
        end_index = 2

    else:

        # Find the first point where kinetic energy becomes negative
        for i in range(moving_index, npts):

            if ke[i] < 0:

                stalled = True
                stall_x = x[i - 1]
                end_index = i

                break

    # Remove unreachable points
    x = x[:end_index]
    y = y[:end_index]
    s = s[:end_index]

    pe = pe[:end_index]
    loss = loss[:end_index]
    ke = ke[:end_index]

    # Make negative kinetic energy equal to zero
    for i in range(len(ke)):

        if ke[i] < 0:
            ke[i] = 0

    # Calculate velocity
    v = np.zeros(len(x))

    for i in range(len(x)):

        v[i] = np.sqrt(2 * ke[i] / m)

    # Calculate time
    t = np.zeros(len(x))

    for i in range(1, len(x)):

        ds = s[i] - s[i - 1]

        average_velocity = (v[i] + v[i - 1]) / 2

        dt = ds / (average_velocity + 1e-9)

        if dt < 0:
            dt = 0

        if dt > 0.5:
            dt = 0.5

        t[i] = t[i - 1] + dt

    # Final results
    final_ke = ke[-1]
    final_velocity = v[-1]
    final_velocity_mph = final_velocity * MS_TO_MPH

    total_length = s[-1]
    total_loss = loss[-1]

    total_energy = ke + pe

    # Store results in dictionary
    results = {
        "x": x,
        "y": y,
        "s": s,
        "pe": pe,
        "ke": ke,
        "loss": loss,
        "v": v,
        "t": t,
        "total": total_energy,

        "node_x": nx,
        "node_y": ny,
        "node_kind": kinds,

        "max_pe": initial_energy,
        "final_ke": float(final_ke),
        "final_v": float(final_velocity),
        "final_v_mph": float(final_velocity_mph),

        "total_loss": float(total_loss),

        "stalled": stalled,
        "stall_x": stall_x,

        "path_length": float(total_length)
    }

    return results


# END HEIGHT FOR TARGET VELOCITY

def end_height_for_speed(p, mu, v_target):

    q = dict(p)

    end_height = 0.0

    for i in range(10):

        q["end_height"] = end_height
        q["mu"] = mu

        total_length = arc_length(q)

        end_height = p["height"] - mu * total_length - v_target**2 / (2 * G)

        if end_height < 0:
            end_height = 0.0

    return float(end_height)


# FRICTION FOR TARGET VELOCITY

def autotune_mu(p, target_v=8.0):

    total_length = arc_length(p)

    mu = (G * p["height"] - 0.5 * target_v**2) / (G * total_length)

    # Keep friction within project limits
    if mu < LIMITS["mu"][2]:
        mu = LIMITS["mu"][2]

    if mu > LIMITS["mu"][3]:
        mu = LIMITS["mu"][3]

    return float(mu)
