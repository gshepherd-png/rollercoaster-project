"""
Physics for the roller coaster project (no GUI code in here).

build_track() - piece-wise track (half-cosine between each min / max)
simulate() - energy conservation with rolling friction
end_height_for_speed() - height of the last track point that gives a chosen final speed
autotune_mu() - friction coefficient that gives a chosen final speed (ground finish)
"""


import numpy as np

G = 9.81
MS_TO_MPH = 2.23694


# CHECK INPUTS

def validate(mass, height, bumps, length, mu):

    if mass < 50 or mass > 5000:
        raise ValueError("Mass must be between 50 and 5000 kg.")

    if height < 5 or height > 120:
        raise ValueError("Height must be between 5 and 120 m.")

    if bumps < 6 or bumps > 15 or bumps != int(bumps):
        raise ValueError("Bumps must be a whole number from 6 to 15.")

    if length < 300 or length > 1200:
        raise ValueError("Length must be between 300 and 1200 m.")

    if mu < 0 or mu > 0.30:
        raise ValueError("Friction must be between 0 and 0.30.")


# BUILD TRACK

def build_track(height, bumps, length, end_height=0):

    peak_x = np.linspace(0, length * 0.85, bumps)
    peak_y = np.zeros(bumps)

    peak_y[0] = height

    # Calculate peak heights
    for i in range(1, bumps):

        shrink = 1 - peak_x[i] / length
        random_height = np.random.uniform(0.60, 0.88)

        peak_y[i] = height * shrink * random_height

    # Store track points
    nodes = np.zeros((2 * bumps, 2))

    index = 0

    for i in range(bumps):

        # Peak
        nodes[index, 0] = peak_x[i]
        nodes[index, 1] = peak_y[i]
        index = index + 1

        # Valley
        if i < bumps - 1:

            valley_x = (peak_x[i] + peak_x[i + 1]) / 2

            valley_y = np.random.uniform(0.12, 0.40) * min(
                peak_y[i], peak_y[i + 1]
            )

            nodes[index, 0] = valley_x
            nodes[index, 1] = valley_y
            index = index + 1

    # End of track
    nodes[index, 0] = length
    nodes[index, 1] = end_height

    return nodes


# TRACK HEIGHT

def track_height(x, nodes):

    y = np.zeros(len(x))

    for j in range(len(x)):

        for i in range(len(nodes) - 1):

            if nodes[i, 0] <= x[j] <= nodes[i + 1, 0]:

                x1 = nodes[i, 0]
                x2 = nodes[i + 1, 0]

                y1 = nodes[i, 1]
                y2 = nodes[i + 1, 1]

                t = (x[j] - x1) / (x2 - x1)

                # Half-cosine track
                y[j] = y1 + (y2 - y1) * (1 - np.cos(np.pi * t)) / 2

                break

    return y


# TRACK LENGTH

def arc_length(height, bumps, length, end_height=0):

    nodes = build_track(height, bumps, length, end_height)

    x = np.linspace(0, length, 3000)
    y = track_height(x, nodes)

    total_length = 0

    for i in range(1, len(x)):

        dx = x[i] - x[i - 1]
        dy = y[i] - y[i - 1]

        distance = np.sqrt(dx**2 + dy**2)

        total_length = total_length + distance

    return total_length


# SIMULATION

def simulate(mass, height, bumps, length, mu, npts=3000):

    validate(mass, height, bumps, length, mu)

    nodes = build_track(height, bumps, length)

    x = np.linspace(0, length, npts)
    y = track_height(x, nodes)

    # Distance along track
    s = np.zeros(npts)

    for i in range(1, npts):

        dx = x[i] - x[i - 1]
        dy = y[i] - y[i - 1]

        s[i] = s[i - 1] + np.sqrt(dx**2 + dy**2)

    # Energy arrays
    pe = np.zeros(npts)
    ke = np.zeros(npts)
    loss = np.zeros(npts)
    v = np.zeros(npts)

    initial_energy = mass * G * height

    # Calculate energy and velocity
    for i in range(npts):

        pe[i] = mass * G * y[i]
        loss[i] = mu * mass * G * s[i]
        ke[i] = initial_energy - pe[i] - loss[i]

        if ke[i] > 0:
            v[i] = np.sqrt(2 * ke[i] / mass)
        else:
            v[i] = 0

    # Check for stall
    stalled = False
    stall_x = length
    end_index = npts

    for i in range(1, npts):

        if ke[i] < 0:

            stalled = True
            stall_x = x[i]
            end_index = i

            break

    # Remove unreachable points
    x = x[:end_index]
    y = y[:end_index]
    s = s[:end_index]
    pe = pe[:end_index]
    ke = ke[:end_index]
    loss = loss[:end_index]
    v = v[:end_index]

    # Calculate time
    t = np.zeros(len(x))

    for i in range(1, len(x)):

        ds = s[i] - s[i - 1]

        average_velocity = (v[i] + v[i - 1]) / 2

        if average_velocity > 0:
            dt = ds / average_velocity
        else:
            dt = 0

        if dt > 0.5:
            dt = 0.5

        t[i] = t[i - 1] + dt

    # Final results
    final_velocity = v[-1]
    final_velocity_mph = final_velocity * MS_TO_MPH

    total_length = s[-1]
    final_ke = ke[-1]
    total_loss = loss[-1]

    results = [
        x, y, s, pe, ke, loss, v, t,
        stalled, stall_x, final_velocity,
        final_velocity_mph, final_ke, total_loss,
        total_length, nodes
    ]

    return results


# END HEIGHT FOR TARGET VELOCITY

def end_height_for_speed(height, bumps, length, mu, target_v):

    end_height = 0

    for i in range(10):

        total_length = arc_length(height, bumps, length, end_height)

        end_height = height - mu * total_length - target_v**2 / (2 * G)

        if end_height < 0:
            end_height = 0

    return end_height


# FRICTION FOR TARGET VELOCITY

def autotune_mu(height, bumps, length, target_v=8.0):

    total_length = arc_length(height, bumps, length)

    mu = (G * height - 0.5 * target_v**2) / (G * total_length)

    if mu < 0:
        mu = 0

    if mu > 0.30:
        mu = 0.30

    return mu
