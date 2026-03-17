import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

M_PLOT_MAX = 1e-6   # persistent normalization scale for M(t)
M_PLOT_DECAY = 0.999  # optional: slow decay so scale can adapt downward over time
EVENT_COUNT_OFFSET = 0
VENT_DROP_OFFSET   = 0.0

# =====================================================
# Alpha Dragon — Schwarzschild Wormhole / Black Hole
# (compact, physics-driven, no hard caps)
# =====================================================

# -----------------
# Normalized physics
# -----------------
C = 1.0            # normalized speed-of-light limit
G = 1.0            # normalized grav constant (visual units)
RS_SCALE = 0.85    # scales Rs into a visible "curvature lane" (visual only)

# -----------------
# Simulation knobs
# -----------------
FPS = 30
DT = 1.0 / FPS

WINDOW = 20.0                  # seconds visible on screen
T_TOTAL = 120.0                # run time (animation loops through this)
BASE_FREQ = 0.95               # base A(t) oscillator frequency
EVENT_THRESH = 0.55            # A(t) threshold to register "mass event"
PRE_EVENT_OFFSET = 0.12        # seconds before event to place neutrino pre-trigger
VENT_LEVEL = -0.55             # y position of vent markers (visual lane)

# mass dynamics (physics-y, but still abstract)
DM_EVENT = 0.055               # mass gained per event
VENT_FRACTION = 0.18           # fraction of mass vented on vent event
VENT_AFTER_EVENTS = 6          # vent after N mass events (periodic release)

# curvature / time dilation feel:
# Rs = 2GM/c^2. We use Rs to slow the local clock (time dilation)
DILATION_STRENGTH = 0.85       # bigger => stronger slowdown as mass grows

# -----------------
# Geodesic sampling layer (clock drift probes)
# -----------------
GEO_N = 6                 # number of probe clocks
GEO_MIN_WEIGHT = 0.15     # far-field probe curvature weight
GEO_MAX_WEIGHT = 1.00     # near-field probe curvature weight
GEO_SPACING = 0.06        # vertical separation between probe traces
GEO_Y_TOP = 0.92          # top lane for the first probe trace
GEO_DRIFT_SCALE = 1.8     # scales visible sag from time dilation drift


# plot styling
DOT_SIZE = 46
STAR_SIZE = 120
XMARK_SIZE = 70

# curvature memory ("edge" response to delta-mass)
RS_MEM_DECAY = 1.10   # 1/sec (higher = shorter memory)
RS_MEM_GAIN  = 0.90   # scales how strongly Rs responds to delta M
RS_MEM_CLAMP = 1.50   # clamp the memory term before mapping to plot lane

# mass → curvature coupling (Schwarzschild layer with inertia)
RS_COUPLE_K    = 1.00   # multiplier on Rs(M) (keep 1.0 unless you want exaggeration)
RS_COUPLE_RATE = 2.20   # 1/sec relaxation speed (higher = tighter, lower = gooier)

M_PLOT_MAX = 1e-6   # persistent normalization scale for M(t)
M_PLOT_DECAY = 0.999  # optional: slow decay so scale can adapt downward over time


# -----------------
# State
# -----------------
render_t = 0.0
M_state = 0.0
Rs_state = 0.0   # smoothed curvature that relaxes toward Rs(M_state)
events_since_vent = 0

event_times = []
vent_times = []
vent_drops  = []   # stores the *actual* amount of mass removed at each vent time
vent_release_amounts = []   # how much "release" happened at each vent (for diagnostics)
pre_times = []
gamma_times = []

# --- History offsets (so we can trim lists without losing cumulative accounting)
EVENT_COUNT_OFFSET = 0          # number of events trimmed away
VENT_DROP_OFFSET   = 0.0        # total vented mass trimmed away

def trim_events_with_offset(event_times, xmin):
    """Trim event_times < xmin, but preserve cumulative mass via EVENT_COUNT_OFFSET."""
    global EVENT_COUNT_OFFSET
    while event_times and event_times[0] < xmin:
        event_times.pop(0)
        EVENT_COUNT_OFFSET += 1

def trim_vents_with_offset(vent_times, vent_drops, xmin):
    """Trim vent_times < xmin, keeping vent_drops aligned and preserving total via VENT_DROP_OFFSET."""
    global VENT_DROP_OFFSET
    while vent_times and vent_times[0] < xmin:
        vent_times.pop(0)
        if vent_drops:
            VENT_DROP_OFFSET += float(vent_drops.pop(0))
        else:
            # safety: if drops somehow missing, still keep stable behavior
            VENT_DROP_OFFSET += 0.0


# -----------------
# Helpers
# -----------------
def schwarzschild_radius(M):
    # Rs = 2GM / c^2
    return 2.0 * G * M / (C * C)

def A_of_t(t, freq):
    # area pulse: a sinusoid is our "field oscillation / heartbeat"
    return np.sin(2.0 * np.pi * freq * t)

def time_dilation_factor(Rs):
    # local clock rate ~ 1/(1 + k*Rs)
    return 1.0 / (1.0 + DILATION_STRENGTH * Rs)

def trim_to_window(arr, xmin):
    # keep only items that are in or near the visible window
    keep = [x for x in arr if x >= xmin - 0.75]
    arr[:] = keep

# -----------------
# Figure
# -----------------
fig, ax = plt.subplots(figsize=(12, 6))
ax.set_title("Alpha Dragon — Schwarzschild Wormhole / Black Hole", fontsize=16)
ax.set_xlabel("time (s)")
ax.set_ylabel("normalized magnitude")

# Base lines
line_A, = ax.plot([], [], lw=2.6, color="black", label="A(t) area pulse")
line_M, = ax.plot([], [], lw=4.0, color="blue",  label="M(t) stacked mass")

# Threshold + vent lane
ax.axhline(EVENT_THRESH, ls="--", lw=2.0, color="gray", alpha=0.8, label="event threshold")
ax.axhline(VENT_LEVEL,    ls=":",  lw=2.2, color="gray", alpha=0.65)

# Scatter artists (initialized empty with correct shape!)
sc_events = ax.scatter([], [], s=DOT_SIZE,  color="red",  label="mass events", zorder=6)
sc_vents  = ax.scatter([], [], s=XMARK_SIZE, marker="x", color="gray", label="vent release", zorder=5)
sc_pre    = ax.scatter([], [], s=STAR_SIZE, marker="*", color="gold",  edgecolor="k", linewidth=0.4,
                       label="neutrino pre-trigger", zorder=7)
sc_gamma  = ax.scatter([], [], s=STAR_SIZE, marker="*", color="orange", edgecolor="k", linewidth=0.4,
                       label="gamma release", zorder=8)

# A dedicated "curvature lane" (visualizing Rs as a depth line)
line_Rs, = ax.plot([], [], lw=2.2, color="purple", alpha=0.7, label="Rs (scaled curvature)")
line_Rs_mirror, = ax.plot([], [], lw=2.0, color="purple", alpha=0.35, ls="--",
                          label="Rs' (mirror curvature)")

# Geodesic sampling: probe clocks at different curvature exposure weights
GEO_WEIGHTS = np.linspace(GEO_MIN_WEIGHT, GEO_MAX_WEIGHT, GEO_N)
geo_lines = []
for _i in range(GEO_N):
    ln, = ax.plot([], [], lw=1.3, alpha=0.55)
    geo_lines.append(ln)


# Legend outside-ish so it doesn’t cover the action
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, framealpha=0.95)

# -----------------
# Animation init
# -----------------
def init():
    ax.set_xlim(0, WINDOW)
    ax.set_ylim(-1.2, 1.2)
    line_A.set_data([], [])
    line_M.set_data([], [])
    line_Rs.set_data([], [])
    line_Rs_mirror.set_data([], [])
    for ln in geo_lines:
        ln.set_data([], [])
    sc_events.set_offsets(np.empty((0, 2)))
    sc_vents.set_offsets(np.empty((0, 2)))
    sc_pre.set_offsets(np.empty((0, 2)))
    sc_gamma.set_offsets(np.empty((0, 2)))
    return (line_A, line_M, line_Rs, line_Rs_mirror, sc_events, sc_vents, sc_pre, sc_gamma, *geo_lines)

# -----------------
# Update
# -----------------
def update(_frame):
    global render_t, M_state, Rs_state, events_since_vent

    # --- Local clock step (time dilation emerges from *smoothed* curvature)
    Rs_eff = max(0.0, Rs_state)
    dt_local = DT * time_dilation_factor(Rs_eff)
    render_t += dt_local

    # wrap time so it can run forever without huge numbers
    if render_t > T_TOTAL:
        render_t = 0.0
        # reset for clean loop
        M_state = 0.0
        Rs_state = 0.0
        event_times.clear()
        vent_times.clear()
        pre_times.clear()
        gamma_times.clear()
        events_since_vent = 0


    # --- Frequency can drift slightly with curvature (optional “tightening”)
    freq = BASE_FREQ * (1.0 + 0.18 * (Rs_eff / (1.0 + Rs_eff)))

    # --- Window bounds
    xmin = max(0.0, render_t - WINDOW)
    xmax = xmin + WINDOW

    # --- Generate time samples for curves in the visible window
    ts = np.linspace(xmin, xmax, 900)
    A_vals = A_of_t(ts, freq)

    # M(t) reconstructed exactly from events + stored vent drops
    # (robust to window trimming via offsets)
    M_vals = np.zeros_like(ts, dtype=float)

    # --- EVENTS: DM_EVENT * (trimmed-away events + events in current window up to each t)
    # NOTE: EVENT_COUNT_OFFSET must be defined globally (Edit 1)
    if event_times:
        ev = np.asarray(event_times, dtype=float)
        ev.sort()
        ev_count = np.searchsorted(ev, ts, side="right")
    else:
        ev_count = np.zeros_like(ts, dtype=int)

    M_vals = DM_EVENT * (EVENT_COUNT_OFFSET + ev_count).astype(float)

    # --- VENTS: subtract (trimmed-away vented mass + vented mass in current window up to each t)
    # NOTE: VENT_DROP_OFFSET must be defined globally AND vent_drops must be kept aligned (Edit 1/2)
    if vent_times and vent_drops:
        vt = np.asarray(vent_times, dtype=float)
        vd = np.asarray(vent_drops, dtype=float)

        order = np.argsort(vt)
        vt = vt[order]
        vd = vd[order]

        vd_cum = np.concatenate(([0.0], np.cumsum(vd)))  # len = len(vd)+1
        v_count = np.searchsorted(vt, ts, side="right")

        # safety clamp (in case of any mismatch)
        v_idx = np.clip(v_count, 0, len(vd_cum) - 1)

        M_vals = M_vals - (VENT_DROP_OFFSET + vd_cum[v_idx])
    else:
        M_vals = M_vals - VENT_DROP_OFFSET

    M_vals = np.maximum(M_vals, 0.0)


    # keep mass physically non-negative
    M_vals = np.maximum(M_vals, 0.0)


    # Keep M line visually inside the band (purely scaling for display)
    # (This is not a hard cap in physics; it’s just a graph normalization.)
    # M(t) — physical stacked mass (normalized for plotting only)
    global M_PLOT_MAX

    mmax_now = float(np.max(M_vals)) if len(M_vals) else 0.0
    # keep the scale from shrinking suddenly (prevents “fake drops”)
    M_PLOT_MAX = max(M_PLOT_MAX * M_PLOT_DECAY, mmax_now, 1e-6)

    M_display = M_vals / (M_PLOT_MAX + 1e-9)
    M_display = np.clip(M_display, 0.0, 1.05)


    # "edge" memory: leaky-integrator driven by changes in M(t)
    Rs_mem_vals = np.zeros_like(M_vals)
    decay_step = np.exp(-RS_MEM_DECAY * dt_local)

    for k in range(1, len(M_vals)):
        dM = M_vals[k] - M_vals[k-1]
        Rs_mem_vals[k] = Rs_mem_vals[k-1] * decay_step + RS_MEM_GAIN * dM
    Rs_mem_vals = np.clip(Rs_mem_vals, -RS_MEM_CLAMP, RS_MEM_CLAMP)

    # --- Event detection at the *current* time
    A_now = A_of_t(render_t, freq)

    # register a mass event when crossing upward over threshold
    # (simple and stable; uses recent sign)
    A_prev = A_of_t(render_t - dt_local, freq)
    crossed_up = (A_prev < EVENT_THRESH) and (A_now >= EVENT_THRESH)

    if crossed_up:
        # Mass event at this time
        event_times.append(render_t)
        M_state += DM_EVENT
        events_since_vent += 1

        # Neutrino pre-trigger (slightly earlier)
        pre_times.append(max(0.0, render_t - PRE_EVENT_OFFSET))

        # Gamma release: show as two photons (two stars)
        gamma_times.append(render_t)

        # Vent periodically (release)
        if events_since_vent >= VENT_AFTER_EVENTS and M_state > 0.0:
            # vent release
            vent_times.append(render_t)

            drop = VENT_FRACTION * M_state          # actual amount removed right now
            vent_drops.append(drop)                 # store it for exact reconstruction

            M_state -= drop
            if M_state < 0.0:
                M_state = 0.0

            events_since_vent = 0

    # --- Schwarzschild coupling with inertia: Rs_state → Rs_target(M_state)
    Rs_target = RS_COUPLE_K * schwarzschild_radius(M_state)
    # stable exponential relaxation factor in [0,1)
    relax = 1.0 - np.exp(-RS_COUPLE_RATE * dt_local)
    Rs_state = Rs_state + relax * (Rs_target - Rs_state)
    

    # --- Trim history to window so markers don’t stack forever (WITHOUT breaking mass accounting)

    # events + vents affect mass, so trim them WITH OFFSETS (preserve totals)
    trim_events_with_offset(event_times, xmin)
    trim_vents_with_offset(vent_times, vent_drops, xmin)

    # these are marker-only, safe to trim normally
    trim_to_window(pre_times, xmin)
    trim_to_window(gamma_times, xmin)


    # --- Update lines
    line_A.set_data(ts, A_vals)
    line_M.set_data(ts, M_display)

    # curvature lane: smoothed Schwarzschild Rs(M) + "edge" memory term
    Rs_target_vals = RS_COUPLE_K * schwarzschild_radius(M_vals)

    Rs_smooth_vals = np.zeros_like(Rs_target_vals)
    decay_c = np.exp(-RS_COUPLE_RATE * dt_local)  # frame-local approximation
    Rs_smooth_vals[0] = Rs_target_vals[0]
    for k in range(1, len(Rs_target_vals)):
        Rs_smooth_vals[k] = Rs_smooth_vals[k-1] * decay_c + (1.0 - decay_c) * Rs_target_vals[k]

    Rs_vals = Rs_smooth_vals + Rs_mem_vals
    Rs_lane = -0.25 - RS_SCALE * (Rs_vals / (1.0 + Rs_vals))  # lives in lower half of plot
    line_Rs.set_data(ts, Rs_lane)

    # Passive mirror geometry: same curvature magnitude, mirrored lane (non-interacting)
    Rs_lane_mirror = -0.25 + RS_SCALE * (Rs_vals / (1.0 + Rs_vals))
    line_Rs_mirror.set_data(ts, Rs_lane_mirror)

    # --- Geodesic sampling layer: probe clock drift under different curvature exposure
    # Each probe i experiences Rs_local = w_i * max(Rs_vals, 0). We integrate dτ = dt * f(Rs_local).
    if len(ts) > 1:
        dt_series = ts[1] - ts[0]
    else:
        dt_series = dt_local

    Rs_pos = np.maximum(0.0, Rs_vals)
    t0 = ts[0] if len(ts) else 0.0
    for _i, w in enumerate(GEO_WEIGHTS):
        Rs_local = w * Rs_pos
        dil = time_dilation_factor(Rs_local)
        tau = np.cumsum(dil) * dt_series
        drift = tau - (ts - t0)  # negative = slower clock
        y_base = GEO_Y_TOP - _i * GEO_SPACING
        geo_lines[_i].set_data(ts, y_base + GEO_DRIFT_SCALE * drift)




    ax.set_xlim(xmin, xmax)

    # --- Update scatters
    # mass events: stack vertically by “rank” within each cycle for readability
    # (creates the red “tower” look you were seeing, but controlled)
    ev_xy = []
    for te in event_times:
        # place the dot at the threshold lane + small staircase based on local ordering
        # (this is just a readable visualization of “density”)
        local_rank = sum(1 for t2 in event_times if abs(t2 - te) < (0.35 / max(freq, 1e-6)) and t2 <= te) - 1
        y = EVENT_THRESH + 0.04 + 0.07 * min(local_rank, 6)
        ev_xy.append((te, y))
    sc_events.set_offsets(np.array(ev_xy) if ev_xy else np.empty((0, 2)))

    # vent events: show a few x's downward like a release plume
    vent_xy = []
    for tv in vent_times:
        for k in range(6):
            vent_xy.append((tv, VENT_LEVEL - 0.08 * k))
    sc_vents.set_offsets(np.array(vent_xy) if vent_xy else np.empty((0, 2)))

    # neutrino pre-trigger
    pre_xy = [(tp, EVENT_THRESH - 0.12) for tp in pre_times]
    sc_pre.set_offsets(np.array(pre_xy) if pre_xy else np.empty((0, 2)))

    # gamma release: two photons (two stars) with tiny x separation
    gam_xy = []
    x_sep = 0.03
    for tg in gamma_times:
        gam_xy.append((tg - x_sep, EVENT_THRESH - 0.02))
        gam_xy.append((tg + x_sep, EVENT_THRESH - 0.02))
    sc_gamma.set_offsets(np.array(gam_xy) if gam_xy else np.empty((0, 2)))

    return (line_A, line_M, line_Rs, line_Rs_mirror, sc_events, sc_vents, sc_pre, sc_gamma, *geo_lines)

# -----------------
# Run
# -----------------
ani = animation.FuncAnimation(
    fig,
    update,
    init_func=init,
    frames=1000000,
    interval=int(1000 / FPS),
    blit=True
)

plt.tight_layout()
plt.show()