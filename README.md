# Alpha-Dragon-Discrete-Black-Hole-Simulator-Schwarzschild-inspired-
Alpha Dragon — Discrete Black Hole Simulator (Schwarzschild-inspired)

What it is:
A deterministic, event-driven simulation where mass, curvature (Schwarzschild radius), and time dilation emerge from discrete events.

The system accumulates mass via events, forms a dynamic horizon, and regulates release through threshold-based venting. Observer trajectories (geodesics) are computed from system state.

Why it’s interesting
Explores whether black-hole-like macroscopic behavior can arise from a fundamentally discrete substrate rather than a continuous field.

Requirements:
- Python 3.9+
- numpy
- matplotlib

Install:
pip install numpy matplotlib

Run:
python NEW_AlphaDragon_v3_50_GEO_SAMPLING_LAYER_March17.py

What to look for:
- Horizon (Rs) growing with accumulated mass
- Time dilation (local clock slows as curvature increases)
- Threshold-triggered venting (regulated release)
- Diverging geodesics (observer-dependent behavior)

Play with it:
- Try modifying:
- event rate / DM_EVENT
- vent threshold / fraction
- curvature inertia (smoothing)
- frequency coupling

Observe stability, horizon formation, and timing effects.

Scope:
This is not a replacement for GR—it's a sandbox for testing discrete, event-driven dynamics that reproduce GR-like behavior.
