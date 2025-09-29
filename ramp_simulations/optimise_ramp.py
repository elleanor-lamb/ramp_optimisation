from bayes_opt import BayesianOptimization
import numpy as np
from helper_functions import load_config_from_json
from simulation import energy_ramp_simulation

V_max = 30e6

rcs_params = load_config_from_json(
    "../MuColAccelerationParameters/RCS_parameters/RCS1.json"
)

print(rcs_params)
# Assume these parameters known:
E_inj = rcs_params["E_inj"]
E_ext = rcs_params["E_ext"]
N_TURNS = rcs_params["number_of_turns"]
V_max = 30e6*rcs_params['number_of_cavities']  # you need to define this

def make_energy_ramp(E_inj, E_ext, N_TURNS, p):
    # p > 0
    turns = np.arange(N_TURNS)
    frac = (turns / (N_TURNS - 1)) ** p
    return E_inj + (E_ext - E_inj) * frac

def objective(p):
    # p is a float parameter
    if p <= 0:
        return -1e6  # penalize invalid p

    energy_ramp = make_energy_ramp(E_inj, E_ext, N_TURNS, p)

    # Compute the required cavity voltage per turn from this ramp
    # Simplified energy gain per turn = ΔE = E[n+1] − E[n]
    dE_per_turn = np.diff(energy_ramp)

    # Given synchronous phase φ_s (you may choose/assume it)
    phi_s = 135  # example
    q = 1  # in units where elementary charge
    # so required V_RF[n] = ΔE[n] / (q * sin(phi_s))
    V_per_turn = dE_per_turn / np.sin(phi_s)
    # Check the constraint
    if np.any(V_per_turn > V_max):
        # penalize heavily if constraint violated
        # e.g., return a large positive emittance growth
        return 1e6 + np.sum(V_per_turn - V_max)

    # Run your simulation with this energy_ramp
    # Let's assume run_simulation returns final emittance (or emittance growth)
    # emittance_growth = run_simulation(energy_ramp)

    # For the example, I'll mock up some "fake" function:
    # Let's say emittance_growth ~ (p − 1)^2 (just for demo)
    # You will replace this with real simulation invocation
    emittance_growth = energy_ramp_simulation(energy_ramp=energy_ramp, phi_s=phi_s)

    # Since BayesianOptimization maximizes target by default,
    # we want to **minimize** emittance_growth → return negative
    return -emittance_growth


# Define bounds for p
pbounds = {
    "p": (0.5, 5.0)  # allow concave to convex ramps
}

optimizer = BayesianOptimization(
    f=objective,
    pbounds=pbounds,
    random_state=42,
    verbose=2
)

# Run optimization: init points (random), then iterations
optimizer.maximize(
    init_points=5,
    n_iter=20,
)

print("Best p:", optimizer.max["params"]["p"])
print("Best (neg) emittance growth:", optimizer.max["target"])
