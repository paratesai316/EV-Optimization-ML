"""
Shared EV design-space definitions.

Centralizing this here (rather than duplicating BOUNDS/COL_NAMES separately
in generate_dataset.py and optimize_and_validate.py, as an earlier version
of this pipeline did) removes the risk of the two definitions silently
drifting apart.

MASS COUPLING
----------------------------------------------------------------------
A previous version of this study sampled `mass` directly and independently
of `battery_kwh` / `motor_kw`. That's physically wrong (a bigger battery and
motor add real mass) and severed the causal link between battery/motor
sizing and predicted energy consumption.

The mass-coupling relationships below follow the general functional form
used in:

    Ramakrishnan, K., Mastinu, G., & Gobbi, M. (2019). "Multidisciplinary
    Design of Electric Vehicles Based on Hierarchical Multi-Objective
    Optimization." ASME Journal of Mechanical Design, 141(9), 091404.
    https://doi.org/10.1115/1.4043840

That paper derives Pareto-based scaling relationships for battery mass
(linear in energy capacity, with a fixed-overhead intercept) and motor mass
(a power-law in rated power, with its own intercept), then sums these with
a base/glider mass to get total vehicle mass, subject to a minimum
power-to-weight (Pareto) constraint -- exactly the structure implemented
here:

    M_batt  = alpha_1 * E_cap + M_batt,0
    M_motor = alpha_2 * P_max^beta + M_motor,0
    M_veh   = M_base + M_batt + M_motor
    rho_pw  = P_max / M_veh  >=  gamma_min

IMPORTANT CAVEAT: the ASME Journal of Mechanical Design article is behind a
publisher paywall, and only its abstract was accessible when this module
was written -- the paper's own fitted coefficients (alpha_1, M_batt,0,
alpha_2, beta, M_motor,0, gamma_min) could not be retrieved or verified.
The constants below therefore implement the *functional form* described in
that paper, but are this study's own illustrative calibration (chosen to
stay physically plausible and consistent with the rest of this dataset),
NOT the paper's reported values. If you obtain the full text, replace
BATTERY_MASS_ALPHA1 / BATTERY_MASS_INTERCEPT_KG / MOTOR_MASS_ALPHA2 /
MOTOR_MASS_BETA / MOTOR_MASS_INTERCEPT_KG / MIN_POWER_TO_WEIGHT_KW_PER_KG
with the paper's actual fitted/reported values and cite the specific
table/equation numbers.

Why a power law (with beta < 1) for the motor rather than the previous
simple linear kg/kW figure: traction motor mass does not scale purely
linearly with rated power in practice -- small motors carry a
proportionally larger fixed overhead (housing, bearings, connectors, base
structure), while larger motors benefit from better power density at
scale. A sub-linear power law with a positive intercept captures both
effects: mass grows more slowly than power at the high end, while a small
motor is not assumed to be free of mass entirely at the low end. The
same reasoning motivates the intercept on the battery mass term (fixed
pack overhead -- enclosure, BMS, cooling, connectors -- largely independent
of cell count).

COST MODEL
----------------------------------------------------------------------
`estimate_relative_cost` produces a unitless *relative* cost score, not a
calibrated real-world price. It captures two qualitative facts that are
true of real EV engineering and are NOT captured anywhere else in this
pipeline's physics:
  - Pushing aerodynamic drag, rolling resistance, mass, or regen-electronics
    efficiency toward their physical/manufacturing limits gets
    disproportionately more expensive near the limit (diminishing returns
    -> modeled as a quadratic penalty in "difficulty", not a real cost curve).
  - Frontal area is treated like the other efficiency levers: a smaller
    cross-section (lower roofline, slimmer body) is harder to package and
    leaves less cabin room, so it carries a quadratic cost toward its lower
    bound. Without this term area had no cost at all and sat at its lower
    bound in 23 of 24 optimized designs, which was a modeling artifact and
    not a finding.
  - Battery and motor sizing cost scales roughly with capacity/power
    (modeled as linear terms).
This is intentionally simple and should be described in any write-up as an
illustrative relative-cost proxy, not sourced supplier/market pricing. The
mass-coupling change above does not require any change to this cost model.

RANGE REQUIREMENT AND BATTERY BOUND
----------------------------------------------------------------------
`REQUIRED_RANGE_KM` (250 km, Ramakrishnan et al. 2019, Table 3) is enforced
by optimize_and_validate.py as a constraint. It is what gives battery
capacity a purpose in the optimization: more kWh buys range but adds mass
and cost. The battery lower bound was reduced from 40 to 15 kWh so the
range constraint can actually bind (designs that just meet 250 km need
roughly 17-35 kWh). Changing this bound changes the sampled design space:
the dataset, surrogate and SHAP results must be regenerated.

PERFORMANCE CONSTRAINT
----------------------------------------------------------------------
`power_to_weight_kw_per_kg` implements rho_pw = P_max / M_veh from
Ramakrishnan et al. (2019), used as a simple proxy for a minimum
acceleration/performance requirement (rather than running a full
longitudinal acceleration-time simulation, which would need its own
validated model). Higher is "quicker"; real EVs are roughly in the
0.05-0.15 kW/kg range depending on segment.
----------------------------------------------------------------------
"""

from collections import OrderedDict

import numpy as np

# ---------------------------------------------------------------------------
# Design-space bounds (single source of truth for dataset generation,
# training, and optimization)
# ---------------------------------------------------------------------------
PARAM_RANGES = OrderedDict([
    ('base_glider_mass', (700.0, 950.0)),   # kg, structure/chassis/interior mass (excludes battery+motor)
    # Lower bound lowered from 40 to 15 kWh: with the 250 km range requirement
    # (see REQUIRED_RANGE_KM) the energy-minimizing designs only need ~17-35 kWh,
    # so a 40 kWh floor was binding in every optimization result and hid the
    # real battery-size trade-off.
    ('battery_kwh', (15.0, 140.0)),          # kWh (this study's E_cap)
    ('motor_kw', (80.0, 250.0)),             # kW (this study's P_max)
    ('cd', (0.20, 0.40)),                    # drag coefficient
    ('area', (1.8, 2.8)),                    # frontal area, m^2
    ('crr', (0.008, 0.015)),                 # rolling resistance coefficient
    ('eta_regen', (0.50, 0.90)),             # regen braking efficiency
])
COL_NAMES = list(PARAM_RANGES.keys())
BOUNDS = list(PARAM_RANGES.values())

# ---------------------------------------------------------------------------
# Mass coupling: M_batt = alpha_1 * E_cap + M_batt,0
# ---------------------------------------------------------------------------
# Illustrative calibration (see module docstring caveat above): chosen so
# the marginal specific energy approaches ~180 Wh/kg at large pack sizes
# (matching this study's earlier constant-specific-energy assumption),
# while a fixed pack overhead makes small packs relatively heavier per kWh
# -- a physically realistic effect the earlier zero-intercept model omitted.
BATTERY_MASS_ALPHA1 = 5.333      # kg per kWh (marginal mass per unit capacity)
BATTERY_MASS_INTERCEPT_KG = 20.0  # M_batt,0: fixed pack overhead (enclosure, BMS, cooling, connectors)

# ---------------------------------------------------------------------------
# Mass coupling: M_motor = alpha_2 * P_max^beta + M_motor,0
# ---------------------------------------------------------------------------
# Illustrative calibration (see module docstring caveat above): beta < 1
# gives sub-linear mass growth with rated power (larger motors benefit from
# better power density), while a positive intercept means a small motor's
# fixed housing/bearing/connector mass isn't assumed away. Coefficients
# chosen so a ~165 kW motor (this dataset's mean) lands close to the
# earlier flat 4 kW/kg calibration, for continuity with prior results.
MOTOR_MASS_ALPHA2 = 0.4336        # kg per kW^beta
MOTOR_MASS_BETA = 0.85            # power-law exponent (sub-linear scaling)
MOTOR_MASS_INTERCEPT_KG = 8.0     # M_motor,0: fixed housing/mounting overhead

FIXED_PAYLOAD_MASS_KG = 150.0     # occupants/cargo/misc hardware not otherwise modeled

# ---------------------------------------------------------------------------
# Reference vehicle values from Ramakrishnan, Mastinu & Gobbi (2019), Table 3
# (institutionally accessed by the study author; used here only as a
# documented cross-check on this study's own sampled bounds, NOT to alter
# them -- see module docstring). Battery/motor mass formulas in that table
# (m_batt = N_bc * m_cell; m_motor depends on axial/radial scaling ratios
# k_a, k_r against a reference motor) are NOT implemented below: cell
# energy capacity/voltage and the k_a,k_r -> mass scaling equation were not
# available in the excerpted tables, so BATTERY_MASS_* / MOTOR_MASS_* below
# remain this study's own illustrative calibration, unchanged from before.
REFERENCE_VEHICLE_RAMAKRISHNAN_2019 = {
    'm_body_kg': 800.0,        # falls inside this study's base_glider_mass range (700-950 kg)
    'frontal_area_m2': 2.0,    # falls inside this study's area range (1.8-2.8 m^2)
    'cd': 0.25,                # falls inside this study's cd range (0.20-0.40)
    'crr': 0.01,               # falls inside this study's crr range (0.008-0.015)
    'n_electric_motors': 2,    # dual in-wheel motor architecture; this study assumes a
                               # single combined motor_kw figure, agnostic to motor count
    'battery_cell_mass_kg': 0.787,
    'required_range_km': 250.0,
}


def _validate_reference_vehicle_within_bounds():
    """Sanity check: confirm the reference vehicle's point values from
    Ramakrishnan et al. (2019) fall inside this study's sampled ranges."""
    checks = [
        ('base_glider_mass', REFERENCE_VEHICLE_RAMAKRISHNAN_2019['m_body_kg']),
        ('area', REFERENCE_VEHICLE_RAMAKRISHNAN_2019['frontal_area_m2']),
        ('cd', REFERENCE_VEHICLE_RAMAKRISHNAN_2019['cd']),
        ('crr', REFERENCE_VEHICLE_RAMAKRISHNAN_2019['crr']),
    ]
    results = []
    for param, value in checks:
        lo, hi = PARAM_RANGES[param]
        within = lo <= value <= hi
        results.append((param, value, lo, hi, within))
    return results


def compute_battery_mass_kg(battery_kwh):
    """M_batt = alpha_1 * E_cap + M_batt,0"""
    return BATTERY_MASS_ALPHA1 * battery_kwh + BATTERY_MASS_INTERCEPT_KG


def compute_motor_mass_kg(motor_kw):
    """M_motor = alpha_2 * P_max^beta + M_motor,0"""
    return MOTOR_MASS_ALPHA2 * (motor_kw ** MOTOR_MASS_BETA) + MOTOR_MASS_INTERCEPT_KG


def compute_total_mass_kg(base_glider_mass, battery_kwh, motor_kw):
    """M_veh = M_base + M_batt + M_motor (+ fixed payload allowance).

    Signature is unchanged from the previous version of this module, so
    fastsim_engine.py, generate_dataset.py, and optimize_and_validate.py
    require no changes to keep using this function.
    """
    return (
        base_glider_mass
        + compute_battery_mass_kg(battery_kwh)
        + compute_motor_mass_kg(motor_kw)
        + FIXED_PAYLOAD_MASS_KG
    )


def power_to_weight_kw_per_kg(motor_kw, total_mass_kg):
    """rho_pw = P_max / M_veh (Ramakrishnan et al., 2019, Eq. for the
    power-to-weight Pareto constraint)."""
    return motor_kw / total_mass_kg


# Performance floor: this study's value for gamma_min (see module docstring
# caveat -- not the paper's own reported value, which could not be
# retrieved). Used by optimize_and_validate.py as a NonlinearConstraint.
MIN_POWER_TO_WEIGHT_KW_PER_KG = 0.08


# ---------------------------------------------------------------------------
# Range requirement (used as a constraint by optimize_and_validate.py)
# ---------------------------------------------------------------------------
# 250 km is the required range in Table 3 of Ramakrishnan, Mastinu & Gobbi
# (2019). Without a range requirement the optimizer has no reason to keep any
# battery capacity at all: battery only adds mass and cost, so every design
# collapses to the smallest allowed pack.
REQUIRED_RANGE_KM = REFERENCE_VEHICLE_RAMAKRISHNAN_2019['required_range_km']


def estimate_range_km(battery_kwh, energy_kwh_per_100km, usable_fraction):
    """range = usable battery energy / energy consumption. Works on scalars
    or numpy arrays. `usable_fraction` is passed in (it lives in
    fastsim_engine.py as USABLE_BATTERY_FRACTION) so there is one definition."""
    return battery_kwh * usable_fraction * 100.0 / energy_kwh_per_100km


# ---------------------------------------------------------------------------
# Relative cost model (unaffected by the mass-coupling change above)
# ---------------------------------------------------------------------------
COST_COEFFICIENTS = {
    'lightweighting': 8000.0,      # cost of pushing base_glider_mass toward its lower bound
    'aero': 6000.0,                 # cost of pushing cd toward its lower bound
    'rolling_resistance': 4000.0,   # cost of pushing crr toward its lower bound
    'regen_electronics': 5000.0,    # cost of pushing eta_regen toward its upper bound
    'frontal_area_packaging': 4000.0,  # cost of pushing frontal area toward its lower bound
                                       # (slimmer cross-section = harder packaging / less cabin room)
    'battery_per_kwh': 120.0,       # roughly linear cost per kWh of battery capacity
    'motor_per_kw': 40.0,           # roughly linear cost per kW of motor power
}


def _difficulty(x, lo, hi, harder_at):
    """Returns a 0-1 'how close to the expensive extreme' score.
    Uses np.clip so it works on scalars and on whole-population arrays
    (optimize_and_validate.py evaluates the population in one batch)."""
    span = hi - lo
    if span <= 0:
        return 0.0
    if harder_at == 'low':
        return np.clip((hi - x) / span, 0.0, 1.0)
    else:
        return np.clip((x - lo) / span, 0.0, 1.0)


def estimate_relative_cost(base_glider_mass, battery_kwh, motor_kw, cd, area, crr, eta_regen):
    lo, hi = PARAM_RANGES['base_glider_mass']
    d_mass = _difficulty(base_glider_mass, lo, hi, harder_at='low')
    lo, hi = PARAM_RANGES['cd']
    d_cd = _difficulty(cd, lo, hi, harder_at='low')
    lo, hi = PARAM_RANGES['crr']
    d_crr = _difficulty(crr, lo, hi, harder_at='low')
    lo, hi = PARAM_RANGES['eta_regen']
    d_regen = _difficulty(eta_regen, lo, hi, harder_at='high')
    lo, hi = PARAM_RANGES['area']
    d_area = _difficulty(area, lo, hi, harder_at='low')

    cost = (
        COST_COEFFICIENTS['lightweighting'] * d_mass ** 2
        + COST_COEFFICIENTS['aero'] * d_cd ** 2
        + COST_COEFFICIENTS['rolling_resistance'] * d_crr ** 2
        + COST_COEFFICIENTS['regen_electronics'] * d_regen ** 2
        + COST_COEFFICIENTS['frontal_area_packaging'] * d_area ** 2
        + COST_COEFFICIENTS['battery_per_kwh'] * battery_kwh
        + COST_COEFFICIENTS['motor_per_kw'] * motor_kw
    )
    return cost


if __name__ == "__main__":
    # Sanity checks: mass-coupling behavior across the design space.
    print("=== Battery mass scaling: M_batt = alpha_1 * E_cap + M_batt,0 ===")
    for e_cap in [40, 90, 140]:
        m = compute_battery_mass_kg(e_cap)
        print(f"  battery_kwh={e_cap:5.0f} -> M_batt={m:7.1f} kg  "
              f"(effective specific energy = {e_cap*1000/m:.1f} Wh/kg)")

    print("\n=== Motor mass scaling: M_motor = alpha_2 * P_max^beta + M_motor,0 ===")
    for p_max in [80, 165, 250]:
        m = compute_motor_mass_kg(p_max)
        print(f"  motor_kw={p_max:5.0f} -> M_motor={m:6.1f} kg  "
              f"(effective power density = {p_max/m:.2f} kW/kg)")

    print("\n=== Total vehicle mass across design-space corners ===")
    lo = {k: v[0] for k, v in PARAM_RANGES.items()}
    hi = {k: v[1] for k, v in PARAM_RANGES.items()}
    tm_min = compute_total_mass_kg(lo['base_glider_mass'], lo['battery_kwh'], lo['motor_kw'])
    tm_max = compute_total_mass_kg(hi['base_glider_mass'], hi['battery_kwh'], hi['motor_kw'])
    print(f"  Min total mass (all params at lower bound): {tm_min:.1f} kg")
    print(f"  Max total mass (all params at upper bound): {tm_max:.1f} kg")

    print("\n=== Power-to-weight range across design space ===")
    p2w_min = power_to_weight_kw_per_kg(lo['motor_kw'], tm_max)
    p2w_max = power_to_weight_kw_per_kg(hi['motor_kw'], tm_min)
    print(f"  Min achievable power-to-weight: {p2w_min:.4f} kW/kg")
    print(f"  Max achievable power-to-weight: {p2w_max:.4f} kW/kg")
    print(f"  Constraint floor (gamma_min):   {MIN_POWER_TO_WEIGHT_KW_PER_KG:.4f} kW/kg")

    print("\n=== Range requirement ===")
    print(f"  Required range: {REQUIRED_RANGE_KM:.0f} km "
          f"(at 12 kWh/100km and 0.95 usable -> needs {REQUIRED_RANGE_KM*12/100/0.95:.1f} kWh; "
          f"battery lower bound = {PARAM_RANGES['battery_kwh'][0]:.0f} kWh)")

    print("\n=== Cross-check against Ramakrishnan, Mastinu & Gobbi (2019) reference vehicle ===")
    for param, value, lo, hi, within in _validate_reference_vehicle_within_bounds():
        status = "OK -- within range" if within else "OUTSIDE this study's range"
        print(f"  {param:18s}: reference={value:7.2f}   study bounds=[{lo}, {hi}]   {status}")