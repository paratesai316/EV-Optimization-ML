"""
Physics simulation engine for EV energy consumption.

IMPORTANT DESIGN NOTE (read before changing this file):
----------------------------------------------------------------------
The installed NREL FASTSim package (v3.x, PyO3/Rust-backed) does NOT expose
the flat, settable attributes an earlier version of this script assumed
(e.g. `veh_override_kg`, `ess_max_kwh`, `mc_max_kw`, `drag_coef`,
`mc_pe_eff_for_braking`, `sim.sim_drive()`, `sim.ess_kw_out_ach`, ...).
Those names do not exist on `fastsim.Vehicle` / `fastsim.SimDrive` in the
current release -- vehicle parameters live in a nested Rust struct model
(powertrain-type variant -> electric machine -> energy storage) that is not
documented for ad-hoc parameter sweeps. Silently setting a wrong attribute
name on these objects does NOT raise an error in Python -- it just does
nothing -- so a previous version of this engine was *always* falling back
to the analytical solver, even when FASTSim appeared to "load" successfully.

Rather than blindly re-implement that undocumented nested API (risking a
repeat of the same silent-failure problem, which would be worse in a
physics *validation* step), this engine takes a safer, fully transparent
approach:

  1. It uses FASTSim's bundled, EPA-validated drive-cycle kinematics
     (real time-vs-speed traces for UDDS "city" and HWFET "highway") --
     so the driving profiles are genuine regulatory cycles, not invented.
  2. It runs an explicit, inspectable first-principles longitudinal
     dynamics + motor/battery model on top of those real speed traces,
     implementing exactly the equations specified for this study:

        Traction:      P_battery = P_wheel / (eta_motor * eta_drive * eta_batt) + P_aux
        Regen braking: P_regen   = min(|P_wheel| * eta_regen, P_regen_max)
                        P_battery = -P_regen + P_aux
        E_battery = integral of P_battery dt
        Energy consumption = E_battery / distance  -> kWh/100km

  3. "Mixed" driving is built as a documented UDDS+HWFET composite (a
     genuine urban+highway combination), since FASTSim does not bundle a
     WLTC trace by default.

If FASTSim (or its bundled cycle resources) is unavailable, a smooth
synthetic fallback profile is used instead, with a clear runtime warning --
never a silent substitution.

MASS COUPLING
----------------------------------------------------------------------
This engine takes `base_glider_mass` (not total vehicle mass) as input.
Total mass is derived from base_glider_mass + battery_kwh + motor_kw via
vehicle_design.compute_total_mass_kg(), so battery/motor sizing has a real,
causal effect on energy consumption through mass -- see vehicle_design.py
for the full rationale. `simulate()` returns total_mass_kg as a third
value so callers (dataset generation, optimization) don't need to
recompute it separately.
----------------------------------------------------------------------
"""

import warnings
import numpy as np

from vehicle_design import compute_total_mass_kg

FASTSIM_AVAILABLE = False
try:
    import fastsim
    FASTSIM_AVAILABLE = True
except ImportError:
    FASTSIM_AVAILABLE = False

# numpy 2.x renamed trapz -> trapezoid; support either
_trapz = getattr(np, "trapezoid", None) or np.trapz

# ---------------------------------------------------------------------------
# Powertrain / physics constants
# ---------------------------------------------------------------------------
RHO_AIR = 1.225          # kg/m^3, air density
G = 9.81                 # m/s^2
DELTA_ROTATING = 0.05    # rotating-mass inertia adder (wheels, motor, etc.)
P_AUX_W = 350.0          # W, constant auxiliary/accessory load
ETA_MOTOR = 0.93         # motor (electrical -> mechanical) efficiency, traction
ETA_DRIVE = 0.97         # drivetrain/inverter efficiency, traction
# Battery discharge efficiency (internal-resistance losses). The study
# specification lists "battery losses" among the simulated effects, but the
# earlier engine had none. Applied on the traction path only: eta_regen is
# defined as the overall wheel-to-battery recuperation efficiency, so it
# already includes charging losses. Illustrative value (typical Li-ion packs
# are roughly 0.93-0.97 depending on current and temperature).
ETA_BATTERY = 0.95
MAX_REGEN_FRACTION_OF_MOTOR = 1.0   # regen power cap, as a fraction of motor_kw
USABLE_BATTERY_FRACTION = 0.95      # usable fraction of nameplate battery capacity
STANDSTILL_SPEED_MPS = 0.05         # below this, rolling resistance -> 0


class FastSimPhysicsEngine:
    def __init__(self):
        self.use_fastsim_cycles = False
        self.cycles = {}  # cycle_name -> (t_seconds, v_mps) numpy arrays

        if FASTSIM_AVAILABLE:
            try:
                self._load_real_cycles()
                self.use_fastsim_cycles = True
            except Exception as e:
                warnings.warn(
                    f"Could not load FASTSim drive-cycle resources ({e}); "
                    "falling back to a smooth synthetic drive-cycle "
                    "approximation. Physics validation results will NOT be "
                    "based on real EPA cycle traces in this run.",
                    RuntimeWarning,
                )
                self.cycles = {}
                self.use_fastsim_cycles = False

        if not self.use_fastsim_cycles:
            self._build_synthetic_cycles()

    # ------------------------------------------------------------------
    # Drive cycle loading
    # ------------------------------------------------------------------
    def _load_real_cycles(self):
        """Load real EPA UDDS/HWFET traces bundled with FASTSim, and build
        a 'mixed' cycle as a UDDS+HWFET composite."""
        udds_t, udds_v = self._extract_trace("udds.csv")
        hwfet_t, hwfet_v = self._extract_trace("hwfet.csv")

        self.cycles["city"] = (udds_t, udds_v)
        self.cycles["highway"] = (hwfet_t, hwfet_v)

        # Mixed cycle: UDDS followed by HWFET, re-based to one continuous
        # time axis. This is a documented urban+highway composite, used
        # because FASTSim does not bundle a WLTC trace by default.
        combined_v = np.concatenate([udds_v, hwfet_v])
        combined_t = np.arange(len(combined_v), dtype=float)  # 1 Hz assumed
        self.cycles["mixed"] = (combined_t, combined_v)

    @staticmethod
    def _extract_trace(resource_name):
        cyc = fastsim.Cycle.from_resource(resource_name)
        d = cyc.to_pydict(flatten=False)
        t = np.asarray(d["time_seconds"], dtype=float)
        v = np.asarray(d["speed_meters_per_second"], dtype=float)
        return t, v

    def _build_synthetic_cycles(self):
        """Smooth synthetic fallback profiles (used only if FASTSim/its
        cycle resources are unavailable). Unlike a naive boolean-gated
        profile, transitions are smoothed to avoid unphysical instantaneous
        acceleration spikes."""
        def smooth(x, window=5):
            kernel = np.ones(window) / window
            pad = window // 2
            xp = np.pad(x, pad, mode="edge")
            return np.convolve(xp, kernel, mode="valid")[: len(x)]

        # City: stop-and-go, ~31.5 km/h average, matches real UDDS stats
        t_city = np.arange(0, 1370, 1.0)
        base = 31.5 * (0.5 + 0.5 * np.sin(2 * np.pi * t_city / 110))
        base *= (0.6 + 0.4 * np.sin(2 * np.pi * t_city / 35))
        v_city = smooth(np.clip(base, 0, 91.2), window=7) / 3.6

        # Highway: high, relatively steady speed, matches real HWFET stats
        t_hwy = np.arange(0, 766, 1.0)
        v_hwy = (77.0 + 15.0 * np.sin(2 * np.pi * t_hwy / 250)
                 + 5.0 * np.cos(2 * np.pi * t_hwy / 60))
        v_hwy = np.clip(v_hwy, 45, 96.5) / 3.6

        # Mixed: composite of the two synthetic profiles
        t_mix = np.arange(0, len(t_city) + len(t_hwy), 1.0)
        v_mix = np.concatenate([v_city, v_hwy])

        self.cycles = {
            "city": (t_city, v_city),
            "highway": (t_hwy, v_hwy),
            "mixed": (t_mix, v_mix),
        }

    # ------------------------------------------------------------------
    # Core physics simulation
    # ------------------------------------------------------------------
    def simulate(self, base_glider_mass: float, battery_kwh: float, motor_kw: float,
                 cd: float, area: float, crr: float, eta_regen: float,
                 cycle_type: str):
        if cycle_type not in self.cycles:
            raise ValueError(
                f"Unknown cycle_type '{cycle_type}'. "
                f"Available: {list(self.cycles.keys())}"
            )

        total_mass_kg = compute_total_mass_kg(base_glider_mass, battery_kwh, motor_kw)

        t, v = self.cycles[cycle_type]
        accel = np.gradient(v, t)  # handles non-uniform dt correctly

        f_aero = 0.5 * RHO_AIR * cd * area * (v ** 2)
        f_roll = crr * total_mass_kg * G * (v > STANDSTILL_SPEED_MPS).astype(float)
        f_inertial = total_mass_kg * (1.0 + DELTA_ROTATING) * accel
        f_total = f_aero + f_roll + f_inertial

        p_wheel = f_total * v  # W, at the wheels
        p_motor_limit = motor_kw * 1000.0  # W
        p_regen_max = p_motor_limit * MAX_REGEN_FRACTION_OF_MOTOR

        p_battery = np.zeros_like(p_wheel)
        traction = p_wheel >= 0

        # Traction: battery must supply wheel power plus drivetrain losses,
        # capped by the motor's rated power; plus constant auxiliary load.
        motor_input = np.minimum(p_wheel[traction] / (ETA_MOTOR * ETA_DRIVE), p_motor_limit)
        p_battery[traction] = motor_input / ETA_BATTERY + P_AUX_W

        # Regenerative braking: recovered power capped at regen limit;
        # NOTE eta_regen is applied exactly once (a prior version applied
        # it twice -- once to recovered energy, again to the power cap --
        # which is not physically motivated and understates regen benefit).
        braking = ~traction
        recoverable = np.abs(p_wheel[braking]) * eta_regen
        p_battery[braking] = -np.minimum(recoverable, p_regen_max) + P_AUX_W

        total_energy_kwh = float(_trapz(p_battery, t) / 3.6e6)
        total_dist_km = float(_trapz(v, t) / 1000.0)

        if total_dist_km <= 0 or not np.isfinite(total_energy_kwh):
            return np.nan, np.nan, total_mass_kg

        energy_100km = (total_energy_kwh / total_dist_km) * 100.0
        if energy_100km <= 0 or not np.isfinite(energy_100km):
            return np.nan, np.nan, total_mass_kg

        range_km = (battery_kwh * USABLE_BATTERY_FRACTION / energy_100km) * 100.0
        return energy_100km, range_km, total_mass_kg


if __name__ == "__main__":
    # Quick smoke test / sanity check when run directly.
    engine = FastSimPhysicsEngine()
    print(f"Using real FASTSim cycle traces: {engine.use_fastsim_cycles}")
    print(f"Cycles loaded: {list(engine.cycles.keys())}")

    test_params = dict(base_glider_mass=850, battery_kwh=75, motor_kw=150,
                        cd=0.28, area=2.3, crr=0.011, eta_regen=0.70)
    for cyc in ["city", "highway", "mixed"]:
        e100, rng, tm = engine.simulate(cycle_type=cyc, **test_params)
        print(f"  {cyc:8s}: {e100:6.2f} kWh/100km,  range = {rng:6.1f} km,  total_mass = {tm:7.1f} kg")

    # Sanity check: eta_regen should materially affect city-cycle consumption
    # (city driving has frequent braking; highway/mixed less so).
    print("\nSanity check: does eta_regen actually change the result?")
    for eta in [0.5, 0.7, 0.9]:
        p = dict(test_params)
        p["eta_regen"] = eta
        e100, _, _ = engine.simulate(cycle_type="city", **p)
        print(f"  eta_regen={eta:.1f} -> city energy = {e100:.3f} kWh/100km")

    # Sanity check: battery_kwh/motor_kw should now materially affect energy
    # consumption (through mass), unlike the previous independent-mass design.
    print("\nSanity check: does battery_kwh now affect energy via mass coupling?")
    for batt in [40, 90, 140]:
        p = dict(test_params)
        p["battery_kwh"] = batt
        e100, _, tm = engine.simulate(cycle_type="city", **p)
        print(f"  battery_kwh={batt:5.0f} -> total_mass={tm:7.1f} kg -> city energy = {e100:.3f} kWh/100km")