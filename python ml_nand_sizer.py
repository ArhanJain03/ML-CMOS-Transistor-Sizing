import os
import re
import shutil
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

# ==============================================================================
# 1. CONFIGURATION & AUTO-LOCATE NGSPICE
# ==============================================================================
def find_ngspice():
    """Finds ngspice_con.exe in system PATH or standard Windows install folders."""
    candidates = [
        shutil.which("ngspice_con.exe"),
        shutil.which("ngspice_con"),
        shutil.which("ngspice.exe"),
        r"C:\Spice64\bin\ngspice_con.exe",
        r"C:\ngspice\bin\ngspice_con.exe",
        r"C:\Program Files\Spice64\bin\ngspice_con.exe",
        r"C:\Program Files (x86)\Spice64\bin\ngspice_con.exe",
        os.path.expanduser(r"~\Spice64\bin\ngspice_con.exe"),
        os.path.expanduser(r"~\ngspice\bin\ngspice_con.exe"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Could not locate ngspice_con.exe automatically. "
        "Please set NGSPICE_PATH manually to the exact path used in ml_nor_sizer.py."
    )

NGSPICE_PATH = find_ngspice()
NETLIST_FILE = "temp_nand_sim.sp"
PLOT_FILE = "ml_optimization_results.png"

# Search Space Bounds (in micrometers)
WP_BOUNDS = (0.5, 10.0)
WN_BOUNDS = (0.5, 10.0)

# Bayesian Optimization Settings (23 Total Trials)
N_INIT = 8      # Cold-start random exploration trials
N_ITER = 15     # Active ML-guided optimization trials
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ==============================================================================
# 2. 180 nm CMOS 2-INPUT NAND NETLIST TEMPLATE
# ==============================================================================
NAND_NETLIST_TEMPLATE = """* 180nm 2-Input CMOS NAND Gate Sizing Optimization
.model nmos_180 nmos level=1 vto=0.45 kp=180u lambda=0.05
.model pmos_180 pmos level=1 vto=-0.45 kp=60u lambda=0.05

* Power Supply (1.8 V)
Vdd vdd 0 DC 1.8

* Input Stimuli: Hold B high (1.8V), pulse A to measure worst-case single-input switching
Va in_a 0 PULSE(0 1.8 1n 0.1n 0.1n 4n 10n)
Vb in_b 0 DC 1.8

* Pull-Up Network: Two PMOS in Parallel
Mp1 out in_a vdd vdd pmos_180 l=0.18u w={wp}u
Mp2 out in_b vdd vdd pmos_180 l=0.18u w={wp}u

* Pull-Down Network: Two NMOS in Series
Mn1 out in_a mid 0 nmos_180 l=0.18u w={wn}u
Mn2 mid in_b 0 0 nmos_180 l=0.18u w={wn}u

* Load Capacitance (Standard fan-out load)
Cload out 0 20f

* Transient Analysis
.tran 0.01n 12n

* Automated SPICE Measurements
* t_fall: Input A rises (50% = 0.9V) -> Output falls (50% = 0.9V)
.meas tran t_fall TRIG v(in_a) VAL=0.9 RISE=1 TARG v(out) VAL=0.9 FALL=1
* t_rise: Input A falls (50% = 0.9V) -> Output rises (50% = 0.9V)
.meas tran t_rise TRIG v(in_a) VAL=0.9 FALL=1 TARG v(out) VAL=0.9 RISE=1
* Average Power over full switching period
.meas tran i_avg AVG i(Vdd) FROM=0n TO=10n
.meas tran p_avg PARAM='abs(i_avg)*1.8'

.end
"""

# ==============================================================================
# 3. SPICE EXECUTION & OBJECTIVE FUNCTION
# ==============================================================================
def run_ngspice_simulation(wp, wn):
    """Writes netlist with candidate (Wp, Wn), runs ngspice, and parses metrics."""
    netlist_content = NAND_NETLIST_TEMPLATE.format(wp=f"{wp:.4f}", wn=f"{wn:.4f}")
    with open(NETLIST_FILE, "w") as f:
        f.write(netlist_content)

    try:
        result = subprocess.run(
            [NGSPICE_PATH, "-b", NETLIST_FILE],
            capture_output=True,
            text=True,
            check=True,
            timeout=15
        )
        output = result.stdout + "\n" + result.stderr

        t_rise_match = re.search(r"t_rise\s*=\s*([0-9.eE+-]+)", output)
        t_fall_match = re.search(r"t_fall\s*=\s*([0-9.eE+-]+)", output)
        p_avg_match = re.search(r"p_avg\s*=\s*([0-9.eE+-]+)", output)

        if not (t_rise_match and t_fall_match and p_avg_match):
            return 0.0, 0.0, 0.0, 1e6

        t_rise = float(t_rise_match.group(1))  # Seconds
        t_fall = float(t_fall_match.group(1))  # Seconds
        p_avg = float(p_avg_match.group(1))    # Watts

        # Objective Cost Function:
        # Minimize delay mismatch (in ps) + weighted average power (in uW)
        mismatch_ps = abs(t_rise - t_fall) * 1e12
        power_uw = p_avg * 1e6
        cost = mismatch_ps + 0.05 * power_uw

        return t_rise * 1e12, t_fall * 1e12, power_uw, cost

    except Exception as e:
        print(f"Simulation error at Wp={wp:.3f}, Wn={wn:.3f}: {e}")
        return 0.0, 0.0, 0.0, 1e6

# ==============================================================================
# 4. BAYESIAN OPTIMIZATION (EXPECTED IMPROVEMENT ACQUISITION)
# ==============================================================================
def expected_improvement(X_candidates, gpr, y_best, xi=0.01):
    """Computes Expected Improvement (EI) over candidate points."""
    mu, sigma = gpr.predict(X_candidates, return_std=True)
    sigma = np.maximum(sigma, 1e-9)

    improvement = y_best - mu - xi
    Z = improvement / sigma
    ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma <= 1e-9] = 0.0
    return ei

def optimize_nand_sizing():
    print(f"Using Ngspice executable: {NGSPICE_PATH}\n")
    X_sample = []
    y_sample = []
    history = []

    print("=" * 76)
    print("  ML-ASSISTED CMOS NAND TRANSISTOR SIZING (BAYESIAN OPTIMIZATION + GPR)")
    print("=" * 76)

    # --- Phase 1: Cold-Start Random Initialization (8 Trials) ---
    print(f"\n[Phase 1] Running {N_INIT} Cold-Start Random SPICE Evaluations...")
    for i in range(N_INIT):
        wp = np.random.uniform(*WP_BOUNDS)
        wn = np.random.uniform(*WN_BOUNDS)
        tr, tf, pwr, cost = run_ngspice_simulation(wp, wn)

        X_sample.append([wp, wn])
        y_sample.append(cost)
        history.append((i + 1, wp, wn, tr, tf, pwr, cost))
        print(f"Trial {i+1:02d} (Init) | Wp={wp:6.3f}u, Wn={wn:6.3f}u | "
              f"tr={tr:6.2f}ps, tf={tf:6.2f}ps | Mismatch={abs(tr-tf):6.2f}ps | "
              f"Pwr={pwr:6.3f}uW | Cost={cost:7.3f}")

    X_sample = np.array(X_sample)
    y_sample = np.array(y_sample)

    # Define Gaussian Process Surrogate Kernel
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=[1.0, 1.0], length_scale_bounds=(1e-2, 1e2), nu=2.5)
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e1))
    )
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        normalize_y=True,
        random_state=RANDOM_SEED
    )

    # --- Phase 2: Active ML Surrogate Optimization (15 Trials) ---
    print(f"\n[Phase 2] Running {N_ITER} Active ML-Guided Optimization Trials...")
    wp_grid = np.linspace(WP_BOUNDS[0], WP_BOUNDS[1], 100)
    wn_grid = np.linspace(WN_BOUNDS[0], WN_BOUNDS[1], 100)
    WP_mesh, WN_mesh = np.meshgrid(wp_grid, wn_grid)
    X_candidates = np.column_stack([WP_mesh.ravel(), WN_mesh.ravel()])

    for step in range(N_ITER):
        trial_num = N_INIT + step + 1
        gpr.fit(X_sample, y_sample)
        y_best = np.min(y_sample)

        ei = expected_improvement(X_candidates, gpr, y_best, xi=0.01)
        best_candidate_idx = np.argmax(ei)
        next_wp, next_wn = X_candidates[best_candidate_idx]

        tr, tf, pwr, cost = run_ngspice_simulation(next_wp, next_wn)

        X_sample = np.vstack([X_sample, [next_wp, next_wn]])
        y_sample = np.append(y_sample, cost)
        history.append((trial_num, next_wp, next_wn, tr, tf, pwr, cost))

        print(f"Trial {trial_num:02d} (ML)   | Wp={next_wp:6.3f}u, Wn={next_wn:6.3f}u | "
              f"tr={tr:6.2f}ps, tf={tf:6.2f}ps | Mismatch={abs(tr-tf):6.2f}ps | "
              f"Pwr={pwr:6.3f}uW | Cost={cost:7.3f}")

    # --- Final Results Summary ---
    best_idx = int(np.argmin(y_sample))
    best_trial, opt_wp, opt_wn, opt_tr, opt_tf, opt_pwr, opt_cost = history[best_idx]

    print("\n" + "=" * 76)
    print("  OPTIMAL 180 nm CMOS NAND SIZING FOUND")
    print("=" * 76)
    print(f"  Best Evaluation   : Trial #{best_trial}")
    print(f"  Optimal Widths    : Wp = {opt_wp:.3f} um, Wn = {opt_wn:.3f} um (Wp/Wn = {opt_wp/opt_wn:.2f})")
    print(f"  Rise / Fall Delay : t_rise = {opt_tr:.2f} ps, t_fall = {opt_tf:.2f} ps")
    print(f"  Delay Mismatch    : {abs(opt_tr - opt_tf):.2f} ps")
    print(f"  Average Power     : {opt_pwr:.3f} uW")
    print(f"  Minimum Cost      : {opt_cost:.3f}")
    print("=" * 76)

    # ==========================================================================
    # 5. CONVERGENCE & DESIGN SPACE VISUALIZATION
    # ==========================================================================
    trials = [h[0] for h in history]
    costs = [h[6] for h in history]
    best_so_far = np.minimum.accumulate(costs)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Plot 1: Optimization Convergence Curve
    axes[0].plot(trials, costs, "o--", color="#64748b", alpha=0.7, label="Trial Cost")
    axes[0].plot(trials, best_so_far, "s-", color="#2563eb", linewidth=2.2, label="Best Cost So Far")
    axes[0].axvline(N_INIT + 0.5, color="#dc2626", linestyle=":", label="End of Random Cold-Start")
    axes[0].set_title("CMOS NAND Bayesian Optimization Convergence")
    axes[0].set_xlabel("Ngspice Evaluation Trial")
    axes[0].set_ylabel("Objective Cost Score")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Plot 2: Explored (Wp, Wn) Design Space
    sc = axes[1].scatter(X_sample[:, 0], X_sample[:, 1], c=y_sample, cmap="viridis_r", s=70, edgecolors="k")
    axes[1].scatter(opt_wp, opt_wn, color="red", marker="*", s=240, edgecolors="black",
                    label=f"Optimal ({opt_wp:.2f}u, {opt_wn:.2f}u)")
    axes[1].set_title("Explored Transistor Width Space (Wp vs Wn)")
    axes[1].set_xlabel("PMOS Width Wp (um)")
    axes[1].set_ylabel("NMOS Width Wn (um)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()
    plt.colorbar(sc, ax=axes[1], label="Objective Cost")

    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=300)
    print(f"\nSaved convergence plot to: {PLOT_FILE}")

if __name__ == "__main__":
    optimize_nand_sizing()