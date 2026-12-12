import subprocess
import re
import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from scipy.stats import norm

NGSPICE_EXE = r"C:\Users\arhan\Downloads\ngspice-47_64\Spice64\bin\ngspice_con.exe"

# Parameterized Ngspice Netlist (2-Input CMOS NOR)
NETLIST_TEMPLATE = """* ML-Driven CMOS NOR Transistor Sizing
.option temp=27
Vdd vdd 0 DC 1.8
Va  in_a 0 PULSE(0 1.8 2n 0.1n 0.1n 10n 20n)
Vb  in_b 0 PULSE(0 1.8 4n 0.1n 0.1n 20n 40n)

* Pull-Up PMOS in Series (Width Wp)
Mp1 mid  in_a vdd vdd PMOS_MOD W={wp:.4f}u L=0.18u
Mp2 out  in_b mid vdd PMOS_MOD W={wp:.4f}u L=0.18u

* Pull-Down NMOS in Parallel (Width Wn)
Mn1 out in_a 0 0 NMOS_MOD W={wn:.4f}u L=0.18u
Mn2 out in_b 0 0 NMOS_MOD W={wn:.4f}u L=0.18u

Cload out 0 50fF

.model NMOS_MOD NMOS (LEVEL=1 VTO=0.4 KP=120u LAMBDA=0.02)
.model PMOS_MOD PMOS (LEVEL=1 VTO=-0.4 KP=50u LAMBDA=0.02)

.tran 0.05n 45n

* At t=2n: in_a rises while in_b=0 -> out falls (t_phl)
* At t=22n: in_a falls (FALL=2) while in_b=0 -> out rises (t_plh)
.meas tran t_phl TRIG v(in_a) VAL=0.9 RISE=1 TARG v(out) VAL=0.9 FALL=1
.meas tran t_plh TRIG v(in_a) VAL=0.9 FALL=2 TARG v(out) VAL=0.9 RISE=1
.meas tran i_avg AVG i(Vdd) FROM=0n TO=45n
.meas tran p_avg PARAM='-1.8 * i_avg'
.end
"""

def simulate_circuit(wp, wn):
    with open("ml_nor_temp.sp", "w") as f:
        f.write(NETLIST_TEMPLATE.format(wp=wp, wn=wn))
    
    proc = subprocess.run([NGSPICE_EXE, "-b", "ml_nor_temp.sp"], capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    
    def extract(metric):
        m = re.search(rf"{metric}\s*=\s*([0-9.eE+-]+)", out, re.IGNORECASE)
        return float(m.group(1)) if m else None

    t_phl = extract("t_phl")
    t_plh = extract("t_plh")
    p_avg = extract("p_avg")
    
    if t_phl is None or t_plh is None or p_avg is None:
        return 999.0, 999.0, 999.0, 999.0
    
    t_phl_ps = t_phl * 1e12
    t_plh_ps = t_plh * 1e12
    p_uw = p_avg * 1e6
    
    mismatch_ps = abs(t_phl_ps - t_plh_ps)
    avg_delay_ps = 0.5 * (t_phl_ps + t_plh_ps)
    cost = mismatch_ps + 0.15 * avg_delay_ps + 1.5 * p_uw
    return cost, t_phl_ps, t_plh_ps, p_uw

def expected_improvement(X_candidates, gp, best_y, xi=0.001):
    mu, sigma = gp.predict(X_candidates, return_std=True)
    sigma = np.maximum(sigma, 1e-9)
    imp = best_y - mu - xi
    Z = imp / sigma
    return imp * norm.cdf(Z) + sigma * norm.pdf(Z)

bounds = np.array([[0.5, 8.0], [0.5, 4.5]])
np.random.seed(42)

n_init = 8
X_train = np.random.uniform(bounds[:, 0], bounds[:, 1], size=(n_init, 2))
y_train = []
history = []

print("--- PHASE 1: CMOS NOR COLD-START SAMPLING (8 NGSPICE RUNS) ---")
for i, (wp, wn) in enumerate(X_train):
    cost, phl, plh, pwr = simulate_circuit(wp, wn)
    y_train.append(cost)
    history.append((i + 1, wp, wn, phl, plh, abs(phl - plh), pwr, cost))
    print(f"Init {i+1:02d} | Wp={wp:.2f}u, Wn={wn:.2f}u -> t_phl={phl:.1f}ps, t_plh={plh:.1f}ps, Pwr={pwr:.2f}uW | Cost={cost:.2f}")

y_train = np.array(y_train)

kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-3)
gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=42)

print("\n--- PHASE 2: ACTIVE ML SURROGATE OPTIMIZATION FOR NOR (15 ITERATIONS) ---")
n_iter = 15
grid_wp = np.linspace(bounds[0, 0], bounds[0, 1], 60)
grid_wn = np.linspace(bounds[1, 0], bounds[1, 1], 60)
W1, W2 = np.meshgrid(grid_wp, grid_wn)
X_candidates = np.column_stack([W1.ravel(), W2.ravel()])

for step in range(n_iter):
    gp.fit(X_train, y_train)
    best_y = np.min(y_train)
    next_x = X_candidates[np.argmax(expected_improvement(X_candidates, gp, best_y))]
    
    cost, phl, plh, pwr = simulate_circuit(next_x[0], next_x[1])
    X_train = np.vstack([X_train, next_x])
    y_train = np.append(y_train, cost)
    
    iter_num = n_init + step + 1
    history.append((iter_num, next_x[0], next_x[1], phl, plh, abs(phl - plh), pwr, cost))
    print(f"ML Iter {step+1:02d} | Wp={next_x[0]:.2f}u, Wn={next_x[1]:.2f}u -> t_phl={phl:.1f}ps, t_plh={plh:.1f}ps, Mismatch={abs(phl-plh):.2f}ps, Pwr={pwr:.2f}uW")

best_idx = np.argmin(y_train)
best_record = history[best_idx]
print("\n" + "=" * 75)
print(f"ML OPTIMAL NOR TRANSISTOR SIZING FOUND AT EVALUATION #{best_record[0]}:")
print(f" -> Optimal Widths : Wp = {best_record[1]:.3f} um | Wn = {best_record[2]:.3f} um")
print(f" -> Matched Delays : t_phl = {best_record[3]:.2f} ps | t_plh = {best_record[4]:.2f} ps (Mismatch = {best_record[5]:.2f} ps)")
print(f" -> Power Rating   : {best_record[6]:.3f} uW | Composite Cost = {best_record[7]:.2f}")
print("=" * 75)

iters = [h[0] for h in history]
best_so_far = np.minimum.accumulate([h[7] for h in history])
mismatches = [h[5] for h in history]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.plot(iters, best_so_far, marker='o', color='#1B365D', linewidth=2)
ax1.axvline(x=n_init + 0.5, color='red', linestyle='--', label='ML Optimization Starts')
ax1.set_title("CMOS NOR Bayesian Optimization Convergence")
ax1.set_xlabel("Ngspice Simulation Call #")
ax1.set_ylabel("Best Composite Cost Found")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.scatter(iters, mismatches, c=iters, cmap='viridis', s=60)
ax2.axvline(x=n_init + 0.5, color='red', linestyle='--', label='ML Optimization Starts')
ax2.set_title("CMOS NOR Rise/Fall Delay Mismatch")
ax2.set_xlabel("Ngspice Simulation Call #")
ax2.set_ylabel("Delay Mismatch (ps)")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig("ml_nor_optimization_results.png", dpi=200)
print("Saved convergence graph to: ml_nor_optimization_results.png")