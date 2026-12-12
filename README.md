# ML-Assisted Transistor Sizing & Power-Delay Optimization for CMOS NAND and NOR Gates

Automated, closed-loop Electronic Design Automation (EDA) workflow that couples **Ngspice** (180 nm Level-1 SPICE) with **Gaussian Process Bayesian Optimization** (`scikit-learn`) to discover symmetric, low-power transistor channel widths ($W_p, W_n$) for 2-input CMOS NAND and NOR gates in just **23 SPICE evaluations per gate**.

> **Department of Electronics and Communication Engineering (ECE)**  
> **R. V. College of Engineering (RVCE), Bengaluru** — Experiential Learning (Track 7: AI-Enabled VLSI & EDA)

---

## 📌 Overview

Selecting optimal PMOS ($W_p$) and NMOS ($W_n$) widths in static CMOS logic is critical for balancing rise/fall propagation delays ($t_{pLH} \approx t_{pHL}$), minimizing switching delay, and controlling dynamic power. Instead of relying on static textbook ratios ($W_p/W_n = 2:1$) or exhaustive grid sweeps (`3,600+` SPICE runs), this framework builds an active-learning surrogate loop:

1. **Cold-Start Sampling (8 Evaluations):** Samples initial $(W_p, W_n)$ candidates across the continuous design space and runs headless Ngspice transient simulations.
2. **Gaussian Process Surrogate (`Matern ν=2.5 + WhiteKernel`):** Models expected composite cost $\mu(W_p, W_n)$ and predictive uncertainty $\sigma(W_p, W_n)$ across a 3,600-point grid.
3. **Expected Improvement (EI) Acquisition (15 Iterations):** Balances exploitation of low-skew regions with exploration of uncertain regions to converge on the global optimum in **23 total trials**.

### Composite Cost Function
$$\text{Cost} = \vert{}t_{pHL} - t_{pLH}\vert{} + 0.15 \cdot \left(\frac{t_{pHL} + t_{pLH}}{2}\right) + 1.5 \cdot P_{\text{avg}}(\mu\text{W})$$

---

## 📊 Key Experimental Results (180 nm CMOS, $V_{DD} = 1.8\ \text{V}$)

Without hardcoded analytical equations, the Bayesian Optimizer autonomously discovered the physical topology asymmetry between **2-input NAND** (parallel PMOS, series NMOS) and **2-input NOR** (series PMOS, parallel NMOS):

| Metric | NAND Manual (`2:1`) | NAND ML Optimal ($C_L = 50\ \text{fF}$) | NAND ML Optimal ($C_L = 20\ \text{fF}$) | NOR Manual (`2:1`) | NOR ML Optimal ($C_L = 50\ \text{fF}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Optimal PMOS Width ($W_p$)** | $2.000\ \mu\text{m}$ | **$3.428\ \mu\text{m}$** | **$8.369\ \mu\text{m}$** | $2.000\ \mu\text{m}$ | **$7.746\ \mu\text{m}$** |
| **Optimal NMOS Width ($W_n$)** | $1.000\ \mu\text{m}$ | **$2.895\ \mu\text{m}$** | **$4.242\ \mu\text{m}$** | $1.000\ \mu\text{m}$ | **$2.127\ \mu\text{m}$** |
| **Optimal Ratio ($W_p / W_n$)** | $2.00\times$ | **$1.18\times$** | **$1.97\times$** | $2.00\times$ | **$3.64\times$** |
| **Fall Delay ($t_{pHL}$)** | $153.30\ \text{ps}$ | $61.37\ \text{ps}$ | **$25.21\ \text{ps}$** | $71.40\ \text{ps}$ | **$56.33\ \text{ps}$** |
| **Rise Delay ($t_{pLH}$)** | $106.25\ \text{ps}$ | $72.31\ \text{ps}$ | **$25.44\ \text{ps}$** | $198.60\ \text{ps}$ | **$57.11\ \text{ps}$** |
| **Delay Skew ($\vert{}t_{pHL} - t_{pLH}\vert{}$)** | $47.05\ \text{ps}$ | **$10.94\ \text{ps}$ (-76.7%)** | **$0.23\ \text{ps}$ (-99.5%)** | $127.20\ \text{ps}$ | **$0.78\ \text{ps}$ (-99.4%)** |
| **Avg Propagation Delay ($t_{pd}$)** | $129.78\ \text{ps}$ | **$66.84\ \text{ps}$ (-48.5%)** | **$25.33\ \text{ps}$** | $135.00\ \text{ps}$ | **$56.72\ \text{ps}$ (-58.0%)** |
| **Avg Power ($P_{\text{avg}}$)** | $7.240\ \mu\text{W}$ | $7.342\ \mu\text{W}$ | $7.543\ \mu\text{W}$ | $4.120\ \mu\text{W}$ | **$3.759\ \mu\text{W}$ (-8.8%)** |

---

## 📁 Repository Structure

```text
ml-cmos-transistor-sizing/
├── README.md                        # Project overview, setup guide, and benchmark results
├── requirements.txt                 # Python dependencies
├── src/
│   ├── ml_nand_sizer.py             # Bayesian Optimization script for 2-input CMOS NAND
│   └── ml_nor_sizer.py              # Bayesian Optimization script for 2-input CMOS NOR
├── netlists/
│   ├── cmos_nand.sp                 # Baseline 180 nm Level-1 CMOS NAND SPICE netlist
│   └── cmos_nor.sp                  # Baseline 180 nm Level-1 CMOS NOR SPICE netlist
├── results/
│   ├── ml_optimization_results.png  # CMOS NAND convergence & delay-mismatch plot
│   └── ml_nor_optimization_results.png # CMOS NOR convergence & delay-mismatch plot
└── docs/
    └── Team_PhaseI_CMOS_Sizing_Report.pdf
### Optimization Convergence Plots
![CMOS NAND Optimization](results/ml_optimization_results.png)
![CMOS NOR Optimization](results/ml_nor_optimization_results.png)
