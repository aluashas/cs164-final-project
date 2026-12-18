# Builds RESULTS.md from results/results.json (run after run_experiments.py).
import json

d = json.load(open("results/results.json"))
L = []
w = L.append

w("# CS164 Final Project: Test Results\n")
w("All numbers below come from `run_experiments.py` (random seed 164). "
  "A **call** is one evaluation of f or ∇f. A run is a **success** if it ends within 10⁻³ of a known global minimum. "
  "Run times change slightly from run to run.\n")

w("## 1. Head-to-head on the three test functions\n")
w("Median calls (median run time in ms) over 20 random starts in [−3, 3]². Every method succeeded on every start.\n")
w("| Function | Nelder–Mead | BFGS | Adam |")
w("|---|---|---|---|")
t1 = {(r["function"], r["method"]): r for r in d["table1"]}
for f in ["Booth", "Himmelblau", "Rosenbrock"]:
    cells = [f"{t1[(f, m)]['median_evals']:,} ({t1[(f, m)]['median_ms']:.1f})" for m in ["Nelder-Mead", "BFGS", "Adam"]]
    w(f"| {f} | " + " | ".join(cells) + " |")
w("\n![Paths and convergence on Rosenbrock](results/fig1_paths.png)\n")
w("*Paths from (−1.2, 1) on Rosenbrock, and the best f found so far against the number of calls.*\n")

w("## 2. Changing Rosenbrock's valley steepness b (n = 2, 20 starts)\n")
w("| b | Nelder–Mead | BFGS | Adam |")
w("|---|---|---|---|")
A = d["studyA_b"]
for i in range(len(A["BFGS"])):
    row = []
    for m in ["Nelder-Mead", "BFGS", "Adam"]:
        r = A[m][i]
        row.append(f"{r['median_evals']:,}" + ("" if r["success"] == 100 else f" ({r['success']}% success)"))
    w(f"| {A['BFGS'][i]['b']} | " + " | ".join(row) + " |")
w("")

w("## 3. Changing the number of variables n (b = 100, 10 starts in [0, 2]ⁿ)\n")
w("| n | Nelder–Mead calls | Nelder–Mead success | BFGS calls | BFGS success |")
w("|---|---|---|---|---|")
Bn = d["studyB_n"]
for i in range(len(Bn["BFGS"])):
    nm, bf = Bn["Nelder-Mead"][i], Bn["BFGS"][i]
    w(f"| {bf['n']} | {nm['median_evals']:,} | {nm['success']}% | {bf['median_evals']:,} | {bf['success']}% |")
w("\n![Parameter studies](results/fig2_params.png)\n")
w("*Median calls as Rosenbrock gets steeper (left) and higher-dimensional (right).*\n")

w("## 4. Changing Adam's step size α (20 starts)\n")
w("| α | Rosenbrock success | Rosenbrock calls | Himmelblau success | Himmelblau calls |")
w("|---|---|---|---|---|")
for r in d["studyC_adam_alpha"]:
    w(f"| {r['alpha']} | {r['Rosenbrock_success']}% | {r['Rosenbrock_evals']:,} | {r['Himmelblau_success']}% | {r['Himmelblau_evals']:,} |")
w("")

w("## 5. Constrained problem: Rosenbrock inside a disk of radius r\n")
k = d["kkt_r1"]
w(f"For r = 1: x* = ({k['x'][0]:.5f}, {k['x'][1]:.5f}), f* = {k['f']:.6f}, μ* = {k['mu']:.5f}, "
  f"KKT residual ‖∇f(x*) + 2μ*x*‖ = {k['stationarity']:.1e}. SciPy SLSQP gives ({k['scipy'][0]:.5f}, {k['scipy'][1]:.5f}).\n")
w("All 37 radii from 0.20 to 2.00:\n")
w("| r | x* | f* | μ* | −2rμ* | df*/dr (finite difference) | outer rounds | calls | distance to SLSQP |")
w("|---|---|---|---|---|---|---|---|---|")
for r in d["studyD_disk"]:
    fd = f"{r['dfdr_numeric']:.4f}" if "dfdr_numeric" in r else "—"
    pm = f"{r['dfdr_from_mu']:.4f}" if "dfdr_from_mu" in r else f"{-2 * r['r'] * r['mu']:.4f}"
    w(f"| {r['r']:.2f} | ({r['x'][0]:.4f}, {r['x'][1]:.4f}) | {r['f']:.5f} | {r['mu']:.5f} | {pm} | {fd} | {r['outer']} | {r['evals']:,} | {r['err_vs_scipy']:.1e} |")
w("\n![Constrained optimum and multiplier](results/fig3_constrained.png)\n")
w("*Left: the constrained optimum as the disk grows. Right: μ* from the algorithm against −(1/2r) df*/dr.*\n")

w("## 6. Changing the starting penalty ρ₀ (r = 1)\n")
w("| ρ₀ | outer rounds | calls | μ* | distance to SLSQP |")
w("|---|---|---|---|---|")
for r in d["studyE_rho0"]:
    w(f"| {r['rho0']} | {r['outer']} | {r['evals']:,} | {r['mu']:.5f} | {r['err_vs_scipy']:.1e} |")
w("")
w("Raw numbers: [`results/results.json`](results/results.json).")

open("RESULTS.md", "w").write("\n".join(L) + "\n")
print("wrote RESULTS.md")
