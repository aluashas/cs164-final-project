# Runs every experiment in the report and saves tables (json/csv) and figures (png).
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from suite import *

rng = np.random.default_rng(164)
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
OUT = {}
COL = {"Nelder-Mead": "#257de0", "BFGS": "#f47230", "Adam": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2})

FUNCS = {
    "Booth": (booth, booth_grad, np.array([[1.0, 3.0]])),
    "Himmelblau": (himmelblau, himmelblau_grad, HIMMELBLAU_MINS),
    "Rosenbrock": (rosenbrock, rosenbrock_grad, np.array([[1.0, 1.0]])),
}


def run(method, f, gr, x0, alpha=0.01):
    c = Counted(f, gr)
    t = time.perf_counter()
    if method == "Nelder-Mead":
        x, _ = nelder_mead(c.f, x0, counter=c)
    elif method == "BFGS":
        x, _ = bfgs(c.f, c.grad, x0)
    else:
        x, _ = adam(c.grad, x0, alpha=alpha)
    return x, c.evals, 1000 * (time.perf_counter() - t)


def success(x, mins):
    return np.min(np.linalg.norm(mins - x, axis=1)) < 1e-3


METHODS = ["Nelder-Mead", "BFGS", "Adam"]
STARTS = rng.uniform(-3, 3, size=(20, 2))

# ---------------------------------------------------------------- Table 1: 3 methods x 3 functions
table1 = []
for fname, (f, gr, mins) in FUNCS.items():
    for m in METHODS:
        res = [run(m, f, gr, x0) for x0 in STARTS]
        ok = [success(x, mins) for x, _, _ in res]
        table1.append(dict(function=fname, method=m, success=int(100 * np.mean(ok)),
                           median_evals=int(np.median([e for _, e, _ in res])),
                           median_ms=round(float(np.median([t for _, _, t in res])), 2)))
        if fname == "Himmelblau":
            which = [int(np.argmin(np.linalg.norm(mins - x, axis=1))) for x, _, _ in res]
            table1[-1]["minima_found"] = len(set(which))
OUT["table1"] = table1

# ---------------------------------------------------------------- Study A: Rosenbrock valley steepness b
bs = [1, 3, 10, 30, 100, 300, 1000]
studyA = {m: [] for m in METHODS}
for b in bs:
    f = lambda x, b=b: rosenbrock(x, b=b)
    gr = lambda x, b=b: rosenbrock_grad(x, b=b)
    for m in METHODS:
        res = [run(m, f, gr, x0) for x0 in STARTS]
        studyA[m].append(dict(b=b, success=int(100 * np.mean([success(x, np.array([[1, 1.]])) for x, _, _ in res])),
                              median_evals=int(np.median([e for _, e, _ in res]))))
OUT["studyA_b"] = studyA

# ---------------------------------------------------------------- Study B: dimension n
ns = [2, 4, 6, 8, 10]
studyB = {m: [] for m in ["Nelder-Mead", "BFGS"]}
for n in ns:
    starts = rng.uniform(0, 2, size=(10, n))      # box around the global min, away from the n>=4 local min
    for m in studyB:
        res = [run(m, rosenbrock, rosenbrock_grad, x0) for x0 in starts]
        studyB[m].append(dict(n=n, success=int(100 * np.mean([np.linalg.norm(x - 1) < 1e-3 for x, _, _ in res])),
                              median_evals=int(np.median([e for _, e, _ in res]))))
OUT["studyB_n"] = studyB

# ---------------------------------------------------------------- Study C: Adam learning rate
alphas = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
studyC = []
for a in alphas:
    row = dict(alpha=a)
    for fname in ["Rosenbrock", "Himmelblau"]:
        f, gr, mins = FUNCS[fname]
        res = [run("Adam", f, gr, x0, alpha=a) for x0 in STARTS]
        row[fname + "_success"] = int(100 * np.mean([success(x, mins) for x, _, _ in res]))
        row[fname + "_evals"] = int(np.median([e for _, e, _ in res]))
    studyC.append(row)
OUT["studyC_adam_alpha"] = studyC

# ---------------------------------------------------------------- Study D: constrained Rosenbrock on a disk of radius r
def solve_disk(r, rho=10.0, growth=2.0):
    c = Counted(rosenbrock, rosenbrock_grad)
    g = lambda x: x @ x - r ** 2
    gg = lambda x: 2 * x
    x, mu, hist = augmented_lagrangian(c.f, c.grad, g, gg, np.zeros(2), rho=rho, growth=growth)
    return x, mu, hist, c.evals


def slsqp_disk(r):
    s = minimize(rosenbrock, np.zeros(2), jac=rosenbrock_grad, method="SLSQP", tol=1e-14,
                 constraints=[{"type": "ineq", "fun": lambda x: r ** 2 - x @ x,
                               "jac": lambda x: -2 * x}])
    return s.x


rs = np.round(np.arange(0.20, 2.001, 0.05), 3)
studyD = []
for r in rs:
    x, mu, hist, ev = solve_disk(r)
    xs = slsqp_disk(r)
    studyD.append(dict(r=float(r), x=x.tolist(), f=float(rosenbrock(x)), mu=float(mu), outer=len(hist),
                       evals=ev, err_vs_scipy=float(np.linalg.norm(x - xs))))
# sensitivity check: df*/dr (central difference) should equal -2 r mu
for i in range(1, len(studyD) - 1):
    d = (studyD[i + 1]["f"] - studyD[i - 1]["f"]) / (rs[i + 1] - rs[i - 1])
    studyD[i]["dfdr_numeric"] = float(d)
    studyD[i]["dfdr_from_mu"] = float(-2 * rs[i] * studyD[i]["mu"])
OUT["studyD_disk"] = studyD

# KKT check at r = 1 : grad f + mu * grad g = 0
x1, mu1, hist1, ev1 = solve_disk(1.0)
OUT["kkt_r1"] = dict(x=x1.tolist(), mu=mu1, f=float(rosenbrock(x1)),
                     stationarity=float(np.linalg.norm(rosenbrock_grad(x1) + mu1 * 2 * x1)),
                     g=float(x1 @ x1 - 1), outer_history=[(k, xx.tolist(), m, rh, v) for k, xx, m, rh, v in hist1],
                     scipy=slsqp_disk(1.0).tolist())

# ---------------------------------------------------------------- Study E: starting penalty rho0
studyE = []
for rho0 in [0.01, 0.1, 1, 10, 100, 1000]:
    x, mu, hist, ev = solve_disk(1.0, rho=rho0)
    studyE.append(dict(rho0=rho0, outer=len(hist), evals=ev, mu=mu,
                       err_vs_scipy=float(np.linalg.norm(x - slsqp_disk(1.0)))))
OUT["studyE_rho0"] = studyE

with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
    json.dump(OUT, fh, indent=1)

# ================================================================= FIGURES
X, Y = np.meshgrid(np.linspace(-2, 2, 400), np.linspace(-1, 3, 400))
Z = 100 * (Y - X ** 2) ** 2 + (1 - X) ** 2
levels = np.logspace(-1, 3.3, 18)

# Figure 1: paths + convergence from the classic start (-1.2, 1)
x0 = np.array([-1.2, 1.0])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax1.contour(X, Y, Z, levels=levels, colors="#bdbdbd", linewidths=0.6)
paths, curves = {}, {}
for m in METHODS:
    log = []
    def f_log(x): log.append(rosenbrock(x)); return rosenbrock(x)
    def g_log(x): log.append(rosenbrock(x)); return rosenbrock_grad(x)
    c = Counted(f_log, g_log)
    if m == "Nelder-Mead":
        _, p = nelder_mead(c.f, x0, counter=c)
    elif m == "BFGS":
        _, p = bfgs(c.f, c.grad, x0)
    else:
        _, p = adam(c.grad, x0, alpha=0.01)
    paths[m] = p
    curves[m] = np.minimum.accumulate(np.array(log))
for m in METHODS:
    p = paths[m]
    ax1.plot(p[:, 0], p[:, 1], "-", color=COL[m], lw=1.6, label=f"{m} ({len(p)-1} iterations)")
ax1.plot(*x0, "o", color=INK, ms=6); ax1.annotate("start (-1.2, 1)", x0, xytext=(-1.95, 0.55), color=INK2)
ax1.plot(1, 1, "*", color=INK, ms=10); ax1.annotate("min (1, 1)", (1, 1), xytext=(1.05, 0.55), color=INK2)
ax1.set_xlabel("$x_1$"); ax1.set_ylabel("$x_2$"); ax1.set_xlim(-2, 2); ax1.set_ylim(-1, 3)
ax1.set_title("(a) Paths on Rosenbrock", loc="left", fontsize=9)
ax1.legend(fontsize=7, loc="lower left")
for m in METHODS:
    ax2.loglog(np.arange(1, len(curves[m]) + 1), np.maximum(curves[m], 1e-16), color=COL[m], label=m)
    ax2.annotate(m, (len(curves[m]), max(curves[m][-1], 1e-16)), xytext=(3, 0),
                 textcoords="offset points", color=INK, fontsize=7, va="center")
ax2.set_xlabel("function + gradient calls"); ax2.set_ylabel("best $f$ so far  ($f^*=0$)")
ax2.set_title("(b) Error vs. cost", loc="left", fontsize=9)
ax2.grid(True, color=GRID, lw=0.6); ax2.set_xlim(1, 2e4)
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig1_paths.png"), dpi=200); plt.close(fig)

# Figure 2: parameter studies b and n
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
for m in METHODS:
    ev = [d["median_evals"] for d in studyA[m]]
    ax1.loglog(bs, ev, "o-", color=COL[m], ms=4, label=m)
    for b, d in zip(bs, studyA[m]):
        if d["success"] < 100:
            ax1.annotate(f'{d["success"]}%', (b, d["median_evals"]), xytext=(0, 6),
                         textcoords="offset points", fontsize=6.5, color=INK2, ha="center")
ax1.set_xlabel("valley steepness $b$"); ax1.set_ylabel("median calls (20 starts)")
ax1.set_title("(a) Rosenbrock, changing $b$", loc="left", fontsize=9)
ax1.grid(True, color=GRID, lw=0.6); ax1.legend(fontsize=7)
for m in studyB:
    ax2.semilogy(ns, [d["median_evals"] for d in studyB[m]], "o-", color=COL[m], ms=4, label=m)
    for n, d in zip(ns, studyB[m]):
        if d["success"] < 100:
            ax2.annotate(f'{d["success"]}%', (n, d["median_evals"]), xytext=(0, 6),
                         textcoords="offset points", fontsize=6.5, color=INK2, ha="center")
ax2.set_xlabel("number of variables $n$"); ax2.set_ylabel("median calls (10 starts)")
ax2.set_title("(b) Rosenbrock, changing $n$", loc="left", fontsize=9)
ax2.grid(True, color=GRID, lw=0.6); ax2.legend(fontsize=7); ax2.set_xticks(ns)
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig2_params.png"), dpi=200); plt.close(fig)

# Figure 3: constrained problem
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax1.contour(X, Y, Z, levels=levels, colors="#bdbdbd", linewidths=0.6)
xs = np.array([d["x"] for d in studyD])
th = np.linspace(0, 2 * np.pi, 200)
for r in [0.5, 1.0, 1.5]:
    ax1.plot(r * np.cos(th), r * np.sin(th), color=INK2, lw=0.8, ls="--")
    ax1.text(-0.35, r, f"r = {r}", fontsize=7, color=INK2, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
ax1.plot(xs[:, 0], xs[:, 1], "o-", color="#257de0", ms=3, lw=1.2, label="$x^*(r)$, r = 0.2 ... 2.0")
ax1.plot(1, 1, "*", color=INK, ms=10)
ax1.set_xlim(-1.6, 1.8); ax1.set_ylim(-1.0, 1.9); ax1.set_aspect("equal")
ax1.set_xlabel("$x_1$"); ax1.set_ylabel("$x_2$"); ax1.legend(fontsize=7, loc="lower right")
ax1.set_title("(a) Optimum as the disk grows", loc="left", fontsize=9)
ax2.plot(rs, [d["mu"] for d in studyD], color="#257de0", label=r"$\mu^*$ from augmented Lagrangian")
mid = [d for d in studyD if "dfdr_numeric" in d]
ax2.plot([d["r"] for d in mid], [-d["dfdr_numeric"] / (2 * d["r"]) for d in mid], "o", ms=3.5,
         color="#f47230", label=r"$-\frac{1}{2r}\,\frac{df^*}{dr}$ (finite difference)")
ax2.axvline(np.sqrt(2), color=INK2, lw=0.8, ls=":")
ax2.text(np.sqrt(2) + 0.03, 0.3, "$r=\\sqrt{2}$:\nconstraint\nstops binding,\n$\\mu^*=0$", fontsize=7, color=INK2, va="top")
ax2.set_yscale("log"); ax2.set_ylim(1e-3, 30)
ax2.set_xlabel("disk radius $r$"); ax2.set_ylabel("multiplier $\\mu^*$ (log)")
ax2.set_title("(b) Multiplier = sensitivity", loc="left", fontsize=9)
ax2.grid(True, color=GRID, lw=0.6); ax2.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 1.02))
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig3_constrained.png"), dpi=200); plt.close(fig)
print("done")
