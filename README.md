# CS164 Final Project: A Small Suite of Optimization Algorithms

Final project for CS164 Optimization Methods (Minerva University, Prof. J. Levitt, Fall 2026), Option 3.

Four optimization algorithms that were not covered in class, written from scratch with NumPy:

| Algorithm | Needs | What it is for |
|---|---|---|
| Nelder–Mead simplex | f only | Problems with no gradient |
| BFGS (quasi-Newton) | f and ∇f | Newton-like speed without the Hessian |
| Adam | ∇f only | Momentum plus a separate step size per coordinate |
| Augmented Lagrangian | f, ∇f and a constraint g(x) ≤ 0 | Constrained problems, from an infeasible start |

They are tested on the Booth, Himmelblau and Rosenbrock functions, and the augmented Lagrangian on Rosenbrock constrained to a disk of radius r. SciPy is only used to double-check the constrained answers.

**Test results:** [RESULTS.md](RESULTS.md)

## Files

- `suite.py`: the four algorithms, the test functions and a call counter
- `run_experiments.py`: runs every test and saves `results/results.json` and the figures
- `make_results_page.py`: builds `RESULTS.md` from `results/results.json`
- `results/`: saved numbers and figures

## How to run

```bash
pip install -r requirements.txt
python run_experiments.py      # about 45 seconds
python make_results_page.py
```

The random starts are fixed (seed 164), so the call counts come out the same every time. Run times change slightly from run to run.

## References

- Kochenderfer, M. J., & Wheeler, T. A. (2019). *Algorithms for optimization*. MIT Press.
- Nocedal, J., & Wright, S. J. (2006). *Numerical optimization* (2nd ed.). Springer.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. ICLR.
- Nelder, J. A., & Mead, R. (1965). A simplex method for function minimization. *The Computer Journal, 7*(4), 308–313.
