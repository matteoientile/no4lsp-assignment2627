# Numerical Optimization for Large Scale Problems

## Assignment 1.1 – Derivative-Based Methods for Unconstrained Optimization

**Politecnico di Torino**  
MSc in Data Science and Engineering  
Academic Year 2026–2027

**Authors**
- Matteo Ientile
- Sofia Mirra

[Final project report](NumOptReport2627_Ientile_Mirra.pdf)

## Project Overview

This project investigates the performance of derivative-based
optimization methods for large-scale unconstrained problems.

Two objective functions with different Hessian structures are
considered across three problem dimensions, n = 2, 10³ and 10⁵.

The numerical experiments assess convergence, computational cost,
derivative approximation accuracy and sensitivity to the starting
point.

## Assignment Functions

| Function | Hessian structure | NCG variant |
|---|---|---|
| Problem 79 (q = 8) | Sparse pentadiagonal | Polak–Ribière |
| Problem 16 (p = 4) | Diagonal | Fletcher–Reeves |

Modified Newton is implemented for both functions, exploiting
their respective Hessian structures.

## Implemented Methods

- Nonlinear Conjugate Gradient (NCG)
  - Fletcher–Reeves
  - Polak–Ribière
  - Descent direction restart

- Modified Newton
  - Hessian correction
  - Sparse Cholesky factorization
  - Componentwise solution for diagonal Hessians

Both methods use an Armijo backtracking line search.

The implementation also includes analytical derivatives,
structure-aware finite differences and experimental convergence
order estimation.

## Repository Structure

| Directory | Description |
|---|---|
| `src/` | Objective functions, derivatives, optimization algorithms and auxiliary functions |
| `test/` | Numerical experiments and validation scripts |
| `test_results/` | Numerical results stored in tab-delimited text files |
| `figures/` | Optimization paths exported as vector PDF files |

Additional validation scripts and the Jupyter notebook are retained
as supplementary material and are not required to reproduce the
reported experiments.

## Requirements

A recent MATLAB installation is required to run the numerical
experiments.

The optimization algorithms are implemented directly in MATLAB.
No external optimization solver is required.

## Running the Experiments

Open MATLAB and set the repository root as the current folder.

Run the following commands in order:

```matlab
addpath('src')
addpath('test')

test_ncg_modnewton;
test_fd;
test_random;
test_plot;
```

| Script | Description | Assignment |
|---|---|---|
| `test_ncg_modnewton.m` | Exact derivatives and suggested starting points | Point 3 |
| `test_fd.m` | Finite-difference approximations and step selection | Point 4 |
| `test_random.m` | Experiments from perturbed starting points | Point 5 |
| `test_plot.m` | Two-dimensional optimization paths | Point 6 |

The execution order is important because the random experiments
reuse the reference solutions and finite-difference configurations
from the preceding tests.

The plotting script uses the starting points and configurations
recorded by the random experiments.

Running the scripts overwrites the corresponding numerical results
and figures.

## Numerical Results

| File | Content |
|---|---|
| `ncg_modnewton_results.txt` | 12 exact-derivative experiments |
| `fd_results.txt` | 54 finite-difference trials, including 18 selected configurations |
| `random_results.txt` | 30 experiments from perturbed starting points |

Finite-difference steps are selected among 10⁻⁴, 10⁻⁸ and 10⁻¹².

The random experiments use seed `357948` and retain the solver
parameters and finite-difference steps selected in the previous
experiments.

The reported stopping criteria distinguish between convergence
according to the gradient supplied to the solver and an independent
verification using the exact gradient.

Execution times may vary depending on hardware, MATLAB version
and system load.

## Optimization Paths

The two-dimensional experiments are available as vector figures.

- [Non-diagonal function – Problem 79](figures/paths_problem79_n2.pdf)
- [Diagonal function – Problem 16](figures/paths_problem16_n2.pdf)

## References

- Numerical Optimization for Large Scale Problems, course slides,
  laboratory notes and Assignment 1.1, Professors Pieraccini and
  Della Santa, Politecnico di Torino, 2026–2027.
- J. Nocedal and S. J. Wright, *Numerical Optimization*,
  2nd edition, Springer, 2006.

## Academic Context

This repository contains the implementation and numerical
experiments developed for Assignment 1.1 of the Numerical
Optimization for Large Scale Problems course.
