# Numerical Optimization for Large Scale Problems

**Assignment 1.1 — Derivative-Based Methods**  
Politecnico di Torino | MSc in Data Science and Engineering  
Academic Year 2026–2027

## Overview

This repository contains the MATLAB implementation and numerical analysis developed for Assignment 1.1 of the *Numerical Optimization for Large Scale Problems* course at Politecnico di Torino.

The project focuses on derivative-based methods for large-scale unconstrained optimization, comparing their convergence behavior, computational efficiency, and numerical accuracy across problems with different Hessian structures.

## Team Members

| Student | Student ID |
|---|---|
| Matteo Ientile | To be added |
| Sofia Mirra | S378841 |

## Assignment Description

The assignment considers two test functions defined in the official coursework:

- **Non-diagonal Hessian:** a function with a sparse, non-diagonal Hessian matrix (Appendix A.1)
- **Diagonal Hessian:** a parametric function with a diagonal Hessian matrix (Appendix A.2)

The following numerical methods have been selected for implementation:

| Method | Non-diagonal Hessian | Diagonal Hessian |
|---|---|---|
| Nonlinear Conjugate Gradient | Polak-Ribière | Fletcher-Reeves |
| Modified Newton | Backtracking | Backtracking |

The numerical experiments consider problem dimensions \(n=2,\ 10^3,\ 10^5\), with exact and finite-difference derivatives.

The analysis includes convergence performance, parameter configurations, sensitivity to initial points, and visualization of optimization trajectories.

## Repository Structure

| Path | Description |
|---|---|
| `src/` | MATLAB implementations of the optimization methods, objective functions, gradients, and Hessians |
| `main.m` | Main MATLAB script for the assignment |
| `report/` | LaTeX report and numerical analysis |
| `figures/` | Plots and visualizations of the experimental results |

Additional scripts and numerical experiments are developed as the assignment progresses.

## Tools and Technologies

**MATLAB** is used for numerical implementations and experiments, while **LaTeX** is used to prepare the final report.

Python and SymPy are also used as supporting tools for symbolic derivative calculations and verification.

## Course Information

**Course:** Numerical Optimization for Large Scale Problems  
**Instructor:** Prof. Sandra Pieraccini, Dott. Francesco Della Santa  
**Institution:** Politecnico di Torino  
**Academic Year:** 2026–2027

The project follows the requirements and reporting guidelines of the official Assignment 1.1.
