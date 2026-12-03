# My AI Engineering Path
<!-- Managed by the ai-engineering-from-scratch learning skills.
     Repo: https://github.com/rohitg00/ai-engineering-from-scratch -->

## Mission

I'm a first year undergrad with a Python background and calculus experience and basic linear algebra understanding. I'm learning this for research/understanding, not to ship a product. My goal: learn the math well enough to implement a neural network completely from scratch using only NumPy (no frameworks) so I truly understand what's happening under the hood, then follow Andrej Karpathy's "GPT from scratch" videos and build a GPT myself. Going as fast as possible.

## Placement

- Date: 2026-08-09
- Score: self-selected
- Entry point: Phase 1 — Math Foundations
- Pace: as fast as possible

## Path

| Phase | Name | Status | Est. hours |
| ------- | ------ | -------- | ------------ |
| 0 | Setup & Tooling | Skip | 14 |
| 1 | Math Foundations | Do | 23 |
| 2 | ML Fundamentals | Do | 21 |
| 3 | Deep Learning Core | Do | 15 |
| 4 | Computer Vision | Do | 27 |
| 5 | NLP — Foundations to Advanced | Do | 30 |
| 6 | Speech & Audio | Do | 18 |
| 7 | Transformers Deep Dive | Do | 14 |
| 8 | Generative AI | Do | 14 |
| 9 | Reinforcement Learning | Do | 13 |
| 10 | LLMs from Scratch | Do | 26 |
| 11 | LLM Engineering | Do | 17 |
| 12 | Multimodal AI | Do | 65 |
| 13 | Tools & Protocols | Do | 24.5 |
| 14 | Agent Engineering | Do | 42 |
| 15 | Autonomous Systems | Do | 20 |
| 16 | Multi-Agent & Swarms | Do | 28 |
| 17 | Infrastructure & Production | Do | 32 |
| 18 | Ethics, Safety & Alignment | Do | 31 |
| 19 | Capstone Projects | Do | 620 |

## Progress log

| Date | Lesson | Quiz | Note |
| ------ | -------- | ------ | ------ |
| 2026-08-09 | 1/01 Linear Algebra Intuition | 3/3 | Built Vector/Matrix/gram_schmidt from scratch, found and fixed own bugs (flipped assert, missing return, shape check, loop-var shadowing, int-only scalar mul); went beyond the lesson to derive and implement rank-revealing QR (Q, R) by hand, including a non-square transpose fix and correct handling of dependent vectors mid-sequence and non-unit magnitudes |
| 2026-08-09 | 1/02 Vectors, Matrices & Operations | 3/3 | Extended linalg.py with elementwise/scalar mul, determinant (recursive cofactor expansion, fixed a missing alternating-sign bug), minor_matrix, cofactor (fixed an operator-precedence sign bug), adjoint, and inverse — verified A @ A.inverse() == I for 2x2 and 3x3; built and ran a working dense NN layer (W @ x + b, ReLU) using Matrix column-vector convention; slightly fuzzy on stating the element-wise-vs-matmul distinction precisely (conflated it with the similarity-search interpretation of dot product) |
| 2026-08-10 | 1/03 Matrix Transformations & Eigenvalues | 3/3 | Implemented eigenvalue_2x2 (fixed a quadratic-formula sign bug: used -trace instead of +trace) and eigenvector_2x2 from scratch via (A-lambda*I)v=0; debugged through three real issues — a closure bug where handle_value() ignored its own argument and always solved for lambda1, a row-0-is-zero-row edge case needing fallback to row 1, and the row-1 fallback missing the same a==0-but-b!=0 branch row 0 had; verified against test_linalg.py with A@v == lambda*v checks (asymmetric, symmetric, and degenerate diagonal cases all pass) |
| 2026-08-10 | 1/04 Calculus for ML: Derivatives & Gradients | 3/3 | Built calculus.py from scratch: numerical_derivative (central difference), numerical_gradient (per-coordinate central difference off a fixed base point, generalized to accept tuples via list(point)), and gradient_descent — correctly reasoned through the simultaneous-update requirement unprompted (computing the full gradient from one fixed snapshot before updating any coordinate, rather than letting later coordinates see earlier ones' updates, which would degrade into coordinate descent); verified against test_calculus.py with known analytical answers (x^2, x^3, x^2*y+y^3, x^2+y^2+z^2) and gradient_descent converging to true minima from both near and far start points; also covered Hessian matrix (positive/negative definite -> min/max/saddle, ties back to eigenvalues) and Taylor series (linear approx justifies gradient descent, quadratic justifies Newton's method) conceptually, no code required |

## Review queue
