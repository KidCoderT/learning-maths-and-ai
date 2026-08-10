# My AI Engineering Path
<!-- Managed by the ai-engineering-from-scratch learning skills.
     Repo: https://github.com/rohitg00/ai-engineering-from-scratch -->

## Mission
I'm a 12th grader with a Python background and calculus experience, but not much linear algebra yet. I'm learning this for research/understanding, not to ship a product. My goal: learn the math well enough to implement a neural network completely from scratch using only NumPy (no frameworks) so I truly understand what's happening under the hood, then follow Andrej Karpathy's "GPT from scratch" videos and build a GPT myself. Going as fast as possible.

## Placement
- Date: 2026-08-09
- Score: self-selected
- Entry point: Phase 1 — Math Foundations
- Pace: as fast as possible

## Path
| Phase | Name | Status | Est. hours |
|-------|------|--------|------------|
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
|------|--------|------|------|
| 2026-08-09 | 1/01 Linear Algebra Intuition | 3/3 | Built Vector/Matrix/gram_schmidt from scratch, found and fixed own bugs (flipped assert, missing return, shape check, loop-var shadowing, int-only scalar mul); went beyond the lesson to derive and implement rank-revealing QR (Q, R) by hand, including a non-square transpose fix and correct handling of dependent vectors mid-sequence and non-unit magnitudes |
| 2026-08-09 | 1/02 Vectors, Matrices & Operations | 3/3 | Extended linalg.py with elementwise/scalar mul, determinant (recursive cofactor expansion, fixed a missing alternating-sign bug), minor_matrix, cofactor (fixed an operator-precedence sign bug), adjoint, and inverse — verified A @ A.inverse() == I for 2x2 and 3x3; built and ran a working dense NN layer (W @ x + b, ReLU) using Matrix column-vector convention; slightly fuzzy on stating the element-wise-vs-matmul distinction precisely (conflated it with the similarity-search interpretation of dot product) |

## Review queue
