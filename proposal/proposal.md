---
geometry: "margin=0.55in"
fontsize: 9pt
colorlinks: true
linkcolor: NavyBlue
header-includes: |
  \usepackage{booktabs}
  \usepackage{enumitem}
  \setlist[itemize]{noitemsep, topsep=2pt, leftmargin=14pt}
  \pagenumbering{gobble}
  \setlength{\parskip}{3pt}
  \setlength{\parindent}{0pt}
  \usepackage{titlesec}
  \titlespacing*{\section}{0pt}{6pt}{2pt}
  \titleformat{\section}{\normalfont\normalsize\bfseries}{}{0pt}{}
---

\begin{center}
{\Large\bfseries PDC Project Proposal: Parallel Dense Matrix Multiplication}\\[2pt]
{\normalsize Performance Analysis of Sequential C++, OpenMP (CPU), and CUDA (GPU)}\\[4pt]
{\small\textbf{Course:} Parallel and Distributed Computing (PDC) \quad|\quad \textbf{Target Platform:} Intel Core i5-10400 (6C/12T) + NVIDIA RTX 3060 (12 GB)}
\end{center}
\vspace{-4pt}
\hrule
\vspace{4pt}

| Role | Group Member | Primary Ownership |
| :--- | :--- | :--- |
| **Member A** | Ali Sharjeel (23K-0904) | Sequential C++ baseline, OpenMP CPU strategies (`rows`, `collapsed`, `tiled`), CPU unit tests |
| **Member B** | Muhammad Saim | CUDA GPU kernels (naive & shared-memory tiled), block sweeps, transfer & kernel event timing |
| **Member C** | Mishaal Fahim | Shared seeded inputs, element-wise verifier, unified benchmark runner, plots, final report |

## 1. Project Overview & Objectives
Dense matrix multiplication ($C = A \times B$, requiring $2N^3$ FLOPs) is a foundational kernel in scientific computing, graphics, and machine learning. Its $O(N^3)$ computational intensity and memory-hierarchy sensitivity make it an ideal benchmark for comparing sequential execution against shared-memory CPU parallelism and massively parallel GPU execution.

**Research Questions:** (1) How much faster is OpenMP than sequential C++? (2) Which CPU thread count, scheduling policy, and tile size perform best? (3) Does CUDA still win when host--device copy times are included? (4) At what matrix size $N$ does the GPU overtake the CPU? (5) How effectively does cache/shared-memory tiling improve performance as $N$ grows?

## 2. Parallel Computing Model (Hybrid: OpenMP + CUDA)
We implement a **hybrid multi-paradigm parallel model** comparing a sequential C++ (`ijk`) baseline against two parallel models via one shared C++ contract (`include/matmul.hpp`):

- **OpenMP (CPU Shared-Memory):** Parallelizes across $1, 2, 4, 8, 12$ threads with three strategies---`rows` (cache-friendly `i-k-j`), `collapsed` (`collapse(2)`), and cache-blocked `tiled` (tiles $16, 32, 64$)---and three schedules (`static`, `dynamic`, `guided`). Disjoint output ownership eliminates locks and race conditions.
- **CUDA (GPU SIMT):** Implements a naive kernel (one thread per output element) and a shared-memory tiled kernel loading $B \times B$ tiles of $A$ and $B$ into `__shared__` memory synchronized by two `__syncthreads()` barriers, tested across $8\times8$, $16\times16$, and $32\times32$ thread blocks. Explicit FP32 multiply-then-add (`__fmul_rn`, `__fadd_rn`) matches CPU arithmetic rounding on cancellation-heavy inputs.

## 3. Large Problem Size & Verification Criterion
All implementations multiply contiguous row-major `float` square matrices generated from one deterministic seed (`2026`):

- **Main Scaling Suite:** $N \in \{128, 256, 512, 1024, 2048, 4096\}$ (dense random in $[-1, 1]$). At $N = 4096$, a single call executes **137.4 billion FLOPs** on **192 MiB** of matrix data ($16\times$ larger than the i5-10400's 12 MB L3 cache).
- **Edge & Stress Cases:** Non-divisible tile-edge sizes ($N = 1025$ mixed, $N = 2051$ random) and scaled stress inputs (`small`: $0.01\times$, `large`: $100\times$, `mixed`: $0.01/1/100\times$) at $N = 512$.
- **Verification:** Every parallel output element is checked against the sequential baseline via $|c_{\text{par}} - c_{\text{seq}}| \le 0.001 + 0.001 \cdot |c_{\text{seq}}|$, rejecting any `NaN`/`Inf`.

## 4. Brief Execution Plan & Evaluation Metrics
| Phase | Scope & Deliverable |
| :--- | :--- |
| **1. Sequential & OpenMP (CPU)** | Define `include/matmul.hpp`; implement sequential `ijk` and OpenMP (`rows`, `collapsed`, `tiled`); verify against an independent `double` oracle. |
| **2. CUDA Kernels (GPU)** | Implement naive & shared-memory tiled CUDA kernels with RAII memory management, non-blocking stream, and separate H2D / kernel / D2H event timings. |
| **3. Unified Benchmarking** | Link all implementations into one runner using shared seeded inputs, warm-up calls, repeated sampling, per-call verification, and CSV logging. |
| **4. Performance Analysis & Report** | Measure execution time, speedup ($T_{\text{seq}}/T_p$ and $T_1/T_p$), parallel efficiency ($S_p/p$), and GFLOPS; produce scaling/efficiency graphs and the final report. |
