---
geometry: "margin=0.5in"
fontsize: 10pt
colorlinks: true
linkcolor: NavyBlue
header-includes: |
  \usepackage{booktabs}
  \usepackage{tabularx}
  \usepackage{enumitem}
  \setlist[itemize]{noitemsep, topsep=1pt, leftmargin=13pt}
  \pagenumbering{gobble}
  \setlength{\parskip}{2.5pt}
  \setlength{\parindent}{0pt}
  \usepackage{titlesec}
  \titlespacing*{\section}{0pt}{5pt}{1.5pt}
  \titleformat{\section}{\normalfont\normalsize\bfseries}{}{0pt}{}
---

\small
\renewcommand{\arraystretch}{0.95}

\begin{center}
{\Large\bfseries PDC Project Proposal: Parallel Dense Matrix Multiplication}\\[2pt]
{\normalsize Performance Analysis of Sequential C++, OpenMP (CPU), and CUDA (GPU)}\\[4pt]
{\small\textbf{Course:} Parallel and Distributed Computing (PDC) \quad|\quad \textbf{Platform:} Intel i5-10400 (6C/12T) + NVIDIA RTX 3060 12 GB}
\end{center}
\vspace{2pt}
\hrule
\vspace{6pt}

\begin{tabularx}{\textwidth}{@{}l l X@{}}
\toprule
\textbf{Role} & \textbf{Group Member} & \textbf{Primary Ownership} \\
\midrule
\textbf{Member A} & Ali Sharjeel (23K-0904) & Sequential C++ baseline, OpenMP CPU strategies (\texttt{rows}, \texttt{collapsed}, \texttt{tiled}), CPU tests \\
\textbf{Member B} & Muhammad Saim & CUDA GPU kernels (naive \& shared-memory tiled), block sweeps, transfer/kernel event timing \\
\textbf{Member C} & Mishaal Fahim & Shared seeded inputs, element-wise verifier, unified benchmark runner, plots, final report \\
\bottomrule
\end{tabularx}

## 1. Project Overview & Objectives
Dense matrix multiplication ($C = A \times B$, requiring $2N^3$ floating-point operations) is a core kernel in scientific computing, graphics, and machine learning. Its $O(N^3)$ computational intensity and memory-hierarchy sensitivity make it an ideal benchmark for comparing sequential execution against shared-memory CPU parallelism and massively parallel GPU execution.

**Research Questions:** (1) How much speedup does OpenMP achieve over sequential C++? (2) Which CPU thread count, scheduling policy, and tile size perform best? (3) Does CUDA still win when host--device memory transfers are included? (4) At what matrix size $N$ does the GPU overtake the CPU? (5) How effectively does cache/shared-memory tiling improve performance as $N$ grows?

## 2. Parallel Computing Model (Hybrid: OpenMP + CUDA)
We adopt a **hybrid multi-paradigm parallel model** comparing a sequential C++ (`ijk`) reference against two parallel architectures through a single shared C++ contract (`include/matmul.hpp`):

- **OpenMP (CPU Shared-Memory):** Parallelizes across $1, 2, 4, 8, 12$ threads using three strategies---`rows` (cache-friendly `i-k-j` traversal), `collapsed` (`collapse(2)`), and cache-blocked `tiled` (tiles $16, 32, 64$)---and three schedules (`static`, `dynamic`, `guided`). Disjoint output ownership eliminates locks and race conditions.
- **CUDA (GPU SIMT):** Implements a naive kernel (one thread per output element) and a shared-memory tiled kernel loading $B \times B$ tiles of $A$ and $B$ into `__shared__` memory synchronized by two `__syncthreads()` barriers, tested across $8\times8$, $16\times16$, and $32\times32$ thread blocks. Explicit FP32 multiply-then-add (`__fmul_rn`, `__fadd_rn`) preserves CPU rounding order on cancellation-heavy inputs.

## 3. Large Problem Size & Verification Plan
All implementations multiply contiguous row-major single-precision (`float`) square matrices generated from one deterministic seed (`2026`):

- **Primary Scaling Suite:** $N \in \{128, 256, 512, 1024, 2048, 4096\}$ (dense random in $[-1, 1]$). At $N = 4096$, a single call executes **137.4 billion FLOPs** across **192 MiB** of matrix data ($16\times$ larger than the i5-10400's 12 MB L3 cache).
- **Edge & Numerical Stress Cases:** Non-divisible tile-edge dimensions ($N = 1025$ mixed, $N = 2051$ random) and scaled stress inputs (`small`: $0.01\times$, `large`: $100\times$, `mixed`: $0.01/1/100\times$) at $N = 512$.
- **Correctness Criterion:** Every output element of every parallel run is verified against the sequential baseline via $|c_{\text{par}} - c_{\text{seq}}| \le 0.001 + 0.001 \cdot |c_{\text{seq}}|$, rejecting any `NaN`/`Inf`.

## 4. Execution Plan & Evaluation Metrics
\vspace{2pt}
\begin{tabularx}{\textwidth}{@{}l X@{}}
\toprule
\textbf{Phase} & \textbf{Scope \& Deliverable} \\
\midrule
\textbf{1. Sequential \& OpenMP} & Define \texttt{include/matmul.hpp}; implement sequential \texttt{ijk} and OpenMP (\texttt{rows}, \texttt{collapsed}, \texttt{tiled}); verify against an independent \texttt{double} oracle. \\
\textbf{2. CUDA Kernels} & Implement naive \& shared-memory tiled CUDA kernels with RAII memory management, non-blocking streams, and separate H2D / kernel / D2H event timings. \\
\textbf{3. Unified Benchmarking} & Link all implementations into one runner with shared seeded inputs, warm-up calls, repeated sampling, per-call verification, and structured CSV logging. \\
\textbf{4. Analysis \& Report} & Measure execution time, speedup ($T_{\text{seq}}/T_p$ and $T_1/T_p$), parallel efficiency ($S_p/p$), and GFLOPS; generate scaling/efficiency graphs and deliver the final report. \\
\bottomrule
\end{tabularx}
