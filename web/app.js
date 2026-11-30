/* ==========================================================================
   PDC Matrix Multiplication Interactive Showcase — Application Logic
   All metrics come strictly from window.BENCHMARK_DATA (results/final/benchmark.csv).
   ========================================================================== */

(() => {
  "use strict";

  const DATA = window.BENCHMARK_DATA;
  if (!DATA) return;

  const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const COLORS = {
    seq: "#18181B",
    omp: "#0072B2",
    cuda: "#D55E00",
    kernel: "#0F766E",
    h2d: "#0284C7",
    d2h: "#059669",
    alloc: "#64748B",
    rows: "#0072B2",
    tiled: "#D55E00",
    static: "#0072B2",
    dynamic: "#D97706",
    guided: "#0F766E",
  };

  function fmtTime(ms) {
    if (ms >= 10000) return `${(ms / 1000).toFixed(2)} s`;
    if (ms >= 1000) return `${(ms / 1000).toFixed(3)} s`;
    if (ms >= 10) return `${ms.toFixed(1)} ms`;
    return `${ms.toFixed(3)} ms`;
  }

  function fmtFlops(flops) {
    if (flops >= 1e9) return `${(flops / 1e9).toFixed(1)} B FLOPs`;
    if (flops >= 1e6) return `${(flops / 1e6).toFixed(1)} M FLOPs`;
    return `${flops.toLocaleString()} FLOPs`;
  }

  function fmtMem(mib) {
    if (mib < 1) return `${(mib * 1024).toFixed(0)} KiB`;
    return `${mib.toFixed(1)} MiB`;
  }

  // ==================== 1. HERO LIVE INSPECTOR ====================
  let heroN = 4096;

  function renderHero(n) {
    heroN = n;
    const d = DATA.per_size[String(n)];
    if (!d) return;

    document.querySelectorAll("#hero-size-pills .pill").forEach((b) => {
      const active = Number(b.dataset.n) === n;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });

    document.getElementById("hero-flops").textContent = fmtFlops(d.flops);
    document.getElementById("hero-mem").textContent = fmtMem(d.memory_mib);

    const cpuWins = d.omp_ms < d.cuda_total_ms;
    const winnerPill = document.getElementById("hero-winner-pill");
    const winnerText = document.getElementById("hero-winner-text");
    const note = document.getElementById("hero-crossover-note");

    winnerPill.classList.toggle("cpu-wins", cpuWins);
    note.classList.toggle("cpu-wins", cpuWins);

    if (cpuWins) {
      const ratio = (d.cuda_total_ms / d.omp_ms).toFixed(1);
      winnerText.textContent = `OpenMP CPU wins ${ratio}x`;
      note.innerHTML = `<strong>Crossover Insight (N = ${n}):</strong> OpenMP CPU beats CUDA end-to-end by <strong>${ratio}&times;</strong> (${fmtTime(d.omp_ms)} vs ${fmtTime(d.cuda_total_ms)}) because GPU allocation &amp; PCIe copies dwarf a ${fmtTime(d.cuda_kernel_ms)} kernel. Click <strong>256</strong> to watch the GPU take over.`;
    } else {
      const ratio = (d.omp_ms / d.cuda_total_ms).toFixed(1);
      winnerText.textContent = `CUDA GPU wins ${ratio}x over CPU`;
      note.innerHTML = `At <strong>N = ${n}</strong>, CUDA (<code>${d.cuda_total_label}</code>) finishes in <strong>${fmtTime(d.cuda_total_ms)} total</strong> including PCIe copies &mdash; <strong>${d.cuda_total_speedup}&times;</strong> faster than sequential and <strong>${ratio}&times;</strong> faster than 12-thread OpenMP.`;
    }

    // Log-compressed bar width so huge 1159x differences remain cleanly visible
    const rows = [
      { name: "Sequential (i-j-k)", ms: d.seq_ms, tag: "1.0x baseline", tagCls: "", color: COLORS.seq, gflops: `${d.seq_gflops} GFLOPS` },
      { name: `OpenMP 12T (${d.omp_label.split(" / ")[0]})`, ms: d.omp_ms, tag: `${d.omp_speedup}x`, tagCls: "tag-omp", color: COLORS.omp, gflops: `${d.omp_gflops} GFLOPS` },
      { name: `CUDA Total (incl. copies)`, ms: d.cuda_total_ms, tag: `${d.cuda_total_speedup}x`, tagCls: "tag-cuda", color: COLORS.cuda, gflops: `${d.cuda_total_gflops} GFLOPS` },
      { name: `CUDA Kernel Only`, ms: d.cuda_kernel_ms, tag: `${d.cuda_kernel_speedup}x`, tagCls: "tag-kernel", color: COLORS.kernel, gflops: `${d.cuda_kernel_gflops} GFLOPS` },
    ];

    const maxLog = Math.log10(Math.max(d.seq_ms, d.cuda_total_ms) * 100 + 1);
    const minLog = Math.log10(Math.min(d.cuda_kernel_ms, d.omp_ms) * 100 + 1) * 0.65;

    const barsEl = document.getElementById("hero-bars");
    barsEl.innerHTML = rows.map((r) => {
      const valLog = Math.log10(r.ms * 100 + 1);
      const pct = Math.max(4, Math.min(100, ((valLog - minLog) / (maxLog - minLog + 1e-6)) * 100));
      return `
        <div class="hbar-row">
          <div class="hbar-meta">
            <span class="hbar-name">
              <span class="swatch" style="background:${r.color}"></span>
              ${r.name}
            </span>
            <span class="hbar-stats">
              <span>${fmtTime(r.ms)}</span>
              <span class="speed-tag ${r.tagCls}">${r.tag}</span>
            </span>
          </div>
          <div class="hbar-track">
            <div class="hbar-fill" style="width:${pct.toFixed(1)}%;background:${r.color}"></div>
          </div>
        </div>
      `;
    }).join("");
  }

  document.getElementById("hero-size-pills").addEventListener("click", (e) => {
    const btn = e.target.closest(".pill");
    if (!btn) return;
    renderHero(Number(btn.dataset.n));
  });

  // ==================== 2. DARK STAGE SIMULATOR ====================
  const GRID_N = 8;
  const simState = {
    mode: "seq",
    step: 0,
    playing: !REDUCED_MOTION,
    timer: null,
  };

  const CODE_SNIPPETS = {
    seq: {
      file: "src/cpu/sequential.cpp",
      tag: "Baseline · 1 Thread",
      lines: [
        { text: "for (int row = 0; row < n; ++row) {", hl: "" },
        { text: "  for (int col = 0; col < n; ++col) {", hl: "" },
        { text: "    float sum = 0.0f;", hl: "" },
        { text: "    for (int k = 0; k < n; ++k)", hl: "" },
        { text: "      sum += a[row*n + k] * b[k*n + col];", hl: "hl-warn" },
        { text: "    c[row*n + col] = sum;", hl: "" },
        { text: "  }", hl: "" },
        { text: "}", hl: "" },
      ],
      takeaways: [
        "<strong>Root Bottleneck:</strong> <code>b[k*n + col]</code> jumps by <code>N</code> floats (16 KiB at N=4096) every iteration, triggering constant L1/L2/L3 cache misses.",
        "<strong>Measured Result:</strong> Throughput collapses from 2.45 GFLOPS (N=128) to <strong>0.275 GFLOPS</strong> (499.9 s) at N=4096.",
      ],
    },
    omp: {
      file: "src/cpu/openmp.cpp",
      tag: "OpenMP · 12 Threads · 0 Locks",
      lines: [
        { text: "#pragma omp parallel for collapse(2) \\", hl: "hl-omp" },
        { text: "        schedule(runtime) num_threads(threads)", hl: "hl-omp" },
        { text: "for (int tr = 0; tr < tiles; ++tr)", hl: "" },
        { text: "  for (int tc = 0; tc < tiles; ++tc) {", hl: "" },
        { text: "    // Disjoint C tile per thread (no mutex)", hl: "" },
        { text: "    for (int ks = 0; ks < n; ks += T)", hl: "" },
        { text: "      for (int r = r0; r < r1; ++r)", hl: "" },
        { text: "        for (int k = ks; k < k1; ++k)", hl: "" },
        { text: "          for (int c = c0; c < c1; ++c)", hl: "hl-teal" },
        { text: "            C[r*n+c] += A[r*n+k] * B[k*n+c];", hl: "hl-teal" },
        { text: "  }", hl: "" },
      ],
      takeaways: [
        "<strong>Two Combined Wins:</strong> Contiguous <code>i-k-j</code> access to <code>B</code> gives <strong>11.5x</strong> even on 1 thread; 12 threads + cache tiling add <strong>7.05x</strong> pure scaling (58.7% efficiency).",
        "<strong>Zero Lock Contention:</strong> Every thread owns disjoint output tiles of <code>C</code>; inner <code>k</code>-tiles stay sequential inside each thread.",
      ],
    },
    cuda: {
      file: "src/cuda/matmul.cu",
      tag: "CUDA · 16×16 Shared Memory",
      lines: [
        { text: "__shared__ float tile_a[Tile][Tile];", hl: "hl-teal" },
        { text: "__shared__ float tile_b[Tile][Tile];", hl: "hl-teal" },
        { text: "for (size_t s = 0; s < n; s += Tile) {", hl: "" },
        { text: "  tile_a[y][x] = inA ? A[row*n + s+x] : 0;", hl: "hl-omp" },
        { text: "  tile_b[y][x] = inB ? B[(s+y)*n + col] : 0;", hl: "hl-omp" },
        { text: "  __syncthreads();  // Barrier 1: loaded", hl: "hl-cuda" },
        { text: "  for (int k = 0; k < Tile; ++k)", hl: "hl-teal" },
        { text: "    sum = __fadd_rn(sum, __fmul_rn(ta, tb));", hl: "hl-teal" },
        { text: "  __syncthreads();  // Barrier 2: reused", hl: "hl-cuda" },
        { text: "}", hl: "" },
      ],
      takeaways: [
        "<strong>Why TWO Barriers?</strong> Barrier 1 ensures all 256 threads finish loading SRAM before computing; Barrier 2 stops fast warps from overwriting SRAM before slow warps finish.",
        "<strong>Bit-Exact Agreement:</strong> Explicit <code>__fmul_rn</code> + <code>__fadd_rn</code> (no FMA) produces <strong>0.0 error</strong> vs CPU <code>/fp:strict</code> across all 510 runs.",
      ],
    },
  };

  function buildGrids() {
    ["grid-a", "grid-b", "grid-c"].forEach((id) => {
      const el = document.getElementById(id);
      el.innerHTML = Array.from({ length: GRID_N * GRID_N }, (_, i) => `<div class="cell" data-idx="${i}"></div>`).join("");
    });
    ["sram-a", "sram-b"].forEach((id) => {
      const el = document.getElementById(id);
      el.innerHTML = Array.from({ length: 16 }, () => `<div class="cell"></div>`).join("");
    });
  }

  function renderCodePanel(mode) {
    const spec = CODE_SNIPPETS[mode];
    document.getElementById("code-file").textContent = spec.file;
    document.getElementById("code-tag").textContent = spec.tag;
    document.getElementById("code-body").innerHTML = spec.lines
      .map((l) => `<span class="code-line ${l.hl}">${l.text.replace(/</g, "&lt;").replace(/>/g, "&gt;")}</span>`)
      .join("");
    document.getElementById("code-takeaways").innerHTML = spec.takeaways.map((t) => `<div>${t}</div>`).join("");
  }

  function renderSimFrame() {
    const cellsA = document.getElementById("grid-a").children;
    const cellsB = document.getElementById("grid-b").children;
    const cellsC = document.getElementById("grid-c").children;
    for (let i = 0; i < 64; i++) {
      cellsA[i].className = "cell";
      cellsB[i].className = "cell";
      cellsC[i].className = "cell";
    }

    const badge = document.getElementById("sim-phase-badge");
    const status = document.getElementById("sim-status-text");
    const sramTray = document.getElementById("sram-tray");
    const b1 = document.getElementById("barrier-1");
    const b2 = document.getElementById("barrier-2");

    if (simState.mode === "seq") {
      sramTray.hidden = true;
      const totalCells = 16; // walk first 2 rows smoothly
      const cellNum = Math.floor(simState.step / GRID_N) % totalCells;
      const k = simState.step % GRID_N;
      const row = Math.floor(cellNum / GRID_N);
      const col = cellNum % GRID_N;

      for (let done = 0; done < cellNum; done++) cellsC[done].classList.add("c-done");
      for (let x = 0; x <= k; x++) cellsA[row * GRID_N + x].classList.add("c-read-a");
      for (let y = 0; y <= k; y++) cellsB[y * GRID_N + col].classList.add("c-read-b-miss");
      cellsC[row * GRID_N + col].classList.add("c-write");

      badge.className = "sim-phase-badge phase-miss";
      badge.textContent = `CACHE MISS #${simState.step + 1}`;
      status.textContent = `Single thread computes C[${row},${col}] — jumping down column ${col} of B (stride N)`;
      document.getElementById("grid-b-sub").textContent = "strided column jumps";
      document.getElementById("grid-c-sub").textContent = "1 cell sequentially";
      document.getElementById("tele-workers").textContent = "1 CPU Thread";
      document.getElementById("tele-mem").textContent = "Strided B (L3 Misses)";
      document.getElementById("tele-sync").textContent = "None (Sequential)";
      document.getElementById("tele-result").textContent = "499.91 s · 0.275 GFLOPS";
    } else if (simState.mode === "omp") {
      sramTray.hidden = true;
      // 4 threads own 4 disjoint 4x4 quadrants of C; sweep k-tiles & contiguous rows of B
      const phase = simState.step % 16;
      const kTile = Math.floor(phase / 8); // 0 or 1
      const sub = phase % 8;
      const localRow = Math.floor(sub / 2); // 0..3
      const localK = kTile * 4 + (sub % 2) * 2;

      // Paint C's 4 disjoint thread quadrants
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const tid = (r < 4 ? 0 : 2) + (c < 4 ? 0 : 1);
          const isActiveRow = (r % 4) === localRow;
          cellsC[r * 8 + c].classList.add(isActiveRow ? `t${tid}` : `t${tid}-dim`);
        }
      }
      // Highlight A elements read by top/bottom thread pairs
      cellsA[localRow * 8 + localK].classList.add("t0");
      cellsA[localRow * 8 + localK + 1].classList.add("t1");
      cellsA[(localRow + 4) * 8 + localK].classList.add("t2");
      cellsA[(localRow + 4) * 8 + localK + 1].classList.add("t3");

      // Highlight contiguous row of B (stride-1 cache-friendly!)
      for (let c = 0; c < 8; c++) {
        cellsB[localK * 8 + c].classList.add("c-read-b-hit");
      }

      badge.className = "sim-phase-badge phase-omp";
      badge.textContent = `4 PARALLEL TILES · k-TILE ${kTile + 1}/2`;
      status.textContent = `Threads T0–T3 own 4 disjoint tiles of C and read row ${localK} of B contiguously (stride-1)`;
      document.getElementById("grid-b-sub").textContent = "contiguous row hits";
      document.getElementById("grid-c-sub").textContent = "4 disjoint tiles (0 locks)";
      document.getElementById("tele-workers").textContent = "12 OpenMP Threads";
      document.getElementById("tele-mem").textContent = "Cache-Blocked Stride-1";
      document.getElementById("tele-sync").textContent = "0 Locks · Implicit Barrier";
      document.getElementById("tele-result").textContent = "6.85 s · 72.9x Speedup";
    } else {
      // CUDA Shared Memory Tiled: 4 phases per k-tile (Load -> Barrier 1 -> Compute -> Barrier 2)
      sramTray.hidden = false;
      const cycle = simState.step % 8;
      const kTile = Math.floor(cycle / 4); // 0 or 1
      const phase = cycle % 4; // 0=load, 1=b1, 2=compute, 3=b2
      const sramA = document.getElementById("sram-a").children;
      const sramB = document.getElementById("sram-b").children;
      for (let i = 0; i < 16; i++) {
        sramA[i].className = "cell";
        sramB[i].className = "cell";
      }
      b1.classList.remove("lit");
      b2.classList.remove("lit");

      // Focus Block (0,0): rows 0..3, cols 0..3 of C
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          cellsA[r * 8 + (kTile * 4 + c)].classList.add("cuda-tile-a");
          cellsB[(kTile * 4 + r) * 8 + c].classList.add("cuda-tile-b");
          cellsC[r * 8 + c].classList.add(phase === 2 ? "cuda-block-c" : "cuda-block-c-done");
        }
      }

      if (phase === 0) {
        for (let i = 0; i < 16; i++) {
          sramA[i].classList.add("cuda-tile-a");
          sramB[i].classList.add("cuda-tile-b");
        }
        badge.className = "sim-phase-badge phase-omp";
        badge.textContent = `TILE ${kTile + 1}/2 · COOPERATIVE LOAD`;
        status.textContent = "All 16 block threads load 1 element of A and 1 of B from global VRAM into on-chip SRAM";
      } else if (phase === 1) {
        for (let i = 0; i < 16; i++) {
          sramA[i].classList.add("cuda-tile-a");
          sramB[i].classList.add("cuda-tile-b");
        }
        b1.classList.add("lit");
        badge.className = "sim-phase-badge phase-barrier";
        badge.textContent = "BARRIER 1 · __syncthreads()";
        status.textContent = "Block pauses until all threads finish writing tile_a and tile_b into __shared__ memory";
      } else if (phase === 2) {
        for (let i = 0; i < 16; i++) {
          sramA[i].classList.add("c-read-b-hit");
          sramB[i].classList.add("c-read-b-hit");
        }
        badge.className = "sim-phase-badge phase-compute";
        badge.textContent = `TILE ${kTile + 1}/2 · SRAM COMPUTE`;
        status.textContent = "All threads reuse SRAM tiles in parallel using __fmul_rn / __fadd_rn (zero global reads)";
      } else {
        for (let i = 0; i < 16; i++) {
          sramA[i].classList.add("c-done");
          sramB[i].classList.add("c-done");
        }
        b2.classList.add("lit");
        badge.className = "sim-phase-badge phase-barrier";
        badge.textContent = "BARRIER 2 · __syncthreads()";
        status.textContent = "Block pauses before next tile load so fast warps never overwrite SRAM still in use";
      }

      document.getElementById("grid-b-sub").textContent = "coalesced tile load";
      document.getElementById("grid-c-sub").textContent = "16x16 GPU block";
      document.getElementById("tele-workers").textContent = "256 Threads / Block";
      document.getElementById("tele-mem").textContent = "On-Chip __shared__ SRAM";
      document.getElementById("tele-sync").textContent = "2× __syncthreads()";
      document.getElementById("tele-result").textContent = "431 ms Kernel · 1,159.5x";
    }
  }

  function startSimLoop() {
    clearInterval(simState.timer);
    if (!simState.playing) return;
    const interval = simState.mode === "cuda" ? 1100 : simState.mode === "omp" ? 720 : 480;
    simState.timer = setInterval(() => {
      simState.step++;
      renderSimFrame();
    }, interval);
  }

  function setSimMode(mode) {
    simState.mode = mode;
    simState.step = 0;
    document.querySelectorAll("#sim-mode-tabs .seg-btn").forEach((b) => {
      const active = b.dataset.mode === mode;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    renderCodePanel(mode);
    renderSimFrame();
    startSimLoop();
  }

  document.getElementById("sim-mode-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    setSimMode(btn.dataset.mode);
  });

  document.getElementById("sim-play-btn").addEventListener("click", (e) => {
    simState.playing = !simState.playing;
    e.currentTarget.textContent = simState.playing ? "Pause" : "Play";
    startSimLoop();
  });

  document.getElementById("sim-step-btn").addEventListener("click", () => {
    simState.playing = false;
    document.getElementById("sim-play-btn").textContent = "Play";
    clearInterval(simState.timer);
    simState.step++;
    renderSimFrame();
  });

  document.getElementById("sim-reset-btn").addEventListener("click", () => {
    simState.step = 0;
    renderSimFrame();
  });

  // ==================== 3. SPEED RACE & GPU ANATOMY ====================
  let raceN = 4096;
  let raceRaf = null;

  function renderAnatomy(n) {
    const d = DATA.per_size[String(n)];
    document.getElementById("anat-n-label").textContent = n;
    document.getElementById("anat-total").textContent = fmtTime(d.cuda_total_ms);

    const h2d = d.cuda_h2d_ms;
    const kern = d.cuda_stage_kernel_ms;
    const d2h = d.cuda_d2h_ms;
    const alloc = Math.max(0, d.cuda_total_ms - (h2d + kern + d2h));
    const total = d.cuda_total_ms;

    const parts = [
      { label: "Host → Device (H2D)", ms: h2d, color: COLORS.h2d },
      { label: "CUDA Kernel", ms: kern, color: COLORS.cuda },
      { label: "Device → Host (D2H)", ms: d2h, color: COLORS.d2h },
      { label: "Alloc / Stream / Sync", ms: alloc, color: COLORS.alloc },
    ];

    document.getElementById("anat-stacked-bar").innerHTML = parts
      .map((p) => `<div class="sseg" style="width:${((p.ms / total) * 100).toFixed(2)}%;background:${p.color}" title="${p.label}: ${fmtTime(p.ms)}"></div>`)
      .join("");

    document.getElementById("anat-legend").innerHTML = parts
      .map((p) => {
        const pct = ((p.ms / total) * 100).toFixed(1);
        return `
          <div class="aleg-item">
            <div class="aleg-top"><span class="swatch" style="background:${p.color}"></span>${p.label}</div>
            <div><span class="aleg-val">${fmtTime(p.ms)}</span><span class="aleg-pct">${pct}%</span></div>
          </div>
        `;
      })
      .join("");

    const copyPct = (((h2d + d2h) / total) * 100).toFixed(1);
    const kernPct = ((kern / total) * 100).toFixed(1);
    const verdict = document.getElementById("anat-verdict");
    if (n === 128) {
      verdict.innerHTML = `<strong>Why GPU loses at N=128:</strong> The actual kernel takes only <strong>${fmtTime(kern)} (${kernPct}%)</strong>, while per-call <code>cudaMalloc</code> and PCIe transfers swallow <strong>${(100 - Number(kernPct)).toFixed(1)}%</strong>. OpenMP wins 4.1&times; here.`;
    } else if (n === 256) {
      verdict.innerHTML = `<strong>Crossover Point (N=256):</strong> Compute grows as $O(N^3)$ while transfers grow only as $O(N^2)$. Even though transfers still take ${copyPct}%, CUDA total (${fmtTime(total)}) already overtakes OpenMP (${fmtTime(d.omp_ms)}).`.replace(/\$O\(N\^3\)\$/g, "O(N³)").replace(/\$O\(N\^2\)\$/g, "O(N²)");
    } else {
      verdict.innerHTML = `<strong>Compute Dominates at N=${n}:</strong> The kernel accounts for <strong>${kernPct}%</strong> and PCIe transfers take <strong>${copyPct}%</strong>. Even with full H2D/D2H copy and allocation overhead, CUDA beats 12-thread OpenMP by <strong>${(d.omp_ms / total).toFixed(1)}&times;</strong>.`;
    }
  }

  function renderRaceTracks(n, progressMap) {
    const d = DATA.per_size[String(n)];
    document.getElementById("race-n-label").textContent = n;
    const tracks = [
      { id: "kernel", name: "CUDA Kernel Only", cfg: d.cuda_kernel_label, ms: d.cuda_kernel_ms, speedup: `${d.cuda_kernel_speedup}x`, color: COLORS.kernel },
      { id: "cuda", name: "CUDA Total (incl. copies)", cfg: d.cuda_total_label, ms: d.cuda_total_ms, speedup: `${d.cuda_total_speedup}x`, color: COLORS.cuda },
      { id: "omp", name: "OpenMP 12 Threads", cfg: d.omp_label, ms: d.omp_ms, speedup: `${d.omp_speedup}x`, color: COLORS.omp },
      { id: "seq", name: "Sequential Baseline", cfg: "ijk / 1t", ms: d.seq_ms, speedup: "1.0x", color: COLORS.seq },
    ];

    const container = document.getElementById("race-tracks");
    container.innerHTML = tracks.map((t) => {
      const p = progressMap ? progressMap[t.id] : 1;
      const done = p >= 0.999;
      return `
        <div class="rtrack">
          <div class="rtrack-head">
            <div><span class="rtrack-name">${t.name}</span><span class="rtrack-config mono">${t.cfg}</span></div>
            <span class="rtrack-time" style="color:${done ? t.color : '#6E7484'}">${done ? `${fmtTime(t.ms)} (${t.speedup})` : fmtTime(t.ms * p)}</span>
          </div>
          <div class="rtrack-rail">
            <div class="rtrack-fill" style="width:${(p * 100).toFixed(1)}%;background:${t.color}"></div>
            <span class="rtrack-badge ${done ? "done" : ""}">${done ? "DONE" : `${Math.round(p * 100)}%`}</span>
          </div>
        </div>
      `;
    }).join("");
  }

  function runRace() {
    cancelAnimationFrame(raceRaf);
    const d = DATA.per_size[String(raceN)];
    const slowest = Math.max(d.seq_ms, d.cuda_total_ms);
    // Compress slowest time into 3600 ms visually while keeping true relative speeds legible (power 0.55)
    const durationFor = (ms) => Math.max(140, 3600 * Math.pow(ms / slowest, 0.55));
    const durs = {
      kernel: durationFor(d.cuda_kernel_ms),
      cuda: durationFor(d.cuda_total_ms),
      omp: durationFor(d.omp_ms),
      seq: durationFor(d.seq_ms),
    };
    const totalAnim = Math.max(durs.kernel, durs.cuda, durs.omp, durs.seq);
    const start = performance.now();
    const clock = document.getElementById("race-clock");
    const btn = document.getElementById("race-start-btn");
    btn.textContent = "Racing...";

    function tick(now) {
      const elapsed = now - start;
      const prog = {
        kernel: Math.min(1, elapsed / durs.kernel),
        cuda: Math.min(1, elapsed / durs.cuda),
        omp: Math.min(1, elapsed / durs.omp),
        seq: Math.min(1, elapsed / durs.seq),
      };
      renderRaceTracks(raceN, prog);
      const simMs = slowest * Math.pow(Math.min(1, elapsed / totalAnim), 1 / 0.55);
      clock.textContent = elapsed >= totalAnim ? `Finished · ${fmtTime(slowest)}` : fmtTime(simMs);
      if (elapsed < totalAnim) {
        raceRaf = requestAnimationFrame(tick);
      } else {
        btn.textContent = "Replay Race";
      }
    }
    raceRaf = requestAnimationFrame(tick);
  }

  function setRaceSize(n) {
    cancelAnimationFrame(raceRaf);
    raceN = n;
    document.querySelectorAll("#race-size-pills .pill").forEach((b) => {
      const active = Number(b.dataset.n) === n;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.getElementById("race-clock").textContent = "Ready";
    document.getElementById("race-start-btn").textContent = "Run Race";
    renderRaceTracks(n, null);
    renderAnatomy(n);
  }

  document.getElementById("race-size-pills").addEventListener("click", (e) => {
    const btn = e.target.closest(".pill");
    if (!btn) return;
    setRaceSize(Number(btn.dataset.n));
  });

  document.getElementById("race-start-btn").addEventListener("click", runRace);

  // ==================== 4. INTERACTIVE SVG BENCHMARK EXPLORER ====================
  const chartState = {
    tab: "scaling",
    scalingMetric: "time",   // time | gflops
    show2051: true,
    effN: 4096,              // 1024 | 2048 | 4096
    blockMetric: "kernel",   // kernel | total
  };

  function makeTooltip(container) {
    let tip = container.querySelector(".chart-tooltip");
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "chart-tooltip";
      container.appendChild(tip);
    }
    return tip;
  }

  function bindPointTooltips(container) {
    const tip = makeTooltip(container);
    container.querySelectorAll("[data-tip]").forEach((el) => {
      el.addEventListener("mouseenter", (e) => {
        tip.innerHTML = el.getAttribute("data-tip");
        const rect = container.getBoundingClientRect();
        const r = el.getBoundingClientRect();
        let left = r.left - rect.left + 12;
        let top = r.top - rect.top - 12;
        if (left > rect.width - 230) left = r.left - rect.left - 220;
        if (top < 6) top = 6;
        tip.style.left = `${Math.max(8, left)}px`;
        tip.style.top = `${top}px`;
        tip.classList.add("visible");
      });
      el.addEventListener("mouseleave", () => tip.classList.remove("visible"));
    });
  }

  function renderScalingChart() {
    const isGflops = chartState.scalingMetric === "gflops";
    document.getElementById("chart-heading").textContent = isGflops
      ? "Throughput (GFLOPS) vs. Matrix Size"
      : "Execution Time vs. Matrix Size (Log Scale)";
    document.getElementById("chart-desc").textContent = isGflops
      ? "Higher is better. Sequential peaks at 2.45 GFLOPS (N=128) and plunges to 0.275 GFLOPS once matrices spill out of L3 cache."
      : "Lower is better. Hover any point for exact milliseconds, speedup, and GFLOPS.";

    document.getElementById("chart-subcontrols").innerHTML = `
      <button type="button" class="sub-pill ${!isGflops ? "active" : ""}" data-smetric="time">Execution Time (ms)</button>
      <button type="button" class="sub-pill ${isGflops ? "active" : ""}" data-smetric="gflops">Throughput (GFLOPS)</button>
      <button type="button" class="sub-pill ${chartState.show2051 ? "active" : ""}" data-toggle2051="1">Highlight N=2051 Anomaly</button>
    `;

    const sizes = DATA.meta.sizes_main;
    const W = 920, H = 330, pad = { l: 74, r: 28, t: 26, b: 44 };
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

    const xOf = (n) => pad.l + ((Math.log2(n) - Math.log2(128)) / (Math.log2(4096) - Math.log2(128))) * iw;

    const series = [
      { key: "seq", label: "Sequential (i-j-k)", color: COLORS.seq, dash: "", vals: sizes.map((n) => isGflops ? DATA.per_size[n].seq_gflops : DATA.per_size[n].seq_ms) },
      { key: "omp", label: "Best OpenMP (12T)", color: COLORS.omp, dash: "", vals: sizes.map((n) => isGflops ? DATA.per_size[n].omp_gflops : DATA.per_size[n].omp_ms) },
      { key: "cuda", label: "Best CUDA (Total)", color: COLORS.cuda, dash: "", vals: sizes.map((n) => isGflops ? DATA.per_size[n].cuda_total_gflops : DATA.per_size[n].cuda_total_ms) },
      { key: "kernel", label: "Best CUDA (Kernel)", color: COLORS.kernel, dash: "6 4", vals: sizes.map((n) => isGflops ? DATA.per_size[n].cuda_kernel_gflops : DATA.per_size[n].cuda_kernel_ms) },
    ];

    const minExp = isGflops ? -1 : -2;
    const maxExp = isGflops ? 3 : 6;
    const yOf = (v) => pad.t + (1 - (Math.log10(Math.max(v, 1e-4)) - minExp) / (maxExp - minExp)) * ih;

    let gridSvg = "";
    for (let e = minExp; e <= maxExp; e++) {
      const y = yOf(Math.pow(10, e));
      const lbl = e >= 6 ? `${Math.pow(10, e - 6)}M` : e >= 3 ? `${Math.pow(10, e - 3)}k` : `${Math.pow(10, e)}`;
      gridSvg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(17,19,24,0.08)" />`;
      gridSvg += `<text x="${pad.l - 10}" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono" font-size="11" fill="#6E7484">${lbl}</text>`;
    }
    sizes.forEach((n) => {
      const x = xOf(n);
      gridSvg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H - pad.b}" stroke="rgba(17,19,24,0.06)" />`;
      gridSvg += `<text x="${x}" y="${H - pad.b + 20}" text-anchor="middle" font-family="JetBrains Mono" font-size="11.5" fill="#111318">${n}</text>`;
    });

    // Crossover shading between 128 and 256
    const x128 = xOf(128), x256 = xOf(256);
    const crossSvg = `
      <rect x="${x128}" y="${pad.t}" width="${x256 - x128}" height="${ih}" fill="rgba(213,94,0,0.05)" />
      <text x="${(x128 + x256) / 2}" y="${pad.t + 14}" text-anchor="middle" font-family="JetBrains Mono" font-size="10" font-weight="600" fill="#D55E00">CROSSOVER</text>
    `;

    let linesSvg = "";
    let pointsSvg = "";
    series.forEach((s) => {
      const pts = sizes.map((n, idx) => `${xOf(n).toFixed(1)},${yOf(s.vals[idx]).toFixed(1)}`).join(" ");
      linesSvg += `<polyline fill="none" stroke="${s.color}" stroke-width="2.5" stroke-dasharray="${s.dash}" points="${pts}" />`;
      sizes.forEach((n, idx) => {
        const d = DATA.per_size[n];
        const tip = `<strong>${s.label} · N=${n}</strong><br>${isGflops ? `${s.vals[idx]} GFLOPS` : fmtTime(s.vals[idx])}${s.key === "omp" ? ` (${d.omp_speedup}x)` : s.key === "cuda" ? ` (${d.cuda_total_speedup}x)` : s.key === "kernel" ? ` (${d.cuda_kernel_speedup}x)` : ""}`;
        pointsSvg += `<circle cx="${xOf(n).toFixed(1)}" cy="${yOf(s.vals[idx]).toFixed(1)}" r="5" fill="${s.color}" stroke="#fff" stroke-width="2" style="cursor:pointer" data-tip="${tip.replace(/"/g, "&quot;")}" />`;
      });
    });

    // Optional N=2051 callout
    let anomSvg = "";
    if (chartState.show2051) {
      const d2051 = DATA.per_size["2051"];
      const v2051 = isGflops ? d2051.seq_gflops : d2051.seq_ms;
      const cx = xOf(2051) + 4, cy = yOf(v2051);
      anomSvg = `
        <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6" fill="#DC2626" stroke="#fff" stroke-width="2" data-tip="<strong>N=2051 Sequential Anomaly</strong><br>${fmtTime(d2051.seq_ms)} (${d2051.seq_gflops} GFLOPS)<br>17% FASTER than N=2048 (avoids cache set conflicts)" style="cursor:pointer" />
        <text x="${(cx + 10).toFixed(1)}" y="${(cy + 4).toFixed(1)}" font-family="JetBrains Mono" font-size="10.5" font-weight="600" fill="#DC2626">2051 (-17% seq)</text>
      `;
    }

    const legendSvg = series.map((s, i) => `
      <g transform="translate(${pad.l + i * 198}, 12)">
        <line x1="0" y1="0" x2="18" y2="0" stroke="${s.color}" stroke-width="2.5" stroke-dasharray="${s.dash}" />
        <text x="24" y="4" font-family="Inter" font-size="11.5" font-weight="600" fill="#111318">${s.label}</text>
      </g>
    `).join("");

    const canvas = document.getElementById("chart-canvas");
    canvas.innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Scaling chart across matrix sizes 128 to 4096">
        ${crossSvg}${gridSvg}${linesSvg}${pointsSvg}${anomSvg}${legendSvg}
        <text x="${W / 2}" y="${H - 6}" text-anchor="middle" font-family="Inter" font-size="12" fill="#525866">Matrix Dimension N (N &times; N)</text>
        <text x="16" y="${H / 2}" text-anchor="middle" transform="rotate(-90 16 ${H / 2})" font-family="Inter" font-size="12" fill="#525866">${isGflops ? "Throughput (GFLOPS)" : "Time per Multiplication (ms)"}</text>
      </svg>
    `;
    bindPointTooltips(canvas);

    document.getElementById("chart-footer").innerHTML = `
      <div class="insight-chip"><strong>L3 Cache Cliff (Sequential)</strong>Peaks at 2.45 GFLOPS (N=128), drops to 1.28 (N=1024), then plunges to 0.275 GFLOPS once matrices exceed the 12 MB L3 cache.</div>
      <div class="insight-chip"><strong>Power-of-Two Conflict Misses</strong>N=2051 does 0.4% more FLOPs than 2048 yet runs 17% faster sequentially (47.85 s vs 57.61 s) by breaking cache-set aliasing.</div>
      <div class="insight-chip"><strong>1,159.5x Peak Kernel Speedup</strong>At N=4096, CUDA tiled (16&times;16) hits 318.8 GFLOPS kernel throughput and 732.8x end-to-end speedup including transfers.</div>
    `;
  }

  function renderEfficiencyChart() {
    const n = chartState.effN;
    const entry = DATA.thread_scaling[String(n)];
    document.getElementById("chart-heading").textContent = `OpenMP Thread Scaling & Pure Parallel Efficiency (N = ${n})`;
    document.getElementById("chart-desc").textContent = "Separating true multi-core thread scaling (T1 / Tp) from memory-order gains across 1, 2, 4, 8, and 12 threads.";

    document.getElementById("chart-subcontrols").innerHTML = [1024, 2048, 4096].map((sz) =>
      `<button type="button" class="sub-pill ${n === sz ? "active" : ""}" data-effn="${sz}">N = ${sz}</button>`
    ).join("");

    const W = 920, H = 320;
    const drawPanel = (ox, title, yLabel, maxVal, isEff) => {
      const pw = 425, ph = 240, pl = 54, pt = 34;
      const iw = pw - pl - 18, ih = ph - pt - 14;
      const xOf = (t) => ox + pl + ((t - 1) / 11) * iw;
      const yOf = (v) => pt + (1 - v / maxVal) * ih;
      let svg = `<text x="${ox + pl + iw / 2}" y="18" text-anchor="middle" font-family="Inter" font-size="13" font-weight="700" fill="#111318">${title}</text>`;

      const yTicks = isEff ? [0, 0.25, 0.5, 0.75, 1.0] : [0, 3, 6, 9, 12];
      yTicks.forEach((v) => {
        const y = yOf(v);
        svg += `<line x1="${ox + pl}" y1="${y}" x2="${ox + pl + iw}" y2="${y}" stroke="rgba(17,19,24,0.08)" />`;
        svg += `<text x="${ox + pl - 8}" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono" font-size="10.5" fill="#6E7484">${isEff ? `${Math.round(v * 100)}%` : `${v}x`}</text>`;
      });

      // 6 physical cores marker
      const x6 = xOf(6);
      svg += `<line x1="${x6}" y1="${pt}" x2="${x6}" y2="${pt + ih}" stroke="#6E7484" stroke-dasharray="4 4" stroke-width="1.2" />`;
      svg += `<text x="${x6 + 5}" y="${pt + 12}" font-family="JetBrains Mono" font-size="9.5" fill="#6E7484">6 physical cores</text>`;

      // Ideal reference
      if (isEff) {
        svg += `<line x1="${xOf(1)}" y1="${yOf(1)}" x2="${xOf(12)}" y2="${yOf(1)}" stroke="#18181B" stroke-dasharray="2 3" stroke-opacity="0.45" />`;
      } else {
        svg += `<line x1="${xOf(1)}" y1="${yOf(1)}" x2="${xOf(12)}" y2="${yOf(12)}" stroke="#18181B" stroke-dasharray="2 3" stroke-opacity="0.45" />`;
      }

      [1, 2, 4, 8, 12].forEach((t) => {
        const x = xOf(t);
        svg += `<text x="${x}" y="${pt + ih + 18}" text-anchor="middle" font-family="JetBrains Mono" font-size="11" fill="#111318">${t}t</text>`;
      });

      ["rows", "tiled"].forEach((st) => {
        const arr = entry[st];
        const col = COLORS[st];
        const pts = arr.map((r) => `${xOf(r.threads).toFixed(1)},${yOf(isEff ? r.pure_eff : r.self_speedup).toFixed(1)}`).join(" ");
        svg += `<polyline fill="none" stroke="${col}" stroke-width="2.6" points="${pts}" />`;
        arr.forEach((r) => {
          const val = isEff ? r.pure_eff : r.self_speedup;
          const cx = xOf(r.threads), cy = yOf(val);
          const lbl = isEff ? `${Math.round(r.pure_eff * 100)}%` : `${r.self_speedup.toFixed(1)}x`;
          const dy = st === "tiled" ? -10 : 15;
          const tip = `<strong>OpenMP ${st} · ${r.threads}t (N=${n})</strong><br>Time: ${fmtTime(r.ms)} (${r.gflops} GFLOPS)<br>Self-Speedup: ${r.self_speedup}x · Pure Eff: ${(r.pure_eff * 100).toFixed(1)}%<br>vs Seq: ${r.speedup_seq}x`;
          svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.8" fill="${col}" stroke="#fff" stroke-width="1.8" style="cursor:pointer" data-tip="${tip.replace(/"/g, "&quot;")}" />`;
          svg += `<text x="${cx.toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono" font-size="10" font-weight="600" fill="${col}">${lbl}</text>`;
        });
      });

      svg += `<text x="${ox + 14}" y="${pt + ih / 2}" text-anchor="middle" transform="rotate(-90 ${ox + 14} ${pt + ih / 2})" font-family="Inter" font-size="11" fill="#525866">${yLabel}</text>`;
      return svg;
    };

    const canvas = document.getElementById("chart-canvas");
    canvas.innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="OpenMP pure thread efficiency and self-scaling">
        ${drawPanel(10, "Pure Thread Efficiency: (T1 / Tp) / p", "Efficiency", 1.15, true)}
        ${drawPanel(475, "Pure Thread Self-Speedup: T1 / Tp", "Self-Speedup (x)", 12.6, false)}
        <g transform="translate(320, 298)">
          <rect x="0" y="-8" width="12" height="4" rx="2" fill="${COLORS.tiled}" />
          <text x="18" y="-2" font-family="Inter" font-size="12" font-weight="600" fill="#111318">tiled (tile 32, static)</text>
          <rect x="170" y="-8" width="12" height="4" rx="2" fill="${COLORS.rows}" />
          <text x="188" y="-2" font-family="Inter" font-size="12" font-weight="600" fill="#111318">rows (i-k-j, static)</text>
        </g>
      </svg>
    `;
    bindPointTooltips(canvas);

    const lastT = entry.tiled[entry.tiled.length - 1];
    const lastR = entry.rows[entry.rows.length - 1];
    document.getElementById("chart-footer").innerHTML = `
      <div class="insight-chip"><strong>Tiled Retains Higher Efficiency</strong>At N=${n}, 12 threads: <code>tiled</code> hits <strong>${(lastT.pure_eff * 100).toFixed(1)}%</strong> (${lastT.self_speedup}x) vs <code>rows</code> at <strong>${(lastR.pure_eff * 100).toFixed(1)}%</strong> (${lastR.self_speedup}x) by reducing DRAM traffic.</div>
      <div class="insight-chip"><strong>Why Efficiency Drops Past 6 Cores</strong>The i5-10400 has 6 physical cores + SMT. Hyper-Threading still speeds up 12t over 8t by 1.17&times;, with shared-core and bandwidth diminishing returns.</div>
      <div class="insight-chip"><strong>Stronger Scaling on Bigger N</strong>12-thread pure efficiency rises from 49.6% (N=1024) &rarr; 54.1% (N=2048) &rarr; <strong>58.7%</strong> (N=4096) as work amortizes barrier overhead.</div>
    `;
  }

  function renderBlocksChart() {
    const isTotal = chartState.blockMetric === "total";
    document.getElementById("chart-heading").textContent = isTotal
      ? "CUDA Strategy & Block Size — Total Wall Time at N = 4096"
      : "CUDA Strategy & Block Size — Kernel Time at N = 4096";
    document.getElementById("chart-desc").textContent = "Lower is better. 16×16 (256 threads, 2 KiB shared memory) hits the optimal occupancy sweet spot on RTX 3060.";

    document.getElementById("chart-subcontrols").innerHTML = `
      <button type="button" class="sub-pill ${!isTotal ? "active" : ""}" data-bmetric="kernel">Kernel Only</button>
      <button type="button" class="sub-pill ${isTotal ? "active" : ""}" data-bmetric="total">Total (incl. H2D + D2H)</button>
    `;

    const W = 920, H = 310, pad = { l: 74, r: 30, t: 36, b: 48 };
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    const blocks = [8, 16, 32];
    const maxV = isTotal ? 1600 : 1350;
    const yOf = (v) => pad.t + (1 - v / maxV) * ih;

    let svg = "";
    [0, 300, 600, 900, 1200, 1500].filter((v) => v <= maxV).forEach((v) => {
      const y = yOf(v);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(17,19,24,0.08)" />`;
      svg += `<text x="${pad.l - 10}" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono" font-size="11" fill="#6E7484">${v} ms</text>`;
    });

    const groupW = iw / 3;
    const barW = 76;
    blocks.forEach((b, gi) => {
      const cx = pad.l + groupW * gi + groupW / 2;
      const naive = DATA.cuda_blocks_4096.find((x) => x.strategy === "naive" && x.block === b);
      const tiled = DATA.cuda_blocks_4096.find((x) => x.strategy === "tiled" && x.block === b);
      [
        { item: naive, x: cx - barW - 6, color: COLORS.omp, name: "Naive CUDA" },
        { item: tiled, x: cx + 6, color: COLORS.cuda, name: "Shared-Memory Tiled" },
      ].forEach((bar) => {
        const val = isTotal ? bar.item.total_ms : bar.item.kernel_ms;
        const y = yOf(val), h = pad.t + ih - y;
        const tip = `<strong>${bar.name} · ${b}&times;${b}</strong><br>Kernel: ${bar.item.kernel_ms} ms (${bar.item.kernel_speedup}x, ${bar.item.kernel_gflops} GFLOPS)<br>Total: ${bar.item.total_ms} ms (${bar.item.total_speedup}x)`;
        svg += `<rect x="${bar.x}" y="${y.toFixed(1)}" width="${barW}" height="${h.toFixed(1)}" rx="5" fill="${bar.color}" style="cursor:pointer" data-tip="${tip.replace(/"/g, "&quot;")}" />`;
        svg += `<text x="${bar.x + barW / 2}" y="${(y - 7).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono" font-size="11.5" font-weight="600" fill="#111318">${Math.round(val)} ms</text>`;
      });
      svg += `<text x="${cx}" y="${H - 18}" text-anchor="middle" font-family="JetBrains Mono" font-size="12.5" font-weight="600" fill="#111318">${b}&times;${b} (${b * b} threads)</text>`;
    });

    const canvas = document.getElementById("chart-canvas");
    canvas.innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="CUDA naive vs tiled block size comparison">
        <g transform="translate(${pad.l}, 16)">
          <rect x="0" y="-9" width="12" height="10" rx="2" fill="${COLORS.omp}" />
          <text x="18" y="0" font-family="Inter" font-size="12" font-weight="600" fill="#111318">Naive Global-Memory Kernel</text>
          <rect x="210" y="-9" width="12" height="10" rx="2" fill="${COLORS.cuda}" />
          <text x="228" y="0" font-family="Inter" font-size="12" font-weight="600" fill="#111318">Shared-Memory Tiled Kernel</text>
        </g>
        ${svg}
      </svg>
    `;
    bindPointTooltips(canvas);

    document.getElementById("chart-footer").innerHTML = `
      <div class="insight-chip"><strong>8&times;8 (64 threads, 512 B SRAM)</strong>Tiling cuts kernel time nearly in half (1,202 ms &rarr; 626 ms), but 2 warps/block under-utilizes RTX 3060 SMs.</div>
      <div class="insight-chip"><strong>16&times;16 Wins Overall (256 threads)</strong>Optimal balance of warp occupancy and 2 KiB SRAM reuse: <strong>431 ms kernel</strong> (318.8 GFLOPS), <strong>682 ms total</strong>.</div>
      <div class="insight-chip"><strong>32&times;32 (1,024 threads, 8 KiB SRAM)</strong>Hits max threads/block limit, reducing scheduling flexibility and barrier efficiency (672 ms tiled).</div>
    `;
  }

  function renderSchedulesChart() {
    document.getElementById("chart-heading").textContent = "OpenMP Schedules & CPU Tile Sizes at N = 4096 (12 Threads)";
    document.getElementById("chart-desc").textContent = "Lower is better. Schedule policies shift runtime by under 14%, while choosing tile 64 saves 40% over tile 16.";
    document.getElementById("chart-subcontrols").innerHTML = "";

    const W = 920, H = 310;
    // Left panel: Schedules (rows vs tiled)
    let leftSvg = `<text x="245" y="20" text-anchor="middle" font-family="Inter" font-size="13" font-weight="700" fill="#111318">Scheduling Policies (N=4096, 12t)</text>`;
    const lp = { l: 58, t: 44, w: 390, h: 205 };
    const maxS = 10500;
    const yS = (v) => lp.t + (1 - v / maxS) * lp.h;
    [0, 2500, 5000, 7500, 10000].forEach((v) => {
      const y = yS(v);
      leftSvg += `<line x1="${lp.l}" y1="${y}" x2="${lp.l + lp.w}" y2="${y}" stroke="rgba(17,19,24,0.08)" />`;
      leftSvg += `<text x="${lp.l - 8}" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono" font-size="10" fill="#6E7484">${(v / 1000).toFixed(1)}s</text>`;
    });

    ["rows", "tiled"].forEach((st, gi) => {
      const cx = lp.l + (gi === 0 ? lp.w * 0.27 : lp.w * 0.74);
      ["static", "dynamic", "guided"].forEach((sc, si) => {
        const item = DATA.omp_schedules_4096.find((x) => x.strategy === st && x.schedule === sc);
        const bw = 42, bx = cx + (si - 1) * (bw + 5) - bw / 2;
        const y = yS(item.ms), h = lp.t + lp.h - y;
        const tip = `<strong>OpenMP ${st} / ${sc} (12t)</strong><br>${fmtTime(item.ms)} &middot; ${item.gflops} GFLOPS`;
        leftSvg += `<rect x="${bx.toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${h.toFixed(1)}" rx="4" fill="${COLORS[sc]}" style="cursor:pointer" data-tip="${tip.replace(/"/g, "&quot;")}" />`;
        leftSvg += `<text x="${(bx + bw / 2).toFixed(1)}" y="${(y - 6).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono" font-size="10" font-weight="600" fill="#111318">${(item.ms / 1000).toFixed(2)}s</text>`;
      });
      leftSvg += `<text x="${cx}" y="${lp.t + lp.h + 20}" text-anchor="middle" font-family="JetBrains Mono" font-size="12" font-weight="600" fill="#111318">${st}</text>`;
    });

    // Right panel: Tile sizes (16, 32, 64)
    let rightSvg = `<text x="700" y="20" text-anchor="middle" font-family="Inter" font-size="13" font-weight="700" fill="#111318">CPU Tile Size Impact (tiled, static, 12t)</text>`;
    const rp = { l: 535, t: 44, w: 350, h: 205 };
    const maxT = 13000;
    const yT = (v) => rp.t + (1 - v / maxT) * rp.h;
    [0, 3000, 6000, 9000, 12000].forEach((v) => {
      const y = yT(v);
      rightSvg += `<line x1="${rp.l}" y1="${y}" x2="${rp.l + rp.w}" y2="${y}" stroke="rgba(17,19,24,0.08)" />`;
      rightSvg += `<text x="${rp.l - 8}" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono" font-size="10" fill="#6E7484">${(v / 1000).toFixed(0)}s</text>`;
    });

    DATA.omp_tiles_4096.forEach((item, idx) => {
      const cx = rp.l + (idx + 0.5) * (rp.w / 3);
      const bw = 64, bx = cx - bw / 2;
      const y = yT(item.ms), h = rp.t + rp.h - y;
      const col = item.tile === 64 ? COLORS.kernel : item.tile === 32 ? COLORS.omp : "#64748B";
      const tip = `<strong>OpenMP tiled / static / 12t / tile ${item.tile}</strong><br>${fmtTime(item.ms)} (${item.speedup}x vs seq) &middot; ${item.gflops} GFLOPS`;
      rightSvg += `<rect x="${bx.toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${h.toFixed(1)}" rx="5" fill="${col}" style="cursor:pointer" data-tip="${tip.replace(/"/g, "&quot;")}" />`;
      rightSvg += `<text x="${cx.toFixed(1)}" y="${(y - 6).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono" font-size="11" font-weight="600" fill="#111318">${(item.ms / 1000).toFixed(2)}s</text>`;
      rightSvg += `<text x="${cx.toFixed(1)}" y="${rp.t + rp.h + 20}" text-anchor="middle" font-family="JetBrains Mono" font-size="12" font-weight="600" fill="#111318">tile ${item.tile}</text>`;
    });

    const canvas = document.getElementById("chart-canvas");
    canvas.innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="OpenMP schedule and CPU tile size comparison">
        ${leftSvg}${rightSvg}
        <g transform="translate(115, 294)">
          <rect x="0" y="-8" width="10" height="9" rx="2" fill="${COLORS.static}" /><text x="15" y="0" font-family="Inter" font-size="11.5" fill="#111318">static</text>
          <rect x="82" y="-8" width="10" height="9" rx="2" fill="${COLORS.dynamic}" /><text x="97" y="0" font-family="Inter" font-size="11.5" fill="#111318">dynamic</text>
          <rect x="182" y="-8" width="10" height="9" rx="2" fill="${COLORS.guided}" /><text x="197" y="0" font-family="Inter" font-size="11.5" fill="#111318">guided</text>
        </g>
      </svg>
    `;
    bindPointTooltips(canvas);

    document.getElementById("chart-footer").innerHTML = `
      <div class="insight-chip"><strong>Balanced Dense Work</strong>Every row/tile performs identical FLOPs, so <code>static</code> wins for <code>tiled</code> (7.63 s) with minimal queue overhead.</div>
      <div class="insight-chip"><strong>Tile 64 Wins at N=4096</strong>6.85 s (<strong>72.9x</strong> vs seq, 20.05 GFLOPS) &mdash; 10% faster than tile 32 and 40% faster than tile 16.</div>
      <div class="insight-chip"><strong>Why Collapsed Was Skipped</strong><code>collapsed</code> keeps strided <code>i-j-k</code> access on <code>B</code>, stalling at 4.1&ndash;5.5x speedup at N=512&ndash;1024.</div>
    `;
  }

  function renderActiveChart() {
    if (chartState.tab === "scaling") renderScalingChart();
    else if (chartState.tab === "efficiency") renderEfficiencyChart();
    else if (chartState.tab === "blocks") renderBlocksChart();
    else renderSchedulesChart();
  }

  document.getElementById("chart-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    chartState.tab = btn.dataset.chart;
    document.querySelectorAll("#chart-tabs .seg-btn").forEach((b) => {
      const active = b.dataset.chart === chartState.tab;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    renderActiveChart();
  });

  document.getElementById("chart-subcontrols").addEventListener("click", (e) => {
    const btn = e.target.closest(".sub-pill");
    if (!btn) return;
    if (btn.dataset.smetric) chartState.scalingMetric = btn.dataset.smetric;
    if (btn.dataset.toggle2051) chartState.show2051 = !chartState.show2051;
    if (btn.dataset.effn) chartState.effN = Number(btn.dataset.effn);
    if (btn.dataset.bmetric) chartState.blockMetric = btn.dataset.bmetric;
    renderActiveChart();
  });

  // ==================== 5. NAV SCROLL SPY ====================
  const sections = document.querySelectorAll("main > section[id]");
  const navLinks = document.querySelectorAll(".nav-link");
  const spy = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        const id = entry.target.id;
        navLinks.forEach((a) => a.classList.toggle("active", a.dataset.section === id));
      }
    });
  }, { rootMargin: "-35% 0px -55% 0px" });
  sections.forEach((s) => spy.observe(s));

  // ==================== INIT ====================
  buildGrids();
  renderHero(4096);
  setSimMode("seq");
  document.getElementById("sim-play-btn").textContent = simState.playing ? "Pause" : "Play";
  setRaceSize(4096);
  renderActiveChart();
})();
