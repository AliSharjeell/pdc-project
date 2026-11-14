# Person C — shared benchmarking

| File | Purpose |
| --- | --- |
| `runner.cpp` | One program: sequential + OpenMP (+ CUDA when built with `PDC_WITH_CUDA`), shared inputs, shared check, CSV |
| `build.ps1` / `build.sh` | CPU-only build (any PC, no GPU): `build/shared-check`, `build/benchmark` |
| `build-cuda.ps1` | CUDA build, **RTX 3060 machine only**: `build/benchmark-cuda.exe` |
| `run-final.ps1` | The agreed final measurement protocol in one command |
| `plot.py` | CSV -> figures + `summary.md` (`pip install -r benchmarks/requirements.txt`) |
| `../tests/shared/` | `inputs.hpp` (generator), `verify.hpp` (check rule), `check.cpp` (19,564 checks) |

Quick start (PowerShell, repo root):

```powershell
.\benchmarks\build.ps1
.\build\shared-check.exe
.\build\benchmark.exe --sizes=128,256,512 --repeats=5 --label=my-laptop
python benchmarks\plot.py --machine my-laptop
```

Full documentation: [docs/person-c/README.md](../docs/person-c/README.md).
