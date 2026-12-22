# Glacier.Clavier Empirical Benchmarks (`v1.3.0`)

All measurements below were recorded in `Release` configuration (`-c Release`, `.NET 10`) on physical hardware:
- **Workstation 1 (Windows 11 x64):** AMD Ryzen AI 9 HX 370 (12C/24T Zen 5 AVX-512), AMD Radeon 890M RDNA 3.5 APU, 31 GB RAM, `.NET 10.0.15` / `10.0.16`
- **Workstation 2 (Apple Silicon M6):** Apple M6 (12C: 2 Super + 4 Performance + 6 Efficiency, `AdvSimd.Arm64`), `32 GiB` Unified Memory, `macOS 27.3.0` (`Arm64`), `.NET 10.0.16` (`Glacier.Gpu 2.1.0`)

## Single-Thread Demo Shootout (`Glacier.Clavier.Demo`, `.NET 10.0.16`)

Measured across `3,000` warm inferences (`1,000` per primitive after `20` JIT warmup iterations) with `embeddingDim: 768`, `hiddenDim: 256`, and `8` candidate actions:

| Primitive | Payload Size | Mean Latency | Throughput | Notes |
| :--- | :---: | ---: | ---: | :--- |
| `Choice` (`Decide`) | `8 B` (`ClavierDecision`) | `97.4 us/op` (`0.097 ms`) | `10,266 decisions/s` | Jointly encodes `(state, candidateAction[i])` across 8 candidates |
| `Noul` (`Verify`) | `8 B` (`ClavierNoul`) | `12.3 us/op` (`0.012 ms`) | `81,500 verifications/s` | Binary hypothesis probability `[0, 1]` |
| `Score` (`Score`) | `8 B` (`ClavierScore`) | `11.5 us/op` (`0.011 ms`) | `87,125 ratings/s` | Bounded scalar `[min, max]` regression |

Unified memory probe on AMD Radeon 890M (`gfx1150`, 8 CUs, 12.14 GB addressable VRAM) during the same run:

- **Direct Host/GPU Zero-Copy Access:** `2.000 us` (`0 ns` PCIe staging penalty)
- **Sustained Unified Memory Bandwidth (`256 MB` buffer):** `30.78 GB/s` (`8.12 ms` turnaround)

## Ecosystem Baseline Report (`ECOSYSTEM_BENCHMARK_REPORT.md`, `.NET 10.0.15`)

Measured under the serialized ecosystem benchmark suite on the same workstation:

| Kernel / Path | Measured Result | Notes |
| :--- | ---: | :--- |
| `SimdKernels.Dot` (4-way FMA, `4096`-dim) | `0.49 us/op` | 4 independent vector accumulators + `TensorPrimitives` |
| `DecideBatch(64)` | `0.094 ms/batch` (`677,966 decisions/s`) | Single `_rwLock.EnterReadLock()` across the 64-sample batch |
| System-1 Policy Turnaround | `9.4 – 11.0 us` (`106k decisions/s`) | Choice / Noul / Score fast path |
| Direct Host/GPU APU Access Latency | `0.900 us` (`29.26 GB/s` @ `256 MB` in `8.54 ms`) | Zero-copy unified coherency |

## Apple Silicon M6 ARM64 NEON (`SimdKernels`, `v1.3.0`)

Measured in `Release` (`5` warmup / `40` timed iterations, `.NET 10.0.16` `Arm64`, `macOS 27.3.0`) using 4-way unrolled `AdvSimd.Arm64` `FusedMultiplyAdd` and `AddPairwiseScalar` reduction:

| Benchmark | Shape | Median (ms) | Mean (ms) | p95 (ms) | Compute Rate | Memory Bandwidth |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `simd_dot_4096` | `dim=4096 x 1024` | `0.8705` | `0.8737` | `0.8860` | **9.636 GFLOPS** | **38.55 GB/s** |
| `simd_sum_of_squares_4096` | `dim=4096 x 1024` | `0.8739` | `0.9013` | `0.9469` | **9.599 GFLOPS** | **19.20 GB/s** |

## Reproduce Locally

```powershell
dotnet run --project samples/Glacier.Clavier.Demo/Glacier.Clavier.Demo.csproj -c Release
```
