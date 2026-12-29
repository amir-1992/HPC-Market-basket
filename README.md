# HPC-Market-basket
Testbed & Build Environment

All binaries were compiled and benchmarked on the following configuration:

Operating System: Windows 10 (AMD64, Build 19041)

CPU: Intel Core i5-6500 @ 3.20GHz (4 Physical / 4 Logical Cores)

GPU: NVIDIA GeForce GT 730

C++ Compiler: MSVC (cl, Visual Studio 2019 Enterprise via VsDevCmd.bat) with C++17, OpenMP, and AVX2

MPI: Microsoft MPI (MS-MPI SDK & Runtime)

CUDA: NVIDIA CUDA Toolkit v11.4 (nvcc)

Python: Python 3.8.1 (mlxtend, pandas, numpy)

Execution & Verification

Pre-compiled Binaries: All eight Windows executables (apriori_*.exe, fp_growth_*.exe) are available in the build/ directory.

Run Pipeline: Execute run_all.bat (or python run_all_tasks.py) to run the automated build, benchmarking, and verification suite. Refer to RUN_ALL.md for additional execution details.

Results (results/):

Correctness: All 8 implementations are validated against mlxtend on dataset D1 (verify_D1/) and cross-verified on dataset D5 (verify_D5/, d5_per_k_counts.csv).

Benchmarks: Runtime metrics and environment details are recorded in benchmark_results.csv and system_specs.txt.
