# Universal LoRA Hub — Controlled Production A/B Benchmark Report

Generated automatically by [`scripts/run_ab_benchmark.py`](../scripts/run_ab_benchmark.py).

## Executive A/B Scoreboard (Without vs. With `UniversalLoRAHub`)

| Production Scenario | Metric | Without Tool (Naive Stack) | With `UniversalLoRAHub` (`balanced`) | With `UniversalLoRAHub` (`strict_safe`) | Measured Improvement |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. 4-Step (`3+1`) Distilled Collision** | Parallel Velocity Drift | `0.6868` | **`0.1359`** | `0.0520` | **`-80.2%` drift** |
| **1. 4-Step (`3+1`) Distilled Collision** | Endpoint Trajectory Error | `0.1883` | **`0.0388`** | `0.0245` | **`-79.4%` error** |
| **1. 4-Step (`3+1`) Distilled Collision** | Concept Signal / Drift Ratio | `1.99×` | **`2.53×`** | — | **Cleaner concept fidelity** |
| **2. Heavy 8-LoRA Stack Blowout** | Combined Spectral Norm | `6.985` | **`3.715`** | `3.018` | **`1.88×` lower blowout** |
| **2. Heavy 8-LoRA Stack Blowout** | Activation Burnout (`>3σ`) | `14.47%` | **`0.25%`** | `0.23%` | **Matches clean base (`0.23%`)** |
| **3. MiniMax-H3 Outlier + Token-0 Sink** | Activation Transport MSE (`R²`) | `6.3149` (`R²=0.281`) | **`0.00459` (`R²=0.99948`)** | Rigid Procrustes: `6.1686` | **`1375.7×` lower MSE** |
| **4. Creator Control `3.0×` Push** | `3.0×` vs `1.0×` Output Punch | Nanny Clamp: `1.00×` (flat!) | **`3.00×` (linear!)** | `unleashed`: raw full scale | **Zero silent nanny clamping** |
| **5. 33B-Scale (`5376×5376`, 8 LoRAs)** | Working Memory / Speed | `7056 MiB` dense | **`84.0 MiB`** (`120.5 ms/layer`) | Pass 1: `0.43s` | **`84.0×` lower RAM** |
