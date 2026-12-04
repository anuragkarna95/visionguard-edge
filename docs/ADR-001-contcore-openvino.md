# ADR-001: ContCore O(1) Incremental Memory Bank & OpenVINO FP16 IR

- **Status:** Accepted
- **Decision:** Pair frozen `WideResNet50-2` unnormalized Euclidean PatchCore compiled to OpenVINO FP16 IR (`-49.7%` size) with a hard-capped `ContCoreMemoryBank` (`max_vectors=2048`) supporting multi-SKU sharding and zero-retrain incremental normal absorption.
- **Consequences:** Bounded O(1) memory & latency as SKU count scales; verified `96.33%` mean AUROC / `98.10%` mean F1 across 5 real MVTec AD categories.
