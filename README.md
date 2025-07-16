# ExtractAI

## Overview

**ExtractAI** is a performance analysis and feature selection framework for embedded multicore platforms. It provides a structured methodology to identify, reduce, and prioritize PMU (Performance Monitoring Unit) events based on their relevance to performance interference in mixed-criticality systems. 

ExtractAI was developed to support performance analysis pipelines running atop Static Partitioning Hypervisors, such as Bao, and can operate independently of guest OSes. The framework combines hypervisor-level data collection, statistical feature augmentation, correlation-based filtering, and relevance-driven dimensionality reduction to output a compact, interpretable set of high-impact PMU events.

---

## Motivation

Modern embedded systems are increasingly composed of heterogeneous processing elements, consolidated into a single platform to meet strict SWaP-C constraints. In such systems, isolating performance-critical behavior becomes difficult due to shared resource interference (e.g., caches, memory bus, IOMMU). While PMUs offer visibility into hardware-level events, the sheer volume of available counters—and the correlations between them—make it impractical to identify meaningful signals manually.

**ExtractAI addresses this problem by:**
- Reducing the dimensionality of PMU traces without loss of relevance.
- Selecting only the most informative events for interference detection.
- Enabling scalable, platform-agnostic feature extraction pipelines.

The result is a reusable and extensible toolset for performance modeling, system optimization, and ML-based prediction pipelines in embedded systems.

---

## Key Components

### 📊 Hypervisor-Level PMU Profiling
- Implemented directly inside the Bao hypervisor.
- Collects PMU event traces from each CPU core using minimal overhead.
- Sampling frequency is user-defined (e.g., 1µs).
- Output includes timestamps, event values, and CPU identifiers.

### 🔍 Feature Extraction Pipeline
- Parses and organizes raw profiling data by scenario, frequency, and period.
- Discards null events and augments remaining counters with statistical descriptors (e.g., standard deviation, kurtosis, skewness).
- Uses a correlation matrix to eliminate redundant features.

### 🧠 Feature Selection Strategies
- **MI-only**: Ranks features by their mutual information with a performance metric.
- **SFS-only**: Applies a model-based forward selection procedure (e.g., decision tree regressor).
- **Hybrid**: Combines MI for pruning and SFS for refined selection.

### 📐 PCA-Based Ranking
- PCA reduces the feature space and highlights key patterns.
- Euclidean distance in PC space is used to rank events by contribution.
- Final Top-N selection reflects events most sensitive to interference.

---

## Example Use Cases

- Identifying dominant interference sources in cache- and memory-bound workloads.
- Generating reduced input sets for ML-based performance prediction.
- Automating event selection in real-time monitoring pipelines.

---

### 📦 Installation

```bash
git clone https://github.com/<your-username>/extractai.git
cd ExtractAI
```
Before running the framework, navigate to the Instructions/ directory and consult the instructions.md file for detailed guidance on configuring the environment and organizing the input data
```bash
cd Instructions
less instructions.md
```
Make sure to prepare the config.yaml file and structure your profiling data accordingly before proceeding.

