# PMUXtract

PMUXtract is an offline research prototype for selecting PMU events from workload traces, developed for an MSc thesis. It summarizes event distributions, filters low-variance and correlated signals, selects statistical descriptors and ranks events with PCA. Selected events remain interpretable as original counter names.

## Quick start

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r Instructions/requirements.txt
cp config.yaml.example config.yaml
python run_pmuxtract.py
```

The example configuration reads the synthetic traces in `examples/clean_basicmath_small` and writes results under `results/`. These examples demonstrate the workflow and are not experimental measurements. To use your own data, set `Paths.wrk_dir` and `Paths.root_dir` in `config.yaml`. Output directories must not overlap input directories. Existing output directories are preserved, although files with the same generated names are replaced.

Each workload directory contains one CSV per scenario. The supported short names include `solo.csv`, `interf.csv` and `interf_cc_2_6.csv`, with optional size suffix such as `interf_cc_2_6-1024.csv`. Columns contain numeric PMU event samples. The same event columns must be available across scenarios. Input traces from separate profiling passes must be aligned before analysis.

The default configuration selects up to six events. The time-series PCA branch uses event-indexed loadings and optional descriptor-based workload impact. The workload-impact mode takes the Euclidean norm of retained event loadings, combines that value with selected descriptor summaries, and applies a softmax to obtain ranking weights. Event rankings are observational and depend on the input scenarios and settings. The current example is not a reproduction of thesis results.

See `Instructions/instructions.md` for background and configuration details. Some historical material may describe earlier algorithm versions.

## Related publication

This framework led to the following conference paper on PMUXtract, which integrates PMU profiling with the Bao static partitioning hypervisor and evaluates the approach on an Arm Cortex-A53 platform:

Gonçalo Moreira, Diogo Costa, João Sousa, Sandro Pinto, and Tiago Gomes. “PMUXtract: Intelligent PMU Feature Extraction in Static Partitioning Hypervisors.” In *Data Science and Artificial Intelligence (DSAI 2026)*, Communications in Computer and Information Science, vol. 3251, pp. 243–257. First published online 23 December 2026.

## License

This project is available under the [MIT License](LICENSE).
