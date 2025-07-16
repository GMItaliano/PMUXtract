
# How to Use

Before executing the extraction pipeline, the user must configure a YAML file and organize the profiling data according to a predefined structure. This configuration-driven design ensures that ExtractAI remains modular and adaptable to new workloads, sampling setups, or feature configurations.

## 1. Configure the YAML File

The framework is controlled via a `config.yaml` file that must reside in the same directory as the script `run_extractai.py`. This file contains two main sections: `Paths` and `ExtractAI`.

A sample configuration file is shown below:

```yaml
Paths:
  framework: False
  root_dir: /ExtractAI
  wrk_dir:  /ExtractAI/wrkdir/organized_results
  res_dir:  /ExtractAI/results

ExtractAI:
  clean_files: True
  use_expanded_feats: False
  use_complete_data: True
  corr_threshold: 0.9

  machine_learning:
    use_mi: False
    use_sfs: True
    mi_feats: 0
    sfs_feats: 7

  pca:
    use_pca: True
    pca_feats: 5
    pca_threshold: 0.9
    pca_ev_extract: 8
```

- If `wrk_dir` or `res_dir` is not defined, they default to `${root_dir}/wrkdir` and `${root_dir}/ExtractAI/results`.
- All paths must be absolute or relative to `root_dir`.

## 2. Organize the Input Data

The input data must follow a strict folder hierarchy inside the directory specified in `wrk_dir`. This layout ensures the framework can distinguish between benchmarks, sampling setups, and workloads:

```
wrk_dir/
└── benchmark/                             # e.g., mibench
    └── vm_profile/                        # e.g., linux_ps_1000_s_10000
        └── workload/                      # e.g., qsort-small, susan-large
            ├── interference_X.csv
            ├── interference_Y.csv
            ├── solo.csv
            └── ...
```

Where:
- `benchmark`: Describes the application domain (e.g., `mibench`). For synthetic loads or composed workloads, use a generic name like `synthetic`.
- `vm_profile`: Encodes the main VM, profiling frequency, and number of samples (e.g., `linux_ps_1000_s_10000` for 1kHz over 10,000 samples).
- `workload`: Name of the application run under interference (e.g., `qsort-small`).
- `.csv` files: Each file contains raw PMU data of each event under a different interference condition.

> All files must be in CSV format, with PMU events as columns and time samples as rows.

## 3. Run the Extraction Script

Once the data is in place and `config.yaml` is defined, execute:

```bash
python run_extractai.py
```

This will:
- Parse and validate the YAML configuration.
- Load and preprocess the profiling data.
- Apply correlation filtering and statistical augmentation.
- Run the feature selection pipeline (MI, SFS, or hybrid).
- Apply PCA and rank the most representative events.
- Export the selected Top-N events to the results directory.

No further manual configuration is required. All behavior is controlled via the YAML.
