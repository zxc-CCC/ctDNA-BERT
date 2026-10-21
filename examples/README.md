# Offline synthetic example

From the repository root, using a Python environment with the workflow dependencies:

```bash
python ctdna-bert demo --output-dir outputs/synthetic_smoke
```

The command creates its own small input data, a patient/library-disjoint split manifest and a tiny randomly initialized BERT configuration. The illustrative classes are `class_A=0` and `class_B=1`, without biological interpretation. It uses the repository BPE tokenizer. No model or data download is performed. Use a new output directory for each run.

From a source checkout, `python examples/run_smoke.py` calls the same example.

Expected outputs are:

- `datasets/train.arrow` and `datasets/eval.arrow`, each with 12 synthetic reads.
- `samples.json` with eight distinct sample/patient/library identities, four in each partition.
- `mlm/`, `tissue/` and `xenograft/` run directories, each recording two optimizer updates and saved checkpoints.
- `scores.csv` with 12 predictions on four evaluation samples. The selected synthetic class is `class_A`, index 0.
- `aggregation/sample_summary.csv` with four sample summaries.
- `attention/` with token, read-category and layer attention exports.
- `smoke_result.json` with `status: passed`, structural counts and elapsed time.

The example uses one Torch CPU thread and writes elapsed time to `smoke_result.json`. It checks read/sample counts, class mapping, probability ranges and completion status. Runtime and floating-point probabilities depend on the platform and installed numerical libraries.
