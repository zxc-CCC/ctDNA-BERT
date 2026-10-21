# Reference runtime

The reference Linux runtime uses the following versions:

| Component | Version |
| --- | --- |
| Python | 3.9.25 |
| PyTorch | 1.13.0+cu116 |
| CUDA build reported by PyTorch | 11.6 |
| Transformers | 4.41.1 |
| tokenizers | 0.19.1 |
| NumPy | 1.26.4 |
| pandas | 2.3.2 |
| SciPy | 1.13.1 |
| scikit-learn | 1.6.1 |
| datasets | 3.3.2 |
| PyArrow | 19.0.0 |
| pysam | 0.23.3 |
| safetensors | 0.6.2 |
| Accelerate | 0.34.2 |
| huggingface-hub | 0.34.4 |

`requirements.txt` lists supported workflow dependencies. `requirements-testing.txt` pins the Python 3.9 reference dependencies and test tools. Use an existing Python environment containing the dependencies required by the selected workflow. On macOS, use the platform-native PyTorch 1.13.0 build. Linux CUDA execution requires the CUDA 11.6 build and a compatible NVIDIA driver; see the [PyTorch version guide](https://pytorch.org/get-started/previous-versions/).

Use safetensors with the reference runtime. Bin-only inputs are rejected before registration under PyTorch <2.6. The project does not bypass safe-loading restrictions. Directory and single-file registration preserve weight bytes and the saved class mapping.

The source interface supports Python >=3.9. Model workflows require Transformers 4.41.1 and tokenizers 0.19.x. NumPy is constrained below 2 for compatibility with the PyTorch 1.13 runtime.

PyArrow is constrained below 26 to retain NumPy 1.x compatibility. [PyArrow 26 requires NumPy 2.x](https://arrow.apache.org/blog/2026/10/08/26.0.0-release/). The reference environment remains on PyArrow 19.0.0.

Samtools is a separate executable required by the BAM mixture workflow. The reference version is samtools 1.24. Its version is recorded by each mixing run.
