# Quickstart

Follow [dataset acquisition and hashes](DATASETS.md) and the [task-specific commands](PUBLICATION_WORKFLOWS.md).

```bash
sha256sum -c SHA256SUMS
conda env create -f environment.yml
conda activate matformer-dr
CUDA_VISIBLE_DEVICES='' python -B tests/publication_fixtures.py
```

This check verifies the public model facade, gradient and identity handling on small CPU fixtures. Use --check on the supported training and evaluation commands to validate local data and checkpoint bindings before a real run.
