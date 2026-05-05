# Local Data

This directory is for local benchmark data only. Downloaded I2EBench archives, extracted images, metadata, and subset JSONL files are not committed to git.

Run:

```bash
bash scripts/download_i2ebench.sh
python scripts/prepare_i2ebench_subset.py --root data/i2ebench --make-defaults
```
