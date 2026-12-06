# R50 原生时间、分组和光学参考的可转移性

[Review](review.md) 汇总资格、冻结方法、可核实的主结果和限制。[Exposure ledger](data_exposure_r50.csv) 保留全部原始采集编号。[Receipt](status.json) 记载本轮结果的校验值。

使用 [Zenodo 7297897](https://doi.org/10.5281/zenodo.7297897) 的原版 raw_data.zip。round-49 的结果 JSON 作为已复核的输入摘要。使用 Python 3.12 和 NumPy 2。

```sh
sha256sum -c SHA256SUMS
mkdir -p out
python roundness_reference_audit.py raw_data.zip protocol.md data_exposure_r50.csv ../round-49/results.json out
```
