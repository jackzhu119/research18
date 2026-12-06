# R51 三探针投影的独立谱幅检验

[Review](review.md) 汇总资格、冻结方法、可核实的主结果和限制。[Exposure ledger](data_exposure_r51.csv) 保留全部原始采集编号。[Receipt](status.json) 记载本轮结果的校验值。

使用 [Zenodo 7004548](https://doi.org/10.5281/zenodo.7004548) 的原版 roundness_measurement_dataset.zip。round-50 的结果 JSON 作为已复核的输入摘要。使用 Python 3.12 和 NumPy 2。

```sh
sha256sum -c SHA256SUMS
mkdir -p out
python roundness_center_transfer.py roundness_measurement_dataset.zip protocol.md data_exposure_r51.csv ../round-50/results.json out
```
