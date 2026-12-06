# R53 物理标记资格修订及外部对照

[Review](review.md) 记载结论、真实分母和限制。[Protocol](protocol.md) 记载冻结规则。[Receipt](status.json) 用于核对结果。

Python 3.12 和 NumPy 2。复算从原作者的 [Zenodo 7004548](https://doi.org/10.5281/zenodo.7004548) 获取 roundness_measurement_dataset.zip，与有关轮次共同解压为同一父目录下的 round-51、round-52 和 round-53。

```sh
sha256sum -c SHA256SUMS
mkdir -p out
PYTHONPATH=../round-51:../round-52 python roundness_tape_marker_transfer.py roundness_measurement_dataset.zip protocol.md data_exposure_r53.csv ../round-51 ../round-52 out
```
