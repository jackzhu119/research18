# R47 实物台阶返程计量

[Review](review.md) 记录两件标准、19 个匹配台位对、304 张评分图和完整的 368 张分母。[Acquisitions](acquisitions.csv) 给出原始文件名、摘要、原始时间和资格。[Calibration curve](calibration_curve.csv) 给出可复用的冻结长扫曲线。其标称坐标以扫描顶部为原点。

用 [NIST v1.0.1](https://doi.org/10.18434/mds2-3116) 复算。在输入目录保存 [Release metadata](https://data.nist.gov/rmm/records/mds2-3116) 为 `records.json`，按发布目录放置两种台阶的 368 张 DATX、长扫的 `frequencies15.pickle` 和 R46 的九张长扫原始 SWLX 抽核件。R46 抽核件名单见 [Previous archive](../round-46/raw_audit.csv)。随附的 R46 结果为校准指纹。

在 Python 3.12、NumPy 2、SciPy 和 h5py 下运行。

```sh
sha256sum -c SHA256SUMS
mkdir -p out
python nist_step_return.py inputs r46_results.json protocol.md out
```
