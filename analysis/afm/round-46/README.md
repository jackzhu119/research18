# R46 光学纵扫的固定校准迁移

[Review](review.md) 记录固定比较、采集分母、结果、不确定性和决策。[Acquisitions](acquisitions.csv) 登记 861 个公开原始编号、原文件校验值和可用拟合中心数。较低调制度记录保留在原分母。

复算使用 [NIST mds2-3116 v1.0.1](https://doi.org/10.18434/mds2-3116)。在输入目录内保存 [Release metadata](https://data.nist.gov/rmm/records/mds2-3116) 为 `records.json`，并依照发布目录结构放置两个 `frequencies15.pickle` 和 [Raw audit](raw_audit.csv) 列出的 18 个原始文件。发布清单和所有输入的 SHA-256 由程序核对。缓存是作者每条干涉图的拟合记录。

用 Python 3.12、NumPy 2、SciPy 和 h5py 运行。

```sh
sha256sum -c SHA256SUMS
mkdir -p out
python nist_scan_transfer.py inputs protocol.md out
```
