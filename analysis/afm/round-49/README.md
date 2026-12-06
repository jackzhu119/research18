# R49 XL-80 压电标定的同档留出检验

[Review](review.md) 含可核验命题、方法、逐档误差及敏感性。Excel 兼容的 CSV 依次保留 [原始采集](records.csv)、[平台窗口](steps.csv) 和 [同档留出](holdout.csv)。[数据暴露登记](data_exposure_r49.csv) 保留此次公开档案的 192 个原始编号及其角色。

从 [Zenodo archive](https://doi.org/10.5281/zenodo.7297897) 获取作者的 `raw_data.zip`。程序校验发布档案 SHA-256 和 MD5。复算使用 Python 3.12 和 NumPy 2。

```sh
sha256sum -c SHA256SUMS
mkdir -p out
python xl80_depth_transfer.py raw_data.zip protocol.md data_exposure_r49.csv out
```
