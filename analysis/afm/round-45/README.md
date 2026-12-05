# R45 NMM-1 撤针回访

[Review](review.md) 记录相邻回访高度重复性、同预算基线、错配检验和计量限制。使用 [Zenodo 7318734 v1](https://doi.org/10.5281/zenodo.7318734) 原档 `100_Zenodo.zip`，SHA-256 为 `56f2d3990b7bac093e7ad44827b3a6bc93405bd4dc10418f0e62d0f34316ac09`。随附 R43 结果锁定探针标定，R45 无需重新拟合。

用 Python 3.10 或更高版本和 NumPy 运行。

```sh
sha256sum -c SHA256SUMS
mkdir -p out
python long_term_revisit.py 100_Zenodo.zip r43_results.json protocol.md out
```

[Exposure register](data_exposure_r45.csv) 中 107 行为本轮新分析的原始回访，另 50 行标定已在先前轮次登记。两者都来自一台 NMM-1。
