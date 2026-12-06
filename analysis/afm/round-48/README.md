# R48 固定阶高的分段加权矩

[Review](review.md) 记录固定阶高的计算、两件标准、数值误差和所需成本。[Moment record](moments.npz) 和 [Scalar record](scalar_results.npz) 是实际计时的压缩档案。矩档案复现计算的舍入差在报告中逐图登记。校准网格、公共有效区和原始编号均随档。

用 Python 3.12、NumPy 2、SciPy 和 h5py 复算。

```sh
sha256sum -c SHA256SUMS
python -c 'from nist_step_moments import replay; print(replay("moments.npz"))'
```

完整比较使用 [NIST release v1.0.1](https://doi.org/10.18434/mds2-3116) 的两个阶高目录和发布元数据 `records.json`。在 `r47/` 放置 [R47 archive](https://drive.google.com/file/d/1SKdVrTpCbAkhoGX6_HGFOXAe2PoX2dpD/view) 的结果 JSON 和四个计算 CSV，将 [Receipt](r47_receipt.json) 复制成 `r47/status.json`。

```sh
mkdir -p out
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python nist_step_moments.py inputs r47 protocol.md out
```
