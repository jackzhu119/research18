# R98　51 条约束下，按单删降幅选取优于几何覆盖

保留原两组各 112 点、每组两份证书、0.078791132 nm 门槛、原逐点盒、相邻差、横坡扩张和舍入项。两轨各留 27 和 24 条原三点约束。以 R97 降幅下界排序，与精确最小最大距离覆盖比较。复核时用严格小于实测覆盖距离的分段最短路排除更小覆盖值，并逐行回代 16 个支持 LP 的非负乘子、剩余盒与有理收缩见证。异号小对照零、一、全三点的损失分别为 1、3/4、15/32。 [Protocol](protocol.md) [Theory](theory.md) [Verification](verification.json)

| 112 点布局 | 按降幅选取容限（nm） | 几何覆盖容限（nm） | 降幅选取保留的增益 | 几何覆盖保留的增益 |
|---|---:|---:|---:|---:|
| 乘子选点 | 27.501506 | 9.649978 | 17.45% | 0.0214% |
| 等数覆盖 | 220.640125 | 20.348196 | 99.98% | 1.0731% |

增益保留比例等于相对零三点的容限增量除以全三点至零三点的容限差。两组区间均严格分离。四个半径区间的最大宽度约 $3.21\times10^{-9}$ nm。有理数复核覆盖 2,480 个双侧约束行和 848 个轨道见证位置。所有值来自同一仿真与冻结证书，原登记为 18 次采集和四次既有回放。51 条是本轮约束预算，实际标定量、全局最优子集和全模型 P95 符号仍待确定。 [Results](results.json) [Verification](verification.json) [Exposure](exposure.json)

Ophus 等研究异向扫描校正，Nečas 等量化整平偏差，Micchelli 等研究有限采样恢复，Ben-Tal 与 Nemirovski 研究鲁棒规划。R98 在同一 AFM 原参考位置上验证两种有限校准约束分配对环深证书的差别。唯一下一问是在同一 51 条预算下，联合优化能否改善单删排序的证书半径。 [Ophus et al.](https://doi.org/10.1016/j.ultramic.2015.12.002) [Nečas et al.](https://doi.org/10.1038/s41598-020-72171-8) [Micchelli et al.](https://research.ibm.com/publications/the-optimal-recovery-of-smooth-functions) [Ben-Tal and Nemirovski](https://doi.org/10.1016/S0167-6377(99)00016-4)
