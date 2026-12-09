# R124　两法排除 43 条

原查询 54.119743098714 nm、P95 零阈、原 102 个候选中心和两份冻结证书不变。两法在同一全阶库和 658 个 43–49 条原配额上，各完成 12 个逐轨键。强基线求完整有限最小值，比较法用原允许总损失减去另一轨下界后的单个门槛。独立回放原门槛、等号、严格超限、分枝和三套逐配额账本。 [Protocol](protocol.md) [Verification](verification.json)

| 方法 | 覆盖判定 | 原账本新增排除 | 43 条容限上界（nm，约） |
|---|---:|---:|---:|
| 完整有限搜索 | 118 | 16 | 53.978455613 |
| 单门槛判定 | 12 | 6 | 54.092732187 |

两法均严格排除全部 88 个 43 条配额。合并数量界为 [44, 50]，50 条沿用 R120 的实际原布局。44 条仅余 R89 的 16+28 与 17+27，上界分别约 54.442668317 和 54.202679619 nm。单门槛法在本轮更快得出同一个 43 条判定，完整法保留更强上界并多排除其它配额。独立重放完整法 5,012 个覆盖分枝和单门槛法 91 个覆盖分枝。下一问是，在这两个剩余 44 条配额上，直接最小化门槛以上见证的弦差超限，能否比优化支持的基线给出更强排除。 [Results](results.json) [Count frontier](verified-threshold-count-frontier.json)

既有暴露为 R39 的 18 次采集和 R55 的四次回放。新增支持 LP、实测、仿真采集、独立标定与原图重评分均为零。实际仪器容限与全模型 P95 符号仍待证。R01–R02 缺完整回执时标未核，R54 继续暂停。 [Exposure](exposure.json)

Elfving 研究最优观测分配，Ben-Tal 与 Nemirovski 研究鲁棒约束，Micchelli 等研究有限采样恢复。Ophus 等和 Nečas 等分别研究扫描漂移与整平误差。R124 衡量了给定 AFM 查询下，逐轨单门槛判定的证明成本和完整配额传播的收紧幅度。 [Elfving](https://doi.org/10.1214/aoms/1177729442) [Ben-Tal and Nemirovski](https://doi.org/10.1016/S0167-6377(99)00016-4) [Micchelli et al.](https://research.ibm.com/publications/the-optimal-recovery-of-smooth-functions) [Ophus et al.](https://doi.org/10.1016/j.ultramic.2015.12.002) [Nečas et al.](https://doi.org/10.1038/s41598-020-72171-8)
