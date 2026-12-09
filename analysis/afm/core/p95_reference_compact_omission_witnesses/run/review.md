# R122　40 条被排除，配额单调性进一步排除 41 条

原查询为 54.119743098714 nm。40 条原 82 个配额中，R121 留下 R89 的 15+25。R122 两法的共同起点包含 R121 的断点库及 R106、R105 的 2,656 条已核短见证。合并后，两轨有限最小损失分别约为 0.000229942264 和 0.000323161942，有理和约 0.000553104206，严格超过原允许损失 0.000471569082。15+25 的容限上界约为 46.141752914 nm。合并其余 81 个配额，40 条全域上界约为 54.046549786 nm。 [Protocol](protocol.md) [Results](results.json)

独立回放两法 40 个覆盖判定，含 16 次拒绝和 2,756 个覆盖分支记录。16 个拒绝门槛的相应纯单点与双点图均有合法遗漏集。共同库中较高阶的超限集合参与了严格排除。两法在第一次搜索均达到预设停止条件，辅助和实际支持 LP 都是零。恰省两点与恰省三点的增量比较仍未决。原程序按预注册规则给出 [41, 50]。 [Verification](verification.json)

复核时按原嵌套校准约束传播这两个逐轨下界，逐项排除 41 条的 84 个配额。41 条全域上界约为 52.165300438 nm，严格低于原查询。原 102 个候选中心和两份冻结证书下，最少条数的严格范围收为 [42, 50]。50 条的可达证据沿用 R120。下一问是，用同一批证据和同一搜索预算，把较高阶超限集纳入覆盖能否排除 42 条及以上的剩余配额。 [Count frontier](verified-compact-count-frontier.json) [41-allocation proof](verified-41-allocation-propagation.json)

既有暴露为 R39 的 18 次采集和 R55 的四次回放，新增实测、仿真采集、独立标定与原图重评分均为零。实际仪器误差和全模型 P95 符号仍待证。R01–R02 缺完整回执时标未核，R54 圆度仪继续暂停。 [Exposure](exposure.json)

Elfving 的最优观测分配、Ben-Tal 与 Nemirovski 的鲁棒约束、Micchelli 等的有限采样恢复构成理论比较。Ophus 等和 Nečas 等分别研究正交扫描漂移校正和整平偏差。R122 在固定 AFM 原坐标、误差盒和查询下，合并短与高阶超限集合，给出两方向全配额的校准数量下界。 [Elfving](https://doi.org/10.1214/aoms/1177729442) [Ben-Tal and Nemirovski](https://doi.org/10.1016/S0167-6377(99)00016-4) [Micchelli et al.](https://research.ibm.com/publications/the-optimal-recovery-of-smooth-functions) [Ophus et al.](https://doi.org/10.1016/j.ultramic.2015.12.002) [Nečas et al.](https://doi.org/10.1038/s41598-020-72171-8)
