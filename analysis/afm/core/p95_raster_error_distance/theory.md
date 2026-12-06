# 在原读数盒内对原图误差作分量归因

令原图误差为 $e$，已知的模拟原图误差为 $e_0\in\{-\epsilon,0,\epsilon\}^n$，$\epsilon=0.2$ nm。原图盒和待优化距离给出 $|e_i|\leq\epsilon$ 且 $|e_i-e_{0i}|\leq\rho$。所有参考误差仍使用原限与原离格包络。

给原读数方向 $a=(a_N,a_R)$ 和 R65 某个已存档四点对偶 $q$，写 $v=a_N-D^Tq$ 及 $K(q)=c\|q\|_1+q^TDY$。附加盒的支持可直接求和

$$
h(a;\rho)\leq K(q)+\sum_{j}|a_{Rj}|r_{Rj}
+v^Te_0+\sum_i |v_i|\min\{\rho,\epsilon-\operatorname{sgn}(v_i)e_{0i}\}.
$$

当 $e_{0i}=0$ 和 $v_i\ne 0$ 时，相应余量是 $\epsilon$。当初始误差与有符号方向相反时，余量是 $2\epsilon$。同向饱和的余量是零。将前两组绝对权重和写为 $\alpha,\beta$，在 $0\leq\rho\leq 2\epsilon$ 上，支持可写为两个仿射上界的较小者。二者斜率分别为 $\alpha+\beta$ 与 $\beta$，后一截距增加 $\epsilon\alpha$。$q=0$ 给原盒在固定距离下的精确支持。非零 $q$ 给加入原四点曲率条件的外界。

以原重构中心 $\hat d$ 写候选孔径向量 $d$。对每个固定方向和两种符号，$a$ 对应 $\hat d-d$。两截仿射约束皆可直接写为对 $d$ 与 $\rho$ 的线性不等式。用每秩至多 $k-1$ 个读数越过上包变量 $t_k$ 保证 $t_k$ 不低于第 $k$ 大。第七与第六大统计量按原 0.35/0.65 权重传播。加约束 $0.35t_7+0.65t_6\leq0$ 后最小化 $\rho$。物理可行集的每个非正表面均映入该排序放松。它的最小值、有效优化下界或逐孔径直接证书可给出物理非正所需偏离的下界。超过计算时限时单独标记可核下界、放松候选和未闭合差距。

有限点光滑恢复和确定性鲁棒约束提供近邻数学工具。异向校正及逐行整平研究提供仪器背景。本轮保留原观测而拆分原图与参考误差，检验由一个指定误差分量引发的分位数变号最低代价，并将已知局部反例与全视野必要条件分开。 [Micchelli et al.](https://research.ibm.com/publications/the-optimal-recovery-of-smooth-functions) [Ben-Tal and Nemirovski](https://www.sciencedirect.com/science/article/pii/S0167637799000164) [Nečas et al.](https://doi.org/10.1038/s41598-020-72171-8) [Ophus et al.](https://doi.org/10.1016/j.ultramic.2015.12.002)
