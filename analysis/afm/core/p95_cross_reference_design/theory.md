# 交叉高度对比如何在原读数上增加一个约束

四个等长正交臂端的均值减中心高度给出对比 $q$。权重消去常数和任意平面。设两臂为 $v,w$，满足 $v v^\mathsf T+w w^\mathsf T = R^2 I$。对任意二次表面，交叉响应为 $R^2$ 乘其 Hessian 迹的四分之一。R56 实际垂线构造留下一个调和二次模态，其 Hessian 迹为零。交叉对比可使用已核参考和原图观测的同一线性重建。原离格误差仍按 R57 Peano 上界传播。五点自身共定位于原格，无新增离格转移项。

令 $e$ 表示原逐点读数误差及合并后的离格误差，$|e_j|\le r_j$。写原图参考估计为 $\hat q=q+b^\mathsf T e$，新增直接对比为 $m=q+\nu$，其中 $|\nu|\le E=0.20$ nm。给定 $m$ 时，任意兼容表面满足 $|b^\mathsf T e-(\hat q-m)|\le E$。在同一真实模拟面对新误差取最坏情形，相容集的并集在该对比上化为半宽 $2E$、中心 $\hat q-q_0$ 的带。额外的五点误差彼此可相关。最坏界不依赖重复观测的统计独立性。

对于原读数方向 $a$，设 R70 已有两个曲率乘数，记从 $a$ 减去它们以后剩余的权重为 $z$，曲率乘数产生的原读数已知代价为 $K$。新有向支持的安全上界为
$$
 K+\sum_j r_j |z_j-\lambda b_j|+\lambda(\hat q-q_0)+|\lambda|w,
$$
其中 $w$ 在名义和最坏情形分别取 $E$、$2E$。同一个原误差对两个估计的影响在绝对值内合并。该表达式对 $\lambda$ 凸，拐点为 $0$ 与 $z_j/b_j$，可由加权分位数求最小。原盒及原快慢轴证书均作安全回退。在新读数未知时使用零中心倾斜的最小半宽选址，避免用已知模拟终点选择新增位置。优化仍只在冻结方向和有限位置上进行。

Micchelli 等研究有限点光滑恢复，Ben-Tal 与 Nemirovski 给出鲁棒约束的确定性框架。Nečas 等研究 AFM 整平对粗糙度的影响，Ophus 等研究异向扫线的位姿误差。本轮把一个可消去平面和原共同调和模态的局部几何读数，嵌入同一环深分位数的有向误差证书，直接检验增加五点的符号辨别力。 [Micchelli et al.](https://research.ibm.com/publications/the-optimal-recovery-of-smooth-functions) [Ben-Tal and Nemirovski](https://www.sciencedirect.com/science/article/pii/S0167637799000164) [Nečas et al.](https://doi.org/10.1038/s41598-020-72171-8) [Ophus et al.](https://doi.org/10.1016/j.ultramic.2015.12.002)
