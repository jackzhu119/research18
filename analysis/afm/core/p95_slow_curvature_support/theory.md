# 从原图三行导出慢轴曲率对偶

原图模型为 $Y_{ij}=H_{ij}+p_i(x_j)+e_{ij}$。对连续三个慢轴原始行取权 $v=(1,-2,1)$，沿快轴用 $w=(-1,3,-3,1)$ 作用于四个等距列。由于 $w$ 消去每行二次多项式，$D=\Delta_y^2\Delta_x^3$ 的观测里没有行基准。给定同一原步距 $h$ 和全视野 $|H_{yy}|\leq B_y$，每列的二阶差分不超过 $B_yh^2$。因此原误差必须服从
$$
 |D(Y-e)|\leq\|w\|_1 B_yh^2=8B_yh^2.
$$
这个必要条件不要求混合偏导界。若只从 $|H_{xx}|\leq B_x$ 推导同一组合，则上界为 $\|v\|_1(1.5 B_xm^2 h^2)=6 B_xm^2h^2$，其中 $m$ 是快轴列间隔的原像素数。选择使慢轴界严格更紧的最小 $m$。

对原读数方向 $a$，先用 R65 快轴乘数 $q_x$ 产生剩余权重 $a-D_x^Tq_x$。再对慢轴乘数 $q_y$ 计算
$$
 h(a)\leq\epsilon\|a-D_x^Tq_x-D_y^Tq_y\|_1
 +q_x^TD_xY+c_x\|q_x\|_1+q_y^TD_yY+c_y\|q_y\|_1.
$$
每个局部组合上的最优盒乘数由分数背包得到。先在相同三行带选取快轴不相交外接矩形，再选不相交慢轴带。两级递推求解这类可分打包的最优减幅。各慢轴块之间共享误差时应避免把作用重复相加。快慢两种证书可产生重叠，通过最终剩余权重合并后作一次安全传播。任意保存的乘数组合可直接复算。保留原快轴证书作为全部方向的回退。

有限点光滑恢复、确定性鲁棒约束、AFM 整平和异向坐标校正均已有原始工作。本轮把两个纯方向限写成不同规范无关原读数约束，在相同采样数下检验慢轴信息对固定环深分位数的增量。 [Micchelli et al.](https://research.ibm.com/publications/the-optimal-recovery-of-smooth-functions) [Ben-Tal and Nemirovski](https://www.sciencedirect.com/science/article/pii/S0167637799000164) [Nečas et al.](https://doi.org/10.1038/s41598-020-72171-8) [Ophus et al.](https://doi.org/10.1016/j.ultramic.2015.12.002)
