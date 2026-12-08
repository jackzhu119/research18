# R107　同时省略时的有符号可行量

全校准向量为 $u^0$。原 R97 中心 $j$ 的扰动 $v_j$ 是 Dirichlet 折线增量，除中心 $j$ 外，每个原三点弦差对 $v_j$ 的响应为零。对任何省略集 $O$ 令 $u(O)=u^0+\sum_{j\in O}\alpha_j v_j$，其中 $0\le\alpha_j\le1$ 且 $|O|=p=n-k$。未省略的三点约束逐条原样保持，端点为零。

对原有符号盒或相邻差行 $a_\ell^T u\le b_\ell$，定义 $c_{\ell j}=a_\ell^T v_j$，$s_\ell=b_\ell-a_\ell^Tu^0$。逐行约束是 $\operatorname{Top}_p(c_{\ell j}\alpha_j)\le s_\ell$。这里 $\operatorname{Top}_p$ 为最大的 $p$ 项之和，允许负项。强基线用 $\sum_j\max(c_{\ell j},0)\alpha_j\le s_\ell$，覆盖任何大小的省略集。原损失保证可加上 $g_j\alpha_j$ 的最小 $p$ 项之和，其中 $g_j=-w^Tv_j\ge0$。

利用 $\operatorname{Top}_r(z)=\min_t(rt+\sum_i(z_i-t)_+)$ 构造两个 LP。每个处于数值范围的幅度转为有理数后，用原行最大成分和与余量之比向零同缩。重新排列有理增量给最小省略损失，并与 R106 同配额取大。原全校准、横坡及舍入和两轨可独立相加的条件保持。全局上界从全部两证书分配的半径上端取最大。对偶选点或真实图像最优性不由这一组受限误差方向推出。
