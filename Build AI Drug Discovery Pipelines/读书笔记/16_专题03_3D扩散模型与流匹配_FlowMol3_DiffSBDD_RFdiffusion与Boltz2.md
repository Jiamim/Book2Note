# 专题三：三维扩散模型与流匹配实战——FlowMol3、DiffSBDD、RFdiffusion 与 Boltz-2

> **核心脉络**：本专题聚焦现代三维生成式药物与蛋白质设计的核心引擎——**迭代式去噪生成（扩散模型 DDPM/DDIM 与条件流匹配 Conditional Flow Matching, CFM）**。首先剖析直接坐标解码器在三维全原子几何约束下难以中途纠错的瓶颈，并审计主流开源三维生成与共折叠工具的**代码与权重双轨授权合规边界**；随后从零构建二维非凸双月分布对照实验，严格区分数学洁净边界（$t=0, \bar{\alpha}_0 \equiv 1$）与零基数组索引、推导余弦调度单步 $\beta_t$ 截断、DDIM $\eta$-插值与直线条件流匹配，在**受控四臂采样器设置下**对比流匹配与扩散噪声预测参数化的少步采样表现（并定量揭示余弦终端 $\bar{\alpha}_T$ 对 $\hat{\mathbf{x}}_0$ 反解高达 4,058 倍的误差放大效应）；进而将该数学框架推向真实三维生物分子世界——用 **FlowMol3**（$SE(3)$ 零质心连续 ODE + 离散化学键连续时间马尔可夫链 CTMC）开展 12 个配对种子的探索性步数扫描（50 步达 12/12 化学合法，精确 95% 下界 73.5%）与 UFF 构象张力能诊断（中位数 $8.18\text{ kcal/mol} \approx 13.8\,RT$）；用 **DiffSBDD** 在人源腺苷 $\text{A}_{2\text{A}}$ GPCR 受体（`3RFM`）口袋内完成一模三用（从头生成、免重训演化优化 QED $0.54 \to 0.72$、嘌呤母核固定局部修复 Inpainting），剖析“100% 分子图合法 vs. 134.5 kcal/mol 内部高张力”的物理反差及独立 **DiffDock-L 盲重对接交叉检验**；用 **RFdiffusion $\to$ ProteinMPNN $\to$ ESMFold** 走通从头蛋白质骨架设计的模型自洽可设计性筛选（23/24 满足 $\text{scRMSD} < 2.0\,\text{\AA}$）；最后用 **Boltz-2** 全原子共折叠与双头亲和力信号完成从生成洪流到湿实验优先级分诊（Triage）的端到端受控盲评。

---

> **实验范围与复现契约**：本专题内联 Python 代码提供二维分布采样器受控对照与三维分子化学/力场质检的独立可运行实现；而针对大型三维生成与共折叠模型（FlowMol3、DiffSBDD、RFdiffusion、Boltz-2 及托管推理服务）汇报的定量指标、图表与硬件耗时，对应固定预训练检查点、输入结构、随机种子与软件环境下的历史基准记录——完整复现须对齐相同的模型权重版本与推理配置，不可将轻量局部质检函数运行通过等同于大型模型全流程已重新采样复现。

## 专题知识体系导览

1. **三维生成架构与授权范围（16.1 节）**：直接坐标解码与迭代精炼的不同几何约束；VAE 解码器也可以自回归或迭代；9 款工具的历史代码、权重及服务许可备注。
2. **扩散模型（DDPM & DDIM）从零实现与步数瓶颈（16.2 节）**：前向闭合跳步加噪公式、余弦噪声调度（Cosine Schedule）单步 $\beta_t$ 截断防 `0/0 = NaN` 机制、简单噪声回归目标 $\mathcal{L}_{\text{DDPM}}$、同权重解耦切换随机祖先采样与确定性/插值 **DDIM（旋钮 $\eta \in [0,1]$）**，以及削减步数时的能量距离崩塌。
3. **条件流匹配（CFM）与受控归因消融（16.3 节）**：直线条件路径 $\mathbf{x}_t=(1-t)\mathbf{x}_0+t\mathbf{x}_1$、条件速度与边际速度的区别、欧拉 ODE 采样、四采样器和 $\eta$ 扫描，以及有限数据记忆与泛化的条件边界。
4. **无条件三维类药小分子生成：FlowMol3（16.4 节）**：连续坐标 $SE(3)$ 等变零质心 ODE + 离散原子/电荷/键级 **连续时间马尔可夫链（CTMC）** 共享时钟锁步演化、自条件化与虚拟填充原子技巧、全原子显式氢剥离与伪手性清理铁律、**本例 12 种子中的 50 步配置**、PoseBusters / UFF 构象张力能 / REOS 警报体检，以及嵌套参考集合下最近邻相似度的单调性。
5. **靶点口袋条件三维设计：DiffSBDD 一模三用与盲重对接检验（16.5 节）**：冻结刚性口袋 + 配体 $SE(3)$ 等变图去噪、腺苷 $\text{A}_{2\text{A}}$ GPCR（`3RFM`）口袋案例（是否分布外需核对训练集）、**100% 二维拓扑合法 vs. 134.5 kcal/mol 三维内张力反差**、单权重免重训三大工作流（从头生成、演化属性优化、嘌呤母核固定 Inpainting 与三维键级重感知机制），以及 **DiffDock-L 独立盲重对接揭示的镜像物理失效模式**。
6. **基于结构设计的镜像方向：RFdiffusion 蛋白质从头设计（16.6 节）**：“给锁配钥匙” vs. “给钥匙造锁（RFdiffusionAA / RFdiffusion3）”、Contig 拓扑语法精解、**RFdiffusion $\to$ ProteinMPNN $\to$ ESMFold 自洽可设计性测试（$\text{scRMSD} < 2.0\,\text{\AA}, \text{pLDDT} > 70$）** 与 60–150 残基尺度扩展规律。
7. **从生成洪流到湿实验分诊：Boltz-2 多模态连接器（16.7 节）**：预计算深层 MSA 注入、结构界面置信度（`ipTM`）与结合亲和力的不同含义、**二分类与连续头联合使用、门槛由验证集标定**，以及 7 配体 $\times$ 双独立实现（本地 GPU vs. 云端微服务，Spearman $\rho = 0.964$）受控盲评。

---

## 16.1 从潜空间单步跳跃到噪声迭代精炼

### 16.1.1 潜空间单步解码在三维全原子世界的几何困境
VAE 是潜变量建模框架，解码器可以是单次前向、序列自回归或迭代图组装；HierVAE 本身采用层次自回归解码，不能统称为“一步生成”。直接输出三维坐标的解码器可能难以同时满足键长、手性和排斥约束，多步生成则提供逐次修正的机会。几何合法性仍取决于表示、目标和采样，迭代次数本身不保证正确。

**扩散模型（Diffusion）与流匹配（Flow Matching）**改写了生成范式：从纯随机高斯原子云出发，经数十步微小的**迭代精炼（Iterative Refinement）**，学习全局或局部条件下的坐标/化学状态更新，将无序噪声逐步雕塑为三维立体化学自洽的分子或蛋白质结构：

![图 16.1：从潜空间单步解码（左）到多步去噪/直线流匹配迭代精炼（中）再到三维无条件与口袋条件分子设计（右）的技术演进路线](images/book_pdf/p1117_img1_oid37179.png)

### 16.1.2 工业界落地第一道红线：源代码许可证 $\neq$ 预训练权重许可证！
在企业研发管线中集成三维生成与共折叠工具前，必须独立核查**源代码授权（Code License）**与**预训练模型权重 / 云服务条款（Weights / Service License）**——**代码采用宽松 MIT 协议绝不意味着配套预训练权重也可免费商用**！

> **许可证核查范围**：下表汇总各工具公开分发渠道的历史授权备注，不构成替代法务审查的实时授权结论。生产环境集成前须同步锁定代码仓库提交哈希、预训练权重发布页声明及托管服务协议条款——切记训练数据集、开源代码与衍生预训练权重的许可边界彼此独立，不能相互推定。

| 工具 / 模型 | 核心任务定位 | 代码许可证 | **预训练权重 / 服务授权条款** | 典型推理耗时参考 |
| :--- | :--- | :---: | :--- | :--- |
| **FlowMol3** | 无条件三维类药小分子生成 | MIT | **未明确声明（UNSTATED，默认保留权利，商用前须获授权！）** | CPU 全步数扫描约 20 分钟 |
| **DiffSBDD** | 靶点口袋条件三维配体生成 | MIT | **CC-BY-4.0**（公开权重发布页记录；CrossDocked 训练数据与仓库许可须分别核对） | CPU 生成 20 个配体约 286 秒 |
| **RFdiffusion** | 蛋白质三维主链从头生成 | BSD | **BSD（公开仓库渠道记录；商用前仍须核对具体权重分发声明）** | A100 生成 24 条主链约 887 秒 |
| **ProteinMPNN** | 蛋白质逆折叠序列设计 | MIT | MIT（开源权重直接可用） | A100 逆折叠+重折叠 24 条共 79 秒 |
| **ESMFold** | 单序列蛋白质三维折叠 | MIT | MIT | 同上 |
| **Boltz-2（本地开源）** | 全原子共折叠 + 双头结合亲和力 | MIT | **MIT（学术与商业生产均可自由本地部署）** | A100 含预计算 MSA 单复合物约 161 秒 |
| **Boltz-2（云端微服务）** | 托管共折叠与亲和力 API | REST 接口 | **云平台专用服务条款（免费试用层仅限内部评估，禁用于训练衍生模型）** | 云端 7 配体共约 237 秒 |
| **DiffDock（本地开源）** | 扩散盲式分子对接 | MIT | MIT（原始开源权重） | GPU 秒级单配体 |
| **DiffDock-L（云端微服务）** | 托管盲式重对接验证 | REST 接口 | **云平台专有条款（且运行在扩展库重训的独立权重上，与开源版权重不同）** | 云端 20 配体 $\times 10$ 姿态共 29 秒 |

---

## 16.2 扩散模型（DDPM & DDIM）：学习逆转噪声之箭

为了透明解剖迭代去噪的每一个数学齿轮，我们在二维平面构造非凸多模态基准分布——**零均值单位方差标准化的双月分布（Two Moons）** 作为目标分布 $p_{\text{data}}$，以二维标准高斯分布 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 作为噪声源。

### 16.2.1 前向闭合加噪公式与余弦调度 $\beta_t$ 截断防 `NaN` 机制
给定干净样本 $\mathbf{x}_0 \sim p_{\text{data}}$，设单步噪声方差为 $\beta_t \in (0, 1)$，单步信号保留率 $\alpha_t = 1 - \beta_t$，累积信号保留率 $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$（$t = 1, \dots, T$，此处取 $T = 200$）。由独立高斯变量可加性，无需逐步循环即可**一步闭合采样任意噪声层 $t$ 的腐化样本 $\mathbf{x}_t$**：

$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

由于系数平方和恒满足 $(\sqrt{\bar{\alpha}_t})^2 + (\sqrt{1 - \bar{\alpha}_t})^2 = 1$，若数据与噪声独立且每坐标初始方差为 1，则每坐标边际方差保持 1；相关性按 $\bar\alpha_t$ 衰减，一般协方差满足 $\Sigma_t=\bar\alpha_t\Sigma_0+(1-\bar\alpha_t)I$：

![图 16.2：余弦噪声调度下 2,000 个双月样本点沿前向加噪阶梯（t = 0, 25, 50, 100, 150, 200）逐步融化为各向同性高斯云](images/book_pdf/p1120_img1_oid37289.png)

> **⚠️ 余弦噪声调度（Cosine Schedule）的数学洁净边界 vs. 零基数组索引契约**：  
> 在数学符号中，$t = 0$ 代表无噪洁净样本 $\mathbf{x}_0$（严格满足 $\bar{\alpha}_0 \equiv 1$），而加噪步为 $t \in \{1, \dots, T\}$。在 Python 零基索引张量 `abar`（长度 $T = 200$）中，`abar[k]` 存储的是**数学第 $t = k + 1$ 步**的累积信号保留率 $\bar{\alpha}_{k+1}$（`k = 0..199`）！先令 $f(t)=\cos^2(\frac{t/T+s}{1+s}\frac{\pi}{2})$，再由相邻比值计算单步 $\beta_t = 1 - \frac{f(t)}{f(t-1)}$（$t = 1, \dots, T$）并截断至 `[1e-8, 0.999]`（防止 $t \to T$ 时 $\beta_T \to 1$ 奇点），累乘后 `abar[0]`（即 $\bar{\alpha}_1 \approx 0.99975$）严格小于 $1$，从而避免训练或采样时出现 $1 - \bar{\alpha}_1 = 0$ 除零；而在反向采样最后一步（`i == 0`，从 $\mathbf{x}_1$ 还原洁净 $\mathbf{x}_0$，对应 `ab_prev[0] = 1.0`）则必须单独走确定性投影分支，此时该分式分母 $1-\bar\alpha_1>0$、分子为零，方差为零；显式确定性分支可清晰表达该边界。真正应避免的是误把无噪 $t=0$ 当作有噪输入。

---

### 16.2.2 反向噪声预测目标与同权重解耦切换 DDPM / DDIM 采样器

1. **简单噪声均方误差目标（Ho et al., 2020）**：训练去噪网络 $\boldsymbol{\varepsilon}_\theta(\mathbf{x}_t, t)$ 预测混入加噪步 $t \in \{1, \dots, T\}$（对应代码零基下标 `k = 0..T-1`）的那份标准正态噪声 $\boldsymbol{\varepsilon}$：
   $$\mathcal{L}_{\text{DDPM}}(\theta) = \mathbb{E}_{\mathbf{x}_0,\, t \sim \mathcal{U}\{1,\ldots,T\},\, \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0},\mathbf{I})} \left[ \Big\| \boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_\theta\big(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\varepsilon},\; t\big) \Big\|_2^2 \right]$$
2. **统一参数化反向采样方程（Song et al., 2021 DDIM 广义族）**：
   训练好的同一组网络权重 $\boldsymbol{\varepsilon}_\theta$ 无需任何重训即可切换不同采样器！先由当前预测噪声反解干净起点估计 $\hat{\mathbf{x}}_0$：
   $$\hat{\mathbf{x}}_0(\mathbf{x}_t, t) = \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\varepsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}}$$
   再由随机度旋钮 $\eta \in [0, 1]$ 控制单步注入方差 $\sigma_t^2(\eta) = \eta^2 \frac{1 - \bar{\alpha}_t/\bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}(1 - \bar{\alpha}_{t-1})$：
   $$\mathbf{x}_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\,\hat{\mathbf{x}}_0 + \sqrt{\max\!\big(0,\, 1 - \bar{\alpha}_{t-1} - \sigma_t^2(\eta)\big)}\,\boldsymbol{\varepsilon}_\theta(\mathbf{x}_t, t) + \sigma_t(\eta)\,\mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
   - **$\eta = 1.0$**：在**完整未跳步时间网格（$S = T$）、采用真实后验方差 $\tilde{\beta}_t$ 且不启用 `x0_clip` 的相同参数化下**，与经典随机祖先采样（Ancestral DDPM）更新式精确等价（若启用跳步子序列重排或固定 $\beta_t$ 方差变体则不再恒等）；
   - **$\eta = 0.0$**：关停随机噪声注入，得到**确定性 DDIM 采样**（在步长趋零的连续时间极限下对应扩散概率流常微分方程 Probability-Flow ODE 的一阶离散近似）。

### 16.2.3 本例采样器的步数敏感性

用严格恰当的两样本分布散度——**能量距离（Energy Distance）**：
$$D_E(X, Y) = 2\,\mathbb{E}\|\mathbf{X} - \mathbf{Y}\|_2 - \mathbb{E}\|\mathbf{X} - \mathbf{X}'\|_2 - \mathbb{E}\|\mathbf{Y} - \mathbf{Y}'\|_2 \ge 0$$
（当且仅当两分布完全一致时 $D_E = 0$；本例把 $D_E<0.01$ 作为探索性阈值，数值依坐标尺度和估计方式而变）评估步数压缩影响：

![图 16.3：双月分布上的 200 步反向去噪轨迹（a）与步数预算从 200 砍至 4 步时的生成质量坍塌（b）](images/book_pdf/p1124_img1_oid37393.png)

> **【图解与算力痛点】**：200 步与 32 步时双月清晰（$D_E \approx 0.005$）；一旦将步数压缩至 16、8、4 步，新月迅速弥散坍塌为一团红雾！在真实三维分子或大蛋白网络中，每一步都是一次昂贵的等变图或全原子 Transformer 前向传播——如何用十余步甚至几步就走完高质量生成？可比较流匹配、高阶求解器、不同预测参数化及蒸馏；以下实验只覆盖其中部分设置。

---

## 16.3 条件流匹配（CFM）与四采样器受控归因消融

### 16.3.1 条件直线路径与边际生成轨迹为何不同？
- **轨迹曲率的可能来源**：多模态分布下，高噪声去噪预测会平均多个可能终点，低噪声阶段再分辨模态；这可能产生弯曲的概率流轨迹。大步长在高曲率区域会增加积分误差，但并非所有扩散路径天然弯曲，也不能只凭示意图断言 CFM 的误差更小。
- **条件流匹配（Conditional Flow Matching, Lipman et al. 2023）**：直接连接源高斯噪声点 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$（注意流匹配时间约定：$t=0$ 为纯噪声，$t=1$ 为真实数据）与目标样本 $\mathbf{x}_1 \sim p_{\text{data}}$ 的**欧氏直线轨道**：
  $$\mathbf{x}_t = (1 - t)\,\mathbf{x}_0 + t\,\mathbf{x}_1, \qquad \mathbf{u}_t(\mathbf{x}_t \mid \mathbf{x}_0, \mathbf{x}_1) = \frac{\mathrm{d}\mathbf{x}_t}{\mathrm{d}t} = \mathbf{x}_1 - \mathbf{x}_0$$
  流匹配等价性定理严格证明：直接最小化网络速度场 $\mathbf{v}_\theta(\mathbf{x}_t, t)$ 与简单成对条件速度 $(\mathbf{x}_1 - \mathbf{x}_0)$ 的均方误差：
  $$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}[0,1],\, \mathbf{x}_0 \sim \mathcal{N}(\mathbf{0},\mathbf{I}),\, \mathbf{x}_1 \sim p_{\text{data}}} \left[ \Big\| \mathbf{v}_\theta\big((1-t)\mathbf{x}_0 + t\mathbf{x}_1,\; t\big) - (\mathbf{x}_1 - \mathbf{x}_0) \Big\|_2^2 \right]$$
  在条件期望存在、可交换微分与积分等正则条件下，两个总体平方损失相差与 $\theta$ 无关的常数，因此期望梯度相同！推理时仅需 5 行前向欧拉积分 $\mathbf{x}_{k+1} = \mathbf{x}_k + \frac{1}{K}\mathbf{v}_\theta(\mathbf{x}_k, t_k)$（若进一步结合小批量最优传输配对 Minibatch OT 或重整流 Rectified Flow，可在适当条件下减少路径交叉与曲率，但有限训练与有限次重整流不保证边际轨迹完全笔直）。

```python
import math
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_moons

def sample_standardized_two_moons(n: int, noise: float = 0.06, seed: int | None = None) -> torch.Tensor:
    """用固定近似总体均值/每坐标尺度标准化双月点云，不是样本精确白化"""
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 2 or not math.isfinite(noise) or noise < 0:
        raise ValueError("n 须至少为 2，noise 须有限非负")
    pts, _ = make_moons(n_samples=n, noise=noise, random_state=seed)
    pts = (pts - np.array([0.5, 0.25])) / np.array([0.87, 0.50])
    return torch.tensor(pts, dtype=torch.float32)

@torch.no_grad()
def compute_energy_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    """计算生成点云 x 与参考真值点云 y 之间的含对角项的经验 V 统计量 D_E(X, Y)；适合本例小点云，显式距离矩阵需要平方内存"""
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(x.size(0), y.size(0)) == 0 or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("点云须为非空、同特征维的有限二维张量")
    d_xy = torch.cdist(x, y, p=2).mean()
    d_xx = torch.cdist(x, x, p=2).mean()
    d_yy = torch.cdist(y, y, p=2).mean()
    return float((2.0 * d_xy - d_xx - d_yy).item())

def build_safe_cosine_schedule(T: int = 200, s: float = 0.008) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构建截断单步 beta_t 防 0/0=NaN 的良态余弦噪声调度"""
    if not isinstance(T, (int, np.integer)) or isinstance(T, bool) or T < 1 or not math.isfinite(s) or s < 0:
        raise ValueError("T 须为正整数，s 须有限非负")
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1.0 + s) * math.pi / 2.0) ** 2
    abar_raw = f / f[0]
    betas = (1.0 - (abar_raw[1:] / abar_raw[:-1])).clamp(1e-8, 0.999).float()
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, dim=0)
    return betas, alphas, abar

class SinusoidalTimeMLP(nn.Module):
    """DDPM (预测噪声) 与 CFM (预测速度) 完全共享的 74,882 参数公平对比网络"""
    def __init__(self, data_dim: int = 2, hidden: int = 128, temb_dim: int = 64, depth: int = 3):
        super().__init__()
        if data_dim < 1 or hidden < 1 or depth < 1 or temb_dim < 4 or temb_dim % 2:
            raise ValueError("维数/深度须为正，时间嵌入须为至少 4 的偶数")
        self.temb_dim = temb_dim
        self.tproj = nn.Sequential(nn.Linear(temb_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        layers: list[nn.Module] = [nn.Linear(data_dim + hidden, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers.append(nn.Linear(hidden, data_dim))
        self.net = nn.Sequential(*layers)

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        half = self.temb_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / (half - 1))
        ang = t[:, None] * freqs[None, :] * 2.0 * math.pi
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, self.tproj(self._time_embed(t))], dim=-1))

def preserve_eval_mode(fn):
    from functools import wraps
    @wraps(fn)
    def wrapped(model, *args, **kwargs):
        flags = [(m, m.training) for m in model.modules()]
        try:
            model.eval()
            return fn(model, *args, **kwargs)
        finally:
            for module, flag in flags:
                module.training = flag
    return wrapped

@torch.no_grad()
@preserve_eval_mode
def ddim_respaced_sample(
    eps_net: nn.Module, abar: torch.Tensor, n: int, steps: int = 200,
    eta: float = 1.0, seed: int = 0, x0_clip: float | None = None
) -> torch.Tensor:
    """支持任意步数子序列重排 (Respacing)、eta 随机度插值与终端 x0_hat 截断的通用扩散采样器"""
    if abar.ndim != 1 or abar.numel() == 0 or not torch.isfinite(abar).all() or not torch.all((abar > 0) & (abar < 1)) or not torch.all(abar[1:] < abar[:-1]):
        raise ValueError("abar 须为 (0,1) 内严格递减有限一维调度")
    param = next(eps_net.parameters())
    abar = abar.to(device=param.device, dtype=param.dtype)
    T_max = len(abar)
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1 or not isinstance(steps, (int, np.integer)) or isinstance(steps, bool) or not 1 <= steps <= T_max or not math.isfinite(eta) or not 0 <= eta <= 1 or (x0_clip is not None and (not math.isfinite(x0_clip) or x0_clip <= 0)):
        raise ValueError("要求 1 <= steps <= T，且 eta 在 [0,1]")
    g = torch.Generator(device=abar.device).manual_seed(seed)
    idx = torch.linspace(T_max - 1, 0, steps, device=abar.device).round().long().flip(0)
    ab_sub = abar[idx]
    ab_prev = torch.cat([torch.ones(1, dtype=abar.dtype, device=abar.device), ab_sub[:-1]])
    x = torch.randn(n, 2, generator=g, dtype=abar.dtype, device=abar.device)

    for i in reversed(range(steps)):
        tb = torch.full((n,), float(idx[i]) / T_max, dtype=abar.dtype, device=abar.device)
        eps = eps_net(x, tb)
        ab, abp = ab_sub[i], ab_prev[i]
        x0_hat = (x - (1.0 - ab).sqrt() * eps) / ab.sqrt()
        if x0_clip is not None:
            x0_hat = x0_hat.clamp(-x0_clip, x0_clip)
        if i > 0:
            sig2 = (eta ** 2) * (1.0 - ab / abp) * (1.0 - abp) / (1.0 - ab)
            c = (1.0 - abp - sig2).clamp_min(0.0).sqrt()
            x = abp.sqrt() * x0_hat + c * eps + sig2.clamp_min(0).sqrt() * torch.randn(n, 2, generator=g, device=abar.device, dtype=abar.dtype)
        else:
            x = abp.sqrt() * x0_hat + (1.0 - abp).clamp_min(0.0).sqrt() * eps
    return x

@torch.no_grad()
@preserve_eval_mode
def cfm_euler_sample(vel_net: nn.Module, n: int, steps: int = 8, seed: int = 0) -> torch.Tensor:
    """零噪声调度表、5 行前向欧拉积分的条件流匹配采样器"""
    if not isinstance(steps, (int, np.integer)) or isinstance(steps, bool) or steps < 1 or not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("steps/n 须为正整数")
    param = next(vel_net.parameters())
    g = torch.Generator(device=param.device).manual_seed(seed)
    x = torch.randn(n, 2, generator=g, device=param.device, dtype=param.dtype)
    dt = 1.0 / steps
    for i in range(steps):
        x = x + dt * vel_net(x, torch.full((n,), i * dt, device=x.device, dtype=x.dtype))
    return x
```

---

> **条件目标不等于实际轨迹**：CFM 的总体平方损失最优解是 $v^*(x,t)=\mathbb E[x_1-x_0\mid x_t=x]$。每个训练配对沿直线运动，但边际速度平均了可能相交的条件路径，ODE 解仍可弯曲，不能因此保证一步生成。扩散的轨迹曲率也取决于数据分布、时间参数化和采样器。比较采样成本应报告 NFE（网络前向次数）、设备、总训练预算及多随机种子质量曲线；高阶积分器的一步可能调用网络多次。这里的二维 CPU 示例只展示数值方法，不能将单次双月结果外推为三维药物生成的普适速度排名。DDIM 单步模式必须从最高噪声索引出发，不能误选索引0。

### 16.3.2 四采样器受控归因拆解：省步数究竟赢在直线几何，还是赢在确定性采样？

在严格同架构（同为 74,882 参数 `SinusoidalTimeMLP`）、5 随机种子 $\times$ 10 步数档位上，对比流匹配欧拉采样与三种扩散采样器的能量距离 $D_E$（越小越优）：

| 采样器方案 | 4 步能量距离 | **8 步同预算能量距离** | 32 步能量距离 | 200 步能量距离 | **跨入 $D_E < 0.01$ 高质量门槛所需最小步数** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`fm_euler`（流匹配前向欧拉 ODE）** | `0.04025` | **`0.00998`（基准 $1.0\times$）** | `0.00203` | `0.00147` | **仅需 8 步（全场最快！）** |
| **`ddpm_ancestral`（随机祖先 DDPM，$\eta=1$）** | `1.21777` | `0.04072`（劣 $4.1\times$） | `0.00475` | `0.00177` | **需 32 步（慢 $4\times$）** |
| **`ddim_eta0`（确定性 DDIM，$\eta=0$，未截断）** | `2.68448` | `0.84861`（劣 **$85.0\times$**！） | `0.29000` | `0.07318` | **200 步全跑完仍卡在 `0.073` 未达标** |
| **`ddim_eta0_x0clip`（DDIM $\eta=0$ + $\hat{\mathbf{x}}_0 \in [-4,4]$ 截断）** | `0.12142` | `0.05953`（劣 $6.0\times$） | `0.01432` | `0.00331` | **需 64 步（仍比流匹配慢 $8\times$！）** |

**八步结果有两种数值记录。** 连续文字举例给出祖先扩散约 0.388，归档的四采样器对照在五个种子上的八步均值为 0.04072，流匹配为 0.00998。上表采用同一归档表内的结果，二者相除约为 4.1。两个例子都显示这项二维任务在八步时流匹配的能量距离较小；跨记录相除会得到没有共同实验口径的倍率。

![图 16.4：多采样器步数预算受控对比曲线（左）与 8 步极低预算生成双月点云直观对决（右）](images/book_pdf/p1132_img1_oid37605.png)

> **【双月受控实验的两大诊断洞见与归因边界】**  
> 1. **在本实验的余弦调度 + $\boldsymbol{\varepsilon}$-参数化设置下，关掉随机噪声（$\eta: 1 \to 0$）非但没有追平流匹配，反而显著劣化！**  
>    - **待检验解释**：随机采样与确定性采样对模型误差的传播方式不同；高斯噪声本身没有把样本拉回高密度区域的方向性，不能直接称为已证实的朗之万校正机制。
>    - **机理二（余弦终端极低信噪比下 $\boldsymbol{\varepsilon}$-参数化的 4,058 倍反解奇点，以及与 $\mathbf{x}_0$ / $\mathbf{v}$-预测的信噪比统一视角）**：定义扩散步 $t$ 的信噪比为 $\operatorname{SNR}(t) \triangleq \frac{\bar{\alpha}_t}{1 - \bar{\alpha}_t}$。在零基末位 `k = 199`（数学 $t=200$）处 $\bar{\alpha}_{200} = 6.07 \times 10^{-8}$（$\operatorname{SNR} \to 0$）：
>      - **$\boldsymbol{\varepsilon}$-预测（Noise Prediction）**：反解 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\varepsilon}_\theta)/\sqrt{\bar{\alpha}_t}$ 必须除以 $\sqrt{\bar{\alpha}_{200}} \approx 2.46 \times 10^{-4}$，将网络微小的噪声预测残差瞬间**放大了 $1 / 2.46\times 10^{-4} = \mathbf{4,058}$ 倍**，使点云半径首步飙升至 `20.6`（加入 `x0_clip = 4.0` 修复终端病态反解后，确定性 DDIM 需 **64 步**达到流匹配 **8 步**的能量距离门槛）；
>      - **$\mathbf{x}_0$-预测（Clean Data Prediction，常见于三维蛋白质/分子坐标扩散如 RFdiffusion / AlphaFold3）**：直接令网络输出几何结构 $\hat{\mathbf{x}}_0(\mathbf{x}_t, t)$，天然便于叠加刚体对齐与键长几何损失，但在极低噪声端（$\bar{\alpha}_t \to 1$）换算噪声 $\hat{\boldsymbol{\varepsilon}} = (\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\hat{\mathbf{x}}_0)/\sqrt{1 - \bar{\alpha}_t}$ 时反过来面临 $1/\sqrt{1-\bar{\alpha}_t}$ 放大；
>      - **$\mathbf{v}$-预测（Velocity Parameterization，Salimans & Ho 2022）**：定义球面角度旋转速度目标 $\mathbf{v}_t \triangleq \sqrt{\bar{\alpha}_t}\boldsymbol{\varepsilon} - \sqrt{1 - \bar{\alpha}_t}\mathbf{x}_0$，则由正交旋转逆变换还原干净样本为 **$\hat{\mathbf{x}}_0 = \sqrt{\bar{\alpha}_t}\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\hat{\mathbf{v}}_\theta(\mathbf{x}_t, t)$——全程零除法、零终端奇点**（当 $\bar{\alpha}_T \to 0$ 时平滑退化为预测 $-\mathbf{x}_0$；当 $\bar{\alpha}_t \to 1$ 时平滑退化为预测 $\boldsymbol{\varepsilon}$），其隐式损失权重恰好等价于 $\operatorname{SNR}(t) + 1$，在数学本质上与条件流匹配（CFM）直接回归有界速度场 $\mathbf{x}_1 - \mathbf{x}_0$ 殊途同归！同时需严谨指出：**独立耦合 CFM 虽然条件配对路径为直线，但其学到的边际速度场 $\mathbf{v}_t^*(\mathbf{x}) = \mathbb{E}[\mathbf{x}_1 - \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ 在多模态轨迹交叉区仍存在非零曲率**；在相同问题上进一步对比扩散 $\mathbf{v}$-预测、终端零 SNR 修正与二阶/三阶常微分方程求解器（如 Heun / DPM-Solver++），可精细拆解“路径直线度、预测参数化与数值积分阶数”各自的贡献。  
> 2. **记忆与泛化之谜：为什么有限训练集上的精确最优流场必然 100% 死记硬背，而真实神经网络却能发明全新分子？**  
>    - **经验风险最小化闭式解的 Voronoi 坍缩证明**：设训练集为有限的 $N$ 个样本点 $\{\mathbf{x}_1^{(i)}\}_{i=1}^{N}$（经验分布 $\hat{p}_{\text{data}}(\mathbf{x}_1) = \frac{1}{N}\sum_{i=1}^N \delta(\mathbf{x}_1 - \mathbf{x}_1^{(i)})$）。在独立直线耦合 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\mathbf{x}_1^{(i)}$（$\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$）下，给定终点 $\mathbf{x}_1^{(i)}$ 时中间态服从高斯分布 $p_t(\mathbf{x} \mid \mathbf{x}_1^{(i)}) = \mathcal{N}\big(\mathbf{x};\, t\mathbf{x}_1^{(i)},\, (1-t)^2\mathbf{I}_d\big)$，且成对条件速度恒为 $\mathbf{x}_1^{(i)} - \mathbf{x}_0 = \frac{\mathbf{x}_1^{(i)} - \mathbf{x}_t}{1 - t}$。由贝叶斯后验公式，使经验流匹配平方损失全局最小的**精确理论最优速度场**具有解析闭式表达：
>      $$\mathbf{v}_t^{\text{emp}}(\mathbf{x}) = \mathbb{E}\!\left[\frac{\mathbf{x}_1 - \mathbf{x}}{1 - t} \;\middle|\; \mathbf{x}_t = \mathbf{x}\right] = \sum_{i=1}^{N} w_i(\mathbf{x}, t)\,\frac{\mathbf{x}_1^{(i)} - \mathbf{x}}{1 - t}, \qquad w_i(\mathbf{x}, t) = \operatorname{softmax}_i\!\left( -\frac{\big\|\mathbf{x} - t\mathbf{x}_1^{(i)}\big\|_2^2}{2(1 - t)^2} \right)$$
>      观察当 $t \to 1^-$ 时的数学极限：分母有效温度 $2(1-t)^2 \to 0^+$，导致 Softmax 权重瞬间退化为**硬最近邻指示函数（One-Hot Voronoi 剖分）** $w_{i^*}(\mathbf{x}, t) \to 1$（其中 $i^* = \arg\min_i \|\mathbf{x} - \mathbf{x}_1^{(i)}\|_2$），速度场化为直接指向唯一最近训练样本 $\mathbf{x}_1^{(i^*)}$ 的奇异吸引子 $\frac{\mathbf{x}_1^{(i^*)} - \mathbf{x}}{1 - t}$，精确积分到 $t=1$ 将 **100% 逐字复刻训练样本，零泛化、零新颖性**！  
>    - **受控欠拟合与几何归纳偏置成就真实泛化**：实际三维分子生成模型之所以能创造训练集之外的新颖合法分子，恰恰是因为有限容量神经网络配合早停优化**无法拟合 $t \to 1^-$ 时无穷尖锐的分片不连续场**，转而在局部平滑插值；特别是 $SE(3)$ 等变图网络强制以局部原子邻域共享消息传递函数构建全局势场，允许网络将从分子 A 学到的酰胺基团几何与从分子 B 学到的氟代芳环局部势场**跨分子重组拼装**（类似图像扩散模型在互不相交的半集训练后仍收敛至高度一致的谐波几何基，Kadkhodaie et al. 2024）。这也警示我们：**模型规模越大、相对于小训练集训练越久，就越逼近上述记忆吸引子，因此任何生成新颖性声明都必须经过全量训练语料库的最近邻相似度审计！**

---

## 16.4 无条件三维类药小分子生成：FlowMol3 深度实战

### 16.4.1 多模态共享时钟耦合流：连续坐标 $SE(3)$ 等变 ODE + 离散化学键 CTMC
真实三维分子同时包含连续空间几何与离散原子/键级身份。**FlowMol3** 在同一虚拟时钟 $t \in [0, 1]$ 上锁步耦合两套生成流：
1. **连续三维原子坐标流（$\mathbf{X} \in \mathbb{R}^{N \times 3}$）**：采用 **$SE(3)$ 旋转平移等变图网络**并在**零质心坐标系（$\frac{1}{N}\sum_{i=1}^N \mathbf{x}_i = \mathbf{0}$）** 下积分直线流匹配速度场 ODE；
2. **离散原子元素、形式电荷与化学键级流**：通过**连续时间马尔可夫链（CTMC）**，由网络实时根据当前正在成型的三维原子间距与局部环境预测离散状态间的**瞬时跃迁速率矩阵（Jump Rates）**，使连续与离散状态联合演化，但有限采样下不保证键长、键级与价态完全自洽；
3. **三大工程强化技巧**：**自条件化（Self-Conditioning，把先前终点预测作为额外输入；通常停止其梯度）**、**虚拟填充原子（Fake Atoms，支持单批次并行生成不同原子数分子）**与**训练期坐标微扰增广（增强中途几何容错纠偏力）**。

#### 多模态三维分子流匹配的三大底层数学公理（零质心子空间定理、离散 CTMC 跃迁速率矩阵与潜空间 vs. 坐标空间对比）

1. **为什么三维分子概率密度必须严格定义在 $(3N - 3)$ 维零质心线性子空间 $\mathcal{X}_0$ 上？（平移不变不可归一化定理，Hoogeboom et al. 2022）**：
   物理空间中的自由分子满足全局平移不变性：将全部 $N$ 个原子坐标整体平移任意常向量 $\mathbf{a} \in \mathbb{R}^3$（记为 $\mathbf{X} + \mathbf{1}_N\mathbf{a}^\top$），分子内能与化学身份完全不变。然而在全欧氏空间 $\mathbb{R}^{N \times 3}$ 上，**根本不存在满足勒贝格积分归一化的非零平移不变概率密度**！因为若 $p(\mathbf{X} + \mathbf{1}_N\mathbf{a}^\top) \equiv p(\mathbf{X}) > 0$，沿 3 维质心平移方向积分必有 $\int_{\mathbb{R}^3} p(\mathbf{X}_0 + \mathbf{1}_N\mathbf{a}^\top)\,\mathrm{d}\mathbf{a} = +\infty \neq 1$。
   **唯一严密的数学解法**是将状态空间限制在质心恒在原点的 **$(3N - 3)$ 维零质心超平面** $\mathcal{X}_0 = \big\{\mathbf{X} \in \mathbb{R}^{N \times 3} : \frac{1}{N}\mathbf{1}_N^\top \mathbf{X} = \mathbf{0}^\top\big\}$：
   - 定义对称幂等投影矩阵 $\mathbf{P}_0 = \mathbf{I}_N - \frac{1}{N}\mathbf{1}_N\mathbf{1}_N^\top$（满足 $\mathbf{P}_0^2 = \mathbf{P}_0$ 且秩为 $\operatorname{tr}(\mathbf{P}_0) = N - 1$）；
   - 初始先验采样先抽取 $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{3N})$ 再投影 $\mathbf{X}_0 = \mathbf{P}_0 \boldsymbol{\varepsilon}$（其在 $\mathcal{X}_0$ 子空间内的有效高斯归一化常数为 $(2\pi)^{-3(N-1)/2}$，计算精确对数似然时自由度必须用 $3(N-1)$ 而非 $3N$！）；
   - 对网络输出的每一层更新与速度场强制施加 $\mathbf{v}_\theta(\mathbf{X}_t, t) \leftarrow \mathbf{P}_0 \tilde{\mathbf{v}}_\theta(\mathbf{X}_t, t)$ 且对任意旋转矩阵 $\mathbf{R} \in SO(3)$ 满足 $\mathbf{v}_\theta(\mathbf{X}_t \mathbf{R}^\top, t) = \mathbf{v}_\theta(\mathbf{X}_t, t)\mathbf{R}^\top$，从而保证整条 ODE 轨迹始终锁定在 $\mathcal{X}_0$ 流形内部且推送出的终端分布严格具有 $SO(3)$ 旋转不变性！
2. **离散原子/电荷/键级通道的连续时间马尔可夫链（CTMC / Discrete Flow Matching，Campbell et al. 2024）**：
   对于离散原子类别或化学键级 $c_t \in \{1, \dots, K, \texttt{MASK}\}$（FlowMol3 支持吸收态掩码先验或均匀边际先验），连续微分速度无意义。以最直观的**吸收掩码条件概率路径**为例，在 $t \in [0, 1]$ 上构造从全掩码态 $\delta_{c, \texttt{MASK}}$ 到真实化学标签 $\delta_{c, c_1}$ 的凸插值边缘分布：
   $$p_{t \mid 1}(c \mid c_1) = (1 - t)\,\delta_{c, \texttt{MASK}} + t\,\delta_{c, c_1}$$
   离散时间演化遵循 **Kolmogorov 前向主方程** $\frac{\mathrm{d}}{\mathrm{d}t} p_t(j) = \sum_{i} p_t(i) R_t(i \to j)$，其中瞬时生成元速率矩阵 $R_t$ 满足非对角元 $R_t(i \to j) \ge 0\;(i \neq j)$ 且行和为零 $R_t(i \to i) = -\sum_{j \neq i} R_t(i \to j)$。容易验证：当当前状态处于未揭晓态 $i = \texttt{MASK}$ 时，令条件跃迁速率为 $R_t(\texttt{MASK} \to j \mid c_1) = \frac{\delta_{j, c_1}}{1 - t}$ 即可精确生成上述线性概率路径！对未知真实终点 $c_1$ 取后验期望，神经网络只需根据当前部分成型的三维几何与已揭晓化学上下文 $\mathcal{G}_t$ 预测各离散通道的**去噪分类概率分布** $\hat{p}_{1 \mid t}^\theta(j \mid \mathcal{G}_t) = \operatorname{softmax}_j\big(\mathbf{z}_\theta(\mathcal{G}_t)\big)$（用标准交叉熵损失训练），采样时在时间步 $[t, t + \Delta t]$ 内以概率 $1 - \exp\!\big(-\frac{\Delta t}{1 - t}\big) \approx \frac{\Delta t}{1 - t}$ 从 $\texttt{MASK}$ 按 $\hat{p}_{1\mid t}^\theta(\cdot \mid \mathcal{G}_t)$ 跃迁翻牌（还可叠加随机重掩码校正噪声 $\eta_{\text{stoch}}$ 修正早期错配键级）！
3. **物理坐标空间直接生成 vs. 两阶段潜空间扩散（Latent Diffusion）的架构分野**：
   本章介绍的 `FlowMol3`、`DiffSBDD` 与 `RFdiffusion` 均直接在三维笛卡尔物理坐标空间运行 ODE/扩散（优点是每一步都能精确施加 $SE(3)$ 几何对称性与口袋边界距离约束）；而在图像视频领域（如 Stable Diffusion）及部分大分子生成系统（如 `GeoLDM`）中，则采用 **“等变变分自编码器压缩至低维连续潜空间 $\to$ 在紧凑潜空间内运行扩散/流匹配 $\to$ 末端单次解码回全原子图”** 的两阶段设计，以换取数量级的采样提速，代价是潜编码器的重构误差与对称性保持精度会成为整个生成系统的硬天花板。

---

### 16.4.2 显式氢剥离与伪手性清理铁律、50 步饱和拐点与三维张力能质检

```python
import os
import sys
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, QED, RDConfig

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer

def sanitize_and_strip_explicit_hs_for_2d_scoring(raw_3d_mol: Chem.Mol) -> Chem.Mol | None:
    """
    本例面向二维打分的清洗策略（原始合法率/连通率必须在丢片段之前统计）：
      1. 提取最大连通组分并执行 RDKit 化合价/芳香性 Sanitization；
      2. 评估 QED 与 SA Score 前必须调用 RemoveHs 剥离显式氢（保留显式氢会污染重原子碎片指纹使 SA 虚高数分），
         随后紧接 AssignStereochemistry(cleanIt=True, force=True) 清除 -CH3 / -CF3 等对称基团残留的幽灵伪手性标记！
    """
    if raw_3d_mol is None:
        return None
    frags = Chem.rdmolops.GetMolFrags(raw_3d_mol, asMols=True, sanitizeFrags=False)
    if not frags:
        return None
    largest = Chem.Mol(max(frags, key=lambda f: f.GetNumHeavyAtoms()))
    try:
        Chem.SanitizeMol(largest)
        heavy_mol = Chem.RemoveHs(largest)
        Chem.AssignStereochemistry(heavy_mol, cleanIt=True, force=True)
        return heavy_mol
    except Exception:
        return None

def compute_uff_conformational_strain_energy(mol_3d_with_h: Chem.Mol, num_ref_confs: int = 50) -> float | None:
    """
    计算三维生成构象的连续 UFF 构象张力能 (Strain Energy, kcal/mol)：
      定义为『生成三维构象的单点力场能』减去『同一分子有限 ETKDG+UFF 搜索中的最低收敛能量（不保证全局最低）』。
      专门揪出二维分子图 100% 合法但三维键角/二面角被强行拧歪的高内能病态构象！
    """
    if mol_3d_with_h is None or mol_3d_with_h.GetNumConformers() == 0:
        return None
    if not isinstance(num_ref_confs, (int, np.integer)) or isinstance(num_ref_confs, bool) or num_ref_confs < 1:
        raise ValueError("num_ref_confs 须为正整数")
    if not AllChem.UFFHasAllMoleculeParams(mol_3d_with_h):
        return None
    gen_copy = Chem.Mol(mol_3d_with_h)
    ff_gen = AllChem.UFFGetMoleculeForceField(gen_copy)
    if ff_gen is None:
        return None
    e_generated = float(ff_gen.CalcEnergy())

    ref_mol = Chem.AddHs(Chem.RemoveHs(Chem.Mol(mol_3d_with_h)))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    cids = list(AllChem.EmbedMultipleConfs(ref_mol, numConfs=num_ref_confs, params=params))
    if not cids:
        return None
    opt_res = AllChem.UFFOptimizeMoleculeConfs(ref_mol, maxIters=500)
    conv_energies = [float(e) for conv, e in opt_res if conv == 0]
    if not conv_energies:
        return None
    return e_generated - min(conv_energies)  # 负值提示参考构象搜索未找到更低能态，不能静默截零
```

![图 16.5：FlowMol3 无条件生成分子在口服药物四大经典理化指标（QED、SA、MW、cLogP）上的分布画像](images/book_pdf/p1138_img1_oid37767.png)

> **【成药性画像与 12 种子配对步数扫描分析】**  
> 1. **天然落入黄金类药窗（图 16.5）**：在 GEOM-Drugs 分布上预训练的 FlowMol3 无需外部属性引导，生成分子平均 `QED = 0.72`（最高达 **`0.92`**，对应三氟甲氧基二芳基苯甲酰胺 `Cc1ccc(NC(=O)c2ccc(OC(F)(F)F)cc2)cc1`），平均 `SA = 2.43`；SA 分数不证明某分子可一步合成，仍须核对原料、反应路线与条件。  
> 2. **配对噪声种子步数扫描（$n = 12$，下表与图 16.6）**：固定 12 组初始噪声种子扫描积分步数（控制样本间随机波动以便配对比较），在 **50 步**处该组 12 个样本全部达到化学合法与单片段连通（`12/12 = 100%`；注意由 Clopper-Pearson 精确二项区间，$n=12$ 全中对应的 95% 置信下界约为 **`73.5%`**，故此处 `50 步` 代表本探索性配对示例的实用拐点配置，大规模生产基准须扩展至数千样本并按重原子数分层汇报有效率区间与函数求值次数 NFE）：

| 积分步数 `n_timesteps` | 化学合法率（Validity %, $n=12$） | 单片段连通率（Connected %, $n=12$） | 平均类药性（Mean QED） | 平均合成难度（Mean SA $\downarrow$） |
| :---: | :---: | :---: | :---: | :---: |
| **10 步** | 41.7% (5/12) | 75.0% (9/12) | 0.52 | 5.23 |
| **25 步** | 83.3% (10/12) | 75.0% (9/12) | 0.62 | 3.50 |
| **50 步（示例拐点）** | **100.0% (12/12)** | **100.0% (12/12)** | **0.73** | **2.79** |
| **100 步 / 250 步** | 100.0% / 100.0% | 100.0% / 100.0% | 0.72 / 0.67 | 2.43 / 2.32 |

固定初始噪声后，10、25、50 步对应的有效数依次为 5、10、12。这个设计减少了不同起点带来的波动。若要检验配对差异，应保留每个样本两种步数下的成败，用“失败转成功”和“成功转失败”的个数推断。仅凭 5/12 与 10/12 两个总数，无法确定究竟有几个样本反向变化。二维双月实验的误差、三维有效分子数以及送入湿实验的结合命中数回答三个不同的问题。

![图 16.6：FlowMol3 分子合法率（左轴）与合成可及性 SA（右轴）随积分步数变化的 50 步饱和曲线](images/book_pdf/p1139_img1_oid37787.png)

3. **三维构象张力诊断与新颖性单调下界定律**：
   - **PoseBusters 11 项分子内几何测试 100% 全过**，Glaxo REOS 55 条结构警报 **0 触发**，连续 UFF 构象张力能（相对同一拓扑 ETKDGv3+UFF 松弛最低能构象的真空分子力学势能差）中位数为 **`8.18 kcal/mol`**（在 $298.15\text{ K}$ 下 $RT \approx 0.592\text{ kcal/mol}$，该值约合 $13.8\,RT$——虽显著高于单个自由度的室温热涨落且不等同于水溶液相对自由能，但作为粗筛诊断远低于下文刚性口袋强挤压产生的逾百千卡高张力态；跨模型对比张力能时还须匹配分子量、可旋转键数与质子化加氢协议）；
   - **新颖性（Novelty）审计纪律**：生成分子对单个参考分子（如咖啡因）的中位 Tanimoto 仅 `0.25`，但对训练集 GEOM-Drugs 抽样子集的最近邻中位相似度随抽样库扩大（$3\text{K} \to 6\text{K} \to 12\text{K} \to 24\text{K}$）从 `0.527` 单调上升至 **`0.584`**——当参考子集嵌套扩展时，最近邻只近不远；独立重采样的不同子集不保证逐次单调，任何抽样最近邻相似度都必须标注为**训练集相似度的下界（即新颖性的上界）**；且汇报内部多样性时必须绑定声明指纹类型与比特长度（同一批分子在路径指纹下多样性为 `0.789`，换 Morgan `r=2` 即跳至 `0.870`）。

---

## 16.5 靶点口袋条件三维从头设计：DiffSBDD 一模三用与盲重对接检验

### 16.5.1 非对称口袋条件扩散机制与腺苷 $\text{A}_{2\text{A}}$ 受体（`3RFM`）挑战
**DiffSBDD**（Schneuing et al., 2024）将靶点结合口袋残基原子 $\mathbf{P}$（截取参考配体周围 $8\,\text{\AA}$ 壳层）与待生成配体原子共同送入 **$SE(3)$ 等变图神经网络（EGNN；对坐标输出，须联合变换配体和口袋，使 $F(RX+a,RP+a)=RF(X,P)+a$；对位移输出才不加末项 $a$）**：前向过程**冻结口袋原子精确晶体坐标不变、仅对配体原子加噪**；反向过程以刚性口袋原子特征与几何作为条件逐步去噪还原配体：

$$\mathbf{x}_{\text{lig}}^{(t-1)} = \operatorname{Denoise}_\theta\!\left(\mathbf{x}_{\text{lig}}^{(t)} \;\middle|\; \text{Frozen Pocket }\mathbf{P},\; t\right)$$

针对神经与肿瘤免疫 GPCR 靶点——**人源腺苷 $\text{A}_{2\text{A}}$ 受体与拮抗剂咖啡因共晶复合物（PDB: `3RFM`）**（是否 OOD 需审计训练库中的同靶点/同源受体及口袋相似性，不能只凭 GPCR 类别判断），采样生成 20 个口袋条件配体。

---

### 16.5.2 核心物理警示：“100% 二维分子图合法”掩盖的 `134.5 kcal/mol` 内部高张力！

对这 20 个口袋条件生成配体执行二维拓扑与三维物理双层体检，暴露出刚性口袋条件扩散模型的标志性通病：
- **二维拓扑层与分子间无碰撞检查**：**100%（20/20）通过 RDKit Sanitization**，且与蛋白受体的最小原子间距、体积无碰撞等 **PoseBusters 9 项分子间检查（`config="dock"`，注意评估前必须剔除受体 PDB 中的共晶咖啡因 `HETATM` 记录以免误判辅因子体积碰撞！）全部 100% 通过**；
- **分子内几何扭曲与高构象张力能**：分子内键角通过率降至 `85%`、整体 PoseBusters 通过率降至 **`75%（15/20）`**；更关键的是，连续 UFF 构象张力能中位数飙升至 **`134.48 kcal/mol`**（四分位距 `[71.4, 309.5]`，为共晶咖啡因 `0.39 kcal/mol` 的 **约 345 倍（按显示的 0.39 计算）**、无条件 FlowMol3 `8.18 kcal/mol` 的 **约 16.4 倍**）！

![图 16.7：无条件 FlowMol3 与刚性口袋条件 DiffSBDD 在 PoseBusters 分子内检查（a）、分子间检查（b）与对数 UFF 构象张力能（c）上的鲜明对比](images/book_pdf/p1145_img1_oid37943.png)

![图 16.8：20 个 DiffSBDD 口袋条件生成配体的类药性 QED（a）、合成难度 SA（b）及相对共晶咖啡因的 Tanimoto 相似度分布（c）](images/book_pdf/p1146_img1_oid37958.png)

> **【物理根源与管线过滤处方】**  
> 这些结果显示原子碰撞检查与配体内能诊断可以明显分离，但不能单独证明张力由“迎合刚性口袋”造成；后处理键级、加氢、原子类型及力场适用性也需排查。建议报告松弛前后几何、力场参数覆盖和合成路线检查，阈值按靶点与项目校准。

---

### 16.5.3 单一预训练权重解锁三大药化工作流：免重训演化优化与母核固定 Inpainting

无需微调重训扩散权重，仅改变反向去噪的起止与掩码方式即可零样本复用同一检查点完成先导优化两大核心任务：

1. **免重训黑盒属性演化优化（Evolutionary Partial-Noising Optimization）**：
   以低分共晶咖啡因（`QED = 0.54`）为第 0 代种子，每轮仅施加**部分步数的前向加噪**（保留核心骨架轮廓同时激发局部结构变异），在口袋内去噪还原后按任意黑盒目标函数（无需可微，可直接接入逆合成或对接打分！）择优保留 Top-$k$，仅迭代 **3 代**即将最优 `QED` 从 **`0.54` 推升至 `0.72`**：

![图 16.9：从咖啡因种子出发免重训演化采样 3 代，将口袋内候选配体最优 QED 从 0.54 稳步推升至 0.72](images/book_pdf/p1148_img1_oid38004.png)

2. **优势母核固定的局部生长修复（Scaffold-Constrained Inpainting）**：
   钉死咖啡因的 **9 原子双环嘌呤核心**在口袋内的精确三维坐标，在每步去噪中通过 `resamplings = 8` 反复重协调固定核心与新生长外围侧链的化学键缝合边界，生成 10 个全新衍生物——**全部 10 个分子 100% 通过 RDKit 价态检查且 9 个母核重原子的三维空间坐标与原子映射保留率达 `100%`**（注：由于点云扩散模型仅输出原子坐标与元素种类，化学键级由后处理工具依据原子间距重感知推断 Bond Perception；严格审计“母核保留”须分别报告三维坐标偏差、环连接关系、形式电荷、手性与非共振键级变化，区分合法的芳香共振等价重标定与外围取代基诱导的真实饱和度改变）：

![图 16.10：在腺苷 A2A 口袋内固定 9 原子嘌呤核心的局部修复（Inpainting）结果——QED 分布与 6 个多样化侧链衍生分子](images/book_pdf/p1151_img1_oid38064.png)

#### 深度拆解：外部演化引导 vs. 内部梯度/无分类器引导（CFG）、RePaint 谐和重采样机制与键级重感知陷阱

1. **定向操控预训练扩散/流模型的内外双路径（Evolutionary Resampling vs. Classifier / Classifier-Free Guidance）**：
   - **外部黑盒演化循环（如图 16.9）**：完全不改动反向去噪步内部逻辑，仅通过“局部前向加噪 $\to$ 反向去噪生成子代池 $\to$ 外部黑盒打分择优保留父代”推进——最大优势是**目标函数无需可微**（可直接接入 RDKit `QED`、`SA`、逆合成树搜索成功标志或物理对接器！），代价是需要多代群体采样；
   - **内部轨迹引导——分类器引导（Classifier Guidance）与无分类器引导（Classifier-Free Guidance, CFG，Ho & Salimans 2022）**：若目标属性 $y$ 由在含噪样本 $\mathbf{x}_t$ 上训练的可微代理预测器 $p_\psi(y \mid \mathbf{x}_t, t)$ 给出，由贝叶斯乘积求梯度立得条件分数函数 $\nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t \mid y) = \nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t) + s\,\nabla_{\mathbf{x}_t}\log p_\psi(y \mid \mathbf{x}_t, t)$（引导尺度 $s > 0$）；而 **CFG** 则在训练期以 $10\%\sim 20\%$ 概率随机丢弃条件 $c$（置为空标记 $\varnothing$）令同一个去噪网络同时习得条件预测与无条件预测，在推理期按外推线性组合引导轨迹：
     $$\tilde{\boldsymbol{\varepsilon}}_\theta(\mathbf{x}_t, c, t) = (1 + w)\,\boldsymbol{\varepsilon}_\theta(\mathbf{x}_t, c, t) - w\,\boldsymbol{\varepsilon}_\theta(\mathbf{x}_t, \varnothing, t)$$
     CFG 无需额外训练含噪分类器，代价是每次迭代需执行两次网络前向（条件 + 无条件）且要求训练阶段已见过条件变量 $c$。
2. **为什么母核固定 Inpainting 必须引入 `resamplings = U` 步往返重采样谐和？（RePaint 边界防撕裂数学机理）**：
   设二值掩码 $\mathbf{m} \in \{0, 1\}^N$ 标记固定的母核原子（$m_i = 1$，真值洁净坐标为 $\mathbf{x}_0^{\text{fix}}$）与待生长的新原子（$m_i = 0$）。在反向第 $t \to t-1$ 步，若只做一次简单硬替换：先从前向边缘分布独立采样加噪母核 $\mathbf{x}_{t-1}^{\text{known}} \sim q(\mathbf{x}_{t-1} \mid \mathbf{x}_0^{\text{fix}})$，再与网络去噪出的新侧链 $\mathbf{x}_{t-1}^{\text{gen}} \sim p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{P})$ 按掩码拼接 $\mathbf{x}_{t-1} = \mathbf{m}\odot\mathbf{x}_{t-1}^{\text{known}} + (\mathbf{1}-\mathbf{m})\odot\mathbf{x}_{t-1}^{\text{gen}}$——请注意： **$\mathbf{x}_{t-1}^{\text{gen}}$ 是网络看着上一时刻含噪的 $\mathbf{x}_t$ 猜出来的，根本不知道刚刚独立抽出的 $\mathbf{x}_{t-1}^{\text{known}}$ 具体落在了哪里！** 两者在母核与新取代基的交界共价键处极易发生键长拉断或原子重叠（边缘乘积分布失配）。
   **RePaint 往返谐和（Lugmayr et al., 2022）** 在同一噪声层 $t$ 内重复循环 $r = 1, \dots, U$（如 `resamplings = 8`）次：每次拼合出 $\mathbf{x}_{t-1}^{(r)}$ 后（若 $r < U$），立即对其施加单步前向马尔可夫微加噪跳回第 $t$ 层：
   $$\mathbf{x}_t^{(r+1)} \sim \mathcal{N}\!\left(\sqrt{1 - \beta_t}\,\mathbf{x}_{t-1}^{(r)},\; \beta_t \mathbf{I}\right)$$
   再送入网络重新预测 $\mathbf{x}_{t-1}^{\text{gen}, (r+1)}$！这 $U=8$ 次“退一步、看一眼固定母核、再重新长侧链”的局部混合迭代，使新生长的外围重原子与锁死的 9 原子嘌呤环在三维键长与键角上严丝合缝耦合。
3. **“三维原子坐标 100% 保留”却导致“严格芳香嘌呤 SMARTS 仅 2/10 匹配”的后处理键级重感知真相**：
   点云扩散模型（如 `DiffSBDD`）只输出原子三维笛卡尔坐标与元素原子序数 $\{(\mathbf{x}_i, Z_i)\}$，并不显式输出共价键级！最终分子图的单/双/芳香键是由后处理几何感知器（如 OpenBabel 或 RDKit `rdDetermineBonds`）完全根据成对原子距离、键角与总形式电荷推断填回的。当 Inpainting 在嘌呤环外围连接上亚胺基 `=NH`、羰基或饱和支链时，外围双键共轭会触发环内 $\pi$ 电子互变异构重分配（将原芳香嘌呤重标定为外环亚胺或部分非芳香共振式）——**9 个母核重原子的三维空间位置分毫未动（坐标保留率 `1.00`），但严格限定芳香键属性的子结构查询 `c1nc2c([nH]1)c(=O)ncn2` 仅命中 `2/10`**！这一经典案例提醒药化工程师：审计三维点云 Inpainting 结果必须区分**几何原子框保留（Coordinate Retention）**与**电子共振键级保留（Electronic / Bond-Order Retention）**。

```python
import torch
import torch.nn as nn

class ZeroCoMEquivariantLayer(nn.Module):
    """
    自包含 SE(3)/E(3) 等变零质心图更新层（FlowMol3 与 DiffSBDD 核心几何消息传递原语）：
      - 标量特征依赖旋转平移不变的距离平方 ||x_i - x_j||^2；
      - 坐标速度由相对位移向量 (x_i - x_j) 乘以标量边权叠加生成，并在输出端投影回零质心子空间 P_0！
    """
    def __init__(self, feat_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(feat_dim * 2 + 1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU()
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(feat_dim + hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, feat_dim)
        )
        self.coord_weight = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1, bias=False)
        )

    def forward(self, h: torch.Tensor, x: torch.Tensor, movable_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        h: (N, D) 原子特征 | x: (N, 3) 三维坐标 | movable_mask: 可选布尔掩码（口袋条件/Inpainting 冻结固定原子）
        返回: 更新后特征 h_next (N, D) 与满足 SE(3) 等变性的速度/位移场 v (N, 3)
        """
        rel_vec = x[:, None, :] - x[None, :, :]                       # (N, N, 3)
        dist_sq = (rel_vec ** 2).sum(dim=-1, keepdim=True)            # (N, N, 1) 严格刚体不变量
        n_atoms = h.size(0)
        h_pair = torch.cat([h[:, None, :].expand(n_atoms, n_atoms, -1),
                            h[None, :, :].expand(n_atoms, n_atoms, -1),
                            dist_sq], dim=-1)
        m_ij = self.edge_mlp(h_pair)                                  # (N, N, H)
        # 剔除 i == j 自环零向量，归一化相对方向防短程梯度爆炸
        eye_mask = ~torch.eye(n_atoms, dtype=torch.bool, device=x.device)
        unit_rel = rel_vec / (dist_sq.sqrt() + 1.0)
        vel = (unit_rel * self.coord_weight(m_ij) * eye_mask.unsqueeze(-1)).sum(dim=1)
        h_next = h + self.node_mlp(torch.cat([h, (m_ij * eye_mask.unsqueeze(-1)).sum(dim=1)], dim=-1))

        if movable_mask is None:
            # 无条件生成：严格正交投影至 (3N - 3) 维零质心线性子空间
            vel = vel - vel.mean(dim=0, keepdim=True)
        else:
            # 口袋条件或局部修复：被锚定的参考原子速度严格置零（参考框架已破坏全局自由平移简并）
            vel = vel * movable_mask.unsqueeze(-1).to(vel.dtype)
        return h_next, vel

@torch.no_grad()
def repaint_harmonized_scaffold_step(
    denoise_step_fn,
    x_t: torch.Tensor,
    x0_scaffold: torch.Tensor,
    fixed_mask: torch.Tensor,
    alpha_t: float,
    abar_prev: float,
    resamplings: int = 8,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    单时间步 t -> t-1 的 RePaint 母核固定往返重采样谐和器：
      - fixed_mask: True 表示钉死三维坐标的母核原子，False 表示自由生长的外围侧链原子
    """
    if resamplings < 1 or not (0.0 < alpha_t < 1.0) or not (0.0 < abar_prev <= 1.0):
        raise ValueError("resamplings >= 1，且 0 < alpha_t < 1, 0 < abar_prev <= 1")
    beta_t = 1.0 - alpha_t
    m = fixed_mask.unsqueeze(-1).to(x_t.dtype)
    curr_xt = x_t.clone()

    for r in range(resamplings):
        noise_known = torch.randn(x_t.shape, dtype=x_t.dtype, device=x_t.device, generator=generator)
        x_prev_known = (abar_prev ** 0.5) * x0_scaffold + ((1.0 - abar_prev) ** 0.5) * noise_known
        x_prev_gen = denoise_step_fn(curr_xt)
        x_prev = m * x_prev_known + (1.0 - m) * x_prev_gen
        if r < resamplings - 1:
            # 往返前向微加噪回 t 层，迫使下一轮侧链去噪感知固定母核的精确几何边界
            jump_noise = torch.randn(x_t.shape, dtype=x_t.dtype, device=x_t.device, generator=generator)
            curr_xt = (alpha_t ** 0.5) * x_prev + (beta_t ** 0.5) * jump_noise
    return x_prev
```

---

### 16.5.4 独立盲重对接交叉检验：位点高度一致，但姿态分歧与物理短板完全镜像反转！

![图 16.11：DiffSBDD 生成的高类药性配体（QED = 0.79）嵌入腺苷 A2A 口袋的三维表面视图](images/book_pdf/p1152_img1_oid38079.png)

切勿仅凭单一生成模型给出的漂亮口袋嵌入图（图 16.11）就轻信其结合姿态！将上述 20 个生成配体的三维坐标全部抹去，仅将二维分子连接图交给独立的扩散盲对接器 **DiffDock-L** 在全蛋白表面盲搜重对接：

![图 16.12：DiffDock-L 对 20 个 DiffSBDD 生成配体的独立盲重对接交叉验证——镜像反转的 PoseBusters 物理缺陷（a）、重对接姿态 RMSD 分布（b）与距咖啡因口袋中心距离（c）](images/book_pdf/p1153_img1_oid38098.png)

> **【交叉验证揭示的深刻工程铁律（图 16.12）】**  
> 1. **口袋位置达成共识，微观姿态严重分歧**：盲对接将 **19/20** 个分子的质心准确放回了距咖啡因 $5\,\text{\AA}$ 以内的正构口袋（图 16.12c）；但两模型预测姿态的原位对称校正 RMSD **无一落在 $2.0\,\text{\AA}$ 以内（中位偏差达 `4.39 Å`）**！  
> 2. **互补镜像的物理失效模式（图 16.12a）**：DiffDock 冻结输入 RDKit 构象的共价键长与键角自由度，仅更新整体刚体平移旋转与可旋转单键二面角，故**保持输入构象的键长/键角，因此通过与否取决于输入构象质量（扭转仍可能引发分子内非键位阻），但 55% 的姿态与刚性蛋白发生原子碰撞**；反观 DiffSBDD **分子间零碰撞，但分子内键角/二面角拧出高张力**。在缺乏实验共晶的新设计分子上，要求 **“口袋条件生成姿态与独立重对接/共折叠姿态达成 $<2.0\,\text{\AA}$ 共识且双向通过 PoseBusters 与力场张力校验”**，可作为保守分诊信号；模型共享训练先验且存在多结合模式，共识既非真实姿态证明，分歧也不自动表示无活性！

---

## 16.6 RFdiffusion：基于结构设计的镜像方向与自洽可设计性闭环

### 16.6.1 结构生成的对称双翼：给锁配钥匙 vs. 给钥匙造锁

![图 16.13：结构基扩散设计的双向镜像——左：DiffSBDD 固定蛋白口袋生成小分子配体；右：全原子 RFdiffusionAA 固定小分子配体从头生长包裹它的蛋白质口袋](images/book_pdf/p1155_img1_oid38144.png)

**RFdiffusion** 在蛋白质残基刚体帧（$\text{C}_\alpha$ 平移坐标 + 局部旋转矩阵 $\in SE(3)$）上执行条件去噪：
- **残基局部刚体帧 $T_i = (\mathbf{R}_i, \mathbf{t}_i) \in SE(3)$ 与 $SO(3)$ 流形布朗扩散数学机理**：
  每个氨基酸残基 $i \in \{1,\dots,L\}$ 的主链三原子 $(\mathbf{x}_{\text{N},i}, \mathbf{x}_{\text{C}_\alpha,i}, \mathbf{x}_{\text{C},i})$ 通过 **Gram–Schmidt 正交化**唯一确定一个三维特殊欧氏群刚体帧 $T_i = (\mathbf{R}_i, \mathbf{t}_i)$：平移原点取 $\mathbf{t}_i = \mathbf{x}_{\text{C}_\alpha, i} \in \mathbb{R}^3$，局部正交标架取 $\mathbf{e}_{1,i} = \operatorname{norm}(\mathbf{x}_{\text{C},i} - \mathbf{x}_{\text{C}_\alpha,i})$、$\mathbf{u}_{2,i} = \mathbf{x}_{\text{N},i} - \mathbf{x}_{\text{C}_\alpha,i}$、$\mathbf{e}_{2,i} = \operatorname{norm}\big(\mathbf{u}_{2,i} - (\mathbf{e}_{1,i}^\top\mathbf{u}_{2,i})\mathbf{e}_{1,i}\big)$、$\mathbf{e}_{3,i} = \mathbf{e}_{1,i} \times \mathbf{e}_{2,i}$，拼成右手旋转矩阵 $\mathbf{R}_i = [\mathbf{e}_{1,i}, \mathbf{e}_{2,i}, \mathbf{e}_{3,i}] \in SO(3)$（满足 $\mathbf{R}_i^\top\mathbf{R}_i = \mathbf{I}_3, \det\mathbf{R}_i = +1$）。
  前向加噪时，两个子流形解耦演化：① $\text{C}_\alpha$ 坐标 $\mathbf{t}_i$ 在零质心 $\mathbb{R}^3$ 空间执行标准欧氏 Ornstein–Uhlenbeck 高斯扩散；② 旋转矩阵 $\mathbf{R}_i$ 不能做破坏正交性的矩阵加减，而是沿紧致李群 $SO(3)$ 上的黎曼布朗运动采样 **各向同性旋转高斯分布 $\mathcal{IG}_{SO(3)}(\mathbf{R}_t \mid \mathbf{R}_0, \sigma_t^2)$** ——设相对旋转矩阵 $\Delta\mathbf{R} = \mathbf{R}_0^\top\mathbf{R}_t$ 的测地转角为 $\omega = \arccos\!\big(\frac{\operatorname{tr}(\Delta\mathbf{R}) - 1}{2}\big) \in [0, \pi]$，其关于 Haar 测度的角密度由不可约特征标级数精确给出：
  $$f_{\mathcal{IG}}(\omega; \sigma_t^2) = \sum_{\ell=0}^{\infty} (2\ell + 1) \exp\!\left(-\frac{\ell(\ell + 1)\sigma_t^2}{2}\right) \frac{\sin\!\big((\ell + 1/2)\omega\big)}{\sin(\omega / 2)}$$
  当 $\sigma_t \to \infty$ 时级数仅剩 $\ell = 0$ 常数项，精确收敛至 $SO(3)$ 均匀 Haar 分布；反向去噪时网络（微调自 RoseTTAFold 结构模块）直接预测干净参考帧 $\hat{T}_{0,i} = (\hat{\mathbf{R}}_{0,i}, \hat{\mathbf{t}}_{0,i})$ 并在李代数切空间 $\mathfrak{so}(3)$ 沿指数映射测地线步进！
- **靶向结合蛋白（Mini-binder）设计**：通过简洁的 Contig 拓扑DSL（例如 `'contigmap.contigs=[A1-150/0 70-100]'` 配合 `'ppi.hotspot_res=[A59,A83,A91]'`），表示冻结保留靶点蛋白 A 链 1–150 号残基，断开链（`/0`）后瞄准三个表面热点残基从高斯噪声从头生长一条长 70–100 残基的全新结合蛋白主链；
- **全原子小分子结合蛋白/人工酶从头设计（RFdiffusionAA / RFdiffusion3）**：反过来固定小分子配体或催化过渡态辅因子，围绕其从头定制生长高互补蛋白质口袋。

### 16.6.2 三阶段模型自洽可设计性筛选：RFdiffusion $\to$ ProteinMPNN $\to$ ESMFold
由于 RFdiffusion 仅输出无侧链身份的纯几何主链，工程上普遍串联**跨模型重折叠自洽往返测试（*In Silico* Self-Consistency Filter）** 提供模型层面的可设计性支持（注意：鉴于生成模型与折叠预测器共享 PDB 结构先验，低 `scRMSD` 仅代表跨模型几何自洽筛选通过，蛋白是否真实可溶表达、单体不聚集并高亲和力结合靶标仍必须由重组表达、圆二色谱/SEC 与 SPR/晶体学湿实验独立证实）：
1. **RFdiffusion** 生成候选主链（平均相邻 $\text{C}_\alpha\text{–C}_\alpha$ 间距为 $3.76\sim 3.80\,\text{\AA}$）；
2. **ProteinMPNN 任意排列自回归逆折叠（Dauparas et al., *Science* 2022）**：给定纯主链四原子 $\{\text{N}, \text{C}_\alpha, \text{C}, \text{O}\}$，首先由理想四面体几何解析构造虚拟侧链锚点 $\mathbf{x}_{\text{C}_\beta} = -0.5827\,\mathbf{b} + 0.5680\,\mathbf{n} - 0.5407\,(\mathbf{b}\times\mathbf{n}) + \mathbf{x}_{\text{C}_\alpha}$（连甘氨酸位点也赋予虚拟 $\text{C}_\beta$ 以避免泄露甘氨酸身份！），在每个残基最近邻 $k=48$ 空间图上用高斯径向基函数（RBF）编码成对 25 组原子间距离，并通过**随机排列次序自回归（Order-Agnostic Autoregression）** $\log p_\theta(\mathbf{s} \mid \mathbf{X}, \boldsymbol{\pi}) = \sum_{m=1}^{L} \log p_\theta\big(s_{\pi(m)} \mid \mathbf{s}_{\pi(<m)}, \mathbf{X}\big)$ 在低温 `sampling_temp = 0.1`（锐化 Softmax 分布 $p_i \propto \exp(z_i / T)$ 压制高熵疏水暴露错误）下为每条主链逆向设计 8 条候选氨基酸序列（同时天然支持锁定活性位点残基不变、多聚对称链绑定解码 `tied_positions`！）；
3. **ESMFold** 在完全看不见设计主链的前提下从单序列盲测重折叠，计算 Kabsch 叠合后的主链自洽偏差 **`scRMSD`** 与置信度 **`pLDDT`**——通过门槛为 **`scRMSD < 2.0 Å` 且 `pLDDT > 70`**：

![图 16.14：RFdiffusion 主链经 ProteinMPNN 逆折叠与 ESMFold 独立重折叠的自洽可设计性验证（scRMSD = 0.43 Å）及 60–150 残基长度扩展实验](images/book_pdf/p1158_img1_oid38191.png)

> **【实测规律】**：80 残基三类不同拓扑主链的 24 条设计序列中有 **23 条（95.8%）通过可设计门控**（三螺旋束最优达亚埃级 `scRMSD = 0.43 Å, TM-score = 0.98, pLDDT = 90`）；该历史样本在 60 至 150 残基梯度上通过率从 **58% 到 88%**，不能据此推断长度越大必然越易设计（注：真实靶点表面条件结合剂设计因额外受制于跨链界面能量，通过率显著低于无条件单体，工业管线通常大规模采样数千至上万主链并串联界面自由能打分后再推进基因合成）。

---

## 16.7 从生成洪流到湿实验分诊：Boltz-2 多模态共折叠连接器

### 16.7.1 预计算深层 MSA 注入与“结构高置信 $\neq$ 真实结合”分诊实证
生成模型每小时可产出数万个合法新分子，亟需全原子共折叠与亲和力模型 **Boltz-2** 充当连接生成端与湿实验合成队列的**分诊守门员（Triage Connector）**（工程加速技巧：对人类靶点如 $\text{A}_{2\text{A}}$ `P29274`，直接本地注入预计算的 17,819 条深层同源序列 MSA，避免在线比对服务器排队瓶颈；单次亲和力评估配体上限为 128 个原子）。

将前文 FlowMol3 无条件生成的全场最高类药性分子（`QED = 0.92, SA = 1.6`，图 16.15）送入 Boltz-2 对抗腺苷 $\text{A}_{2\text{A}}$ 受体：

![图 16.15：送入 Boltz-2 分诊台的 FlowMol3 无条件生成冠军类药分子（QED = 0.92, SA = 1.6）结构与理化档案](images/book_pdf/p1159_img1_oid38227.png)

![图 16.16：Boltz-2 对无条件生成分子的 A2A 分诊结果——极高的复合物界面几何置信度（左，ipTM ≈ 0.95）配对果断的二分类结合门控否决（右，P(binder) = 0.09）](images/book_pdf/p1161_img1_oid38260.png)

> **【双头分诊信号解读与模型预测边界（图 16.16）】**  
> 1. **高 `ipTM`（`0.949`）仅代表“给定该分子放入蛋白体系时，共折叠网络对相对界面几何排布有较高置信度”，本身并不预测结合自由能！**  
> 2. **联合审查二分类结合概率头与连续效价头的内部自洽性**：Boltz-2 二分类头对该无靶向生成分子给出极低的结合概率预测 `P(binder) = 0.093`（将其列为低优先级候选），而连续回归头仍无条件输出 `affinity_pred_value = 1.166`（表面折合 $14.7\,\mu\text{M}$，预测效力强于（预测 IC50 小于）共晶阳性对照咖啡因 `P(binder) = 0.622` 的连续头折合值 $25\,\mu\text{M}$）。这展示两个头可能给出不同排序；仅此个案不能识别训练约束或校准失效原因；同时需保持严谨——由于该从头生成分子尚未经体外 $\text{A}_{2\text{A}}$ 放射性配体竞争结合实测，`P(binder) = 0.093` 仅代表**模型分诊低优先级信号**而非已确证实验真阴性（具体门控阈值与边界复测策略仍须如第 13 章所述在含实测阴阳性对照的开发集上权衡假阴性代价后确定）。

---

### 16.7.2 受控盲评对决：口袋条件化究竟带来了多少真实增益？

在完全一致的 $\text{A}_{2\text{A}}$ 序列配置下，对 **7 个代表性配体**（1 个共晶真阳性咖啡因 + 5 个高 QED 口袋条件生成分子 DiffSBDD + 1 个高 QED 无条件生成分子 FlowMol3）同步在**本地锁定开源版**与**云端微服务版**两套独立实现上开展受控分诊盲评：

| 配体标识 | 生成来源类别 | 类药性 QED | **本地 GPU `P(binder)`** | **云端服务 `P(binder)`** | 本地名次 | 云端名次 | 结合门控结论（`> 0.50`） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`caffeine_control`** | `3RFM` 共晶真阳性对照 | 0.5385 | **`0.6219`** | **`0.6172`** | **1** | **1** | **✅ 双实现唯一通过！** |
| **`diffsbdd_3rfm_0`** | 口袋条件生成（DiffSBDD） | 0.7289 | **`0.4440`** | `0.3828` | 2 | 3 | ❌ 未过（紧逼门控线） |
| **`diffsbdd_3rfm_2`** | 口袋条件生成（DiffSBDD） | 0.7900 | `0.4391` | **`0.4080`** | 3 | 2 | ❌ 未过 |
| **`diffsbdd_3rfm_16`** | 口袋条件生成（含腈基 `C#N`） | 0.6974 | `0.2647` | `0.2202` | 4 | 4 | ❌ 未过 |
| **`diffsbdd_3rfm_18`** | 口袋条件生成（DiffSBDD） | 0.6733 | `0.1564` | `0.1391` | 5 | 5 | ❌ 未过 |
| **`flowmol3_ref`** | **无条件生成（FlowMol3）** | **0.9236** | **`0.0906`** | **`0.0931`** | 6 | 6 | ❌ 未过 |
| **`diffsbdd_3rfm_4`** | 口袋条件生成（DiffSBDD） | 0.6682 | `0.0680` | `0.0562` | 7 | 7 | ❌ 未过 |

![图 16.17：7 个代表配体在本地开源版（红）与云端微服务版（灰蓝）双实现下的结合概率高度一致性对比（Spearman ρ = 0.964）](images/book_pdf/p1163_img1_oid38297.png)

![图 16.18：Boltz-2 共折叠预测的最高分口袋条件生成分子（#0，P = 0.444）嵌入 A2A 口袋姿态（a）及其与共晶咖啡因结合体积的精准重合（b）](images/book_pdf/p1164_img1_oid38312.png)

![图 16.19：Boltz-2 为无条件生成分子共折叠出的 A2A 复合物三维视图（几何置信高、结合分数约 0.09，尚无实测阴性标签）](images/book_pdf/p1165_img1_oid38327.png)

> **【四大终极实证启示】**  
> 1. **阳性对照排在首位**是必要的方向检查之一；单个阳性不足以检验校准、特异性或阈值有效性。
> 2. **选出的两个分子预测分数相差约 4.9 倍**（0.444/0.091），不等于真实结合概率提升，更不能作为口袋条件化的因果增益；需匹配采样预算、筛选规则、分子性质并进行批量实测。
> 3. **QED 与靶点结合衡量不同属性**，高 QED 不保证结合，但这不意味着两者统计独立或完全正交。增加采样量也不保证出现活性苗头，必须检验模型覆盖与实验命中率。
> 4. **这 7 个配体的两个实现排序较一致**（Spearman ρ=0.9643，按表中概率重算 Pearson r≈0.9943）；它支持有限输入上的实现一致性，不代表独立生物学复现或总体校准。

---

## 专题核心知识复盘与实战工程避坑 Checklist

### 1. 四大三维生成与共折叠范式对比矩阵
| 核心维度 | 潜空间 VAE / HierVAE | 三维扩散 DDPM / DiffSBDD | 三维流匹配 FlowMol3 / SimpleFold | 全原子共折叠分诊 Boltz-2 |
| :--- | :--- | :--- | :--- | :--- |
| **生成动力学** | 潜变量条件解码，可自回归或迭代组装 | 学习反向过程，可随机或确定性采样 | 连续流 ODE；部分分子模型结合离散 CTMC | 全原子结构预测与亲和力输出 |
| **步数开销** | 依解码器与分子大小而定 | 依参数化、求解器与质量要求而定 | 本例二维 8 步、FlowMol3 探索配置 50 步；非统一速度比 | recycling、扩散步数与样本数均计入成本 |
| **核心长处** | 紧凑潜空间与条件重构 | 可复用生成、局部加噪优化和 inpainting | 条件路径可灵活设计，适当配置下少步采样 | 免实验复合物输入，提供结构与亲和力筛选信号 |
| **主要风险点** | 潜表示信息损失与几何有效性 | 几何、键级后处理与模型/采样误差 | 有限数据记忆、离散化误差和条件覆盖 | 结构置信不等于结合；预测须用实测对照校准 |

### 2. 血泪工程避坑 Checklist
- [ ] **解析含 SMILES 的注释表格严禁传入 `comment="#"`**：在 SMILES 语法中 `#` 代表**三键（如腈基 `C#N`、炔基 `C#C`）**！使用 `comment="#"` 会在行中静默截断所有含三键分子且不抛异常；必须仅剥离以 `#` 开头的首部注释行：
  ```python
  import pandas as pd

  def read_smiles_table_preserving_triple_bonds(raw_text: str) -> pd.DataFrame:
      import io
      lines = raw_text.splitlines()
      start = next((i for i, ln in enumerate(lines) if ln.strip() and not ln.lstrip().startswith("#")), len(lines))
      if start == len(lines):
          raise ValueError("表格没有标题或数据行")
      return pd.read_csv(io.StringIO("\n".join(lines[start:])))
  ```
- [ ] **全原子三维分子转二维打分必经两步清理**：先 `Chem.RemoveHs(mol)` 再计算 QED 与 SA，紧接 `Chem.AssignStereochemistry(mol, cleanIt=True, force=True)` 消除甲基/三氟甲基残留的伪手性标记。
- [ ] **三维生成质检三件套缺一不可**：在 RDKit 2D 合法率之外，必须同步核查 **PoseBusters**（移除待替换的共晶配体，保留并正确配置必要金属/辅因子）、**连续力场构象张力能（UFF Strain Energy）** 与**独立模型盲重对接交叉验证**。
- [ ] **协同审查结合概率与连续效价并独立核验权重许可证**：切勿将共折叠 `ipTM` 当作结合活性，对低 `affinity_probability_binary` 候选分子的连续回归读数保持警惕并在实测对照集上标定门控阈值；商用上线前务必独立核验预训练权重与分发渠道许可条款。

## 阅读自测

**前向加噪怎样利用累计系数一次到达指定时刻？**

先计算每步保留信号比例的累积乘积，再按其平方根混合干净样本和标准噪声，即可直接采样指定时刻。

**固定模型、改变步数及随机性时怎样比较样本质量？**

固定权重、初始样本及指标，分别改变步数和随机性，并记录网络调用数及耗时。不同实现使用的步数不一定等价。

**二维双月的八步均值究竟来自哪种采样器与什么比较？**

归档四采样器表的五种子均值为流匹配 0.00998、祖先 DDPM 0.04072。相近文字中的另一数值不能和此表混算。

**相同随机种子的步数扫描该保留哪些配对信息？**

应保存每个种子在各步数下的成败。总数 5/12 和 10/12 给出边际变化，却不给出从成功转失败的个数。

**二维图合法能否保证可行的三维构型？**

图的价键可解析仍可能有严重的键角、键长或构象张力问题。需在同一批分子上分别检查图、分子内几何和蛋白环境。

**共折叠的二分类概率与结构置信度各表示什么？**

界面置信度评价几何预测，分类头给出模型的结合分数。两套实现对同一批样本的一致性只说明输出可重复，不替代结合实验。
