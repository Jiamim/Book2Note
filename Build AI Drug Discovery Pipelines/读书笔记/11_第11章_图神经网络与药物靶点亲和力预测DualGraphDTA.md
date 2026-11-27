# 第 11 章：图神经网络与药物-靶点结合亲和力预测——DualGraphDTA 双流架构实战

> **本章核心脉络**：前序序列模型与哈希指纹将分子压缩为一维字符串或定长比特串，迫使网络耗费容量去间接重构原本直观的原子键合与环系拓扑。本章正式进入**几何与图表示学习（Graph Representation Learning）** 领域，聚焦虚拟筛选与多药理学的核心桥梁任务——**药物-靶点结合亲和力（Drug-Target Affinity, DTA）连续回归预测**。通过打破早期混合架构（分子用图、蛋白用一维卷积）的模态不对称性，融合同源多序列比对（MSA）、二维残基空间接触图（2D Contact Maps）与贝叶斯伪计数位置特异性打分矩阵（PSSM），将小分子配体（78 维原子图）与大分子靶点蛋白（54 维残基相互作用图）**对称构建为属性图**；进而从置换不变性/等变性公理出发，完整推导消息传递神经网络（MPNN）、**GCN** 对称归一化邻接传播算子、**GAT** 掩码多头注意力、**GIN** 单射多重集聚合与 **1-WL 图同构表达力上限证明**，剖析深层 GNN **过平滑（Over-smoothing）与过挤压（Over-squashing）** 谱机理，并基于 PyTorch Geometric 块对角零填充批图拼接实现对称双流架构 **`DualGraphDTA`**。

---

## 本章知识体系导览

1. **药物-靶点亲和力（DTA）建模范式、黄金基准与四级泛化评估（11.1 节）**：二分类化合物-蛋白相互作用（CPI）vs. 连续亲和力回归（DTA）；三代 DTA 架构演进（双 1D-CNN $\to$ 分子图+蛋白序列 CNN $\to$ 对称双图 `DualGraphDTA`）；**DAVIS**（激酶组全连接矩阵与 $\text{p}K_d = 5.0$ Kd 标度右删失、pKd 标度左删失的边界尖峰）与 **KIBA**（多源异质活性融合稀疏矩阵）对比；**热启动（Warm-start）与三类冷启动（Cold-drug / Cold-target / Both-cold）** 泛化测试；MSE、**一致性指数（Concordance Index, CI）** 与**过原点校准修正决定系数 $r_m^2$** 完整推导。
2. **小分子图构建与 78 维原子特征工程（11.2 节）**：分子图 $G=(V,E)$ 的四种图表示（三维球棍、抽象拓扑图、稠密邻接矩阵、稀疏 COO 边表 `edge_index`）；RDKit 构建双向有向边、对角自环及含盐孤立离子防丢节点保护；**78 维多热原子特征矩阵**与行和归一化契约。
3. **蛋白质残基相互作用图：二维接触图与贝叶斯伪计数 PSSM（11.3 节）**：氨基酸残基粗粒化图抽象；`HHblits` + `HHfilter` 多序列比对流水线；共进化补偿突变与 $8\,\text{\AA}$ 二维接触图（刚体旋转平移不变性及为何无缺口预测接触图反超残缺实验晶体接触图）；五大侧链理化阵营、**21 槽位贝叶斯伪计数平滑 PPM/PSSM 严格推导**与 **54 维残基特征矩阵**（及现代 ESM-2 / SaProt 语言模型嵌入升级路径）。
4. **图神经网络（GNN）数学基石（11.4 节）**：邻接矩阵展平违背**置换不变性/等变性**严格证明；MPNN 局部感受野与 **Battaglia 边-点-图三级更新方程**；**GCN** 对称归一化邻接传播算子推导；**GAT** LeakyReLU 掩码多头注意力与咖啡因药效团可解释性；**GIN** $(1+\epsilon)$ 单射求和更新与 **Weisfeiler-Lehman（1-WL）图同构表达力定理**（含 Mean/Max 失明数值反例与十氢化萘高阶环盲区）；全局池化与深层 **过平滑 / 过挤压** 马尔可夫平稳分布解释。
5. **DualGraphDTA 双流架构与 PyTorch Geometric 块对角批处理（11.5 节）**：分子流与蛋白流逐层张量形状追踪、双模态融合与沙漏 MLP 回归头；PyG **块对角不相交并集批图（Block-Diagonal Disjoint Union Batch Graph）** 变长异质双图零填充并行批处理与全套可运行实现。
6. **GCN / GAT / GIN 收敛动力学实证、跨版本权重无损迁移与三维等变前沿（11.6–11.7 节）**：DAVIS 与 KIBA 上三类算子的收敛与过拟合规律、全量基准表现（双库 $\text{CI} = 0.904$）、PyG 跨大版本权重转置与防静默丢参校验，以及多药理学、抗生素 Halicin 发现与 **$E(3)/SE(3)$-等变几何图网络**演进。

---

## 11.1 药物-靶点亲和力（DTA）预测：范式演进、基准与评估体系

### 11.1.1 从二分类到连续回归、从非对称序列到对称双图的演进

1. **从二分类 CPI 到连续回归 DTA**：早期方法将配体-受体识别简化为二分类化合物-蛋白相互作用（CPI，仅输出 `0/1`），人为抹杀了纳摩尔级强效抑制剂（$1\text{ nM}$）与微摩尔级弱结合物（$5\,\mu\text{M}$）之间数千倍的浓度比；对应自由能差需取其对数。现代管线统一将其建模为**连续回归任务——药物-靶点亲和力（DTA）预测（CPI 分类仍适用于明确的筛选阈值任务，并未被统一取代）**：
   $$f_\Theta : (\mathcal{G}_{\text{drug}},\, \mathcal{G}_{\text{target}}) \longrightarrow \hat{y} \in \mathbb{R}$$
2. **DTA 深度架构的三代跃迁**：
   - **第一代（双流 1D-CNN，如 DeepDTA）**：分别对 SMILES 字符串与氨基酸序列做一维卷积，丢失了显式成键拓扑（如苯环首尾相连的碳原子在字符串中被迫相隔 6 个字符）；
   - **第二代（非对称混合架构 2D-GNN + 1D-CNN，如 GraphDTA）**：药物端升级为分子图 GNN，但蛋白端仍停留在一维序列卷积，无法显式感知序列相隔上百位却在三维折叠后共同围成结合口袋的空间邻近残基；
   - **第三代（完全对称双图神经网络 2D-GNN + 2D-GNN，`DualGraphDTA` / DGraphDTA）**：通过共进化或折叠接触图将靶点蛋白同步构建为残基空间交互图，实现双模态对称图表示学习：

![图 11.1：用于药物-靶点亲和力连续预测的对称双流图神经网络（DualGraphDTA）全景架构](images/book_pdf/p0523_img1_oid15212.png)

> **【图解与核心机制剖析】**  
> - **配体分子流（上支路）**：药物 SMILES 经 RDKit 解析为重原子节点（78 维多热特征）与共价键边构成的分子图，流经 3 层分子 GNN 与全局均值池化浓缩为 128 维配体表征；  
> - **靶点蛋白流（下支路）**：蛋白氨基酸序列经多序列比对与接触预测构建为残基节点（54 维进化+生化特征）与 $<8\,\text{\AA}$ 空间接触边构成的残基交互图，流经对称的 3 层蛋白 GNN 与全局均值池化浓缩为 128 维靶点表征；  
> - **跨模态融合回归头（右端）**：双流向量拼接为 256 维联合表征，经沙漏型多层感知机输出连续亲和力预测值（如 $\text{p}K_d = 8.42$）。

---

### 11.1.2 两大权威基准数据集深度剖析：DAVIS vs. KIBA

| 对比维度 | **DAVIS 激酶组选择性数据集** (Davis et al., 2011) | **KIBA 多源整合激酶数据集** (Tang et al., 2014) |
| :--- | :--- | :--- |
| **构建动机** | 实测激酶抑制剂横跨**人类催化蛋白激酶组（覆盖 $>80\%$）** 的完整正交结合谱与脱靶选择性 | 统计融合公共库中异质不可直接通约的 **$K_d, K_i, \text{IC}_{50}$** 多源读数，建立数据驱动的综合活性标尺，仍受来源、测定条件和缺失机制影响 |
| **独特药物分子数** | **68 个**临床与探针级激酶抑制剂 | **2,111 个**小分子化合物（分子数约为 DAVIS 的31倍，不能据此换算骨架多样性） |
| **独特靶点蛋白数** | **442 个**人类激酶（ATP 口袋高度同源保守） | **229 个**激酶家族蛋白 |
| **配对总数与矩阵稠密度** | **30,056 对**（$68 \times 442$，**整理后的稠密标签矩阵，含默认弱结合值**） | **118,254 对**（占全部可能配对 $483,419$ 的 **24.5% 稀疏矩阵**） |
| **亲和力标度与方向** | **$\text{p}K_d = 9 - \log_{10}(K_d\text{ [nM]}) \in [5.00, 10.8]$**（越大结合越强） | 无量纲 **KIBA 整合分 $\in [9.1, 16.1]$**（经取反平移约定越大结合越强，注意量纲并非 $\text{p}K_d$） |
| **标签分布统计特征** | **强右偏截断分布**：超 70% 样本堆积在检测上限尖峰 $\text{p}K_d = 5.00$！ | **平滑单峰近对称分布**：集中于 $11 \sim 13$ 区间（均值 $11.75 \pm 0.83$） |

#### DAVIS 数据集 $\text{p}K_d = 5.00$ 巨型尖峰的实验删失根源与建模警示
DAVIS 的常用 DTA 整理版本将大量弱结合或未测得定量亲和力的配对编码为 $K_d=10{,}000\,\mathrm{nM}$。应核查原始测定标记，不能把所有默认值都说成同一滴定检测限下的精确观测；若表示 $K_d\ge10\,\mu\mathrm M$，则在 pKd 标度为左删失 $\mathrm{p}K_d\le5$：
$$\text{p}K_d = -\log_{10}\!\left(\frac{10,000\text{ nM}}{10^9\text{ nM/M}}\right) = -\log_{10}(10^{-5}) = \mathbf{5.00}$$
大量边界标签会支配全局 MSE；评估时应同步汇报常数/单实体基线、分靶点指标、可定量结合子集误差与排序表现。$\operatorname{CI}$ 与 $r_m^2$ 本身不能恢复未知删失对内部的真实次序，保留原始不等号标记时可进一步采用删失区间似然建模，绝不能单凭低 MSE 宣称模型已精确分辨弱结合强度。

![图 11.2a：DAVIS 数据集（pKd）与 KIBA 数据集（KIBA Score）各抽样 1,000 条交互记录的亲和力小提琴分布](images/book_pdf/p0526_img1_oid15320.png)

![图 11.2b：DAVIS 右删失底座尖峰分布与 KIBA 对称纺锤形分布的定量统计对比](images/repo_figures/figures/ch11/dataset_distributions.png)

---

### 11.1.3 泛化评估的四重严苛阶梯：热启动、实体 ID 冷启动与相似度聚类冷启动

1. **热启动随机配对划分（Warm-Start / Random Pair Split）**：随机切分已知 $(d_i, t_j, y_{ij})$ 配对。测试对 $(d^*, t^*)$ 虽未共现，但药物 $d^*$ 与靶点 $t^*$ 各自均在训练集其他配对中反复出现——本质考核**已知化合物与靶点矩阵的缺失值补全（Matrix Completion）**，会显著高估对未知实体的泛化力；
2. **冷药物划分（Cold-Drug Split）**：隔离训练与测试化合物，模拟**针对已知靶点虚拟筛选外部化合物库**。注意必须严格区分**按实体 ID 划分（Entity-ID Cold Split）**与**按结构相似度聚类划分（Scaffold / Tanimoto $< 0.4$ Cluster Split）**——仅按分子 ID 去重仍会让仅差一个甲基或卤素的专利同系物横跨训练/测试集，按骨架或指纹聚类隔离有助于评估结构外推，但二者定义不同，且不能自动保证跨集合最大 Tanimoto 低于某阈值，须直接测量；
3. **冷靶点划分（Cold-Target Split）**：隔离训练与测试蛋白质，模拟**针对新发疾病靶点开展老药重定位**。同理，激酶组内部大量旁系同源蛋白序列一致性超过 $50\%$（ATP 口袋更是高度保守），仅按蛋白 ID 划分仍含同源记忆捷径，严格外推评估须按序列一致性阈值（如 MMseqs2 / CD-HIT $< 30\%$）或蛋白家族聚类隔离；
4. **双冷划分（Both-Cold Split）与单模态边际捷径基线（Marginal Shortcut Baselines）**：测试配对中的化合物簇与蛋白家族双双未在训练集出现，考核零记忆物理化学互补外推天花板。工程审计双流拼接架构时，还应同步评测 **“仅药物流（Ligand-Only）”与“仅靶点流（Target-Only）”边际均值基线**——防止模型未真正学到配体-口袋交叉识别，仅靠拟合某药在全激酶组上的平均混杂度（Promiscuity）或某激酶的平均易结合度便在热启动/单边冷启动中取得虚高 CI！

---

### 11.1.4 DTA 五大核心评估指标数学原理推导

设测试集含 $N$ 个配对，真值向量 $\mathbf{y}$、预测向量 $\hat{\mathbf{y}}$：
1. **MSE、MAE 与 RMSE 的浓度倍数物理换算**：在 $\text{p}K_d = -\log_{10}(K_d\text{ [M]})$ 对数标尺上，平均绝对误差 $\text{MAE}$ 直接给出解离常数 $K_d$ 的精确**几何平均误差倍数** $10^{\text{MAE}} = \exp\!\bigl(\mathbb{E}[|\ln(K_d^{\text{pred}} / K_d^{\text{true}})|]\bigr)$；而均方根误差对大离群残差赋予更高惩罚，如 $\text{MSE} = 0.202 \implies \text{RMSE} = 0.449\text{ p}K_d$ 单位，对应对数均方根误差倍数因子 $10^{\text{RMSE}} = 10^{0.449} \approx \mathbf{2.81\text{ 倍}}$（由 Cauchy-Schwarz 不等式恒有 $10^{\text{MAE}} \le 10^{\text{RMSE}}$，是否接近测定噪声须用同协议重复实验估计，不能由该误差值独立判断）。
2. **一致性指数（Concordance Index, CI —— 首要排序指标）**：遍历所有真值不等的有序对 $y_i > y_j$，统计预测保持同序 $\hat{y}_i > \hat{y}_j$ 的比例（平局赋 `0.5` 分以杜绝常数输出作弊）：
   $$\operatorname{CI} = \frac{1}{Z} \sum_{y_i > y_j} h(\hat{y}_i - \hat{y}_j), \qquad Z = \sum_{1 \le j < i \le N} \mathbb{I}(y_i \neq y_j), \qquad h(u) = \begin{cases} 1.0, & u > 0 \\ 0.5, & u = 0 \\ 0.0, & u < 0 \end{cases}$$
   完美排序 $\operatorname{CI} = 1.0$，与真值独立的随机排序在期望上为 0.5；常数输出在有可比对时因预测并列而恰为 0.5（因阶跃函数 $h(u)$ 梯度几乎处处为零、在跳变点不可导，训练用光滑 MSE 代理优化，评测用 CI 检验排序）。
3. **过原点校准修正决定系数 $r_m^2$（惩罚非零截距偏移及其纯乘法尺度盲区）**：普通皮尔逊平方相关 $r^2$ 对任意正斜率仿射偏移 $\hat{y} = a y + b$（$a > 0$）完全失明（如真值 $+10$ 仍得 $r^2 = 1.0$）。通过最小化无截距残差平方和 $\min_k \sum_{i=1}^N (y_i - k\hat{y}_i)^2$ 求得强制过原点最佳斜率与无截距决定系数：
   $$k = \frac{\sum_{i=1}^N y_i \hat{y}_i}{\sum_{i=1}^N \hat{y}_i^2}, \qquad r_0^2 = 1 - \frac{\sum_{i=1}^N (y_i - k\hat{y}_i)^2}{\sum_{i=1}^N (y_i - \bar{y})^2}$$
   QSAR 理论定义为 $r_{m,\text{Roy}}^2 = r^2\big(1 - \sqrt{|r^2 - r_0^2|}\big)$（注：DTA 经典基准排行榜传统沿用四次方变体 $r_{m,\text{bench}}^2 = r^2\big(1 - \sqrt{|r^4 - r_0^4|}\big)$，横向对标历史文献时需统一口径；外部测试集 $r_m^2 > 0.5$ 为常用门槛）。**但必须洞悉 $r_m^2$ 的代数盲区**：若预测存在纯乘法尺度失真 $\hat{\mathbf{y}} = 2\mathbf{y}$（无截距偏移但数值翻倍），过原点回归斜率会自动取 $k = 0.5$ 将尺度误差完全吸收，使 $k\hat{y}_i \equiv y_i \implies r_0^2 = r^2 = 1.0 \implies r_m^2 = 1.0$！因此 $r_m^2$ 绝不能替代绝对误差指标，必须与 **RMSE / MAE、普通决定系数 $R^2$（`r2_score`）及斜率 $k \approx 1$ 校验**联合汇报。

---

## 11.2 小分子图构建与 78 维原子特征工程

### 11.2.1 分子图的四种图表示与稀疏 COO 边表复杂度优势

小分子表示为属性图 $G_{\text{mol}} = (V_{\text{mol}}, E_{\text{mol}}, \mathbf{X}_{\text{mol}})$（重原子数 $N_a = |V_{\text{mol}}|$）：

![图 11.3a：阿司匹林（Aspirin）的四种图表示对比——三维球棍模型、抽象拓扑图、稠密邻接矩阵与稀疏边表](images/book_pdf/p0530_img1_oid15452.png)

![图 11.3b：阿司匹林（13 个重原子、13 根共价键）的四种图数据结构精确对照](images/repo_figures/figures/ch11/molecular_graph_representations.png)

> **【稀疏存储优势】**：稠密邻接矩阵 $\mathbf{A} \in \{0,1\}^{N\times N}$ 空间开销为 $\mathcal{O}(N^2)$ 且绝大部分元素为零；而稀疏坐标格式（COO `edge_index` $\in \mathbb{Z}^{2 \times |E|}$）仅存储真实成键原子对与自环，将边索引存储降至 **$\mathcal{O}(|E|)$**；节点特征和线性投影仍需存储与计算，消息传递开销还取决于特征维度（例如阿司匹林 13 个重原子、13 根共价键拆为 $26$ 条双向有向边加 $13$ 条对角自环，共精确生成 **`39` 条有向边**）。

### 11.2.2 78 维多热原子节点特征规范与构图实现

| 特征分组 | 化学属性 | RDKit 接口 | 编码维度与取值集合 | 物理与药效团识别意义 |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **元素符号** | `atom.GetSymbol()` | **44 维** One-Hot（43 种常见药用/金属元素 + 未知兜底 `'X'`） | 区分电负性、原子半径与杂环配位特性 |
| **2** | **重原子连接度** | `atom.GetDegree()` | **11 维** One-Hot（`0..10`） | 刻画支化度与局部空间位阻（弥补 GCN 度归一化损失） |
| **3** | **连接总氢原子数** | `atom.GetTotalNumHs()` | **11 维** One-Hot（`0..10`） | 隐式氢图下精准识别**氢键供体（$-\text{OH}, -\text{NH}_2$）** |
| **4** | **隐式价数** | `atom.GetValence(IMPLICIT)` | **11 维** One-Hot（`0..10`） | 反映 RDKit 隐式价数；不等同于杂化态或电子态 |
| **5** | **芳香性标志** | `int(atom.GetIsAromatic())` | **1 维** 二值 `{0, 1}` | 标记共轭平面环系（主导口袋 **$\pi\text{-}\pi$ 堆积**） |
| **总计** | — | — | **78 维**（最后执行**行和归 1 缩放** $\mathbf{x}_v / \sum_j x_{v,j}$） | 输出总和恒为 $1.0$ 的标准化初始原子嵌入 |

```python
import numpy as np
import networkx as nx
from rdkit import Chem

ATOM_SYMBOLS = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca",
    "Fe", "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag",
    "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni",
    "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb", "X",
]

def one_of_k_encoding_unk(val, allowable_set: list) -> list[bool]:
    if val not in allowable_set:
        val = allowable_set[-1]
    return [val == s for s in allowable_set]

def extract_78d_atom_features(atom: Chem.Atom) -> np.ndarray:
    feats = (
        one_of_k_encoding_unk(atom.GetSymbol(), ATOM_SYMBOLS)
        + one_of_k_encoding_unk(atom.GetDegree(), list(range(11)))
        + one_of_k_encoding_unk(atom.GetTotalNumHs(), list(range(11)))
        + one_of_k_encoding_unk(atom.GetValence(Chem.ValenceType.IMPLICIT), list(range(11)))
        + [int(atom.GetIsAromatic())]
    )
    arr = np.asarray(feats, dtype=np.float32)
    return arr / (arr.sum() + 1e-10)

def smiles_to_molecular_graph(smiles: str) -> tuple[int, np.ndarray, np.ndarray]:
    """将 SMILES 转化为 (重原子数 N_a, (N_a, 78) 节点特征矩阵, (2, N_edges) COO 有向自环边索引)"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"无法解析或零原子的 SMILES: {smiles}")

    n_atoms = mol.GetNumAtoms()
    x_mat = np.vstack([extract_78d_atom_features(atom) for atom in mol.GetAtoms()])

    # 关键防御：必须先显式注册全部 0..n_atoms-1 节点，防止含无共价键抗衡离子的盐类丢失孤立离子节点！
    g = nx.Graph()
    g.add_nodes_from(range(n_atoms))
    g.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
    g_dir = g.to_directed()

    edges = list(g_dir.edges) + [(i, i) for i in range(n_atoms)]
    edge_index = np.asarray(edges, dtype=np.int64).T
    return n_atoms, x_mat, edge_index
```

---

## 11.3 蛋白质残基相互作用图：二维接触图与贝叶斯伪计数 PSSM

### 11.3.1 残基级粗粒化图抽象与多序列比对（MSA）特征流水线

全原子蛋白图动辄上万节点；采用**残基级粗粒化（Coarse-Grained）图抽象** $G_{\text{pro}} = (V_{\text{pro}}, E_{\text{pro}}, \mathbf{X}_{\text{pro}})$——以每个氨基酸残基为节点（共 $L$ 个），以三维折叠态下空间距离靠近（$C_\beta\text{–}C_\beta < 8\,\text{\AA}$，甘氨酸取 $C_\alpha$）的残基对为边：

![图 11.4：从单一蛋白质氨基酸序列构建残基空间接触边与 54 维进化生化节点特征的完整流水线](images/book_pdf/p0538_img1_oid15649.png)

> **【三路并行特征流】**：目标蛋白序列经 `HHblits`（检索同源序列）与 `HHfilter`（90% 一致性去冗余）构建多序列比对（MSA）后：① 左路通过共进化补偿突变信号预测 $L\times L$ 二维接触图确定空间图边；② 中路统计 21 维位置特异性打分矩阵（PSSM）；③ 右路提取 21 维残基独热编码与 12 维侧链理化属性，合并为 $L \times 54$ 节点特征矩阵。

---

### 11.3.2 二维接触图（2D Contact Maps）：SE(3) 不变性与完整覆盖优势

![图 11.5a：三维折叠主链到二维接触矩阵与残基相互作用图的映射](images/book_pdf/p0540_img1_oid15710.png)

![图 11.5b：三维螺旋远程序列空间接触对（a）、对称接触矩阵（b）与跨序列长程捷径图（c）](images/repo_figures/figures/ch11/contact_map_concept.png)

- **共进化与刚体不变性**：二维接触图天然对三维空间任意刚体旋转和平移严格不变（$SE(3)$ Invariance）；且主对角线外的非零块直接为 GNN 架设了跨越数百个残基序号的**三维口袋空间捷径边**。
- **预测接触图与实验结构的权衡**：预测可覆盖完整查询序列，但无序区域、浅 MSA 和构象变化可能降低准确性；实验结构有缺失残基却也有实测坐标证据。应在同一残基映射、覆盖和置信度协议下比较，不能由覆盖率推断预测图通常更准。距离接触图还对镜像反射不变，不能保留手性和连续几何。

---

### 11.3.3 54 维残基节点特征与 21 槽位贝叶斯伪计数 PSSM 严格推导

#### （1）12 维侧链生物化学属性（5 类定性基团标志 + 7 项 Min-Max 归一化物理常数）

![图 11.6：五大化学类别代表性氨基酸侧链结构对比——丙氨酸、苯丙氨酸、丝氨酸、天冬氨酸与赖氨酸](images/book_pdf/p0544_img1_oid15838.png)

> **【侧链类别的含义】**：这些固定标志提供粗粒度生化先验，并非完整互斥分类（G、P 未纳入五组）。H 的质子化、C/Y 等的电离和盐桥形成取决于 pH 与局部环境；历史 PKX 表的0还可能表示未编码，不能解释为侧链 pKa=0。7项常数保留用于复现历史特征，不能替代口袋微观质子化计算。

#### （2）21 维位置概率矩阵（PPM / PSSM）与贝叶斯伪计数公式

![图 11.7a：从同源蛋白多序列比对（MSA）统计进化保守位点构建 PSSM](images/book_pdf/p0546_img1_oid15892.png)

![图 11.7b：MSA 保守列（位置 4/8/13）向位置特异性概率与对数几率热图转化的定量机制](images/repo_figures/figures/ch11/pssm_concept.png)

在第 $i \in \{1,\dots,L\}$ 列上，记剔除比对空位（Gap `'-'`）后的真实氨基酸有效观测总数为 $N_i = \sum_{a \in \Sigma} c_{i,a}$，词表大小 $|\Sigma| = 21$（20 种标准氨基酸 + `'X'`）。引入总伪计数权重 $B = 0.8$ 与均匀先验 $b_a = \frac{1}{|\Sigma|} = \frac{1}{21}$（切忌照搬核酸 4 碱基代码的 $B/4$ 先验导致概率和越界！），后验平滑位置概率严格满足每列和恒等于 $1$：

$$p_{i, a} = \frac{c_{i, a} + B / |\Sigma|}{N_i + B}, \qquad \sum_{a \in \Sigma} p_{i, a} = \frac{\sum_a c_{i,a} + |\Sigma|(B / |\Sigma|)}{N_i + B} = \frac{N_i + B}{N_i + B} = 1.0$$

```python
AMINO_ACIDS = [
    "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
    "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y", "X",
]
ALIPHATIC, AROMATIC = {"A", "I", "L", "M", "V"}, {"F", "W", "Y"}
POLAR_NEUTRAL, ACIDIC, BASIC = {"C", "N", "Q", "S", "T"}, {"D", "E"}, {"H", "K", "R"}

RES_WEIGHT_RAW = {"A":71.08,"C":103.15,"D":115.09,"E":129.12,"F":147.18,"G":57.05,"H":137.14,"I":113.16,"K":128.18,"L":113.16,"M":131.20,"N":114.11,"P":97.12,"Q":128.13,"R":156.19,"S":87.08,"T":101.11,"V":99.13,"W":186.22,"Y":163.18}
# 生化语义注记：历史 DTA 基准沿用的 RES_PKA_RAW / RES_PKB_RAW 实为游离氨基酸主链 α-COOH 的 pKa1 (~2.0) 与 α-NH3+ 的酸解离常数 pKa2 (~9.5，而非碱性常数 pKb = 14 - pKa；且多肽链内部主链氨基/羧基已缩合为中性酰胺键，真正决定口袋电离态的是侧链 RES_PKX_RAW)。此处保留原始数值以严格兼容 54 维预训练特征契约。
RES_PKA_RAW    = {"A":2.34,"C":1.96,"D":1.88,"E":2.19,"F":1.83,"G":2.34,"H":1.82,"I":2.36,"K":2.18,"L":2.36,"M":2.28,"N":2.02,"P":1.99,"Q":2.17,"R":2.17,"S":2.21,"T":2.09,"V":2.32,"W":2.83,"Y":2.32}
RES_PKB_RAW    = {"A":9.69,"C":10.28,"D":9.60,"E":9.67,"F":9.13,"G":9.60,"H":9.17,"I":9.60,"K":8.95,"L":9.60,"M":9.21,"N":8.80,"P":10.60,"Q":9.13,"R":9.04,"S":9.15,"T":9.10,"V":9.62,"W":9.39,"Y":9.62}
RES_PKX_RAW    = {"A":0.00,"C":8.18,"D":3.65,"E":4.25,"F":0.00,"G":0.00,"H":6.00,"I":0.00,"K":10.53,"L":0.00,"M":0.00,"N":0.00,"P":0.00,"Q":0.00,"R":12.48,"S":0.00,"T":0.00,"V":0.00,"W":0.00,"Y":0.00}
RES_PI_RAW     = {"A":6.00,"C":5.07,"D":2.77,"E":3.22,"F":5.48,"G":5.97,"H":7.59,"I":6.02,"K":9.74,"L":5.98,"M":5.74,"N":5.41,"P":6.30,"Q":5.65,"R":10.76,"S":5.68,"T":5.60,"V":5.96,"W":5.89,"Y":5.96}
RES_HYD2_RAW   = {"A":47,"C":52,"D":-18,"E":8,"F":92,"G":0,"H":-42,"I":100,"K":-37,"L":100,"M":74,"N":-41,"P":-46,"Q":-18,"R":-26,"S":-7,"T":13,"V":79,"W":84,"Y":49}
RES_HYD7_RAW   = {"A":41,"C":49,"D":-55,"E":-31,"F":100,"G":0,"H":8,"I":99,"K":-23,"L":97,"M":74,"N":-28,"P":-46,"Q":-10,"R":-14,"S":-5,"T":13,"V":76,"W":97,"Y":63}

def _minmax_norm_table(raw: dict[str, float]) -> dict[str, float]:
    lo, hi = min(raw.values()), max(raw.values())
    out = {k: (v - lo) / (hi - lo) for k, v in raw.items()}
    out["X"] = 0.5  # 严格置于归一化区间 [0, 1] 中点
    return out

NORM_TABLES = [
    _minmax_norm_table(t)
    for t in (RES_WEIGHT_RAW, RES_PKA_RAW, RES_PKB_RAW, RES_PKX_RAW, RES_PI_RAW, RES_HYD2_RAW, RES_HYD7_RAW)
]

def build_33d_sequence_features(seq: str) -> np.ndarray:
    L = len(seq)
    aa_idx = {a: i for i, a in enumerate(AMINO_ACIDS)}
    one_hot = np.zeros((L, 21), dtype=np.float32)
    props   = np.zeros((L, 12), dtype=np.float32)
    for pos, ch in enumerate(seq):
        r = ch if ch in aa_idx else "X"
        one_hot[pos, aa_idx[r]] = 1.0
        props[pos, :5] = [r in ALIPHATIC, r in AROMATIC, r in POLAR_NEUTRAL, r in ACIDIC, r in BASIC]
        props[pos, 5:] = [tbl[r] for tbl in NORM_TABLES]
    return np.concatenate([one_hot, props], axis=1)

def compute_bayesian_pssm(msa_aligned_seqs: list[str], query_seq: str, pseudocount: float = 0.8) -> np.ndarray:
    """从对齐的 MSA 序列列表计算 (L, 21) 贝叶斯伪计数平滑位置概率矩阵 PPM (DTA 54 维特征契约直接采用该概率矩阵并习惯简称为 PSSM；若需经典 BLAST 对数几率 PSSM 可进一步取 log2(ppm / (1/21)))"""
    L, V = len(query_seq), len(AMINO_ACIDS)
    aa_idx = {a: i for i, a in enumerate(AMINO_ACIDS)}
    if L == 0 or not np.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError("查询序列须非空，伪计数须有限且为正")
    counts = np.zeros((L, V), dtype=np.float32)
    obs_n  = np.zeros((L, 1), dtype=np.float32)

    valid_lines = [s.strip().upper() for s in msa_aligned_seqs if s.strip()]
    if any(len(s) != L for s in valid_lines):
        raise ValueError("MSA 须先映射到查询残基列；不能静默丢弃长度不同的行")
    if not valid_lines:
        valid_lines = [query_seq.upper()]  # 显式的单序列回退，不提供共进化信息

    for aln in valid_lines:
        for pos, ch in enumerate(aln):
            if ch in aa_idx:  # 自动跳过比对空位 '-'，不稀释有效观测分母
                counts[pos, aa_idx[ch]] += 1.0
                obs_n[pos, 0] += 1.0

    ppm = (counts + pseudocount / V) / (obs_n + pseudocount)
    return ppm  # shape: (L, 21)，每行和严格等于 1.0

def build_protein_interaction_graph(
    sequence: str, contact_prob_map: np.ndarray, msa_aligned_seqs: list[str], threshold: float = 0.5
) -> tuple[int, np.ndarray, np.ndarray]:
    """组装蛋白质残基相互作用图：返回 (长度 L, (L, 54) 节点特征矩阵, (2, N_edges) COO 边索引)"""
    L = len(sequence)
    contact_prob_map = np.asarray(contact_prob_map, dtype=float)
    if L == 0 or contact_prob_map.shape != (L, L) or not np.isfinite(contact_prob_map).all():
        raise ValueError("接触概率矩阵须有限且与非空序列长度一致")
    if not 0 <= threshold <= 1 or np.any((contact_prob_map < 0) | (contact_prob_map > 1)):
        raise ValueError("概率与阈值须在 [0,1]")
    if not np.allclose(contact_prob_map, contact_prob_map.T):
        raise ValueError("无向接触图要求对称概率矩阵")
    adj = contact_prob_map >= threshold
    np.fill_diagonal(adj, True)
    rows, cols = np.nonzero(adj)
    edge_index = np.vstack([rows, cols]).astype(np.int64)

    pssm_21d = compute_bayesian_pssm(msa_aligned_seqs, sequence)
    seq_33d  = build_33d_sequence_features(sequence)
    node_features_54d = np.concatenate([pssm_21d, seq_33d], axis=1)
    return L, node_features_54d, edge_index
```

> **【可比较的升级路径】**：ESM-2 可提供序列表征；SaProt 通常还需结构词表输入，不能统称为无需结构的单序列替换。更换节点特征不自动生成接触边，需重训网络并在相同冷启动划分下比较准确率、预计算成本和内存。当前 PPM 采用未加权列计数；它不是完整的序列重加权、插入处理或进化推断流水线。

![图 11.8：从一维分子/蛋白序列到富含领域特征的双模态属性图构建闭环](images/book_pdf/p0551_img1_oid16005.png)

---

## 11.4 图神经网络（GNN）数学基石：从对称性公理到 1-WL 定理与过平滑谱理论

### 11.4.1 节点置换等变性与图级置换不变性公理

分子原子不存在天然唯一的整数编号顺序：对含 $|V|$ 个原子的分子施加任意置换矩阵 $\mathbf{P} \in \{0,1\}^{|V|\times|V|}$，变换后的 $(\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top)$ 表达的是**物理上完全相同的分子**。若将邻接矩阵展平喂入普通 MLP，重排原子序号就会得出截然不同的预测结果！合法的图神经网络必须满足两条对称性公理：
1. **节点消息传递层的置换等变性（Permutation Equivariance）**：$F(\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top) = \mathbf{P}\,F(\mathbf{X}, \mathbf{A})$；
2. **图级全局池化读出的置换不变性（Permutation Invariance）**：$g(\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top) = g(\mathbf{X}, \mathbf{A})$。

![图 11.8a：图神经网络将离散局部拓扑与节点属性映射至连续低维几何嵌入空间](images/book_pdf/p0948_img1_oid29993.png)

---

### 11.4.2 消息传递神经网络（MPNN）与 Battaglia 广义图网络方程

标准点级 MPNN 在第 $k$ 层对无序邻居多重集执行置换不变聚合与状态更新：

$$\mathbf{m}_{\mathcal{N}(v)}^{(k)} = \operatorname{AGGREGATE}^{(k)}\!\left(\left\{\!\left\{\mathbf{h}_u^{(k)} : u \in \mathcal{N}(v)\right\}\!\right\}\right), \qquad \mathbf{h}_v^{(k+1)} = \operatorname{UPDATE}^{(k)}\!\left(\mathbf{h}_v^{(k)},\, \mathbf{m}_{\mathcal{N}(v)}^{(k)}\right)$$

![图 11.8b：多层消息传递计算树展开（Aggregate & Update）与双流整图池化机制](images/book_pdf/p0951_img1_oid30088.png)

当需同时显式编码共价化学键属性（键级、共轭、环张力、顺反立体构型）$\mathbf{h}_{(u,v)}^{(k)}$ 与分子全局状态（如溶剂温度、实验 $\text{pH}$ 或整图虚拟超节点）$\mathbf{h}_G^{(k)}$ 时，**Battaglia et al. (2018) 广义图网络（Graph Network Block）**在每一层内按严格因果依赖次序执行**四步耦合更新方程**：
$$\begin{aligned}
\text{① 边状态更新（Edge Update）：}\quad & \mathbf{h}_{(u,v)}^{(k+1)} = \phi^{e}\!\left(\mathbf{h}_{(u,v)}^{(k)},\; \mathbf{h}_u^{(k)},\; \mathbf{h}_v^{(k)},\; \mathbf{h}_G^{(k)}\right) \\
\text{② 邻域边消息汇聚（Edge-to-Node Aggregation）：}\quad & \mathbf{m}_{\mathcal{N}(v)}^{(k+1)} = \rho^{e \to v}\!\left(\left\{\!\left\{\mathbf{h}_{(u,v)}^{(k+1)} : u \in \mathcal{N}(v)\right\}\!\right\}\right) \\
\text{③ 节点状态更新（Node Update）：}\quad & \mathbf{h}_v^{(k+1)} = \phi^{v}\!\left(\mathbf{h}_v^{(k)},\; \mathbf{m}_{\mathcal{N}(v)}^{(k+1)},\; \mathbf{h}_G^{(k)}\right) \\
\text{④ 全局图状态更新（Global Graph Update）：}\quad & \mathbf{h}_G^{(k+1)} = \phi^{u}\!\left(\mathbf{h}_G^{(k)},\; \rho^{e \to u}\!\big(\{\!\{\mathbf{h}_e^{(k+1)}\!\}\!\}\big),\; \rho^{v \to u}\!\big(\{\!\{\mathbf{h}_v^{(k+1)}\!\}\!\}\big)\right)
\end{aligned}$$
其中 $\rho^{e\to v}, \rho^{e\to u}, \rho^{v\to u}$ 均为置换不变聚合算子。这一统一框架不仅将点级 GCN/GAT/GIN 纳为特例（固定边权、无 $\mathbf{h}_G$），也直接支撑了以有向化学键隐状态为核心的分子性质预测标杆 **D-MPNN（Chemprop）** 以及通过全局虚拟主节点 $\mathbf{h}_G$ 打通远端原子长程静电耦合的几何图网络。

> **【化学图算法精析：为何有向键中心消息传递 D-MPNN（Chemprop）要显式阻断逆向边回声？】**  
> 在传统**原子节点中心（Node-Centered）** MPNN 中，第 $k-1$ 轮节点 $v$ 把自身特征传给邻居 $u$，紧接着第 $k$ 轮邻居 $u$ 又将刚收到的 $v$ 信息原封不动掺入 $\mathbf{h}_u^{(k-1)}$ 反弹回节点 $v$——形成 $v \to u \to v$ 的 **二步往返原地回声（Tottering / Backtracking Echo）**，导致局部高度数支化原子的自身特征被反复冗余放大并污染远端环系拓扑感知。  
> **有向键消息传递网络（Directed MPNN / `Chemprop`，Yang et al. 2019）** 将隐藏状态严格定义在**有向化学键 $v \to w$** 上（每根无向共价键拆为 $\mathbf{h}_{vw}$ 与 $\mathbf{h}_{wv}$ 两条反向有向边），更新有向边 $\mathbf{h}_{vw}^{(k+1)}$ 时**只汇聚指向起点 $v$、但不来自终点 $w$ 的前驱有向边**：
> $$\mathbf{h}_{vw}^{(0)} = \sigma\!\Big(\mathbf{W}_i \big[\mathbf{x}_v \oplus \mathbf{e}_{vw}\big]\Big), \qquad \mathbf{h}_{vw}^{(k+1)} = \sigma\!\left(\mathbf{h}_{vw}^{(0)} + \mathbf{W}_h \sum_{u \in \mathcal{N}(v) \setminus \{w\}} \mathbf{h}_{uv}^{(k)}\right)$$
> 最终完成 $K$ 步无回声有向传播后，再汇聚全部入边还原原子表征 $\mathbf{h}_v = \sigma\!\big(\mathbf{W}_o [\mathbf{x}_v \oplus \sum_{u \in \mathcal{N}(v)} \mathbf{h}_{uv}^{(K)}]\big)$。仅仅这一处 $u \in \mathcal{N}(v) \setminus \{w\}$ 非回溯图游走约束，便显著提升了小分子共轭路径、邻/间/对位取代与局部官能团诱导效应的表征信噪比！

---

### 11.4.3 图卷积网络（GCN）：对称归一化邻接聚合推导

为防止蛋白疏水核心高度数枢纽残基的特征模长在多层求和中指数爆炸，同时兼顾收发两端节点度数的对称缩放，Kipf & Welling (2017) 定义增广邻接矩阵 $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}$ 与增广度矩阵 $\tilde{D}_{vv} = \sum_u \tilde{A}_{vu} = |\mathcal{N}(v)| + 1$，导出对无向非负图其归一化邻接特征值落在 $[-1,1]$、谱半径不超过1 的**对称归一化图卷积**：

$$\mathbf{h}_v^{(k)} = \sigma\!\left( \mathbf{W}^{(k)} \sum_{u \in \mathcal{N}(v) \cup \{v\}} \frac{1}{\sqrt{\tilde{d}_v \, \tilde{d}_u}} \mathbf{h}_u^{(k-1)} + \mathbf{b}^{(k)} \right) \quad \Longleftrightarrow \quad \mathbf{H}^{(k)} = \sigma\!\left(\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}\right)$$

（注：对称归一化虽在算子层面抹平了度数幅值，但前文 78 维初始原子特征已显式包含 11 维原子度数独热编码，从而兼顾了数值稳定性与支化度感知。）

---

### 11.4.4 图注意力网络（GAT）：动态掩码多头注意力与化学可解释性

GCN 权重完全由静态度数决定；**GAT（Veličković et al., 2018）** 在成键邻域内通过负半轴非零斜率的 **LeakyReLU**（防止负打分化学键边永久丧失梯度沦为死边）与邻域 Softmax 动态学习每根化学键的重要性权重 $\alpha_{vu}^{(m)}$：

$$e_{vu}^{(m)} = \operatorname{LeakyReLU}\!\left( {\mathbf{a}^{(m)}}^\top \big[ \mathbf{W}^{(m)}\mathbf{h}_v \oplus \mathbf{W}^{(m)}\mathbf{h}_u \big] \right), \qquad \alpha_{vu}^{(m)} = \frac{\exp(e_{vu}^{(m)})}{\sum_{u' \in \tilde{\mathcal{N}}(v)} \exp(e_{vu'}^{(m)})}$$

$$\mathbf{h}_v^{\text{avg}} = \sigma\!\left( \frac{1}{M}\sum_{m=1}^{M} \sum_{u \in \tilde{\mathcal{N}}(v)} \alpha_{vu}^{(m)} \mathbf{W}^{(m)} \mathbf{h}_u \right)$$

![图 11.8c：咖啡因分子在 GAT 第 1 层中 4 个独立注意力头的有向化学键权重分工可视化](images/book_pdf/p0957_img1_oid30422.png)

![图 11.8d：咖啡因分子进入 GAT 第 2 层后向完整药效官能团模体跃迁的高阶注意力分布](images/book_pdf/p0958_img1_oid30437.png)

> **【注意力解释边界与 `GAT` 静态注意力退化定理（`GAT` vs. `GATv2`，Brody et al. 2022）】**：  
> 1. **原始 `GAT` 的“静态邻居排序”代数缺陷严格证明**：将原始 `GAT` 的拼接向量 $\mathbf{a} = [\mathbf{a}_L \oplus \mathbf{a}_R] \in \mathbb{R}^{2d'}$ 拆开，未归一化打分实为**查询项与键项的分离加法**：
>    $$e_{vu}^{\text{GAT}} = \operatorname{LeakyReLU}\!\left( \underbrace{\mathbf{a}_L^\top \mathbf{W}\mathbf{h}_v}_{s_L(v)} + \underbrace{\mathbf{a}_R^\top \mathbf{W}\mathbf{h}_u}_{s_R(u)} \right)$$
>    由于 $\operatorname{LeakyReLU}(\cdot)$ 与 $\exp(\cdot)$ 均为**严格单调递增函数**，对于**任意**查询中心原子 $v$，其对候选邻居集合 $u \in \tilde{\mathcal{N}}(v)$ 的注意力权重高低排序，完全由与查询原子 $v$ 无关的标量函数 $s_R(u) = \mathbf{a}_R^\top \mathbf{W}\mathbf{h}_u$ 唯一锁定：
>    $$s_R(u_1) > s_R(u_2) \implies \alpha_{v, u_1}^{\text{GAT}} > \alpha_{v, u_2}^{\text{GAT}}, \qquad \forall v \in V$$
>    这称为**静态注意力（Static Attention）**——單个注意力头内所有中心原子被迫共享同一套全局邻居偏好排行榜，无法表达“当中心是氢键供体氮时偏爱极性羰基邻居、当中心是疏水芳碳时偏爱非极性碳邻居”的条件异或路由！  
> 2. **`GATv2` 一行换序修复动态条件注意力**：只需将线性投影 $\mathbf{a}^\top$ 移至非线性激活 $\operatorname{LeakyReLU}$ **之后**（PyG `GATv2Conv`）：
>    $$e_{vu}^{\text{GATv2}} = \mathbf{a}^\top \operatorname{LeakyReLU}\!\big( \mathbf{W}_L \mathbf{h}_v + \mathbf{W}_R \mathbf{h}_u \big)$$
>    非线性层使 $\mathbf{h}_v$ 与 $\mathbf{h}_u$ 发生不可分离的通道耦合，立即恢复任意条件动态邻居排序表达力！同时仍须谨记：无论 `GAT` 还是 `GATv2`，注意力权重反映的是网络内部消息路由比例而非物理结合自由能的因果分解，药效团归因须结合特征/子结构反事实干预实验交叉核验。

---

### 11.4.5 图同构网络（GIN）与 1-WL 图同构表达力天花板证明

1. **为什么 `Mean` 与 `Max` 聚合算子在多重集上非单射，以及单射求和的精确前提？**
   - **同基数特征混淆**：设多重集 $M_1 = \{(1, 5), (5, 1)\}$ 与 $M_2 = \{(3, 3), (3, 3)\}$，则 $\operatorname{Mean}(M_1) = (3, 3) = \operatorname{Mean}(M_2)$；对 $M'_2 = \{(5, 5), (1, 1)\}$，逐维最大 $\operatorname{Max}(M_1) = (5, 5) = \operatorname{Max}(M'_2)$；
   - **支化重数混淆**：连接 1 个甲基 $\{\mathbf{x}_{\text{Me}}\}$ 与叔丁基连接 3 个甲基 $\{\mathbf{x}_{\text{Me}}, \mathbf{x}_{\text{Me}}, \mathbf{x}_{\text{Me}}\}$，在 `Mean` 与 `Max` 下输出完全相等！
   - **求和单射性的前提**：在可数特征域和有界多重集大小的条件下，存在适当映射 $f$ 使 $\sum_{x\in M}f(x)$ 对这些多重集单射；“任意单射 $f$”或“任意 MLP”并不足够。图级达到1-WL区分力还需单射读出；均值池化一般丢失纯重数信息。
2. **GIN 单射更新方程与 1-WL 等价定理（Xu et al., 2019）**：
   $$\mathbf{h}_v^{(k)} = \operatorname{MLP}^{(k)}\!\left( \big(1 + \epsilon^{(k)}\big)\mathbf{h}_v^{(k-1)} + \sum_{u \in \mathcal{N}(v)} \mathbf{h}_u^{(k-1)} \right)$$
   理论上，适当嵌入、中心系数与单射更新/读出可达到1-WL区分力；有限维、有限精度和训练后的 MLP 不自动满足这些条件。PyG 默认 GINConv 的 eps=0 且不可训练，本示例沿用此设置及均值池化，不宣称整个模型严格达到该上限。输入须去除预置自环，避免中心项重复计算。
   - **1-WL 的非正则分子反例精析（十氢化萘 vs. 双环戊基）**：常有文献误以为 1-WL 仅在全节点同度的 $d$-正则图上失效；事实上在无属性重原子分子图上，**十氢化萘（Decalin，`C1CCC2CCCCC2C1`，稠合双六元环）与双环戊基（Bicyclopentyl，`C1CCC(C2CCCC2)C1`，单键桥联双五元环）均非正则图**（两者均由 8 个度数为 2 的二级碳与 2 个度数为 3 的三级桥头/连接碳组成，且两个 3 度碳彼此直接相连，其余关联边均连向 2 度碳）！由于每一轮 1-WL 颜色细化中两分子的度分布与高阶邻域颜色多重集完全同构，纯消息传递 GNN 无法分辨二者是“两枚六元环共用一烷键”还是“两枚五元环通过外单键相连”，需显式注入最小环尺寸计数（Ring Size Features）、子结构计数或三维几何坐标网络方可破局。

---

### 11.4.6 图级全局读出池化（Graph-Level Pooling）分类学与靶点口袋信号稀释剖析

经过 $K$ 层局部消息传递得到全体节点特征集 $\{\mathbf{h}_v^{(K)}\}_{v \in V}$ 后，图级回归任务（如水溶性、毒性或药物-靶点亲和力 DTA）必须通过一个满足**置换不变性**且兼容**任意节点数 $|V|$** 的读出算子（Readout / Graph Pooling）将变长节点集压缩为定长向量 $\mathbf{z}_G \in \mathbb{R}^d$。六类主流读出机制在数学表达力与生物物理归纳偏置上各具鲜明利弊：

| 图级池化范式 | 数学形式化定义 | 1-WL 多重集单射性与尺寸感知 | 药物发现与蛋白-配体亲和力（DTA）场景深度权衡 |
| :--- | :--- | :--- | :--- |
| **求和池化（Sum / Add Pool）** | $\mathbf{z}_G = \sum_{v \in V} \mathbf{h}_v^{(K)}$ | **保持多重集重数与分子总尺寸信息**（配合适当单射节点映射可达 1-WL 图级上限） | 极契合具**基团加和性（Extensive Properties）** 的分子性质（如摩尔折射率、原子化能、水合自由能）；但当蛋白长度从 $150$ 跨至 $1,500$ 残基时输出幅值相差 10 倍，易引发跨尺寸数值漂移 |
| **均值池化（Mean Pool）** | $\mathbf{z}_G = \frac{1}{\lvert V\rvert}\sum_{v \in V} \mathbf{h}_v^{(K)}$ | 抹除绝对节点数（如正己烷与正十二烷比例趋同），非多重集单射 | 天然消除变长分子/蛋白的幅值尺度差异（`DualGraphDTA` 默认采用），契合平均极性等**强度性质（Intensive Properties）**；但在大蛋白上存在严重的**结合口袋信号稀释瓶颈**（见下方剖析） |
| **最大池化（Max Pool）** | $z_{G,j} = \max_{v \in V} h_{v,j}^{(K)}$ | 仅保留集合支撑极值，忽略重复基团计数 | 擅长捕获“是否存在至少一个高反应性毒效团/强效药效团锚点”的二元触发任务（如致突变结构警报筛查），但梯度仅回传至单通道极值节点、训练方差偏高 |
| **多聚合器拼接（Multi-Aggregator / PNA）** | $\mathbf{z}_G = \big[\operatorname{Sum} \oplus \operatorname{Mean} \oplus \operatorname{Max} \oplus \operatorname{Std}\big]$ | 同时保留总量、均值组成、极值锚点与分布离散度 | 在小分子 ADMET 基准中常显著优于单一池化，仅增加顶层线性头输入宽度 |
| **门控注意力 / Set2Set 读出** | $\mathbf{z}_G = \sum_{v \in V} \alpha_v \mathbf{h}_v^{(K)},\; \alpha_v = \operatorname{softmax}_v(g_\theta(\mathbf{h}_v^{(K)}))$ | 自适应非均匀加权，打破等权平均稀释 | 可自动为结合口袋关键催化/疏水残基分配高权重、抑制远离活性位点的表面柔性环噪声 |
| **层次化图粗化（Graph Coarsening / DiffPool）** | 软聚类分配矩阵 $\mathbf{S}^{(l)} \in \mathbb{R}^{\lvert V_l\rvert \times \lvert V_{l+1}\rvert}$ 逐级坍缩子图 | 显式构建“原子 $\to$ 官能团/二级结构 $\to$ 结构域 $\to$ 整图”层次树 | 符合化学基序与蛋白结构域层次直觉，但软邻接矩阵 $\mathbf{S}^\top \mathbf{A}\mathbf{S}$ 稠密化带来 $\mathcal{O}(\lvert V\rvert^2)$ 开销与辅助聚类正则调参负担 |

> **【生物物理深潜：`DualGraphDTA` 全局均值池化的“口袋稀释效应”与跨模态注意力升级路线】**  
> 在激酶或 GPCR 等典型药靶（总长 $L \approx 400 \sim 1,200$ 个氨基酸）中，真正与小分子配体发生 $< 5\,\text{\AA}$ 直接非共价接触的**结合口袋残基（Binding Pocket Residues）往往仅有 $15 \sim 30$ 个**！对全长蛋白残基执行等权 `global_mean_pool` 意味着 $95\%$ 以上不接触配体的远端结构域残基以同等权重参评，将关键口袋突变信号（如 EGFR `T790M` 看门人单点突变）稀释了数十倍。这也是为何在冷启动靶点外推中，工程上常采取两条针对性升级：① **先验口袋裁剪子图（Pocket-Centric Graph）**：利用共晶参考配体或口袋检测器（如 fpocket / P2Rank）仅截取口袋周围 $10\sim 12\,\text{\AA}$ 残基子图建图；② **配体引导交叉注意力池化（Bilinear / Cross-Attention Readout，如 DrugBAN / PSICHIC 范式）**：在融合阶段保留残基序列 $\mathbf{H}_P \in \mathbb{R}^{L \times d}$ 与配体原子序列 $\mathbf{H}_M \in \mathbb{R}^{N_a \times d}$，通过带填充掩码的双线性交互矩阵或跨模态交叉注意力自动聚焦高互补口袋残基：

```python
import math
import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch

class PocketGuidedCrossAttentionReadout(nn.Module):
    """
    破解全长蛋白 global_mean_pool 口袋稀释瓶颈的配体-残基跨模态交叉注意力读出头：
      - 将稀疏 PyG 批图无泄漏还原为带布尔有效掩码的稠密张量 (B, N_max, d) 与 (B, L_max, d)
      - 以配体原子表征作为 Query 检索靶点全长残基 Key/Value，输出联合亲和力表征与 (B, H, N_max, L_max) 原子-残基注意力图
    """
    def __init__(self, mol_dim: int = 312, pro_dim: int = 216, hidden_dim: int = 128, num_heads: int = 4):
        super().__init__()
        if hidden_dim <= 0 or num_heads <= 0 or hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim 必须为正且能被 num_heads 整除")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(mol_dim, hidden_dim)
        self.k_proj = nn.Linear(pro_dim, hidden_dim)
        self.v_proj = nn.Linear(pro_dim, hidden_dim)
        self.mol_self_proj = nn.Linear(mol_dim, hidden_dim)
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)
        )

    def forward(
        self, x_mol: torch.Tensor, batch_mol: torch.Tensor, x_pro: torch.Tensor, batch_pro: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mol_dense, mol_mask = to_dense_batch(x_mol, batch_mol)  # (B, N_max, mol_dim), bool (B, N_max)
        pro_dense, pro_mask = to_dense_batch(x_pro, batch_pro)  # (B, L_max, pro_dim), bool (B, L_max)
        bsz, n_max, _ = mol_dense.shape
        l_max = pro_dense.size(1)

        q = self.q_proj(mol_dense).view(bsz, n_max, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(pro_dense).view(bsz, l_max, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(pro_dense).view(bsz, l_max, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, N_max, L_max)
        # 严格屏蔽蛋白 <pad> 虚拟残基列，防止填充零向量分走 Softmax 概率质量！
        scores = scores.masked_fill(~pro_mask[:, None, None, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = attn.masked_fill(~mol_mask[:, None, :, None], 0.0)

        attended_pro = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_max, self.hidden_dim)
        mol_valid_counts = mol_mask.sum(dim=1, keepdim=True).clamp_min(1).to(attended_pro.dtype)
        z_inter = (attended_pro * mol_mask.unsqueeze(-1)).sum(dim=1) / mol_valid_counts
        z_mol = (self.mol_self_proj(mol_dense) * mol_mask.unsqueeze(-1)).sum(dim=1) / mol_valid_counts

        pred_affinity = self.out_mlp(torch.cat([z_mol, z_inter], dim=-1))
        return pred_affinity, attn
```

---

### 11.4.7 深层 GNN 的过平滑（Over-smoothing）与过挤压（Over-squashing）谱机理与雅可比界

与可轻松堆叠数十层的残差图像/文本网络不同，朴素消息传递 GNN 通常在 **3–5 层**达到性能峰值，盲目加深至数十层反而性能雪崩——这背后横亘着两类截然不同的拓扑数学瓶颈：

1. **过平滑（Over-smoothing）：对称归一化传播算子的狄利克雷能量指数衰减**：
   考察线性化传播算子 $\mathbf{S} = \tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$ 及其对应的对称归一化图拉普拉斯矩阵 $\mathcal{L}_{\text{sym}} = \mathbf{I} - \mathbf{S}$。对任意节点标量信号 $\mathbf{x} \in \mathbb{R}^{|V|}$，图上的**归一化狄利克雷能量（Dirichlet Energy，度量相邻节点表征差异度）** 定义为瑞利商二次型：
   $$\mathcal{E}(\mathbf{x}) \triangleq \mathbf{x}^\top \mathcal{L}_{\text{sym}} \mathbf{x} = \frac{1}{2}\sum_{(u,v) \in \tilde{E}} \left(\frac{x_u}{\sqrt{\tilde{d}_u}} - \frac{x_v}{\sqrt{\tilde{d}_v}}\right)^2 \ge 0$$
   在连通且含自环（故非二分）的无向非负图上，$\mathbf{S}$ 的特征值满足 $1 = \lambda_1 > |\lambda_2| \ge \dots \ge |\lambda_{|V|}|$，唯一主特征值 $\lambda_1 = 1$ 对应的归一化主特征向量为 $v_{1,i} = \sqrt{\tilde{d}_i / \sum_u \tilde{d}_u}$（即 $\mathcal{E}(\mathbf{v}_1) = 0$）。随着传播步数 $K \to \infty$，高阶幂收敛至秩一投影 $\mathbf{S}^K \to \mathbf{v}_1 \mathbf{v}_1^\top$，正交于主子空间的局部化学差异分量以谱间隙速率 $|\lambda_2|^{K}$ 指数衰减——最终每个原子的表征退化为仅按自身度数 $\sqrt{\tilde{d}_i}$ 缩放的整图平均值，彻底丧失区分“羰基碳”与“脂肪碳”的局部判别力（注：真实非线性 GNN 含权重矩阵 $\mathbf{W}^{(k)}$、激活函数与层归一化，收敛速率依赖图谱间隙与权重奇异值，并不存在所有图通用的固定“5–6 层”绝对硬阈值）。
2. **过挤压（Over-squashing）：跨拓扑瓶颈边的雅可比敏感度指数压缩**：
   过平滑源于“局部特征趋同”，而**过挤压（Alon & Yahav, 2021; Topping et al., 2022）**则源于**“远端大容量子图信息被迫挤过极窄拓扑咽喉边塞入定长向量 $\mathbb{R}^d$”**！设激活函数与权重满足 Lipschitz 上界 $|\sigma'| \le c_\sigma,\; \|\mathbf{W}^{(l)}\| \le w$，则 $k$ 层 MPNN 中节点 $v$ 对 $k$ 跳远端节点 $u$ 初始特征的偏导雅可比矩阵受传播矩阵 $k$ 次幂严格控制：
   $$\left\| \frac{\partial \mathbf{h}_v^{(k)}}{\partial \mathbf{x}_u^{(0)}} \right\|_1 \le (c_\sigma w)^k \big(\mathbf{S}^k\big)_{vu}$$
   在含有细长连接链（如双功能降解剂 **PROTAC 连接子**、二苯醚桥键或蛋白结构域间单肽链铰链）的分子/蛋白图中，连接左右两个稠密环系团块的割边（Bridge / Cut-edge，对应负的 Ollivier–Ricci 图曲率与低 Cheeger 常数）令 $(\mathbf{S}^k)_{vu}$ 随跨度呈指数级衰减，导致分子一端弹头的信息根本无法无损传至另一端配体（注意在含环的有限分子图中，去重 $k$ 跳邻域节点数最终受 $|V|$ 上界截断，但展开计算树上的路径多重数仍指数膨胀并竞争有限通道容量 $d$）。
3. **工程解耦与深度选型准则**：在 `DualGraphDTA` 中采用 **3 层卷积**使每个原子/残基聚合 3 跳邻域（任意两个共享同一中间汇聚节点的原子最远可覆盖 6 键直径，足以囊括苯环、吲哚等核心杂环基序；但对直径 $>15\,\text{\AA}$ 的大口袋仍属局部感受野）。若需构建更深层几何网络，应系统对比**跨层残差连接（Residual / Dense Skip）**、**跳跃知识聚合（Jumping Knowledge, JK-Net：拼接全层 $[\mathbf{H}^{(1)} \oplus \dots \oplus \mathbf{H}^{(K)}]$）**、**虚拟全局超节点（Virtual Node，一步拉通全图直径缓解过挤压）** 或 **Graph Transformer 全局自注意力**。

![图 11.8e：结合边条件调制与跨层残差跳跃连接的抗过平滑消息传递架构](images/book_pdf/p0964_img1_oid30745.png)

---

## 11.5 DualGraphDTA 对称双流架构与 PyTorch Geometric 无需填充的批处理实现

### 11.5.1 双流逐层张量形状演化表（设批大小为 $B$，批总原子数 $N_{\text{mol}}$、总残基数 $N_{\text{pro}}$）

| 网络层级 | 配体分子流（Molecular Stream） | 分子流张量形状 | 靶点蛋白流（Protein Stream） | 蛋白流张量形状 |
| :--- | :--- | :---: | :--- | :---: |
| **稀疏批图输入** | `data_mol.x`, `edge_index` | `(N_mol, 78)` | `data_pro.x`, `edge_index` | `(N_pro, 54)` |
| **图卷积第 1–3 层** | `Conv(78->78->156->312)` + `ReLU` | `(N_mol, 312)` | `Conv(54->54->108->216)` + `ReLU` | `(N_pro, 216)` |
| **分段全局均值池化** | `global_mean_pool(x, mol_batch)` | **`(B, 312)`** | `global_mean_pool(xt, pro_batch)` | **`(B, 216)`** |
| **单模态非线性投影** | `Linear(312->1024->128)` + `Dropout(0.2)` | **`(B, 128)`** | `Linear(216->1024->128)` + `Dropout(0.2)` | **`(B, 128)`** |
| **拼接与沙漏回归头** | `cat -> Linear(256->1024->512->1)` | **`(B, 1)`** | — | — |

### 11.5.2 块对角不相交并集批处理原理与完整自包含 PyTorch Geometric 实现

手算一个双图批次。两个药物图各有 2、3 个原子，第二图的一条局部边 `(0, 2)` 在拼接后变成 `(2, 4)`，原子归属向量是 `[0, 0, 1, 1, 1]`。蛋白流用自己的节点数重新计算偏移，不能沿用药物的偏移。两流分别池化成两行，然后按同一药物–靶点对的顺序拼接。若只打乱蛋白流，张量形状仍然正确，监督目标却已配错。

为在变长分子（10–100 原子）与变长蛋白（200–1,500 残基）上实现**零 `<pad>` 显存浪费**的 GPU 并行，PyTorch Geometric `Batch.from_data_list` 将批内 $B$ 张小图构造为一张**块对角不相交并集批图（Block-Diagonal Disjoint Union Batch Graph）**：
$$\mathbf{A}_{\text{batch}} = \operatorname{diag}(\mathbf{A}_0, \mathbf{A}_1, \dots, \mathbf{A}_{B-1}), \qquad \mathbf{X}_{\text{batch}} = [\mathbf{X}_0^\top, \mathbf{X}_1^\top, \dots, \mathbf{X}_{B-1}^\top]^\top$$
各子图节点序号自动累加偏移，消息传递边不跨图；BatchNorm 等操作仍可通过批统计耦合样本。末端由一维归属索引向量 `batch = [0,...,0, 1,...,1, ..., B-1]` 驱动 `scatter_mean` 一次性规约还原为 `(B, D)` 整图矩阵！

```python
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, GATConv, GINConv, global_mean_pool
from torch_geometric.utils import remove_self_loops

class BaseDualGraphDTA(nn.Module):
    """对称双流图神经网络基类：统一管理双流 128+128 拼接与 256->1024->512->1 沙漏回归头"""
    def __init__(self, out_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(2 * out_dim, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.out = nn.Linear(512, 1)

    def encode_molecule(self, data_mol: Data) -> torch.Tensor:
        raise NotImplementedError

    def encode_protein(self, data_pro: Data) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, data_mol: Data, data_pro: Data) -> torch.Tensor:
        z_mol = self.encode_molecule(data_mol)
        z_pro = self.encode_protein(data_pro)
        h = torch.cat([z_mol, z_pro], dim=1)
        h = self.dropout(self.relu(self.fc1(h)))
        h = self.dropout(self.relu(self.fc2(h)))
        return self.out(h)

class DualGraphDTA_GCN(BaseDualGraphDTA):
    """双流对称归一化 GCN 架构 (总可训练参数 1,693,525)"""
    def __init__(self, mol_in: int = 78, pro_in: int = 54, out_dim: int = 128, dropout: float = 0.2):
        super().__init__(out_dim, dropout)
        self.mol_conv1 = GCNConv(mol_in, mol_in)
        self.mol_conv2 = GCNConv(mol_in, mol_in * 2)
        self.mol_conv3 = GCNConv(mol_in * 2, mol_in * 4)
        self.mol_fc_g1 = nn.Linear(mol_in * 4, 1024)
        self.mol_fc_g2 = nn.Linear(1024, out_dim)

        self.pro_conv1 = GCNConv(pro_in, pro_in)
        self.pro_conv2 = GCNConv(pro_in, pro_in * 2)
        self.pro_conv3 = GCNConv(pro_in * 2, pro_in * 4)
        self.pro_fc_g1 = nn.Linear(pro_in * 4, 1024)
        self.pro_fc_g2 = nn.Linear(1024, out_dim)

    def encode_molecule(self, data_mol: Data) -> torch.Tensor:
        x, ei, b = data_mol.x, data_mol.edge_index, data_mol.batch
        x = self.relu(self.mol_conv1(x, ei))
        x = self.relu(self.mol_conv2(x, ei))
        x = self.relu(self.mol_conv3(x, ei))
        x = global_mean_pool(x, b)
        return self.dropout(self.mol_fc_g2(self.dropout(self.relu(self.mol_fc_g1(x)))))

    def encode_protein(self, data_pro: Data) -> torch.Tensor:
        xt, ei, b = data_pro.x, data_pro.edge_index, data_pro.batch
        xt = self.relu(self.pro_conv1(xt, ei))
        xt = self.relu(self.pro_conv2(xt, ei))
        xt = self.relu(self.pro_conv3(xt, ei))
        xt = global_mean_pool(xt, b)
        return self.dropout(self.pro_fc_g2(self.dropout(self.relu(self.pro_fc_g1(xt)))))

class DualGraphDTA_GAT(DualGraphDTA_GCN):
    """双流多头图注意力变体 (heads=2, concat=False 保持通道对齐，总参数 1,796,221)"""
    def __init__(self, mol_in: int = 78, pro_in: int = 54, out_dim: int = 128, dropout: float = 0.2, heads: int = 2):
        super().__init__(mol_in, pro_in, out_dim, dropout)
        self.mol_conv1 = GATConv(mol_in, mol_in, heads=heads, concat=False)
        self.mol_conv2 = GATConv(mol_in, mol_in * 2, heads=heads, concat=False)
        self.mol_conv3 = GATConv(mol_in * 2, mol_in * 4, heads=heads, concat=False)
        self.pro_conv1 = GATConv(pro_in, pro_in, heads=heads, concat=False)
        self.pro_conv2 = GATConv(pro_in, pro_in * 2, heads=heads, concat=False)
        self.pro_conv3 = GATConv(pro_in * 2, pro_in * 4, heads=heads, concat=False)

class DualGraphDTA_GIN(DualGraphDTA_GCN):
    """双流 1-WL 单射图同构网络变体 (每层内置双层 MLP，总参数 1,883,449；显式剥离预置自环防止 GINConv 双重累加中心节点)"""
    def __init__(self, mol_in: int = 78, pro_in: int = 54, out_dim: int = 128, dropout: float = 0.2):
        super().__init__(mol_in, pro_in, out_dim, dropout)
        def _mlp(d_in: int, d_out: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(), nn.Linear(d_out, d_out))
        self.mol_conv1 = GINConv(_mlp(mol_in, mol_in))
        self.mol_conv2 = GINConv(_mlp(mol_in, mol_in * 2))
        self.mol_conv3 = GINConv(_mlp(mol_in * 2, mol_in * 4))
        self.pro_conv1 = GINConv(_mlp(pro_in, pro_in))
        self.pro_conv2 = GINConv(_mlp(pro_in, pro_in * 2))
        self.pro_conv3 = GINConv(_mlp(pro_in * 2, pro_in * 4))

    def encode_molecule(self, data_mol: Data) -> torch.Tensor:
        x, ei, b = data_mol.x, remove_self_loops(data_mol.edge_index)[0], data_mol.batch
        x = self.relu(self.mol_conv1(x, ei))
        x = self.relu(self.mol_conv2(x, ei))
        x = self.relu(self.mol_conv3(x, ei))
        x = global_mean_pool(x, b)
        return self.dropout(self.mol_fc_g2(self.dropout(self.relu(self.mol_fc_g1(x)))))

    def encode_protein(self, data_pro: Data) -> torch.Tensor:
        xt, ei, b = data_pro.x, remove_self_loops(data_pro.edge_index)[0], data_pro.batch
        xt = self.relu(self.pro_conv1(xt, ei))
        xt = self.relu(self.pro_conv2(xt, ei))
        xt = self.relu(self.pro_conv3(xt, ei))
        xt = global_mean_pool(xt, b)
        return self.dropout(self.pro_fc_g2(self.dropout(self.relu(self.pro_fc_g1(xt)))))

def collate_dual_graphs(pair_list: list[tuple[Data, Data]]) -> tuple[Batch, Batch]:
    """将双图样本对列表打包为分子与蛋白各自的稀疏不相交并集批图 Batch，无需填充节点"""
    return Batch.from_data_list([p[0] for p in pair_list]), Batch.from_data_list([p[1] for p in pair_list])

def compute_concordance_index_fast(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """基于树状数组 (Fenwick Tree / BIT) 的精确 O(N log N) 成对一致性指数 CI（严格处理真值并列剔除与预测平局 0.5 赋分，毫秒级评估十万级 KIBA 测试集）"""
    yt_raw = np.asarray(y_true, dtype=np.float64)
    yp_raw = np.asarray(y_pred, dtype=np.float64)
    if yt_raw.ndim != 1 or yt_raw.shape != yp_raw.shape or not np.isfinite(yt_raw).all() or not np.isfinite(yp_raw).all():
        raise ValueError("真值和预测须为同长度有限一维数组")
    n = len(yt_raw)
    if n < 2:
        return float("nan")

    order = np.argsort(yt_raw, kind="mergesort")
    yt = yt_raw[order]
    yp = yp_raw[order]

    # 对预测值执行离散化坐标压缩，映射至 1..M 秩空间
    _, inv_ranks = np.unique(yp, return_inverse=True)
    ranks = inv_ranks + 1
    m = int(ranks.max())
    bit = np.zeros(m + 1, dtype=np.int64)
    freq = np.zeros(m + 1, dtype=np.int64)

    def _bit_add(idx: int, delta: int) -> None:
        while idx <= m:
            bit[idx] += delta
            idx += idx & -idx

    def _bit_sum(idx: int) -> int:
        s = 0
        while idx > 0:
            s += int(bit[idx])
            idx -= idx & -idx
        return s

    concordant = 0.0
    valid_pairs = 0
    total_seen = 0
    start = 0
    # 按相等 y_true 分块先整块查询、再整块入树，严格排除 y_i == y_j 的不可比样本对
    while start < n:
        end = start + 1
        while end < n and yt[end] == yt[start]:
            end += 1
        for k in range(start, end):
            r = int(ranks[k])
            valid_pairs += total_seen
            less_cnt = _bit_sum(r - 1)
            eq_cnt = int(freq[r])
            concordant += less_cnt + 0.5 * eq_cnt
        for k in range(start, end):
            r = int(ranks[k])
            _bit_add(r, 1)
            freq[r] += 1
            total_seen += 1
        start = end

    return float(concordant / valid_pairs) if valid_pairs > 0 else float("nan")

def compute_rm2_score(y_obs: np.ndarray, y_pred: np.ndarray, roy_strict: bool = True) -> float:
    """计算过原点校准修正决定系数 r_m^2（支持标准 Roy 定义与历史榜单四次方变体切换）"""
    yo, yp = np.asarray(y_obs, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    if yo.ndim != 1 or yo.shape != yp.shape or not np.isfinite(yo).all() or not np.isfinite(yp).all():
        raise ValueError("真值与预测须为同长度有限一维数组")
    if len(yo) < 2 or np.ptp(yo) == 0 or np.ptp(yp) == 0:
        return float("nan")
    yo_m, yp_m = yo.mean(), yp.mean()
    r2 = float((((yp - yp_m) * (yo - yo_m)).sum() ** 2) / (((yo - yo_m) ** 2).sum() * ((yp - yp_m) ** 2).sum() + 1e-12))
    k = float((yo * yp).sum() / ((yp ** 2).sum() + 1e-12))
    r02 = float(1.0 - (((yo - k * yp) ** 2).sum() / (((yo - yo_m) ** 2).sum() + 1e-12)))
    gap = abs(r2 - r02) if roy_strict else abs(r2 ** 2 - r02 ** 2)
    return float(r2 * (1.0 - np.sqrt(gap)))
```

---

## 11.6 实验评测：GCN / GAT / GIN 收敛动力学对比与跨版本权重迁移

### 11.6.1 三大 GNN 算子在 DAVIS 与 KIBA 上的收敛与过拟合动力学

![图 11.9a：DAVIS 子集 20 轮训练中 GCN、GAT 与 GIN 的验证 MSE、CI 与 RMSE 演化对比](images/book_pdf/p0564_img1_oid16504.png)

![图 11.9b：DAVIS 架构对比完整收敛轨迹与末轮性能星标汇总](images/repo_figures/figures/ch11/davis_architecture_comparison.png)

![图 11.10a：KIBA 子集 20 轮训练中 GCN、GAT 与 GIN 的验证 MSE、CI 与 RMSE 演化对比](images/book_pdf/p0564_img2_oid16505.png)

![图 11.10b：KIBA 架构对比完整收敛轨迹与末轮性能星标汇总](images/repo_figures/figures/ch11/kiba_architecture_comparison.png)

![图 11.10c：三种 GNN 算子综合收敛表现对照](images/repo_figures/figures/ch11/architecture_comparison.png)

> **【三大核心实验规律解读】**  
> 1. **子集结果**：图中末轮排序表现只代表所示配置，不能由1-WL理论推导预测性能或跨数据集胜负。
> 2. **验证曲线波动**：CI 回落提示需要检查过拟合、学习率和随机性，单条曲线不能证明由注意力自由度导致。预先选择主验证指标并保存最佳快照；CI 和 MSE 对应不同任务目标。
> 3. **全量热启动基准定位**：下表汇总全量 DAVIS 与 KIBA 热启动划分下的历史基准评测指标；需注意 78 维原子特征与 54 维残基特征属于有限手工工程表征，且单一热启动基准分数本身不足以断言 GCN 在任意数据集与冷启动场景下必然比 GAT/GIN 更不易过拟合。

| 基准数据集 | 对称双流架构 | 一致性指数 **CI** ($\uparrow$) | 均方误差 **MSE** ($\downarrow$) | 均方根误差 **RMSE** ($\downarrow$) | **Pearson $r$** ($\uparrow$) | **$r_m^2$** ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DAVIS** (30,056 对, $\text{p}K_d$) | `DualGraphDTA (GCN/GCN)` | **0.904** | **0.202** | **0.449** ($\approx 2.8\times K_d$) | **0.867** | **0.700** |
| **KIBA** (118,254 对, KIBA Score) | `DualGraphDTA (GCN/GCN)` | **0.904** | **0.126** | **0.355** | **0.903** | **0.786** |

小样本训练曲线与全量权重是两场实验。20 轮子集曲线中，纸面图给出 GIN 在 DAVIS 与 KIBA 的末轮 CI 分别约 0.6014、0.6109。表中的 0.904 来自 DGraphDTA 双 GCN 的历史全量基准。在训练量、网络与划分不同的条件下，两组 CI 的差不能归因于 GIN 或 GCN 的优势。另需保留标签量纲：DAVIS 的对数误差可折算为浓度倍数，KIBA 是整合分数，没有相同的倍数解释。

### 11.6.2 PyTorch Geometric 跨大版本权重无损转换与防静默丢参铁律
将早期 PyG `1.x` 格式预训练图卷积字典迁移至现代 PyG `2.x` 时，内部线性变换从 `conv.weight [in, out]` 移入了子层 `conv.lin.weight [out, in]`（需转置 `.t()`），但**偏置 `conv.bias` 依然留在顶层而未移入 `lin`**！转换加载时切忌盲目依赖 `strict=False` 忽略报错，必须显式断言缺失与多余键列表均为空：

```python
import torch
import torch.nn as nn

def upgrade_legacy_pyg_gcn_state_dict(legacy_state: dict[str, torch.Tensor], model: nn.Module) -> None:
    """无损迁移旧版 PyG GCNConv 权重布局并严格断言零缺失、零冗余参数"""
    converted = {}
    for k, v in legacy_state.items():
        if ("mol_conv" in k or "pro_conv" in k) and k.endswith(".weight") and ".lin." not in k:
            prefix, suffix = k.rsplit(".", 1)
            converted[f"{prefix}.lin.{suffix}"] = v.t()
        else:
            converted[k] = v  # 保留顶层 .bias 键名不变！
    expected = model.state_dict()
    if set(converted) != set(expected) or any(converted[k].shape != expected[k].shape for k in expected):
        raise ValueError("状态字典键或形状不一致，尚未修改模型")
    model.load_state_dict(converted, strict=True)
    # 键和形状一致不证明语义等价；还需在固定图上对比旧新版本前向输出。
```

---

## 11.7 工业落地场景与三维等变几何深度学习演进

1. **候选筛选场景**：DTA 可辅助虚拟筛选、先导优化、多靶点排序和重定位，但亲和力预测不能直接给出心脏/肝脏毒性或临床效果。Stokes 等的 Halicin 工作采用抗菌表型模型；Halicin 最初来自约2,335分子的重定位库，随后对超一亿 ZINC 分子的搜索发现的是其他候选，不能混为同一次筛选。
2. **迈向三维欧氏群等变几何图网络（$E(3)/SE(3)$-Equivariant GNNs）**：二维连接图与二值接触图丢失了连续键角、手性与空间朝向。新一代等变几何网络（如 EGNN、PaiNN、Equiformer）直接输入三维笛卡尔坐标 $\{\mathbf{r}_i \in \mathbb{R}^3\}$，当复合物经历任意刚体旋转平移 $\mathbf{r}_i \mapsto \mathbf{R}\mathbf{r}_i + \mathbf{t}$ 时，内部矢量特征（如原子受力 $\mathbf{F}_i \mapsto \mathbf{R}\mathbf{F}_i$）严格同步旋转，而末端标量亲和力在共同刚体旋转平移下保持不变。$E(3)$ 还包含反射，$SE(3)$ 不含反射；只用距离的标量网络无法区分整体镜像。单独反射配体而固定手性蛋白并非共同群作用，仍可改变结合；需明确使用的手性特征与复合物坐标。

---

## 本章核心知识全景复盘与工程 Checklist

### 1. 三大核心图神经网络算子横向选型对照表
| 对比维度 | **GCN**（对称归一化图卷积） | **GAT**（多头图注意力） | **GIN**（单射图同构网络） |
| :--- | :--- | :--- | :--- |
| **单层更新核心式** | $\sigma\!\left(\mathbf{W}\sum_{u\in\tilde{\mathcal{N}}(v)}\frac{1}{\sqrt{\tilde{d}_v\tilde{d}_u}}\mathbf{h}_u\right)$ | $\sigma\!\left(\frac{1}{M}\sum_m\sum_{u\in\tilde{\mathcal{N}}(v)}\alpha_{vu}^{(m)}\mathbf{W}^{(m)}\mathbf{h}_u\right)$ | $\operatorname{MLP}\!\left((1+\epsilon)\mathbf{h}_v + \sum_{u\in\mathcal{N}(v)}\mathbf{h}_u\right)$ |
| **理论拓扑分辨力** | 一般不超过1-WL，可能损失重数 | 一般不超过1-WL，注意力不保证优于GCN | 满足单射更新与读出等条件时可达1-WL；本示例均值读出不保证 |
| **参数量与解释性** | 参数量随配置变化，需实算 | 注意力可视化不等于因果或药效解释 | 理论区分力不保证预测优势，也不能区分所有异构体 |

### 2. 实战工程避坑 Checklist
- [ ] **直面删失尖峰与冷启动检验**：评估含检测上限截断（如 DAVIS $\text{p}K_d = 5.0$）的数据集必须联看 **CI** 与 **$r_m^2$**；宣称具备新药发现或老药重定位能力前必须通过 **Cold-drug / Cold-target / Both-cold** 验证。
- [ ] **保留全部节点并显式处理自环**：孤立离子和残基仍是节点；接触概率阈值化后可直接设置对角线，自环无须特定加法顺序。GIN 去掉自环，GCN/GAT 按对应层实现去重。
- [ ] **严格对齐预训练特征缩放契约**：分子 78 维特征执行行和归 1，而蛋白 54 维特征由 21 维列概率归一化 PSSM + 21 维独热 + 12 维 `[0, 1]` 归一化理化属性组成（`'X'` 置 `0.5`，不做整行和缩放）。
- [ ] **缓存唯一实体图并验证深度**：记录标准化和残基映射版本，按验证集选择深度与残差方案，避免把3–4层当作普适上限。

## 阅读自测

**相同蛋白或相同配体出现在两侧时，测试能估计哪种泛化？**

同一实体可以跨集合时，评估侧重已见实体的新配对。要估新药物、新靶点或双冷表现，划分单位必须相应改变。

**怎样从分子图构造原子特征与双向边？**

用节点属性表编码原子，用两个方向的索引存储无向化学键。置换原子顺序时，节点表与边索引须同步重排。

**序列比对如何经位置频率得到残基的进化信息？**

对齐同一残基位置，按可用同源序列统计频率并加伪计数。若进一步转为对数优势分数，还需注明背景频率与缺口处理。

**置换等变的消息传播如何产生置换不变的图级输出？**

邻居聚合使用对顺序不敏感的运算，因此重排节点会重排节点表示；再用求和、均值等对称读出得到图级表示。

**分子图与蛋白图拼批时为什么要分别计算两个节点偏移？**

两流节点数不同。药物图用累计原子数偏移，蛋白图用累计残基数偏移，最后按原来成对的样本次序融合。

**为什么不能把 20 轮子集的 CI 与全量权重表直接作架构比较？**

前者是训练时间有限的子集验证，后者是历史双 GCN 全量基准。数据、架构和训练预算同时改变，分数差不能解释为一个算子的贡献。

**图级池化如何影响对节点数和稀有局部信号的敏感性？**

求和读出可随节点数量变化，均值可能稀释少量关键节点，逐通道最大值强调极值。选择应对应任务信号的尺度。
