# 专题一：知识蒸馏与层次化分子生成（HierVAE）

> **核心定位**：本专题讨论层次化分子生成与知识蒸馏如何降低候选提议成本，梳理基序分解、消息传递、变分编码和师生对齐损失。RDKit 分解与合成链树示例可独立验证局部机制；接入真实 HierVAE 的蒸馏还需匹配模型、词表、张量化器与预训练权重。历史配置中的 7.96M→3.05M 参数变化、1.69 倍速度与样本合法率属于特定实验报告，不能视为本节教学实现的已复现结果或普遍保证。RL 所需交互次数取决于任务、奖励与预算，不预设必须达到百万步。

---

## 知识体系导览

1. **分子生成四代演进与 HierVAE 层次化生成架构（14.1 节）**
   - **四代分子生成表征范式对比**：一维字符串序列生成（SMILES 的表征锯齿性与极低化学有效率 vs. SELFIES 基于形式自动机的 100% 局部化合价保障及其二维拓扑局部性缺失） $\rightarrow$ 逐原子分子图生成（孤立芳香键等非法中间态、超长序列梯度消失与误差累积） $\rightarrow$ 连接树生成 JT-VAE（单环与单键粒度偏小、邻域“一锅法”枚举组装在大环上的指数级组合爆炸） $\rightarrow$ **结构基序层次化生成 HierVAE**（数据驱动挖掘多环/官能团大型基序、逐步精细挂载减少局部组装候选；复杂度与有效性依赖词表、剪枝和校验策略）。
   - **确定性分子基序分解算法**：基于非环桥键（Bridge Bonds）与对称最小环集（SymmSSSR）的双层层次化分解、包含 `0` 号原子的确定性根节点规范化（Canonical Root Selection）、共享交界原子最小生成连接树构建及完整可运行 RDKit 实现。
   - **HierVAE 编解码数学与网络机制**：自底向上的三级消息传递编码器（原子层 $\rightarrow$ 附着接口层 $\rightarrow$ 基序连接树层）、有界对数方差（$\ln \sigma^2 \le 0$）高斯重参数化与闭式 KL 散度推导、由粗到细的三步耦合自回归基序解码器，以及序贯优化中由实际预算决定的推理成本。
2. **知识蒸馏核心理论与微积分基石（14.2 节）**
   - **师生解耦压缩范式**：跨模型容量、跨集成模型与跨模态特权信息的知识迁移机理。
   - **暗知识（Dark Knowledge）与高温 Softmax**：硬/软标签提供的信息不同；教师尾部概率可携带类别相关性，但不保证刻画化学相似性；温度系数 $T$ 在四个物理区间的熵演化规律，以及**高温渐近区（$T \gg \max|z_k|$）下软标签 KL 散度梯度按 $1/T^2$ 缩小与 $T^2$ 尺度补偿惯例的微积分推导**。
   - **三大蒸馏训练模式与无标签伪标签扩增**：在线蒸馏（Online KD）、离线蒸馏（Offline KD）与自蒸馏（Self-Distillation）的显存与收敛特性对比；利用百万级无标签类药分子库生成伪标签（Pseudo-labels）扩增训练流形，以及严禁将伪标签用于测试评估的防回音室铁律。
3. **层次化生成模型复合蒸馏工程、剪枝消融定律与完整实现（14.3 节）**
   - **四通道复合蒸馏目标函数**：任务重构损失 $\mathcal{L}_{\text{task}}$ + 退火/软化散度损失 $\mathcal{L}_{\text{KL}}$ + 隐层多尺度特征对齐损失 $\mathcal{L}_{\text{feat}}$ + 潜空间流形/注意力对齐损失 $\mathcal{L}_{\text{attn/latent}}$；跨维度不匹配（$32\to 16$，$250\to 128$）的**无参前缀截断法、零推理开销可学习线性投影头与关系型距离匹配**对比。
   - **训练动力学稳定化防线**：抵御 VAE 后验坍缩（Posterior Collapse）的四重互补机制（线性与周期性 KL 退火、自由比特 Free Bits、基序词丢弃 Motif Dropout、蒸馏锚点拉力）、离线双前向传播（Dual Forward Pass）、`torch.isfinite` 拦截 `NaN/Inf` 的 IEEE-754 浮点数原理及与学习率衰减的错峰协同。
   - **宽度剪枝 vs. 深度剪枝消融定律与端到端实战**：隐藏层宽度平方级减参定律 $\mathcal{O}(H^2)$ vs. 图消息传递深度守护长程化学感受野定律；一维参数区分偏置与归一化缩放权重的安全初始化准则；七维生成评估指标体系、ChEMBL 实测权衡剖析、教学 PyTorch 组件、依赖外部 HierVAE 的训练接口及合成图消融代码，以及六大前沿压缩演进方向。

---

## 14.1 生成化学的算力瓶颈与层次化分子生成演进

高容量的分子生成深度网络在捕获复杂化学空间分布方面表现卓越，但在训练与推理两端均伴随着可观的显存开销与自回归解码延迟。在真实药物发现工程管线中，分子生成模型往往处于高频迭代闭环的核心位置：在虚拟筛选扩增中需批量生成数百万候选结构；在主动学习（Active Learning）闭环中需反复提议新分子交由对接或自由能微扰（FEP）打分；而在基于强化学习（RL）的多目标先导化合物优化（Lead Optimization）中，智能体为了围绕苗头化合物微调亲和力、溶解度与代谢稳定性，动辄需要执行数十万至数百万次轨迹采样（Rollouts）。若每一步分子编辑动作都依赖庞大的预训练大模型做多步自回归图解码，单次调用的毫秒至秒级延迟经百万倍放大后将使整个优化流程彻底停摆。

若直接在有限规模的下游任务数据上从零训练一个小尺寸生成模型，受限于参数容量与归纳总结能力，模型往往难以同时学好局部化合价规则、全局潜空间流形与自回归拼装策略，导致生成分子的新颖性、唯一性与药理性质分布严重退化。**知识蒸馏（Knowledge Distillation, KD）** 为破解这一“精度-延迟”死结提供了系统性方案：通过训练一个轻量级**学生模型（Student Model）** 同时向真实分子结构与大容量预训练**教师模型（Teacher Model）** 学习，学生不仅模仿最终输出，还直接继承教师的连续潜空间几何拓扑、多尺度中间化学特征以及软化概率分布。要针对分子生成模型设计高保真的蒸馏通道，首先必须深入剖析分子生成表征的四代演进逻辑与 **HierVAE** 的底层数学结构。

---

### 14.1.1 分子生成模型的四代范式演进：从 SMILES/SELFIES、逐原子构图到 JT-VAE 与 HierVAE

分子生成算法的核心矛盾在于：**离散、受严格量子化学化合价约束的二维/三维拓扑图，应当以何种基本构筑单元（Building Blocks）进行编码与自回归生长？** 围绕这一根本问题，分子生成模型经历了四代清晰的架构跃迁：

#### 第一代：一维字符序列生成（SMILES 与 SELFIES 序列模型）
1. **SMILES 字符级序列模型（CVAE / CharRNN / ChemBERTa-GPT）**
   - **核心机制**：将二维分子图按深度优先遍历序列化为线性 ASCII 字符串（如乙醇表示为 `CCO`，阿司匹林表示为 `CC(=O)Oc1ccccc1C(=O)O`），直接复用自然语言处理中的循环神经网络（RNN）、变分自编码器（VAE）或自回归 Transformer 逐字符生成序列，最后交由化学信息学工具解析还原为分子图。
   - **三大结构性缺陷**：
     - **违背药物化学的模块化层次思维**：药物化学家设计分子时以 **母核骨架（Scaffolds）、芳香环系、连接臂（Linkers）与药效官能团（Functional Groups）** 为基本语义单元（例如苯环是不可分割的六电子共轭芳香整体，酰胺键是决定氢键网络与代谢位点的完整基团），而扁平字符流将完整官能团拆散到相距甚远的字符串位置；
     - **表征“锯齿性”（Representational Jaggedness）**：分子图上极其微小的局部拓扑改动（如改变成环切断位点或增减一个甲基），可能导致规范化 SMILES 字符串发生全局重排。这种输入图空间与字符序列空间之间的高度非平滑映射，使得连续潜空间插值极易跨越悬崖，阻碍基于梯度的分子性质优化；
     - **灾难性的语法与化合价失效率**：自回归采样稍有偏差就会产出括号未闭合、成环数字标签悬空（如出现单个 `1` 而无配对闭合 `1`）或五价碳原子等非法字符串。早期字符级变分自编码器 **Character VAE（CVAE）随机采样分子的化学有效率（Validity）仅约 `0.7%`**；即便显式引入上下文无关文法产生式约束的 **Syntax-Directed VAE（SD-VAE），有效率也仅提升至 `43.5%`**，逾半数算力浪费在无效噪声上。
2. **自引用嵌入字符串（SELFIES，Krenn et al., 2020）的突破与局限**
   - **核心改进**：SELFIES 在受支持字母表和语义约束下通过状态相关解释限制价态。它不是双射：多个字符串可表示同一分子；任意损坏串、空图和所有下游化学校验也不能保证成功。
   - **固有局限**：尽管 SELFIES 解决了局部化合价合法性，但它**本质上仍是一维线性序列**——分子中的大环与稠环在序列上依旧被长程索引割裂，且在无约束重排下容易生成虽然化合价合法、但环张力极端畸形（如高度扭曲的反式桥环或超大杂乱环系）、缺乏合成可及性（Synthesizability）与药物化学合理性的“怪物分子”，依然缺乏显式的多尺度子结构归纳偏置。

#### 第二代：逐原子与逐键分子图生成（Atom-by-Atom Graph Generation）
图生成可直接预测节点与边，但 GraphVAE/MolGAN 等存在整图输出方案，不能全部归为逐原子自回归；GraphAF 等逐步模型才具有本节随后讨论的生成时域。
- **两大瓶颈**：
  1. **部分图与完整分子的合法性不同**：构图状态是计算对象，无须每一步都对应可分离的稳定分子。价态掩码、Kekulé 单/双键表示和最终芳香性检查可以约束组装；局部价态合法仍不能保证完成后的环系、立体化学与连通性均满足要求。芳香性涉及环状共轭、几何与电子结构，不能只用环大小或电子计数判断；
  2. **较长的生成视界（Long Generation Horizons）**：若分别执行加原子和加键动作，40 个重原子与45根键可对应近百次决策，具体步数取决于动作定义。较长时域增加自由生成的误差累积与终局奖励的信用分配难度；它并不自动导致梯度消失，后者还取决于架构、优化器及是否跨采样动作反传。

#### 第三代：连接树子结构层次化生成（JT-VAE，Jin et al., 2018）
- **核心跃迁**：JT-VAE 使用预验证的单环和非环键作为构筑单元，降低局部化学规则学习难度，再先生成连接树、后组装原子图。合法片段不保证任意连接方式仍合法；附着点、价态与立体化学校验仍不可缺。
- **扩展性死穴**：
  1. **积木粒度仍然偏碎**：单环与单键面对大分子量天然产物、PROTAC 双功能降解剂或聚合物时，树节点数量依然庞大；
  2. **邻域“一锅法”组装的指数级组合爆炸（One-shot Neighborhood Assembly）**：JT-VAE 在拼装连接树某个节点周围的所有邻居子结构时，采取一次性枚举该节点与所有邻居子图的全部合法原子贴合方式并逐一用 GNN 打分的策略。设中心环有 $k$ 个邻居、每个邻居有 $m$ 种互变异构/位点贴合方式，枚举空间高达 $\mathcal{O}(m^k)$！一旦遇到大于 10 个原子的大环或复杂桥稠环，候选拼接图数量呈指数级爆炸，导致模型在大分子生成上算力失控、性能断崖式下跌。

#### 第四代：大型结构基序粗到细层次化生成（HierVAE，Jin et al., 2020）
- **终极解决方案**：层次化图生成模型 **HierVAE** 将构筑单元从细碎的“单环/单键”升级为从百万级类药分子库中高频统计提取的**大型结构基序（Structural Motifs）**——例如完整的稠合杂环母核（吲哚、喹啉、苯并咪唑）、常见多原子药效官能团（磺酰胺基、三氟甲基、酯基）乃至完整刚性连接臂。
- **减少邻域联合枚举**：HierVAE 采用由粗到细的决策：① 选择待挂载基序；② 选择附着接口；③ 确定原子配对。逐个挂载避免一次枚举所有邻居接口的笛卡尔积，但总耗时仍包含接口候选打分、消息传递与合法性检查。只有每次挂载的这些成本有界时，才能把挂载部分写成关于基序数的线性成本；不能据此宣称整个解码器严格线性。合法率与生成速度还依赖基序库覆盖、分子大小及解码协议，应包含失败尝试并实测。

| 评估维度 | 第一代：1D 序列生成（SMILES / SELFIES） | 第二代：逐原子图生成（Atom-by-Atom） | 第三代：连接树生成（JT-VAE） | 第四代：结构基序层次化生成（HierVAE） |
| :--- | :--- | :--- | :--- | :--- |
| **基本构筑单元** | ASCII 字符 / 状态机派生符号 | 单个重原子节点 + 单根共价键 | 单个最小环（SSSR）+ 单根桥键 | **多环稠合母核 + 完整官能团基序（Motifs）** |
| **中间态化学合法性** | SMILES 前缀可不完整；SELFIES 受语义约束 | 部分图可用价态与动作掩码约束 | 子结构合法，组装仍需检查 | 基序与接口约束减少非法候选，完整输出仍需检查 |
| **生成序列步数** | $\mathcal{O}(L_{\text{char}})$（约 $40\sim 120$ 步） | $\mathcal{O}(\lvert\mathcal{V}\rvert + \lvert\mathcal{E}\rvert)$（约 $60\sim 150$ 步） | 中等（单环单键节点数较多） | **极短 $\mathcal{O}(\lvert\mathcal{V}_{\text{motif}}\rvert)$（通常仅 $5\sim 15$ 步）** |
| **局部组装操作及成本来源** | 追加词元本身可为 $\mathcal{O}(1)$，不含神经网络预测 | 对已有节点逐一评分时单次扩展依赖 $\lvert\mathcal{V}\rvert$ | $k$ 个邻居各有 $m$ 种配对时，联合枚举可达 $\mathcal{O}(m^k)$ | 每次配对一个基序，成本仍依赖接口候选数与图更新 |
| **表示与评估痛点** | 需分别测合法率、重构与潜变量利用，不能由表示名称推出性能 | 较长时域的信用分配与自由生成误差累积 | 高分支节点或复杂接口可能增加枚举成本 | 基序库覆盖与接口选择限制表达；分层特征可用于蒸馏 |

**表 14.1：四代分子生成架构核心表征机制与计算复杂度全景对比**

![图 14.1：逐原子生成、JT-VAE 子结构生成与 HierVAE 层次化结构基序组装机制的演进对比](images/book_pdf/p0758_img1_oid24736.png)

> **图 14.1 机制解析**：自上而下清晰展现了分子图生成粒度的三次跃迁。**顶部（Atom-based）** 逐个添加原子与化学键，生成轨迹漫长；中间状态与完整分子的合法性不同，较长生成时域增加信用分配难度；**中部（JT-VAE）** 虽以单环与单键为合法积木，但在组装连接树节点邻域时将周围多个子结构一次性枚举拼接（One-shot neighborhood assembly），在大环多取代位点场景下引发组合爆炸；**底部（HierVAE）** 直接采用跨越多环与官能团的大型**结构基序（Structural Motifs）** 构建双层层次化图，并在解码时按“预测附着位点（Predict attaching points） $\rightarrow$ 精确匹配对接原子（Match atoms） $\rightarrow$ 每次递进组装单个基序”的线性流程推进，兼顾高化学有效性与大分子可扩展性。

---

### 14.1.2 确定性分子基序分解算法与完备 RDKit 实现

为了支持多尺度层次化推理，HierVAE 将任意输入分子 $G = (\mathcal{V}, \mathcal{E})$ 严密分解为一个**三层耦合图数据结构**：
1. **底层——微观原子-键分子图（Atom-Bond Graph $G_{\text{atom}}$）**：节点为全体重原子，边为共价化学键（Kekulized 单双三键形式，显式消除模糊芳香标记以便精确追踪局部价态）；
2. **中层——附着位点接口层（Attachment Layer）**：刻画每个基序通过自身的哪组交界原子（Intersection / Attachment Atoms）与相邻基序相连；
3. **高层——宏观基序连接树（Motif Tree $\mathcal{T}_{\text{motif}}$）**：以非环桥键簇、环系簇及多簇交界原子节点构成严格无环的树状骨架，确保消息传递与深度优先自回归解码拥有良定义的偏序拓扑。

#### 分解核心三准则与确定性根节点规范化（Deterministic Root Canonicalization）
给定经凯库勒化（Kekulization）清洗后的分子图，基序簇提取与连接树构建遵循以下确定性算法：
1. **非环桥键成簇准则**：遍历分子全部化学键，凡不属于任何环的化学键 $e = (u, v)$（即单键连接臂、羰基双键、氰基三键等支链键），均提取为一个双原子基序簇 $C_k = (u, v)$；
2. **环系整体成簇准则**：调用对称化最小环集算法（Symmetrized Smallest Set of Smallest Rings, `SymmSSSR`）识别所有基本环；若多个单环共享至少两个原子形成稠合或部分桥环体系（如萘环、吲哚环；注：仅共享单个季碳原子的螺环在此规则下不合并），将共享环合并为单一环系基序簇以保留多环骨架整体性（由非环单键相连的共轭片段仍分属不同基序簇）。
3. **确定性根节点提升准则（Atom-0 Root Promotion 与规范原子序前提）**：无向无环树本身不存在唯一的根，但神经网络编码器的自底向上汇聚（Bottom-up Message Passing）与解码器的自顶向下生长（Top-down Autoregressive Decoding）都必须从一个一致的起始基序出发。**算法检索第一个包含 `0` 号原子（`atom 0`）的簇，并将其移至簇列表首位 `clusters[0]` 作为基序树根节点**。注意：该规则仅在**固定输入原子编号顺序**下确定唯一；若同一分子以不同遍历顺序的等价非规范 SMILES 输入，`atom 0` 位置可能改变，因此预处理入口必须先执行规范化重编号（`Chem.MolFromSmiles(Chem.MolToSmiles(mol, canonical=True))`），确保跨等价 SMILES 输入时根基序严格不变！
4. **交界原子树化准则**：建立每个原子所属簇集合的反向索引 `atom_cls[a]`。若某个原子同时隶属于 $\ge 2$ 个簇（`len(atom_cls[a]) >= 2`，如联苯相连的两个碳原子），则不同簇在该交界处产生拓扑连接；当 $\ge 3$ 个簇汇聚于同一中心原子（如季碳或叔胺支化点）时，将该中心交界原子显式提升为连接树中介节点，随后求最大权重生成树（Spanning Tree）消去簇间冗余超环，得到严格无环的基序树 $\mathcal{T}_{\text{motif}}$，最后从根 `0` 出发执行深度优先遍历（DFS）确立唯一生成顺序 `order`。

下面给出完全自包含、可直接独立运行的 RDKit 层次化分子基序分解完整实现：

```python
import networkx as nx
from rdkit import Chem


def sanitize_and_kekulize(smiles: str) -> Chem.Mol:
    """解析 SMILES、先统一转换为 Canonical SMILES 锁定规范 0 号原子编号，再执行凯库勒化（Kekulize）与映射清理"""
    raw_mol = Chem.MolFromSmiles(smiles)
    if raw_mol is None or raw_mol.GetNumAtoms() == 0 or len(Chem.GetMolFrags(raw_mol)) != 1:
        raise ValueError(f"本例要求非空、单连通分子: {smiles}")
    for atom in raw_mol.GetAtoms():
        atom.SetAtomMapNum(0)  # 先去除映射标记，避免其影响规范化原子顺序
    canon_smiles = Chem.MolToSmiles(raw_mol, canonical=True)
    mol = Chem.MolFromSmiles(canon_smiles)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return mol


def extract_fragment_smiles(mol: Chem.Mol, atom_indices: list[int]) -> str:
    """提取指定原子子集构成的化学子结构规范化凯库勒 SMILES（作为基序词表标准键）"""
    smiles = Chem.MolFragmentToSmiles(mol, atom_indices, kekuleSmiles=True)
    sub_mol = Chem.MolFromSmiles(smiles, sanitize=False)
    # 拷贝原始局部自由基与形式电荷以保持子结构精确化合价
    return Chem.MolToSmiles(sub_mol) if sub_mol is not None else smiles


class HierarchicalMolGraph:
    """
    HierVAE 双层层次化分子图分解器（纯 RDKit + NetworkX 完整自包含实现）：
    1. mol_graph : 底层原子-化学键微观连接图
    2. clusters  : 桥键与稠合环系结构基序簇（clusters[0] 确定性锚定包含 atom 0 的根簇）
    3. mol_tree  : 消除超环后的无环基序连接树（含每个节点的基序标签与交界附着原子）
    4. order     : 从根节点出发的深度优先（DFS）自回归解码步序列表
    """

    def __init__(self, smiles: str):
        self.smiles = smiles
        self.mol = sanitize_and_kekulize(smiles)
        self.mol_graph = self._build_atom_graph()
        self.clusters, self.atom_cls = self.find_clusters()
        self.mol_tree = self._build_tree_decomposition()
        self.order = self._label_dfs_generation_order()

    def _build_atom_graph(self) -> nx.Graph:
        graph = nx.Graph()
        for atom in self.mol.GetAtoms():
            graph.add_node(
                atom.GetIdx(),
                symbol=atom.GetSymbol(),
                formal_charge=atom.GetFormalCharge(),
            )
        for bond in self.mol.GetBonds():
            graph.add_edge(
                bond.GetBeginAtomIdx(),
                bond.GetEndAtomIdx(),
                bond_type=str(bond.GetBondType()),
            )
        return graph

    def find_clusters(self) -> tuple[list[tuple[int, ...]], list[list[int]]]:
        """识别分子中全部非环桥键簇与稠合环系簇，并强制确立包含 atom 0 的确定性根簇"""
        n_atoms = self.mol.GetNumAtoms()
        if n_atoms == 1:
            return [(0,)], [[0]]

        clusters: list[tuple[int, ...]] = []
        # 准则 1：所有非环共价键（桥键与末端支链键）各自构成双原子基序簇
        for bond in self.mol.GetBonds():
            a1 = bond.GetBeginAtom().GetIdx()
            a2 = bond.GetEndAtom().GetIdx()
            if not bond.IsInRing():
                clusters.append((a1, a2))

        # 准则 2：基于对称最小环集（SymmSSSR）提取环，并将共享化学键的稠环合并为整体多环基序
        raw_rings = [set(ring) for ring in Chem.GetSymmSSSR(self.mol)]
        merged = True
        while merged:
            merged = False
            for i in range(len(raw_rings)):
                for j in range(i + 1, len(raw_rings)):
                    # 若两个环共享 >= 2 个原子，合并为单一基序（也会合并部分桥环；不等价于必然共享一根键）
                    if len(raw_rings[i] & raw_rings[j]) >= 2:
                        raw_rings[i] |= raw_rings[j]
                        raw_rings.pop(j)
                        merged = True
                        break
                if merged:
                    break
        clusters.extend(tuple(sorted(r)) for r in raw_rings)

        # 准则 3（关键规范化步骤）：将第一个包含 0 号原子的簇强制提升至 clusters[0] 作为树根
        if clusters and 0 not in clusters[0]:
            for idx, cls in enumerate(clusters):
                if 0 in cls:
                    clusters = [clusters[idx]] + clusters[:idx] + clusters[idx + 1 :]
                    break

        # 建立反向归属表：atom_cls[a] 记录第 a 号原子参与的所有基序簇编号
        atom_cls: list[list[int]] = [[] for _ in range(n_atoms)]
        for cls_idx, cls_atoms in enumerate(clusters):
            for atom_idx in cls_atoms:
                atom_cls[atom_idx].append(cls_idx)

        return clusters, atom_cls

    def _build_tree_decomposition(self) -> nx.Graph:
        """利用共享交界原子与最大生成树构建严格无环的基序连接树"""
        candidates = nx.Graph()
        clusters = [list(c) for c in self.clusters]

        # 若某个中心原子同时连接 >= 3 个基序簇（支化交界原子），将其追加为单原子连接簇以消除团状环
        for atom_idx, belonged in enumerate(self.atom_cls):
            if len(belonged) >= 3:
                clusters.append([atom_idx])

        for idx, cls_atoms in enumerate(clusters):
            motif_smi = extract_fragment_smiles(self.mol, cls_atoms)
            candidates.add_node(idx, atoms=cls_atoms, motif_smiles=motif_smi)

        # 在共享原子的基序簇之间添加候选树边（优先保留与支化单原子簇或更大交集的连接）
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                shared = sorted(set(clusters[i]) & set(clusters[j]))
                if shared:
                    is_singleton = (len(clusters[i]) == 1) or (len(clusters[j]) == 1)
                    weight = 100.0 if is_singleton else float(len(shared))
                    candidates.add_edge(i, j, weight=weight, attachment_atoms=shared)

        # 最大权重生成树保证宏观基序拓扑严格无环且全连通
        if not nx.is_connected(candidates):
            raise ValueError("候选簇图不连通，不能声称得到完整连接树")
        tree = nx.maximum_spanning_tree(candidates)
        for atom_idx in range(self.mol.GetNumAtoms()):
            bags = [i for i in tree if atom_idx in tree.nodes[i]["atoms"]]
            if not bags or not nx.is_connected(tree.subgraph(bags)):
                raise ValueError("分解不满足每个原子的 running-intersection 条件")
        for u, v in tree.edges():
            tree.edges[u, v]["attachment_atoms"] = candidates.edges[u, v]["attachment_atoms"]
        return tree

    def _label_dfs_generation_order(self) -> list[tuple[int, int]]:
        """从根簇 0 出发按深度优先遍历（DFS）生成解码器的父子扩展步序 (parent, child)"""
        visited = {0}
        order: list[tuple[int, int]] = []

        def dfs(u: int):
            for v in sorted(self.mol_tree.neighbors(u)):
                if v not in visited:
                    visited.add(v)
                    order.append((u, v))
                    dfs(v)

        dfs(0)
        return order


if __name__ == "__main__":
    # 以非甾体抗炎药塞来昔布（Celecoxib）为例演示确定性基序分解
    demo_smiles = "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"
    hmol = HierarchicalMolGraph(demo_smiles)
    print(f"输入分子重原子数: {hmol.mol.GetNumAtoms()} | 分解基序树节点数: {hmol.mol_tree.number_of_nodes()}")
    print(f"确定性根基序 clusters[0] 原子索引: {hmol.clusters[0]} (必含 0 号原子)")
    print(f"自回归生成步数: {len(hmol.order)} 步 (远少于逐原子生成的 {hmol.mol.GetNumAtoms()} 步)")
```

> **分解代价与收益的工程权衡**：
> 1. **化学先验带来的归纳偏置**：上述分子含 26 个重原子、两个苯环和一个吡唑环。分解器将环系、非环键和交界原子组成基序树，缩短部分传播路径。逐原子与逐基序解码各需要多少步，还取决于节点、键、附着位点与停止动作的定义，不能只用树边数推断完整解码加速比。
> 2. **静态基序词表与词表外（OOV）边界**：训练前需在目标语料库上扫描提取两级词表 `PairVocab`——第一级记录**簇分子骨架类型**（例如在 180 万规模的 ChEMBL 类药分子库上共提取出 **1,578 种簇骨架**），第二级记录**带特定附着原子位点标记的细粒度基序**（ChEMBL 上共计 **5,623 种附着态基序**）。这种闭集词表设计使得解码速度极快，但当模型在潜空间边缘区域采样拼出未收录的罕见多取代环系时，会触发词表外（Out-of-Vocabulary, OOV）异常，这要求评估与推理端必须配备容错隔离机制（详见 14.3.4 节）。

---

> **【架构实现边界与 `Child-Sum Tree-LSTM` 门控机制对照】**  
> 1. **基序分解与教学编码器定位**：上方 `HierarchicalMolGraph` 是零外部词表依赖的确定性桥键+稠环分解器（`clusters` 保留基础簇，`mol_tree` 显式引入共享原子的交界节点以确保严格满足图论运行交集性质 Running-Intersection Property）；下方 `HierMPNEncoder` 展示三级有向边消息汇聚到根节点的端到端张量流，14.3 节通用蒸馏训练器在实际投产时可无缝挂载完整预训练教师网络（合成演示部分单独提供全自包含软标签 KL 实验）。  
> 2. **为什么树状基序层在完整版 HierVAE 中常选用 `Child-Sum Tree-LSTM`（Tai et al., 2015）而非普通链式 GRU？** 在多分支化学骨架（如三取代均三嗪或四取代螺环）上，一个父基序节点 $u$ 同时连接无序的多个子分支 $v \in \operatorname{Ch}(u)$。普通聚合对全体子树隐状态一视同仁求和，而 **`Child-Sum Tree-LSTM` 为每一个子分支 $v$ 独立分配专属遗忘门 $\mathbf{f}_{uv}$**：
>    $$\tilde{\mathbf{h}}_u = \sum_{v \in \operatorname{Ch}(u)} \mathbf{h}_v, \qquad \mathbf{f}_{uv} = \sigma\!\left(\mathbf{W}^{(f)}\mathbf{x}_u + \mathbf{U}^{(f)}\mathbf{h}_v + \mathbf{b}^{(f)}\right), \qquad \mathbf{c}_u = \mathbf{i}_u \odot \tilde{\mathbf{c}}_u + \sum_{v \in \operatorname{Ch}(u)} \mathbf{f}_{uv} \odot \mathbf{c}_v$$
>    这使得父节点在自底向上汇聚分子树语义时，能按化学上下文选择性放大含关键药效团的子支链记忆 $\mathbf{c}_v$、同时抑制惰性保护基侧链噪声。

### 14.1.3 HierVAE 神经网络架构：三级消息传递编码、有界对数方差变分采样与粗到细解码

HierVAE 将**变分自编码器（VAE）**、**神经信念传播消息传递网络（MPNN）**与**多尺度图层次结构**融为一体。透彻理解其内部张量流向，是精准设计多通道知识蒸馏探针的前提。

#### （1）自底向上的三级层次化消息传递编码器（`HierMPNEncoder`）
不同于仅在单一原子平面图上迭代的常规 GNN，`HierMPNEncoder` 通过三个串联的消息传递网络（内部采用基于有向边消息与 LSTM 门控聚合的神经信念传播机制），从微观化学键一路抽象至整分子宏观语义向量：

1. **第一级——微观原子图层（Atom Graph Layer，深度 `depthG = 15`）**：
   设分子图中原子 $u$ 的初始元素、杂化、形式电荷与手性特征为 $\mathbf{x}_u \in \mathbb{R}^{d_a}$，有向化学键 $(u \to v)$ 的键级与立体构型特征为 $\mathbf{e}_{uv} \in \mathbb{R}^{d_b}$。在第 $t = 1, \dots, \text{depthG}$ 轮神经信念传播中，有向边消息 $\mathbf{m}_{uv}^{(t)} \in \mathbb{R}^H$ 按排除反向回声的准则更新：
   $$\mathbf{m}_{uv}^{(t)} = \operatorname{LSTM}\!\left(\operatorname{Concat}(\mathbf{x}_u, \mathbf{e}_{uv}),\; \sum_{w \in \mathcal{N}(u) \setminus \{v\}} \mathbf{m}_{wu}^{(t-1)}\right)$$
   迭代结束后，聚合每个原子的全部入边消息得到局部化学环境感知的**原子级表征**：
   $$\mathbf{h}_u^{\text{atom}} = \operatorname{ReLU}\!\left(\mathbf{W}_a \cdot \operatorname{Concat}\!\Big(\mathbf{x}_u,\; \sum_{w \in \mathcal{N}(u)} \mathbf{m}_{wu}^{(\text{depthG})}\Big)\right) \in \mathbb{R}^H$$
2. **第二级——附着接口中间层（Attachment Layer，深度 `depthT = 15`）**：
   将隶属于同一基序簇内部的原子表征 $\mathbf{h}_u^{\text{atom}}$ 与交界原子的序数位置编码（Position Embedding，上限 `MAX_POS`）拼接，经第二座 `MPNEncoder` 消息传递，提炼出区分不同取代位点的**附着接口层表征** $\mathbf{h}_k^{\text{inter}} \in \mathbb{R}^H$。
3. **第三级——宏观基序连接树层（Motif Tree Layer，深度 `depthT = 15`）**：
   结合双层基序词表嵌入 $\mathbf{E}_c$（簇骨架嵌入）与 $\mathbf{E}_i$（附着态基序嵌入），在无环基序树 $\mathcal{T}_{\text{motif}}$ 上运行 `depthT = 15` 轮树消息传递，得到**基序节点表征** $\mathbf{h}_S^{\text{tree}} \in \mathbb{R}^H$ 与树边消息。最后，提取经 Canonical SMILES 规范原子序锁定后的根基序（`roots`，即包含规范 `atom 0` 的第 `0` 号簇）的特征与关联消息，经双倍宽度线性层与 $\tanh$ 激活融合为整分子级根向量：
   $$\mathbf{h}_{\text{root}} = \tanh\!\Big(\mathbf{W}_{\text{root}} \cdot \operatorname{Concat}\big(\mathbf{h}_{\text{root\_embed}},\, \sum_{S' \in \mathcal{N}(S_0)} \mathbf{m}_{S' \to S_0}^{\text{tree}}\big)\Big) \in \mathbb{R}^H$$

```python
import torch
import torch.nn as nn


class DirectedMPNEncoder(nn.Module):
    """基于有向边神经信念传播（门控循环更新）的通用消息传递编码器"""

    def __init__(self, in_edge_dim: int, in_node_dim: int, hidden_size: int, depth: int, dropout: float = 0.0):
        super().__init__()
        if depth < 1:
            raise ValueError("depth 须至少为 1")
        self.hidden_size = hidden_size
        self.depth = depth
        self.W_in = nn.Linear(in_edge_dim, hidden_size, bias=False)
        self.gru_step = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.W_node = nn.Sequential(
            nn.Linear(in_node_dim + hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        rev_edge_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        参数:
            node_features : [N_nodes, in_node_dim]
            edge_features : [N_edges, in_edge_dim]（已拼接起点节点特征与边特征）
            edge_src/dst  : [N_edges] 有向边起点与终点索引
            rev_edge_idx  : [N_edges] 每条有向边 (u->v) 对应的反向边 (v->u) 索引，用于消除回声消息
        返回:
            h_node : [N_nodes, hidden_size] 节点聚合表征
            h_mess : [N_edges, hidden_size] 最终有向边消息状态
        """
        n_nodes = node_features.size(0)
        n_edges = edge_features.size(0)
        edge_input = torch.relu(self.W_in(edge_features))
        h_mess = edge_input

        for _ in range(self.depth - 1 if n_edges else 0):
            # 聚合汇入每个节点的全部入边消息，再减去反向边消息以严格满足信念传播无回声条件
            agg_at_src = h_mess.new_zeros(n_nodes, self.hidden_size)
            agg_at_src.index_add_(0, edge_dst, h_mess)
            excl_mess = agg_at_src[edge_src] - h_mess[rev_edge_idx]
            _, h_next = self.gru_step(edge_input.unsqueeze(1), excl_mess.unsqueeze(0))
            h_mess = h_next.squeeze(0)

        final_agg = h_mess.new_zeros(n_nodes, self.hidden_size)
        if n_edges > 0:
            final_agg.index_add_(0, edge_dst, h_mess)
        h_node = self.W_node(torch.cat([node_features, final_agg], dim=-1))
        return h_node, h_mess


class HierMPNEncoder(nn.Module):
    """
    HierVAE 三级层次化消息传递编码器：
    Stage 1 (graph_encoder) : 编码微观原子-键分子图 -> hatom
    Stage 2 (inter_encoder) : 结合附着位点序数嵌入编码接口层 -> hinter
    Stage 3 (tree_encoder)  : 编码无环基序连接树并提取根节点整分子向量 -> hnode, hroot
    """

    def __init__(
        self,
        num_clusters: int,
        num_motifs: int,
        atom_dim: int,
        bond_dim: int,
        embed_size: int = 250,
        hidden_size: int = 250,
        max_pos: int = 20,
        depth_t: int = 15,
        depth_g: int = 15,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.E_cluster = nn.Sequential(nn.Embedding(num_clusters, embed_size), nn.Dropout(dropout))
        self.E_motif = nn.Sequential(nn.Embedding(num_motifs, embed_size), nn.Dropout(dropout))
        self.E_pos = nn.Embedding(max_pos, max_pos)

        self.graph_encoder = DirectedMPNEncoder(atom_dim + bond_dim, atom_dim, hidden_size, depth_g, dropout)
        self.inter_encoder = DirectedMPNEncoder(hidden_size + max_pos, hidden_size, hidden_size, depth_t, dropout)
        self.tree_encoder = DirectedMPNEncoder(embed_size + hidden_size, embed_size, hidden_size, depth_t, dropout)
        self.W_root = nn.Sequential(nn.Linear(embed_size + hidden_size, hidden_size), nn.Tanh())

    def forward_root(
        self,
        motif_ids: torch.Tensor,
        tree_edge_feat: torch.Tensor,
        tree_src: torch.Tensor,
        tree_dst: torch.Tensor,
        tree_rev: torch.Tensor,
        root_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """执行基序树级消息传递并汇聚每个分子的确定性根节点表征 hroot"""
        motif_emb = self.E_motif(motif_ids)
        hnode, hmess = self.tree_encoder(motif_emb, tree_edge_feat, tree_src, tree_dst, tree_rev)
        # 提取全图消息汇总至每个分子的根基序节点 root_indices
        agg_tree = hmess.new_zeros(motif_emb.size(0), self.hidden_size)
        if tree_src.numel() > 0:
            agg_tree.index_add_(0, tree_dst, hmess)
        root_concat = torch.cat([motif_emb[root_indices], agg_tree[root_indices]], dim=-1)
        hroot = self.W_root(root_concat)
        return hroot, hnode
```

#### （2）变分高斯重参数化与有界对数方差设计（Bounded Log-Variance Reparameterization）
编码器输出整分子表征 $\mathbf{h}_{\text{root}} \in \mathbb{R}^{B \times H}$ 后，通过均值投影矩阵 $\mathbf{R}_{\text{mean}} \in \mathbb{R}^{D \times H}$ 与方差投影矩阵 $\mathbf{R}_{\text{var}} \in \mathbb{R}^{D \times H}$ 参数化近似后验分布 $q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))$，其中 $D$ 为连续潜空间维度（标准大容量教师模型取 $D = 32$，隐藏维度 $H = 250$）：

1. **高斯对角后验与标准正态先验 $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 的闭式 KL 散度推导**：
   对单个分子样本，各维度相互独立，其解析积分形式为：
   $$\begin{aligned}
   D_{\text{KL}}\!\left(q_\phi(\mathbf{z}\mid\mathbf{x}) \;\|\; p(\mathbf{z})\right)
   &= \sum_{d=1}^{D} \int_{-\infty}^{+\infty} \frac{1}{\sqrt{2\pi \sigma_d^2}} \exp\!\left(-\frac{(z_d - \mu_d)^2}{2\sigma_d^2}\right) \ln \frac{\frac{1}{\sqrt{2\pi \sigma_d^2}} \exp\!\left(-\frac{(z_d - \mu_d)^2}{2\sigma_d^2}\right)}{\frac{1}{\sqrt{2\pi}} \exp\!\left(-\frac{z_d^2}{2}\right)} \,\mathrm{d}z_d \\
   &= \sum_{d=1}^{D} \left[ -\frac{1}{2}\ln \sigma_d^2 - \frac{1}{2} + \frac{1}{2}\mathbb{E}_{q}[z_d^2] \right]
   = -\frac{1}{2} \sum_{d=1}^{D} \left(1 + \ln \sigma_d^2 - \mu_d^2 - \sigma_d^2\right)
   \end{aligned}$$
   其中利用了二阶矩恒等式 $\mathbb{E}_{q}[z_d^2] = \operatorname{Var}_{q}(z_d) + (\mathbb{E}_{q}[z_d])^2 = \sigma_d^2 + \mu_d^2$。

2. **有界对数方差约束 $\ln \sigma_d^2 = -\lvert (\mathbf{R}_{\text{var}}\mathbf{h}_{\text{root}})_d \rvert \le 0$ 的数值机理**：
   常规 VAE 直接令 $\ln \sigma_d^2 = (\mathbf{R}_{\text{var}}\mathbf{h}_{\text{root}})_d \in (-\infty, +\infty)$ 无约束演化；而 HierVAE 显式施加负绝对值算子：
   ```python
   z_mean = self.R_mean(hroot)
   z_log_var = -torch.abs(self.R_var(hroot))  # 强制令 z_log_var <= 0，等价于 0 < sigma^2 <= 1
   kl_loss = -0.5 * torch.sum(1.0 + z_log_var - z_mean.pow(2) - torch.exp(z_log_var)) / batch_size
   z_sample = z_mean + torch.exp(0.5 * z_log_var) * torch.randn_like(z_mean) if perturb else z_mean
   ```
   这一实现选择将每个维度的后验方差封顶在先验单位方差之内（$0 < \sigma_d^2 \le 1$），属于抑制训练初期后验方差异常膨胀（$\sigma_d^2 \gg 1$）的建模正则约束。但需明确：**方差封顶本身并不能防止后验坍缩**——因为完全坍缩解 $\mu_d = 0, \sigma_d^2 = 1$（即 $\ln\sigma_d^2 = 0$）依然满足 $-\lvert 0 \rvert = 0$ 且令 $D_{\text{KL}} = 0$！防范后验坍缩仍必须依靠下文的 **KL 退火、自由比特（Free Bits）与潜空间蒸馏锚点拉力**（详见 14.3.2 节）。

#### （3）由粗到细的三步耦合自回归基序解码器（`HierMPNDecoder`）
在随机生成新分子时，直接绕过编码器采样先验向量 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 送入解码器。解码器维护一棵动态生长的部分分子图与基序树，沿深度优先轨迹每一步依次执行四类紧耦合预测（训练期同步监控对应四项分类准确率）：
1. **拓扑扩展决策（Topological Prediction, `topo`）**：二分类判断当前基序节点是否继续长出新的子基序分支，还是回溯至父节点（直至整棵树闭合终止）；
2. **结构基序分类（Motif / Cluster Prediction, `word`）**：若决定继续生长，结合潜向量 $\mathbf{z}$ 与当前树状态上下文注意力，在簇骨架词表（如 1,578 类）中选定下一个要挂载的化学子结构；
3. **附着接口预测（Attachment Configuration Prediction, `inter`）**：在选定簇骨架的所有合法附着变体子集（总词表 5,623 类）中，确定新基序通过哪组交界原子对外连接；
4. **微观原子成键匹配（Atom-Level Graph Matching, `assm`）**：对新基序接口原子与母体基序交界原子之间的合法手性/位点配对方案逐一打分，精确还原底层共价键。由于候选基序全部合法且交界配对严格满足原子剩余价态守恒，解码产物在构造层面降低非法生成风险；整体合法率须包含解码失败并实测。

---

## 14.2 知识蒸馏核心理论与微积分基石

### 14.2.1 知识蒸馏师生解耦范式

**知识蒸馏（Knowledge Distillation, KD）** 的本质是将高能力**教师模型（Teacher $f_t$）** 已习得的函数映射流形与内部特征空间，压缩迁移至低开销**学生模型（Student $f_s$）** 中。教师模型的性能优势主要源自三个正交维度：
1. **高维参数容量优势（Capacity Advantage）**：教师具备更宽的隐藏层、更高维度的潜空间嵌入以及更充裕的非线性拟合自由度；
2. **多模型异构集成优势（Ensemble Consensus）**：教师可以是由十余个不同随机种子 GNN、Transformer 乃至梯度提升决策树（GBDT）组成的庞大集成系统，其集成可降低部分方差，但相关误差和偏差仍存在，而线上服务无法承受并行调用十几个模型的延迟；
3. **跨模态特权信息优势（Privileged Multimodal Knowledge）**：训练阶段的教师可以同时输入昂贵的蛋白质-配体三维共晶复合物结构与分子二维拓扑图，而蒸馏后的轻量级学生在推理部署时**仅需输入极易获取的二维分子图或一维指纹**，可能改善预测；学生缺失的条件信息会形成不可约限制，不能保证达到教师精度。

尤为关键的是，由于知识通过**输出概率分布与投影中间层表征**传递，**学生网络与教师网络在内部架构上可灵活解耦**——只要明确对齐输出语义、状态步序与类别映射关系（例如将教师的细粒度多档活性概率按区间求和归并为学生的高/中/低三档筛选概率；教师推理端甚至无需对输入可微，仅要求学生侧蒸馏损失关于学生参数可微），即可跨架构乃至跨模型家族实施知识迁移。

![图 14.2：知识蒸馏并行训练范式示意图（真值监督损失与教师软标签蒸馏损失双流引导）](images/book_pdf/p0772_img1_oid25090.png)

> **图 14.2 机制解析**：上半部分展示了标准教师训练过程——大容量教师网络对比预测值与真实硬标签（Ground Truth $y$），通过反向传播调整参数直至收敛；下半部分展示了学生蒸馏过程——紧凑的学生网络同时受**双路监督梯度**驱动：一路对比真实硬标签 $y$ 计算标准任务损失（Student Loss），确保基本任务锚定事实真值；另一路对比教师输出的连续概率“软标签（Soft Labels）”计算蒸馏损失（Distillation Loss），迫使学生复现教师的细粒度推理边界。

---

### 14.2.2 “暗知识”（Dark Knowledge）的化学信息论本质

教师软标签可提供硬标签之外的候选关系，但能否优于同尺寸从头训练取决于教师质量、分布和学生容量。Hinton等提出的“暗知识”描述这种额外监督信息：

- **One-hot 硬标签的关系信息坍缩**：在传统最大似然/交叉熵训练中，真实标签被编码为极端的独热向量 $\mathbf{y} = [0, \dots, 1, \dots, 0]$，所有非真值类别被无差别赋予 $0$ 概率。假设在经典图像分类中真实类别为“苹果”，模型误判为语义相近的“橙子”与误判为毫不相干的“斑马”会遭受完全等量的交叉熵惩罚。映射到 HierVAE 分子生成解码的基序预测任务（5,623 分类）：假设真实待挂载基团为 **“对氟苯基”**，硬标签交叉熵会将药理性质高度相似的经典**生物电子等排体（Bioisosteres）**——如 **“对氯苯基”、“吡啶基”或“噻吩环”**——与化学性质截然相反的 **“长链季铵盐阳离子”** 在真类概率固定时不区分其余概率的分配；对 logit 的梯度仍随当前预测概率变化！小模型不得不耗费宝贵的参数容量去死记硬背孤立样本，无法感知官能团之间的连续药效相似性图谱。
- **软标签尾部分布编码的类间流形拓扑**：一个在 180 万 ChEMBL 分子上充分预训练的教师模型，在面对同一附着环境时，尽管给真值“对氟苯基”赋予最高概率（如 $0.82$），但它同时会给生物电子等排体“对氯苯基”赋予显著的次高概率（如 $0.11$）、给“吡啶基”赋予 $0.05$，而给化学不相容基团赋予近乎为零的概率（如 $10^{-8}$）。**这些蕴藏在非最大概率尾部分布（Tail Probabilities）中的相对数量级比值，以单样本 $\mathcal{O}(C)$ 维稠密实数向量的高带宽形式，提供该上下文下的候选关系信号；它不必满足度量公理，也不保证生物电子等排或活性保持**——这就是令轻量级学生模型突破小样本泛化极限的“暗知识”。

![图 14.3：暗知识的传递机制——传统硬标签等额惩罚所有错误（上）与教师软标签编码细粒度类间相似性信号（下）](images/book_pdf/p0773_img1_oid25117.png)

> **图 14.3 机制解析**：上方传统硬标签监督下，除唯一正类为 $1$ 外其余类别全为 $0$，误差信号丢失了所有候选错误之间的合理性梯度；下方引入教师完整输出分布作为软标签后，全分布散度损失使误差信号与预测合理性精细匹配，学生不仅学会识别最优解，更同步内化了候选类别之间的平滑语义关系。

---

### 14.2.3 温度系数 $T$ 的熵调控规律与 $T^2$ 梯度缩放严格微积分证明

在标准推理设置（$T=1$）下，训练收敛的大容量教师模型往往具有极高的置信度。设教师对四个候选基序输出的原始未归一化对数几率（Logits）为 $\mathbf{t} = [4.5, 1.5, 0.5, -2.0]$，标准指数归一化 $p_i = \frac{e^{t_i}}{\sum_j e^{t_j}} \approx [0.9349, 0.0465, 0.0171, 0.0014]$ 会急剧放大头部峰值并压扁尾部概率——当分类词表扩大至 5,623 个基序时，绝大多数次优等排体的尾部概率会被指数函数挤压至 $10^{-6}$ 量级以下，可能产生较小梯度；FP32 可表示 $10^{-6}$，不能把小概率直接称为浮点下溢。

为此，知识蒸馏在 Softmax 层引入**温度超参数（Temperature $T > 0$）**：
$$p_i(T) = \operatorname{Softmax}_i\!\left(\frac{\mathbf{z}}{T}\right) = \frac{\exp(z_i / T)}{\sum_{j=1}^{C} \exp(z_j / T)}$$

#### （1）温度旋钮 $T$ 在四个渐近物理区间的分布演化
1. **低温“冻结”区（$0 < T < 1$，Freezing Regime）**：除以小于 $1$ 的温度会成倍拉大 Logits 差距，输出分布急剧尖锐化、香农熵 $H(p) = -\sum_i p_i \ln p_i$ 趋近于 $0$；当 $T \to 0^+$ 时，$\operatorname{Softmax}(\mathbf{z}/T)$ 在唯一最大值时趋向 one-hot；并列最大值时极限在并列类间均匀分配；
2. **标准基准区（$T = 1$）**：还原未经缩放的标准玻尔兹曼-Softmax 概率分布；
3. **高温“融化”区（$T > 1$，Melting Regime——蒸馏核心工作区，典型取值 $T \in [2, 5]$）**：按比例缩小 Logits 动态范围，削平最大类垄断峰值，显著抬升尾部次优类别的概率权重（以前述 $\mathbf{t} = [4.5, 1.5, 0.5, -2.0]$ 为例，当升温至 $T = 3$ 时分布软化为 $[0.5727, 0.2108, 0.1510, 0.0656]$，最低类概率约提高46.7倍；概率倍数不是信噪比），增大分布熵，强迫学生匹配完整的类间关系；
4. **无穷高温极限（$T \to +\infty$）**：因对任意有限 $z_i$ 均有 $\exp(z_i / T) \to 1$，分布完全坍平为最大熵均匀分布 $p_i(\infty) = \frac{1}{C}$。这也从理论上解释了为何**温度并非越高越好**：当数据集本身含噪较高或教师预测已较模糊时，过高的 $T$ 会抹平真值主峰与随机噪声的界限，工程调参应以 $T=1, 2, 4$ 为网格起点结合验证集寻优。

#### （2）微积分推导：高温渐近区软标签梯度的 $1/T^2$ 缩放与 $T^2$ 尺度补偿惯例
在标准知识蒸馏实现中，温度 $T$ 下的软标签 KL 散度损失项通常乘上补偿因子 $T^2 \cdot D_{\text{KL}}\big(\mathbf{p}^{(t)}(T) \,\|\, \mathbf{p}^{(s)}(T)\big)$。下面区分**任意温度精确偏导**与**高温渐近展开**给出严格推导：

**定理（高温软标签梯度 $1/T^2$ 衰减定律与零均值 Logit MSE 等价性）**：
设类别总数为 $C$，教师原始 Logits 为 $\mathbf{t} = (t_1, \dots, t_C) \in \mathbb{R}^C$（冻结为常数），学生原始 Logits 为 $\mathbf{s} = (s_1, \dots, s_C) \in \mathbb{R}^C$。记升温后的师生软概率分布分别为：
$$p_k^{(t)}(T) = \frac{\exp(t_k / T)}{\sum_{j=1}^{C} \exp(t_j / T)}, \qquad p_k^{(s)}(T) = \frac{\exp(s_k / T)}{\sum_{j=1}^{C} \exp(s_j / T)}$$
定义未缩放的软标签前向 KL 散度为：
$$\mathcal{L}_{\text{KL}}(T) \triangleq D_{\text{KL}}\!\left(\mathbf{p}^{(t)}(T) \;\|\; \mathbf{p}^{(s)}(T)\right) = \sum_{k=1}^{C} p_k^{(t)}(T) \ln p_k^{(t)}(T) - \sum_{k=1}^{C} p_k^{(t)}(T) \ln p_k^{(s)}(T)$$

**证明步骤 1（精确偏导数求导）**：
由于第一项教师负熵关于学生参数 $\mathbf{s}$ 为常数，将 $\ln p_k^{(s)}(T) = \frac{s_k}{T} - \ln \sum_{j=1}^{C} \exp(s_j / T)$ 代入并对第 $i$ 个学生 Logit $s_i$ 求偏导：
$$\begin{aligned}
\frac{\partial \mathcal{L}_{\text{KL}}(T)}{\partial s_i}
&= -\frac{\partial}{\partial s_i} \sum_{k=1}^{C} p_k^{(t)}(T) \left(\frac{s_k}{T} - \ln \sum_{j=1}^{C} e^{s_j / T}\right) \\
&= -\frac{p_i^{(t)}(T)}{T} + \left(\sum_{k=1}^{C} p_k^{(t)}(T)\right) \cdot \frac{\frac{1}{T} e^{s_i / T}}{\sum_{j=1}^{C} e^{s_j / T}}
\end{aligned}$$
利用概率归一化条件 $\sum_{k=1}^{C} p_k^{(t)}(T) = 1$ 及 $p_i^{(s)}(T)$ 定义，得到任意温度 $T > 0$ 下的**精确梯度公式**：
$$\frac{\partial \mathcal{L}_{\text{KL}}(T)}{\partial s_i} = \frac{1}{T}\Big(p_i^{(s)}(T) - p_i^{(t)}(T)\Big)$$

**证明步骤 2（高温区一阶泰勒展开与 $1/T^2$ 阶浮现）**：
考察高温工作区 $T \gg \max_k(\lvert s_k \rvert, \lvert t_k \rvert)$，利用指数函数在零点的一阶泰勒展开 $e^{u} = 1 + u + \mathcal{O}(u^2)$，可得：
$$p_i^{(s)}(T) = \frac{1 + s_i / T + \mathcal{O}(T^{-2})}{\sum_{j=1}^{C} \big(1 + s_j / T + \mathcal{O}(T^{-2})\big)} = \frac{1 + s_i / T + \mathcal{O}(T^{-2})}{C + \frac{1}{T}\sum_{j=1}^{C} s_j + \mathcal{O}(T^{-2})}$$
记师生 Logits 的类别算术均值分别为 $\bar{s} = \frac{1}{C}\sum_{j=1}^{C} s_j$ 与 $\bar{t} = \frac{1}{C}\sum_{j=1}^{C} t_j$，对分母提取因子 $C$ 并应用几何级数展开 $\frac{1}{1 + \epsilon} = 1 - \epsilon + \mathcal{O}(\epsilon^2)$：
$$p_i^{(s)}(T) = \frac{1}{C}\left(1 + \frac{s_i}{T}\right)\left(1 - \frac{\bar{s}}{T}\right) + \mathcal{O}(T^{-2}) = \frac{1}{C} + \frac{s_i - \bar{s}}{C \cdot T} + \mathcal{O}(T^{-2})$$
同理有 $p_i^{(t)}(T) = \frac{1}{C} + \frac{t_i - \bar{t}}{C \cdot T} + \mathcal{O}(T^{-2})$。将两者代入步骤 1 的精确梯度式，**零阶均匀项 $\frac{1}{C}$ 精确抵消**：
$$\frac{\partial \mathcal{L}_{\text{KL}}(T)}{\partial s_i} = \frac{1}{T}\left(\frac{s_i - \bar{s}}{C \cdot T} - \frac{t_i - \bar{t}}{C \cdot T}\right) + \mathcal{O}(T^{-3}) = \frac{1}{C \cdot T^2}\Big((s_i - \bar{s}) - (t_i - \bar{t})\Big) + \mathcal{O}(T^{-3})$$

**结论与双重工程启示**：
1. **为什么工程惯例乘以 $T^2$（高温近似尺度对齐）**：联合训练中硬标签交叉熵 $\mathcal{L}_{\text{hard}} = \operatorname{CE}(\mathbf{s}, y)$ 固定在 $T=1$ 下计算，其梯度 $\frac{\partial \mathcal{L}_{\text{hard}}}{\partial s_i} = p_i^{(s)}(1) - \mathbb{I}[i = y]$ 量级为 $\mathcal{O}(1)$；而未缩放的软标签散度 $\mathcal{L}_{\text{KL}}(T)$ 精确梯度含一个显式 $1/T$ 因子，且在高温区 $T \gg \max_k(|s_k|, |t_k|)$ 内概率差本身再按 $1/T$ 缩小，导致总梯度近似按 **$1 / T^2$ 萎缩**。乘上补偿因子 $\mathcal{L}_{\text{soft}} \triangleq T^2 \cdot \mathcal{L}_{\text{KL}}(T)$ 可在扫描不同高温 $T$ 时稳定软硬两路损失的相对梯度量级（注：在有限温度且 Logits 幅值较大时，$1/T^2$ 仅为渐近近似而非严格恒等，实际仍可配合蒸馏权重系数协同微调）。
2. **与直接 Logit MSE 蒸馏的统一性**：当乘上 $T^2$ 并取 $T \to \infty$ 时，有：
   $$\lim_{T \to \infty} \frac{\partial \big(T^2 \mathcal{L}_{\text{KL}}(T)\big)}{\partial s_i} = \frac{1}{C}\Big((s_i - \bar{s}) - (t_i - \bar{t})\Big) = \frac{\partial}{\partial s_i} \left[ \frac{1}{2C} \sum_{k=1}^{C} \Big((s_k - \bar{s}) - (t_k - \bar{t})\Big)^2 \right]$$
   这从微积分层面严格证明了：**无穷高温极限下的 $T^2$-缩放 KL 软标签蒸馏，完全等价于在消除平移自由度（零均值中心化）的原始 Logits 上执行均方误差（MSE）匹配**；而有限温度 $T \in (1, 5)$ 则充当了抑制极端负值噪声 Logits（如 $t_k = -50$ 的绝对不可能类别）干扰的自适应软滤波器！

---

### 14.2.4 在线蒸馏、离线蒸馏与自蒸馏及海量无标签伪标签扩增

#### （1）三大知识蒸馏时间流范式对比
根据教师权重在学生训练期间是否同步演化，蒸馏架构分为三类：

| 蒸馏范式 | 教师与学生演化关系 | GPU 显存与算力开销 | 核心优势与适用药物研发场景 |
| :--- | :--- | :--- | :--- |
| **在线蒸馏（Online KD / Deep Mutual Learning）** | 教师与学生均从随机初始化起步，在同一训练循环内逐 Batch 同步前向与反向更新 | **极高**（需同时驻留师生双份参数、激活图与优化器动量状态） | 无需预先准备收敛教师，师生互教互学；适合算力充裕但尚无公开预训练底座的全新架构探索 |
| **离线蒸馏（Offline KD）** | **两阶段离散解耦**：阶段一训练大模型至收敛并永久冻结（`eval()`, `requires_grad=False`）；阶段二在 `torch.no_grad()` 下指导学生 | **低**（教师无反向计算图与梯度缓存，甚至可预先落盘软目标，单张消费级 GPU 即可跑学生） | **工业界标准首选**：昂贵的大规模预训练仅支付一次，后续仍需教师推理或缓存读取、学生训练和评估成本 |
| **自蒸馏（Self-Distillation / Born-Again Networks）** | 无独立大模型；由**同一网络的历史早期权重、指数移动平均权重（EMA / Mean Teacher）或同分子不同图遍历数据增强分支**充当教师 | **极低**（与单模型常规训练基本持平） | 可借软目标平滑与隐式时序集成缓解小样本分子性质预测过拟合（具体增益须按验证集实测确认） |

**表 14.2：在线蒸馏、离线蒸馏与自蒸馏三大训练架构特性对比**

![图 14.4：离线知识蒸馏（Offline KD）跨离散阶段的两步数据流架构](images/book_pdf/p0776_img1_oid25234.png)

> **图 14.4 机制解析**：离线蒸馏在时间轴上彻底切分了教师训练与学生压缩。左侧已完成收敛的教师在推理阶段（Inference Teacher）接收输入分子 $x$ 产出软标签预测 $y'$；右侧轻量级学生在训练阶段同时接收输入 $x$、真实实验标签 $y$ 以及教师推理生成的软标签 $y'$，支持在轻量硬件上高频迭代压缩策略。

#### （2）结合伪标签（Pseudo-Labeling）撬动亿级无标签分子库
在真实新药研发中，获取经湿实验测定的高置信度有标签数据集 $\mathcal{D}_L = \{(x_i, y_i)\}_{i=1}^{N_L}$（如 IC50、肝微粒体清除率或血脑屏障透过率）成本高昂且样本量通常仅有数千条；但获取合法的**无标签类药化学结构库** $\mathcal{D}_U = \{\tilde{x}_u\}_{u=1}^{N_U}$（如 ChEMBL 的 180 万分子、PubChem 的上亿分子或 Enamine REAL 的数十亿可合成虚拟分子，$N_U \gg N_L$）几乎零成本。

离线知识蒸馏天然具备半监督扩增能力：因为冻结教师生成软分布与内部特征 $f_t(\tilde{x}_u)$ **仅依赖分子结构输入 $\tilde{x}_u$，完全不需要真实标签 $y$**！由此可构建两路混合训练目标：
$$\mathcal{L}_{\text{semi-KD}} = \frac{1}{\lvert \mathcal{D}_L \rvert} \sum_{(x, y) \in \mathcal{D}_L} \Big[\mathcal{L}_{\text{hard}}\big(f_s(x), y\big) + \lambda \mathcal{L}_{\text{distill}}\big(f_s(x), f_t(x)\big)\Big] + \frac{\lambda_U}{\lvert \mathcal{D}_U \rvert} \sum_{\tilde{x} \in \mathcal{D}_U} \mathcal{L}_{\text{distill}}\big(f_s(\tilde{x}), \underbrace{f_t(\tilde{x})}_{\text{伪标签 } \tilde{y}'}\big)$$
通过海量无标签分子充当“探测锚点（Transfer Set）”，学生得以在远比 $\mathcal{D}_L$ 稠密得多的广阔化学空间中全面对齐教师的函数决策边界。

![图 14.5：在离线知识蒸馏中引入大规模无标签分子库（x2）生成伪标签扩增学生训练流形](images/book_pdf/p0778_img1_oid25297.png)

> **图14.5的评价边界**：无标签迁移集可用于模仿教师；留出伪标签可衡量教师一致性，不能衡量真实活性准确率。重构和生成合法率可用结构真值检验；药效/安全收益需独立实验标签。还需防止迁移集包含未来测试实体或近重复系列造成隐性泄漏。

---

## 14.3 层次化生成模型复合蒸馏工程、剪枝消融定律与端到端实现

将离线知识蒸馏落地于 HierVAE 层次化分子生成器，需要构建一条涵盖**预训练教师冻结、多尺度软信号提取、四通道学生联合优化与七维质量-效率权衡评估**的闭环工程管线。以在约 **180 万（1,799,433）个 ChEMBL 类药分子**上收敛的 HierVAE 模型作为冻结教师（双层词表覆盖 **1,578 种簇骨架类型与 5,623 种具体附着态基序**），核心工程目标是在不破坏层次化图消息传递归纳偏置的前提下，将模型参数规模压缩逾 60% 并显著提升分子采样吞吐率。

![图 14.6：面向 HierVAE 的四阶段离线知识蒸馏完整工程流水线概览](images/book_pdf/p0779_img1_oid25312.png)

> **图 14.6 机制解析**：完整工程流水线由四大核心阶段串联而成。**阶段一（加载并冻结教师模型）** 实例化大容量预训练 HierVAE，切换至推理模式并关闭全部梯度计算；**阶段二（生成多层级软监督信号）** 在前向传播中同步捕获教师的潜空间分布参数、多尺度编码器隐状态与软化输出分布；**阶段三（训练压缩学生模型）** 通过复合蒸馏目标函数联合优化小容量学生网络；**阶段四（综合评估）** 在有效率、唯一性、重构保真度、理化性质分布、生成吞吐速度与显存占用之间量化评估压缩收益与性能折损。

---

### 14.3.1 四通道复合知识蒸馏损失函数与跨维度对齐机制

在层次化生成式变分自编码器中，教师模型习得的化学知识并非只停留在末端分类层，而是贯穿于从微观原子编码、全局潜流形组织到自回归注意力解码的全链路。为此，生成式模型知识蒸馏采用统一的**四通道复合损失（4-Channel Composite Distillation Loss）** 架构：

$$\mathcal{L}_{\text{total}} = \alpha\,\mathcal{L}_{\text{task}} + \beta\,\mathcal{L}_{\text{KL}} + \gamma\,\mathcal{L}_{\text{feat}} + \delta\,\mathcal{L}_{\text{attn/latent}}$$

将上述通用四通道范式精确映射至 HierVAE 分子生成与通用编解码模型中，各通道的数学形式与物理分工如下：

1. **通道一：任务重构损失 $\mathcal{L}_{\text{task}} \equiv \mathcal{L}_{\text{recon}} = -\mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}[\ln p_\theta(\mathbf{x}\mid\mathbf{z})]$（默认权重 $\alpha = 1.0$）**
   在训练阶段，解码器沿确定性深度优先分解序列 `orders` 采用**教师强制（Teacher Forcing）** 推进，累加拓扑停止二分类（`topo`）、基序词表多分类（`word`）、附着位点分类（`inter`）与原子成键配对（`assm`）四项负对数似然，确保学生具备基本的分子图编码-解码重构能力。
2. **通道二：变分先验正则与高温软分布散度 $\mathcal{L}_{\text{KL}}$（退火目标权重 $\beta_{\text{target}} = 0.1$）**
   包含两部分分布级散度约束：其一是变分后验对标准正态先验的退火正则项 $\beta(t) D_{\text{KL}}\big(q_\phi(\mathbf{z}\mid\mathbf{x}) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$，鼓励聚合后验接近先验，但不保证所有潜点均可有效解码；其二是当显式提取解码器分类头 Logits 时，叠加乘有 $T^2$ 补偿因子的高温软标签散度 $T^2 D_{\text{KL}}\big(\mathbf{p}^{(t)}(T) \,\|\, \mathbf{p}^{(s)}(T)\big)$，传递候选基序与附着点之间的生物电子等排暗知识。
3. **通道三：多尺度编码器隐层特征匹配损失 $\mathcal{L}_{\text{feat}}$（默认权重 $\gamma = 0.2$）**
   对齐师生三级消息传递编码器在整分子根层级（$\mathbf{h}_{\text{root}}$）、基序树层级（$\mathbf{h}_{\text{tree}}$）或原子层级（$\mathbf{h}_{\text{atom}}$）的中间激活状态，迫使窄隐藏层学生直接复现教师已涌现出的芳香环共轭、氢键供受体及电负性基团识别特征：
   $$\mathcal{L}_{\text{feat}} = \frac{1}{B} \sum_{b=1}^{B} \left\| \Psi_{\text{feat}}\!\left(\mathbf{h}_{\text{root}, b}^{(s)}\right) - \mathbf{h}_{\text{root}, b}^{(t)} \right\|_2^2$$
4. **通道四：潜空间几何流形与解码注意力对齐损失 $\mathcal{L}_{\text{attn/latent}}$（默认权重 $\delta = 0.3$）**
   - **连续潜空间流形对齐（Latent Manifold Alignment）**：最小化同一输入分子在师生潜空间后验均值之间的欧氏距离 $\frac{1}{B}\sum_{b=1}^B \|\Psi_{\text{lat}}(\boldsymbol{\mu}_b^{(s)}) - \boldsymbol{\mu}_b^{(t)}\|_2^2$，使学生继承教师“药理相似分子相邻聚簇、线性插值路径平滑过渡”的全局化学空间坐标系；
   - **解码器上下文注意力对齐（Decoder Attention Alignment）**：尽管 HierVAE 的三级编码器纯由图消息传递构成而不含自注意力，但其自回归解码器在每步查询基序树节点上下文时计算了注意力权重分布 $\mathbf{a}_t \in \Delta^{M-1}$（在现代分子与蛋白质 Transformer 生成器中则对应多头注意力矩阵 $\mathbf{A}^{(h)} \in \mathbb{R}^{L \times L}$）。通过最小化归一化注意力分布散度 $\mathcal{L}_{\text{attn}} = \frac{1}{H_{\text{head}}}\sum_{h} D_{\text{KL}}(\mathbf{A}_t^{(h)} \,\|\, \mathbf{A}_s^{(h)})$，可直接教会学生“在决定下一个取代基成键位置时应聚焦母核上的哪几个关键药效团节点”。

| 蒸馏通道 | 对比张量对象 | 迁移的核心化学先验与暗知识 | 计算开销与工程定位 |
| :--- | :--- | :--- | :--- |
| **$\mathcal{L}_{\text{task}}$（重构真值通道）** | 解码四步分类预测 vs. 真实分解树序列 `orders` | 化合价守恒、基序语法与精确重构基本功 | 基础必选项（$\alpha = 1.0$） |
| **$\mathcal{L}_{\text{KL}}$（分布散度通道）** | 后验 $q_\phi(\mathbf{z}\mid\mathbf{x})$ vs. $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 及 $T^2$-软化分类分布 | 潜空间先验可采样性 + 候选基序等排体相对合理性 | 配合线性/周期性 $\beta(t)$ 退火防坍缩 |
| **$\mathcal{L}_{\text{feat}}$（隐层特征通道）** | 编码器中间状态 $\mathbf{h}_{\text{root}}, \mathbf{h}_{\text{tree}}, \mathbf{h}_{\text{atom}}$ | 局部官能团、杂化轨道与多环共轭特征层次 | 加速浅/窄编码器特征收敛（$\gamma = 0.2$） |
| **$\mathcal{L}_{\text{attn/latent}}$（流形与注意力通道）** | 潜均值 $\boldsymbol{\mu}_s$ vs. $\boldsymbol{\mu}_t$ 及解码器上下文注意力权重 $\mathbf{A}_s$ vs. $\mathbf{A}_t$ | 化学空间全局拓扑布局 + 长程药效团聚焦策略 | 守护潜空间插值与优化性质（$\delta = 0.3$） |

**表 14.3：面向分子生成器的四通道复合知识蒸馏机制总览**

#### 核心工程难题：师生张量维度不匹配（Dimension Mismatch）的三种解法对比
压缩后学生的潜空间维度为 $D_s = 16$、隐藏层维度为 $H_s = 128$，而教师潜空间维度为 $D_t = 32$、隐藏层维度为 $H_t = 250$。维度不等的张量无法逐元素相减，工业界主要有三种对齐算子 $\Psi(\cdot)$：

1. **无参数前缀截断法（Prefix Slicing：`teacher[:, :D_s]`）**：
   取公共最小维度 $D_{\min} = \min(D_s, D_t) = 16$，直接计算 $\|\boldsymbol{\mu}_s - \boldsymbol{\mu}_{t, :16}\|_2^2$。该方案零额外参数、代码极简，**但存在显著的信息论缺陷**：标准 VAE 的各向同性高斯先验 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 具有旋转对称性，其 32 个潜维度并无类似主成分分析（PCA）按方差贡献率降序排列的性质（第 $0$ 维并不比第 $31$ 维包含更多化学信息），前缀截断丢弃一半坐标，但丢失的信息比例未知，不能按维数等同为一半语义！
2. **训练期可学习线性投影头（Trainable Linear Projection Head——工业生产首选）**：
   引入线性映射矩阵 $\mathbf{P}_{\text{lat}} \in \mathbb{R}^{D_t \times D_s}$ 与 $\mathbf{P}_{\text{feat}} \in \mathbb{R}^{H_t \times H_s}$，与学生网络参数一同送入优化器最小化 $\|\mathbf{P}_{\text{lat}}\boldsymbol{\mu}_s - \boldsymbol{\mu}_t\|_2^2$。其精妙之处在于：**投影头仅在训练计算损失与反向传播时充当维度桥梁，迫使 16 维学生压缩编码尽可能线性重构出完整的 32 维教师流形；训练完毕部署上线时直接丢弃投影头，推理阶段实现真正的零额外参数与零延迟开销！**
3. **跨维度关系型余弦语法矩阵对齐（Relational Gram-Matrix Alignment）**：
   无需任何投影参数，对 Batch 内 $B$ 个分子的潜向量分别做 $L_2$ 归一化 $\tilde{\boldsymbol{\mu}}_b = \boldsymbol{\mu}_b / \|\boldsymbol{\mu}_b\|_2$，计算 $[B \times B]$ 分子间成对余弦相似度矩阵 $\mathbf{G}^{(s)} = \tilde{\mathbf{M}}_s \tilde{\mathbf{M}}_s^\top$ 与 $\mathbf{G}^{(t)} = \tilde{\mathbf{M}}_t \tilde{\mathbf{M}}_t^\top$（形状均仅取决于批大小 $B$ 而与特征维度 $D_s, D_t$ 完全无关！），再最小化 $\|\mathbf{G}^{(s)} - \mathbf{G}^{(t)}\|_F^2$，对每个非零向量的正比例缩放及共同正交旋转不变；不对任意逐维缩放或非正交降维不变。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiChannelDistillationLoss(nn.Module):
    """
    面向层次化变分自编码器的四通道复合蒸馏损失模块：
    支持可学习线性投影对齐（利用所有教师输出维度构造拟合目标，但不保证无损保留信息）与无参前缀截断两种跨维度模式。
    """

    def __init__(
        self,
        student_latent_dim: int = 16,
        teacher_latent_dim: int = 32,
        student_hidden_dim: int = 128,
        teacher_hidden_dim: int = 250,
        alpha_recon: float = 1.0,
        gamma_feature: float = 0.2,
        delta_latent: float = 0.3,
        eta_attn: float = 0.1,
        use_learned_projection: bool = True,
    ):
        super().__init__()
        self.alpha_recon = alpha_recon
        self.gamma_feature = gamma_feature
        self.delta_latent = delta_latent
        self.eta_attn = eta_attn

        if use_learned_projection:
            self.latent_proj = nn.Linear(student_latent_dim, teacher_latent_dim, bias=False)
            self.feature_proj = nn.Linear(student_hidden_dim, teacher_hidden_dim, bias=False)
        else:
            self.register_parameter("latent_proj", None)
            self.register_parameter("feature_proj", None)

    def align_tensors(
        self, s_tensor: torch.Tensor, t_tensor: torch.Tensor, proj_layer: nn.Module | None
    ) -> torch.Tensor:
        if proj_layer is not None:
            return F.mse_loss(proj_layer(s_tensor), t_tensor.detach())
        min_dim = min(s_tensor.size(-1), t_tensor.size(-1))
        return F.mse_loss(s_tensor[..., :min_dim], t_tensor[..., :min_dim].detach())

    def forward(
        self, student_outputs: dict, teacher_outputs: dict, current_beta: float
    ) -> dict[str, torch.Tensor | float]:
        """
        权重防重乘准则：传入的 current_beta 已由退火调度器从 0.0 线性升温至目标值 BETA_KL (如 0.1)，
        直接计算 `current_beta * kl_loss`；严禁再次乘以常数目标权重，否则会导致正则权重被平方缩水十倍！
        """
        if current_beta < 0:
            raise ValueError("KL 权重不得为负")
        recon_loss = student_outputs["recon_loss"]
        kl_loss = student_outputs["kl_loss"]

        latent_loss = self.align_tensors(
            student_outputs["latent_mean"], teacher_outputs["latent_mean"], self.latent_proj
        )
        feature_loss = self.align_tensors(
            student_outputs["features"]["root_vecs"],
            teacher_outputs["features"]["root_vecs"],
            self.feature_proj,
        )

        # 若解码器暴露了上下文注意力概率分布 [B, Steps, Nodes]，同步执行注意力热力图 KL 对齐
        attn_loss = recon_loss.new_tensor(0.0)
        if "attn_probs" in student_outputs and "attn_probs" in teacher_outputs:
            s_attn = student_outputs["attn_probs"]
            t_attn = teacher_outputs["attn_probs"].detach()
            if s_attn.shape != t_attn.shape or s_attn.ndim != 3:
                raise ValueError("注意力须为节点和步骤已对齐的 [B,Steps,Nodes]")
            # 本简例要求每行已归一化且无 padding；真实树需共同的行/候选掩码。
            attn_loss = F.kl_div(s_attn.clamp_min(1e-8).log(), t_attn, reduction="none").sum(-1).mean()

        total_loss = (
            self.alpha_recon * recon_loss
            + current_beta * kl_loss
            + self.gamma_feature * feature_loss
            + self.delta_latent * latent_loss
            + self.eta_attn * attn_loss
        )

        return {
            "total": total_loss,
            "reconstruction": recon_loss.item(),
            "kl": kl_loss.item(),
            "latent_distill": latent_loss.item(),
            "feature_match": feature_loss.item(),
            "attn_distill": attn_loss.item(),
        }
```

---

### 14.3.2 训练动力学设计：防后验坍缩四重防线、双前向传播与 IEEE-754 数值安全

#### （1）深度图变分自编码器的头号陷阱——后验坍缩（Posterior Collapse）与四重防线
当自回归图解码器具备较强的序列记忆能力时，训练初期的优化曲面存在一个极具诱惑力的病态局部极小值：编码器直接将所有分子的后验均值置零、方差置一，令 $q_\phi(\mathbf{z}\mid\mathbf{x}) \equiv \mathcal{N}(\mathbf{0}, \mathbf{I})$。此时变分正则项 $D_{\text{KL}} \equiv 0$ 瞬间降为理论最小值，而解码器彻底切断与潜向量 $\mathbf{z}$ 的互信息（$I(\mathbf{x}; \mathbf{z}) \to 0$），退化为一颗无条件自回归图模型。一旦发生后验坍缩，虽然先验采样仍可生成合法分子，但**连续潜空间将彻底丧失化学结构组织力，先导化合物潜空间局部扰动、性质梯度上升与分子插值全部瘫痪**。

可比较以下互补措施缓解坍缩，并用潜变量干预、原始KL和留出重构检验效果：
1. **线性与周期性 KL 退火（KL Annealing）**：设当前全局训练步数为 $t = \text{epoch} \cdot S + \text{step}$，预热总步数为 $T_{\text{warmup}} = E_{\text{warmup}} \cdot S$（例如前 5 个 Epoch），令权重 $\beta(t)$ 从 $\beta_{\text{start}} = 0$ 平滑爬升至目标值 $\beta_{\text{target}} = 0.1$：
   $$\beta(t) = \begin{cases} \beta_{\text{start}} + (\beta_{\text{target}} - \beta_{\text{start}}) \cdot \dfrac{t}{T_{\text{warmup}}}, & 0 \le t < T_{\text{warmup}} \\[8pt] \beta_{\text{target}}, & t \ge T_{\text{warmup}} \end{cases}$$
   初期零惩罚窗口允许编码器与解码器率先建立高信噪比的潜编码通信协议，待重构通路稳固后再逐步施加高斯球几何约束（在大规模长周期训练中亦可切换为周期性三角波退火 Cyclical Annealing 反复打开通道）。
2. **自由比特下界保护（Free Bits，Kingma et al., 2016）**：为每个潜空间维度 $d \in \{1,\dots,D\}$ 授予最低 $\tau_{\text{free}}$ 奈特（如 $\tau_{\text{free}} = 0.25\text{ nats}$）的免罚信息配额，将变分正则改写为铰链截断形式：
   $$\mathcal{L}_{\text{KL}}^{\text{free}} = \sum_{d=1}^{D} \max\!\Big(\tau_{\text{free}},\; D_{\text{KL}}\big(q_\phi(z_d\mid\mathbf{x}) \,\|\, p(z_d)\big)\Big)$$
   只要某维度的 KL 散度低于 $\tau_{\text{free}}$，向原点收缩的梯度立即归零，停止该 KL 惩罚的进一步压缩；这不是实际 KL 或互信息的下界，维度仍可能未被使用。
3. **解码器历史基序丢弃（Motif / Word Dropout，Bowman et al., 2016）**：在教师强制训练时以一定概率（如 $p_{\text{drop}} = 0.15$）将上一步真实基序嵌入替换为零向量或掩码嵌入，削弱自回归上文捷径，倒逼解码器时刻依赖全局潜向量 $\mathbf{z}$。
4. **潜均值对齐**：若教师后验随输入变化，该损失可鼓励学生保留信息；但投影矩阵、任务权重和优化过程可能退化，不能保证学生绝不坍缩。只匹配均值也不匹配后验协方差或完整解码分布。

#### （2）离线双前向传播与 `torch.isfinite` 优于单纯梯度裁剪的 IEEE-754 浮点数原理
在离线蒸馏的每一步迭代中，训练器执行**非对称双前向传播（Asymmetric Dual Forward Pass）**：教师全程固定于 `eval()` 模式（彻底关闭 Dropout 随机扰动）并在 `with torch.no_grad():` 上下文内运行，不分配任何反向传播中间激活缓存；唯有学生构建动态计算图并执行反向传播，从而在单卡有限显存下轻松容纳双模型同批推理。

在数值稳定性处理上，工程实践中极易误以为“只要加了梯度范数裁剪 `nn.utils.clip_grad_norm_(params, max_norm=5.0)` 就能免疫数值爆炸”。事实上，根据 **IEEE-754 浮点数算术标准**，梯度裁剪只能线性缩放“幅值巨大但有限（Large-but-finite）”的梯度尖峰；一旦某个极端分子图批次因指数溢出产生 `Inf` 或 `NaN` 损失，反向传播后参数总梯度范数 `total_norm` 变为 `Inf`，此时 `clip_grad_norm_` 内部计算的缩放系数为：
$$\text{clip\_coef} = \frac{\text{max\_norm}}{\text{total\_norm} + 10^{-6}} = \frac{5.0}{+\infty} = 0.0$$
紧接着执行梯度原地乘法 `grad.mul_(0.0)` 时，按照 IEEE-754 铁律：**`0.0 * (±Inf) = NaN`，且 `0.0 * NaN = NaN`！** 这意味着默认梯度裁剪不仅无法清除非有限值，反而会将 `Inf` 转化为 `NaN` 并在 `optimizer.step()` 中污染全网权重与 Adam 二阶动量缓存！而且更需警惕：**即使前向标量 `loss` 完全有限，反向传播后参数梯度仍可能变为 `Inf` 或 `NaN`**（例如 $\sqrt{x}$ 在 $x=0$ 处函数值为 $0$ 但导数为 $+\infty$，或深层循环连乘梯度上溢）！因此，工业级数值防线必须执行**前向与反向双重有限性守卫**：① 在 `loss.backward()` 之前检查 `torch.isfinite(loss)`；② 在 `loss.backward()` 之后检查 `clip_grad_norm_` 返回的 `total_norm` 是否满足 `torch.isfinite(grad_norm)`（若开启混合精度 AMP 须先 `scaler.unscale_(optimizer)` 再检查），一旦发现非有限梯度立即清空梯度并跳过本步 `optimizer.step()`！同时建议将学习率指数衰减推迟至 KL 预热期结束后启动，避免学生在 $\beta(t)$ 爬升阶段过早缩小步长。

```python
from collections import defaultdict
import torch
import torch.nn as nn
import torch.optim as optim


class HierarchicalDistillationTrainer:
    """具备非对称双前向传播、KL 线性退火、IEEE-754 非有限损失拦截与错峰学习率调度的蒸馏训练器"""

    def __init__(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        criterion: MultiChannelDistillationLoss,
        device: torch.device,
        lr: float = 1e-3,
        warmup_epochs: int = 5,
        beta_start: float = 0.0,
        beta_target: float = 0.1,
        clip_norm: float = 5.0,
        lr_decay_gamma: float = 0.95,
    ):
        self.teacher = teacher_model.to(device).eval()
        for param in self.teacher.parameters():
            param.requires_grad_(False)

        self.student = student_model.to(device)
        self.criterion = criterion.to(device)
        self.device = device
        self.warmup_epochs = warmup_epochs
        self.beta_start = beta_start
        self.beta_target = beta_target
        self.clip_norm = clip_norm

        # 联合优化学生网络参数与训练期跨维度投影头参数（部署时投影头可直接剥离）
        trainable_params = list(self.student.parameters()) + list(self.criterion.parameters())
        self.optimizer = optim.Adam(trainable_params, lr=lr)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=lr_decay_gamma)
        self.history: dict[str, list[float]] = defaultdict(list)

    def compute_beta(self, epoch: int, step: int, steps_per_epoch: int) -> float:
        total_steps = epoch * steps_per_epoch + step
        warmup_steps = self.warmup_epochs * steps_per_epoch
        # 当 warmup_epochs == 0 时 warmup_steps 为 0，条件 total_steps < 0 恒假，天然免疫除零错误
        if total_steps < warmup_steps:
            return self.beta_start + (self.beta_target - self.beta_start) * (total_steps / warmup_steps)
        return self.beta_target

    def forward_single_model(self, model: nn.Module, batch) -> dict:
        graphs, (tree_tensors, graph_tensors), orders = batch
        tree_tensors = [t.to(self.device) if isinstance(t, torch.Tensor) else t for t in tree_tensors]
        graph_tensors = [t.to(self.device) if isinstance(t, torch.Tensor) else t for t in graph_tensors]

        root_vecs, tree_vecs, inter_vecs, graph_vecs = model.encoder(tree_tensors, graph_tensors)
        latent_mean = model.R_mean(root_vecs)
        latent_log_var = -torch.abs(model.R_var(root_vecs))

        batch_size = root_vecs.size(0)
        kl_loss = -0.5 * torch.sum(
            1.0 + latent_log_var - latent_mean.pow(2) - torch.exp(latent_log_var)
        ) / batch_size

        latent_vec = latent_mean + torch.exp(0.5 * latent_log_var) * torch.randn_like(latent_mean)
        dec_loss, wacc, iacc, tacc, sacc = model.decoder(
            (latent_vec, latent_vec, latent_vec), graphs, (tree_tensors, graph_tensors), orders
        )
        return {
            "recon_loss": dec_loss,
            "kl_loss": kl_loss,
            "latent_mean": latent_mean,
            "features": {"root_vecs": root_vecs, "tree_vecs": tree_vecs},
            "accuracy": {"word": wacc, "inter": iacc, "topo": tacc, "assm": sacc},
        }

    def train_epoch(self, dataloader, epoch: int) -> dict[str, float]:
        self.student.train()
        self.teacher.eval()
        steps_per_epoch = len(dataloader)
        if steps_per_epoch == 0:
            raise ValueError("训练数据加载器为空，请确认输入分子的基序均已被词表覆盖。")

        epoch_sums: dict[str, float] = defaultdict(float)
        valid_steps = 0
        skipped_steps = 0

        for step, batch in enumerate(dataloader):
            beta = self.compute_beta(epoch, step, steps_per_epoch)

            with torch.no_grad():
                teacher_out = self.forward_single_model(self.teacher, batch)

            student_out = self.forward_single_model(self.student, batch)
            losses = self.criterion(student_out, teacher_out, beta)

            # 双重数值防线 (1): backward 之前检查前向标量 loss 是否有限
            if not torch.isfinite(losses["total"]):
                skipped_steps += 1
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            # 双重数值防线 (2): 有限 loss 仍可能在 backward 中产生 Inf/NaN 梯度！先检视总梯度范数，非有限时立即丢弃本步防止 0.0 * Inf -> NaN 污染权重
            grad_norm = nn.utils.clip_grad_norm_([p for group in self.optimizer.param_groups for p in group["params"]], self.clip_norm)
            if not torch.isfinite(grad_norm):
                skipped_steps += 1
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.optimizer.step()

            for k, v in losses.items():
                epoch_sums[k] += v.item() if isinstance(v, torch.Tensor) else v
            valid_steps += 1

        if valid_steps == 0:
            raise RuntimeError(f"第 {epoch + 1} 轮全部批次均出现非有限损失，请调低学习率。")

        # 错峰调度：仅当 KL 退火预热完成后才启动指数学习率衰减
        if epoch >= self.warmup_epochs:
            self.scheduler.step()

        avg_losses = {k: val / valid_steps for k, val in epoch_sums.items()}
        avg_losses["skipped_steps"] = skipped_steps
        for k, val in avg_losses.items():
            self.history[k].append(val)
        return avg_losses
```

---

### 14.3.3 宽度剪枝 vs. 深度剪枝消融定律与精确参数审计

在设计轻量级图生成学生网络时，架构师面临一个根本性的结构抉择：**为了削减 60% 以上的参数与计算量，应当优先削减隐藏层通道宽度（Width Pruning），还是削减图消息传递迭代深度（Depth Pruning）？**

#### （1）宽度剪枝与深度剪枝的第一性原理消融定律
1. **宽度剪枝的平方级减参红利（Width-Pruning Quadratic Scaling Law）**：
   在 MPNN 的门控循环单元（GRU/LSTM）与多层感知机中，核心变换矩阵的参数规模与单步乘加运算量（MACs）均与隐藏层宽度 $H$ 成**二次方正比关系 $\mathcal{O}(H^2)$**（词表嵌入矩阵为 $\mathcal{O}(\lvert\mathcal{V}\rvert \cdot H)$ 线性关系）。因此，当我们将隐藏维度与嵌入维度从教师的 $H_t = 250$ 缩减近一半至学生的 $H_s = 128$（宽度保留 $51.2\%$）时：
   - 内部稠密线性与门控矩阵参数量直接锐减至 $(128 / 250)^2 = \mathbf{26.21\%}$（单层削减高达 **$73.8\%$**）；
   - 双层基序词表嵌入层参数量同步削减 $1 - 128/250 = \mathbf{48.8\%}$；
   - 整网去重总参数量从 **`7,964,548`（7.96M）精准压缩至 `3,051,986`（3.05M），总体削减达 `61.7%`（体积仅为教师的 `0.38x`）**！
2. **深度剪枝的图感受野坍塌定律（Depth-Pruning Receptive-Field Collapse Law）**：
   在消息传递图神经网络中，迭代步数 $L$（原子图深度 `depthG = 15`、基序树深度 `depthT = 15`）在参数共享的循环消息更新（如 `GRU`/`LSTM` 门控单元）下**几乎不增加额外模型参数量**，但它直接规定了信息在分子拓扑图上的**最大物理传播半径 $R = L$ 跳（Hops）**！
   - 考虑一个典型的激酶抑制剂或双功能小分子：分子一端是结合铰链区的芳香稠环母核，相隔 $10 \sim 14$ 根共价化学键的另一端是调节水溶性或形成盐桥的哌嗪/磺酰胺基团，两端的推拉电子诱导效应、共轭配位与空间相容性共同决定了化合物的成药性与合成合法性；
   - **减少迭代的影响**：局部节点的感受野缩小，但全局池化、层次化路径和其他远程通道可能补充信息；过深也可能过平滑。应按目标任务比较深度、宽度与实际延迟，不把保持15步当作普适铁律。共享迭代次数减少是计算深度缩减，通常不是参数剪枝。
3. **潜空间瓶颈压缩（`latent_size: 32 -> 16`）的双刃剑效应**：
   减小潜维度改变容量与优化难度，可能改善或损害重构、采样和性质控制。高维高斯典型半径随维度改变，但不能据此推导16维必然更少空洞或更高类药采样率；需在相同训练与解码协议下消融。

| 架构子模块 | 教师模型参数量（$H=250, D=32, L=15$） | 学生模型参数量（$H=128, D=16, L=15$） | 模块参数削减率 |
| :--- | ---: | ---: | :---: |
| **层次化编码器（`encoder`）** | `3,853,750` | `1,489,024` | **61.4%** |
| **层次化解码器（`decoder`）** | `5,894,984` | `2,480,562` | **57.9%** |
| **潜均值投影层（`R_mean`）** | `8,032` | `2,064` | **74.3%** |
| **潜方差投影层（`R_var`）** | `8,032` | `2,064` | **74.3%** |
| **全模型去重精确总计（TOTAL）** | **`7,964,548`（7.96M）** | **`3,051,986`（3.05M）** | **61.7%（仅 `0.38x`）** |

**表 14.4：ChEMBL 层次化分子生成器师生网络逐模块精确参数审计表**

> **词表权重共享去重解析与一维参数初始化规范**：
> 1. **为什么表 14.4 中 `encoder (3.85M) + decoder (5.89M) = 9.75M` 大于全网总参数 `7.96M`？**
>    这是因为 HierVAE 在编码器与解码器之间**跨模块共享了双层基序词表嵌入矩阵 `E_c` 与 `E_i`**：在教师模型中，簇骨架嵌入为 $1,578 \times 250 = 394,500$ 参数，细粒度基序嵌入为 $5,623 \times 250 = 1,405,750$ 参数，两者合计恰好为 **`1,800,250`（1.80M）个共享参数**！单独统计子模块时该共享嵌入被重复统计了一次（$3,853,750 + 5,894,984 + 8,032 + 8,032 - 1,800,250 = 7,964,548$），而调用 `model.parameters()` 会按共享 Parameter 对象身份去重；不同 Parameter 即使共享底层 storage 也不一定去重。
> 2. **一维张量区分角色的安全初始化准则**：
>    在早期不含任何归一化层的图网络代码中，常见写法是对所有一维张量（`param.dim() == 1`）统一置零 `nn.init.zeros_(param)`——这在纯线性偏置构成的经典 HierVAE（共 46 个一维偏置张量）中可行；但**在无跨层残差旁路的串行主干中，若接入 `LayerNorm`、`BatchNorm` 或 `RMSNorm`，其可学习缩放系数（`weight` / $\boldsymbol{\gamma}$）同样是一维张量！将其误初始化为 $0$ 会使归一化后的特征信号在第 0 步乘零截断，阻断上游层梯度回传**（注：与之对比，第 12 章带恒等残差支路的 `AdaLN-Zero` 则是刻意将残差门控初值置零以在启动瞬间保持恒等直通，并在后续迭代中随梯度逐步打开）。因此常规串行归一化层初始化应按参数语义角色严格分流：
>    ```python
>    for name, param in student_model.named_parameters():
>        if param.dim() == 1:
>            if "bias" in name:
>                nn.init.zeros_(param)      # 线性层与归一化层偏置置 0
>            else:
>                nn.init.ones_(param)       # LayerNorm / BatchNorm 缩放权重置 1
>        else:
>            nn.init.xavier_normal_(param)  # 二维及以上权重矩阵采用 Xavier 正态初始化
>    ```

---

### 14.3.4 七维综合评估体系、OOV 容错采样与 ChEMBL 蒸馏权衡分析

为全面衡量压缩学生模型在工业管线中的真实可用性，评估框架必须同时覆盖**生成化学质量**与**系统推理效率**共七大核心指标：
1. **化学有效率（Validity）**：生成分子经化学价态与芳香性严格校验可成功解析的比例；
2. **规范化唯一率（Canonical Uniqueness）**：将全部合法生成分子转换为唯一规范化 SMILES（Canonical SMILES）后去重计数占比，防止模型陷入模式坍缩（Mode Collapse）反复背诵少数高频骨架；
3. **编码-解码重构保真度（Reconstruction Fidelity）**：同时统计苛刻的**规范化字符串精确全等率（Exact Match）**与更契合药物化学直觉的**摩根分子指纹谷本相似度（Morgan Fingerprint Tanimoto Similarity）**；
4. **结构新颖率（Novelty）**：生成合法分子中未曾出现在训练集的新化学实体比例；
5. **理化性质分布对齐度（Physicochemical Property Alignment）**：对比师生生成分子集在分子量（MW）、脂水分配系数（LogP）、类药性定量估计（QED）、重原子数与环数五个维度上的均值、标准差与一维瓦瑟斯坦距离（Wasserstein Distance）；
6. **预热后生成吞吐速度（Throughput, `mol/s`）**：先执行一轮 GPU 算子编译与显存池预热（Warmup），再精确计时单位秒内生成的完整合法分子数；
7. **模型参数量与峰值显存占用（Model Footprint）**。

#### 工程鲁棒性设计：基序词表完备性预筛、OOV 降级隔离采样与 NumPy 类型转换
在实际运行大规模层次化生成评估时，有三项关键工程细节直接决定评测结果是否准确且不崩溃：
- **训练分子基序完备性过滤**：从百万级分子库抽样构建蒸馏训练集时，必须先对每个分子做 `HierarchicalMolGraph` 分解，校验其全部基序节点标签与交界附着标签均存在于教师词表映射表 `vocab.vmap` 内（例如从 1,799,433 条 ChEMBL 分子中随机抽样 5,000 条时，有 **3,502 条分子**满足静态词表 100% 覆盖），避免词表外样本在训练期触发查表异常。
- **批调用失败统计**：批量 KeyError 只能定位失败批，不能断定批内每个样本均OOV；缩小后重新调用会采新潜变量，不是隔离原失败样本。下方记录受KeyError影响的尝试数；如需精确逐样本OOV率，必须预采样固定潜变量并逐个解码重试。其他程序异常直接抛出，防止把接口或代码错误误报为低合法率。
- **NumPy 标量序列化兼容性**：统计生成分子重原子数与环数的极值函数 `np.min`/`np.max` 返回 `np.int64` 对象——在 Python 类型体系中，`np.float64` 继承自内置 `float`，但 **`np.int64` 并不继承自内置 `int`**，因此在汇总结构化评估指标字典时必须通过 `isinstance(x, np.integer)` 显式转为原生 `int`。

```python
import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, QED


def to_native_python(obj):
    """将 NumPy 整数/浮点标量、数组及集合安全转换为原生 Python 数据结构（规避 np.int64 非内置 int 问题）"""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return sorted(obj)
    return obj


def safe_hierarchical_sample(model, num_samples: int, init_batch_size: int = 8) -> dict:
    """记录受 KeyError 影响的尝试数并降级批大小；不能定位原批次实际 OOV 样本数"""
    if num_samples < 1 or init_batch_size < 1:
        raise ValueError("样本数与初始批大小须为正")
    mode_flags = [(m, m.training) for m in model.modules()] if hasattr(model, "modules") else []
    try:
        model.eval()
        generated_smiles: list[str] = []
        oov_count, failed_count = 0, 0  # failed_count 表示受 KeyError 影响的尝试数
        total_attempts = 0
        batch_size = init_batch_size

        with torch.no_grad():
            while len(generated_smiles) < num_samples and total_attempts < num_samples * 3:
                cur_bs = min(batch_size, num_samples - len(generated_smiles), num_samples * 3 - total_attempts)
                total_attempts += cur_bs  # 唯一计数入口：严禁在 except 分支二次累加导致稀释 OOV 率
                try:
                    batch_smiles = model.sample(cur_bs, greedy=True)
                    if len(batch_smiles) != cur_bs:
                        raise ValueError("sample 返回数量与请求数不一致")
                    generated_smiles.extend(batch_smiles)
                    batch_size = init_batch_size  # 当前批次顺畅通过后恢复并行批大小
                except KeyError:
                    oov_count += cur_bs
                    failed_count += cur_bs
                    if cur_bs > 1:
                        batch_size = 1  # 触发 OOV 立即退化为单样本粒度以新单样本调用减少后续整批丢弃
                # 其他异常直接传播，供调用者修复；不冒充化学生成失败。

        valid_mols = [Chem.MolFromSmiles(s) if isinstance(s, str) and s.strip() else None for s in generated_smiles]
        canonical_valid = [Chem.MolToSmiles(m) for m in valid_mols if m is not None and m.GetNumAtoms() > 0]
        validity = len(canonical_valid) / len(generated_smiles) if generated_smiles else 0.0
        uniqueness = len(set(canonical_valid)) / len(canonical_valid) if canonical_valid else 0.0
        oov_rate = oov_count / total_attempts if total_attempts > 0 else 0.0

        return {
            "canonical_smiles": canonical_valid,
            "validity": len(canonical_valid) / total_attempts if total_attempts else 0.0,
            "returned_smiles_validity": validity,
            "failed_attempts": failed_count,
            "uniqueness": uniqueness,
            "keyerror_affected_attempt_rate": oov_rate,
            "keyerror_affected_attempts": oov_count,
            "total_attempts": total_attempts,
        }
    finally:
        for module, flag in mode_flags:
            module.training = flag


def evaluate_tanimoto_and_exact_reconstruction(orig_smiles_list: list[str], recon_smiles_list: list[str]) -> dict:
    """同时评估严苛的规范化字符串精确全等率与药物化学摩根指纹（ECFP4）Tanimoto 相似度"""
    if len(orig_smiles_list) != len(recon_smiles_list):
        raise ValueError("原分子与重构结果必须逐项对应，失败位置用空字符串占位")
    exact_matches = 0
    tanimoto_scores: list[float] = []

    for orig_s, recon_s in zip(orig_smiles_list, recon_smiles_list):
        m_orig = Chem.MolFromSmiles(orig_s)
        m_recon = Chem.MolFromSmiles(recon_s) if recon_s else None
        if m_orig is None or m_recon is None:
            tanimoto_scores.append(0.0)
            continue

        if Chem.MolToSmiles(m_orig) == Chem.MolToSmiles(m_recon):
            exact_matches += 1

        fp_orig = AllChem.GetMorganFingerprintAsBitVect(m_orig, radius=2, nBits=2048)
        fp_recon = AllChem.GetMorganFingerprintAsBitVect(m_recon, radius=2, nBits=2048)
        tanimoto_scores.append(DataStructs.TanimotoSimilarity(fp_orig, fp_recon))

    n_total = max(len(orig_smiles_list), 1)
    return {
        "exact_match_rate": exact_matches / n_total,
        "mean_tanimoto_similarity": float(np.mean(tanimoto_scores)) if tanimoto_scores else 0.0,
    }


def compute_drug_property_profile(smiles_list: list[str]) -> dict:
    """计算生成分子集合的五大核心类药理化性质分布统计量"""
    metrics = {"mw": [], "logp": [], "qed": [], "num_atoms": [], "num_rings": []}
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            metrics["mw"].append(Descriptors.MolWt(mol))
            metrics["logp"].append(Descriptors.MolLogP(mol))
            metrics["qed"].append(QED.qed(mol))
            metrics["num_atoms"].append(mol.GetNumAtoms())
            metrics["num_rings"].append(Descriptors.RingCount(mol))

    return {
        prop: {
            "mean": to_native_python(np.mean(vals)),
            "std": to_native_python(np.std(vals)),
            "min": to_native_python(np.min(vals)),
            "max": to_native_python(np.max(vals)),
        }
        for prop, vals in metrics.items()
        if vals
    }
```

#### ChEMBL 预训练教师与压缩学生的实测性能-效率权衡剖析
在概念验证基准测试中（基于 3,502 个词表全覆盖 ChEMBL 类药分子执行 20 个 Epoch 快速离线蒸馏，批量大小 `32`，小批量采样评估），师生网络在七维指标体系下的定量实测对比汇总如下：

| 核心评估维度 | 预训练教师模型（Teacher） | 离线蒸馏学生模型（Student） | 学生/教师比值 | 物理机理与工程折衷深度解读 |
| :--- | :---: | :---: | :---: | :--- |
| **化学有效率** | 历史报告1.0000 | 历史报告1.0000 | 1.00x | 有限样本的观测结果，需明确失败调用是否入分母，不能证明构造上零错误 |
| **规范化唯一率（Uniqueness）** | `1.0000`（100.0%） | `0.9110`（91.1%） | **`0.91x`** | 潜空间减半（$32\to 16$）叠加贪心解码（`greedy=True`），多样性温和折损约 $8.9\%$ |
| **精确字符串重构率（Exact Match）** | `0.1400`（14.0%） | `0.0000`（0.0%） | `0.00x` | 见下方专项机理剖析：多环药物分子重参数化带噪采样后全字匹配极度严苛 |
| **生成吞吐** | 8.2911 mol/s | 14.0173 mol/s | 1.69x | 历史硬件/批次结果；其他批大小或2–3倍加速需重新测量 |
| **模型参数总量（Parameters）** | `7,964,548`（7.96M） | **`3,051,986`（3.05M）** | **`0.38x` 体积** | 权重存储减少约 **61.7%**（同精度下仅计参数）；实际推理峰值显存与端到端延迟需单独测量 |

怎样复核参数统计？附录 C 的模型大小汇总表将教师写成 7,974,548，相邻的逐模块审计与配套运行输出均给出 **7,964,548**。上表采用后一个数，学生为 3,051,986。附录将约 3.5K 样本描述为教师生成，配套日志显示实际从 ChEMBL 记录抽样 5,000 个、通过词表检查 3,502 个；教师在这些输入上提供监督信号。教师产生软目标与教师生成训练分子是两种不同的数据来源。

**表 14.5：ChEMBL 预训练 HierVAE 教师与压缩学生模型实测权衡对比**

> **为什么带噪采样精确匹配重构率（Exact Match Reconstruction）教师仅 `14.0%`、短轮次学生为 `0.0%`？**
> 1. **带噪采样与二值字符串全等的极端严苛性**：在评估编码-解码重构时，若开启重参数化高斯采样噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，一个含 30 余个重原子、多个手性中心与柔性支链的复杂 ChEMBL 类药分子被压缩进低维向量后再经十余步自回归图重建，哪怕仅仅是对位卤素换成邻位、或脂肪碳链增减一个亚甲基，在药物化学与摩根指纹上属于高度相似的近邻类似物（具体 Tanimoto 需计算，小结构修改也可能造成明显指纹或活性变化），但在 `orig_canonical == recon_canonical` 二值字符串判据下却直接计为 `0`！因此在先导化合物局部修饰任务中，应始终以**不加噪后验均值重构（`perturb=False`）结合 ECFP4 指纹谷本相似度**作为核心重构标尺。
> 2. **差距需要实测诊断**：教师与学生训练量、潜维度和对齐方案不同，需分别比较无噪/带噪重构、词元/图全等和邻近相似度。增加数据、训练轮数或改投影头是可测方案，不保证消除差距；学生精确重构为0时尤其不应直接宣称适合先导分子保持约束的RL。

---

#### 一个只依赖 PyTorch 的分类蒸馏实验

先把分子生成器换成可验算的三分类问题。每个样本是 32 位二值向量，前三位之和为 0、1、至少 2 分别对应三个类别。教师和学生分别用 64、16 个隐藏单元。硬标签教分类规则，温度软化后的输出教各类之间的相对偏好，另一个训练期投影把 16 维学生表征映射到 64 维后再计算差异。这个投影参与优化，推理时可以丢弃。

```python
import torch
from torch import nn
from torch.nn import functional as F

def run_fingerprint_distillation(seed=7):
    torch.manual_seed(seed)
    features = torch.randint(0, 2, (640, 32)).float()
    labels = features[:, :3].sum(dim=1).clamp(max=2).long()
    train, test = features[:512], features[512:]
    y_train, y_test = labels[:512], labels[512:]

    def classifier(width):
        return nn.Sequential(nn.Linear(32, width), nn.ReLU(), nn.Linear(width, 3))

    teacher, student = classifier(64), classifier(16)
    projection = nn.Linear(16, 64)
    teacher_optimizer = torch.optim.Adam(teacher.parameters(), lr=0.01)
    for _ in range(120):
        teacher_optimizer.zero_grad()
        F.cross_entropy(teacher(train), y_train).backward()
        teacher_optimizer.step()

    teacher.eval()
    temperature = 2.0
    with torch.no_grad():
        teacher_hidden = teacher[:2](train)
        teacher_probs = (teacher[2](teacher_hidden) / temperature).softmax(dim=1)

    optimizer = torch.optim.Adam([*student.parameters(), *projection.parameters()], lr=0.01)
    for _ in range(120):
        student_hidden = student[:2](train)
        logits = student[2](student_hidden)
        soft_loss = F.kl_div((logits / temperature).log_softmax(dim=1),
                             teacher_probs, reduction="batchmean") * temperature**2
        loss = (F.cross_entropy(logits, y_train) + 0.5 * soft_loss
                + 0.1 * F.mse_loss(projection(student_hidden), teacher_hidden))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        return {name: {"parameters": sum(p.numel() for p in model.parameters()),
                       "test_accuracy": (model(test).argmax(1) == y_test).float().mean().item()}
                for name, model in (("teacher", teacher), ("student", student))}

print(run_fingerprint_distillation())
```

可以在运行前验算参数数目：教师为 $(32+1)64+(64+1)3=2,307$，学生为 $(32+1)16+(16+1)3=579$。投影另有 $(16+1)64=1,088$ 个训练参数。测试准确率考的是合成规则。若要归因于蒸馏，应从相同的学生初值另跑一次仅用硬标签的对照，再在多个种子上比较。后面的树任务另外检验消息传播深度，分子生成表则考察重构与采样。

### 14.3.5 受控合成树消融实验：四通道蒸馏机制与严格 6 跳感受野必要性验证

为了在不依赖外部百万级预训练权重的前提下，在单机数秒内对**① 四通道复合蒸馏损失与可学习线性投影跨维对齐、② 严格 6 跳图消息传递感受野边界**进行隔离验证，下面构建一个**固定 7 节点链状基序树的受控合成玩具基准（`ToyHierMotifVAE`）**（注：本节仅作为蒸馏与感受野机制的受控合成演示，不包含 `14.1–14.3.4` 节真实 `HierVAE` 的多位点化学价态附着枚举与 RDKit 分子图解码；真实分子化学有效率以表 14.5 为准）。

实验中每个样本是一条含 $L = 7$ 个独立随机基序节点的链树（`0 - 1 - 2 - 3 - 4 - 5 - 6`，仅从根节点 `0` 读出整图表征 $\mathbf{h}_{\text{root}}$），全局成药属性标签定义为首端节点 `0` 与相隔 **6 跳**的独立末端节点 `6` 的模 3 协同函数 $y = (m_0 + m_6) \bmod 3$——由于 $m_6$ 与局部邻域 $(m_0, \dots, m_5)$ **统计完全独立**，任何消息传递深度 `depth < 6` 的根节点编码器在信息论上的最高分类准确率被严格锁死在随机猜测基线 **$1/3 \approx 33.3\%$**（彻底杜绝任何局部三跳代数捷径！）。代码对比四个模型：
1. **教师模型（Teacher）**：`H = 64, D = 16, depth = 6`（完整覆盖 6 跳感受野）；
2. **无蒸馏从零训练窄学生（Scratch Width-Pruned）**：`H = 16, D = 8, depth = 6`；
3. **四通道蒸馏宽度剪枝学生（KD Width-Pruned）**：`H = 16, D = 8, depth = 6`（保留完整 6 跳感受野）；
4. **四通道蒸馏深度截断学生（KD Depth-Pruned）**：`H = 32, D = 16, depth = 3`（虽覆盖局部 3 跳但未触达第 6 跳末端节点）。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_synthetic_motif_dataset(num_mols: int = 640, num_nodes: int = 7, vocab_size: int = 12, seed: int = 42):
    """
    构造严格无局部捷径的 6 跳长程依赖合成基序链树数据集：
    全部 7 个节点 (0 - 1 - 2 - 3 - 4 - 5 - 6) 独立均匀采样自 {0, ..., vocab_size-1}；
    全局属性标签仅由根节点 0 与相隔 6 跳的独立末端节点 6 共同决定：y = (m_0 + m_6) mod 3。
    对于任意仅读取根节点 0 且 depth < 6 的编码器，给定局部邻域 (m_0..m_5) 后 y 仍服从均匀分布 (理论上限 33.3%)！
    """
    if num_mols < 1 or num_nodes < 2 or vocab_size < 3:
        raise ValueError("数据量须为正，链至少两个节点，词表至少三类")
    assert vocab_size % 3 == 0, "vocab_size 取 3 的倍数以保证给定 m_0 时 (m_0 + m_6) mod 3 严格均匀分布"
    gen = torch.Generator().manual_seed(seed)
    motifs = torch.randint(0, vocab_size, (num_mols, num_nodes), generator=gen)
    activity_label = ((motifs[:, 0] + motifs[:, -1]) % 3).long()

    # 构建无向链树的双向有向边索引 (共 2 * (num_nodes - 1) 条有向边)
    src_list, dst_list = [], []
    for i in range(num_nodes - 1):
        src_list.extend([i, i + 1])
        dst_list.extend([i + 1, i])
    edge_src = torch.tensor(src_list, dtype=torch.long)
    edge_dst = torch.tensor(dst_list, dtype=torch.long)
    return motifs, activity_label, edge_src, edge_dst


class MotifTreeMPNN(nn.Module):
    """可控宽度 (hidden_dim) 与可控感受野深度 (depth) 的基序树消息传递编码器"""

    def __init__(self, vocab_size: int, hidden_dim: int, depth: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.motif_emb = nn.Embedding(vocab_size, hidden_dim)
        self.msg_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gru_update = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.root_readout = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Tanh())

    def forward(self, motif_seq: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor):
        bsz, n_nodes = motif_seq.shape
        h = self.motif_emb(motif_seq)  # [B, N, H]

        for _ in range(self.depth):
            src_h = self.msg_linear(h[:, edge_src, :])  # [B, E, H]
            agg = torch.zeros_like(h)
            agg.index_add_(1, edge_dst, src_h)
            _, h_next = self.gru_update(
                agg.reshape(-1, 1, self.hidden_dim),
                h.reshape(1, -1, self.hidden_dim),
            )
            h = self.norm(h_next.reshape(bsz, n_nodes, self.hidden_dim))

        # 仅从确定性根节点 (node 0) 提取汇聚后的分子级表征（严格检验消息传递是否跨越了整棵基序树！）
        h_root = self.root_readout(torch.cat([h[:, 0, :], self.motif_emb(motif_seq[:, 0])], dim=-1))
        return h_root, h


class ToyHierMotifVAE(nn.Module):
    """包含基序树消息传递编码、有界对数方差重参数化与潜空间自注意力基序解码器的完整生成模型"""

    def __init__(self, vocab_size: int, hidden_dim: int, latent_dim: int, depth: int, num_nodes: int = 7):
        super().__init__()
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.num_nodes = num_nodes
        self.encoder = MotifTreeMPNN(vocab_size, hidden_dim, depth)
        self.R_mean = nn.Linear(hidden_dim, latent_dim)
        self.R_var = nn.Linear(hidden_dim, latent_dim)

        self.step_pos_emb = nn.Embedding(num_nodes, hidden_dim)
        self.z_to_dec = nn.Linear(latent_dim, hidden_dim)
        self.attn_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.motif_head = nn.Linear(hidden_dim * 2, vocab_size)
        self.prop_head = nn.Linear(latent_dim, 3)

        self._safe_init()

    def _safe_init(self):
        """严格遵循一维参数角色分流准则：偏置置 0，LayerNorm 缩放权重置 1，矩阵 Xavier 初始化"""
        for name, param in self.named_parameters():
            if param.dim() == 1:
                if "bias" in name:
                    nn.init.zeros_(param)
                else:
                    nn.init.ones_(param)
            else:
                nn.init.xavier_normal_(param)

    def decode_from_latent(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """严格仅从潜空间向量 z 解码整棵基序树（保证 z 为纯粹信息瓶颈且支持无编码器先验采样）"""
        bsz = z.size(0)
        steps = torch.arange(self.num_nodes, device=z.device).unsqueeze(0).expand(bsz, -1)
        dec_hidden = torch.tanh(self.z_to_dec(z).unsqueeze(1) + self.step_pos_emb(steps))  # [B, N, H]
        attn_scores = torch.matmul(
            self.attn_query(dec_hidden), self.attn_key(dec_hidden).transpose(-1, -2)
        ) / (dec_hidden.size(-1) ** 0.5)
        attn_probs = F.softmax(attn_scores, dim=-1)  # [B, N, N]
        context = torch.matmul(attn_probs, dec_hidden)
        motif_logits = self.motif_head(torch.cat([dec_hidden, context], dim=-1))  # [B, N, V]
        return motif_logits, attn_probs

    def sample_prior(self, num_samples: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """绕过编码器直接从标准正态先验 N(0, I) 采样生成全新分子基序序列"""
        z_prior = torch.randn(num_samples, self.latent_dim, device=device)
        motif_logits, _ = self.decode_from_latent(z_prior)
        return motif_logits.argmax(dim=-1)

    def forward(self, motif_seq: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor, perturb: bool = True):
        bsz = motif_seq.size(0)
        h_root, _ = self.encoder(motif_seq, edge_src, edge_dst)

        z_mean = self.R_mean(h_root)
        z_log_var = -torch.abs(self.R_var(h_root))  # 有界对数方差 <= 0，后验方差封顶于 1.0
        kl_loss = -0.5 * torch.sum(1.0 + z_log_var - z_mean.pow(2) - z_log_var.exp()) / bsz

        z = z_mean + torch.exp(0.5 * z_log_var) * torch.randn_like(z_mean) if perturb else z_mean
        motif_logits, attn_probs = self.decode_from_latent(z)

        recon_loss = F.cross_entropy(motif_logits.reshape(-1, self.vocab_size), motif_seq.reshape(-1))
        prop_logits = self.prop_head(z_mean)

        return {
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "motif_logits": motif_logits,
            "prop_logits": prop_logits,
            "z_mean": z_mean,
            "h_root": h_root,
            "attn_probs": attn_probs,
        }


def run_distillation_and_pruning_ablation():
    torch.manual_seed(0)
    vocab_size, num_nodes = 12, 7
    motifs, labels, edge_src, edge_dst = build_synthetic_motif_dataset(640, num_nodes, vocab_size)
    train_m, test_m = motifs[:512], motifs[512:]
    train_y, test_y = labels[:512], labels[512:]

    # 1. 训练大容量教师模型 (H=64, D=16, depth=6) 并永久冻结
    teacher = ToyHierMotifVAE(vocab_size, hidden_dim=64, latent_dim=16, depth=6, num_nodes=num_nodes)
    opt_t = torch.optim.Adam(teacher.parameters(), lr=4e-3)
    for epoch in range(220):
        beta = min(0.05, 0.05 * (epoch / 50.0))
        out_t = teacher(train_m, edge_src, edge_dst, perturb=True)
        loss_t = out_t["recon_loss"] + beta * out_t["kl_loss"] + 0.5 * F.cross_entropy(out_t["prop_logits"], train_y)
        opt_t.zero_grad()
        loss_t.backward()
        opt_t.step()

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        t_targets = teacher(train_m, edge_src, edge_dst, perturb=False)

    # 2. 定义通用学生训练函数（对比无蒸馏从零训练 vs 四通道复合蒸馏）
    def train_student(h_dim: int, z_dim: int, depth: int, enable_kd: bool, epochs: int = 220):
        torch.manual_seed(7)
        student = ToyHierMotifVAE(vocab_size, hidden_dim=h_dim, latent_dim=z_dim, depth=depth, num_nodes=num_nodes)
        proj_feat = nn.Linear(h_dim, 64, bias=False)
        proj_lat = nn.Linear(z_dim, 16, bias=False)
        params = list(student.parameters()) + (
            list(proj_feat.parameters()) + list(proj_lat.parameters()) if enable_kd else []
        )
        opt = torch.optim.Adam(params, lr=4e-3)
        T = 2.5  # 高温软化系数

        for ep in range(epochs):
            beta = min(0.05, 0.05 * (ep / 50.0))
            out_s = student(train_m, edge_src, edge_dst, perturb=True)
            # 通道 1: 硬标签重构与属性监督损失
            task_loss = out_s["recon_loss"] + 0.5 * F.cross_entropy(out_s["prop_logits"], train_y)
            # 通道 2: 退火先验 KL 正则
            kl_prior_loss = beta * out_s["kl_loss"]

            if enable_kd:
                # 通道 2 扩展: 乘以 T^2 梯度补偿的高温基序暗知识 KL 散度（input 传 log_softmax，target 传 softmax）
                soft_motif_kl = F.kl_div(
                    F.log_softmax(out_s["motif_logits"].reshape(-1, vocab_size) / T, dim=-1),
                    F.softmax(t_targets["motif_logits"].reshape(-1, vocab_size) / T, dim=-1),
                    reduction="batchmean",
                ) * (T * T)
                # 通道 3: 经零推理成本线性投影对齐的编码器根特征 MSE
                feat_loss = F.mse_loss(proj_feat(out_s["h_root"]), t_targets["h_root"])
                # 通道 4: 潜空间流形对齐 + 解码器注意力热力图 KL 对齐
                lat_attn_loss = F.mse_loss(proj_lat(out_s["z_mean"]), t_targets["z_mean"]) + F.kl_div(
                    out_s["attn_probs"].clamp_min(1e-8).log(),
                    t_targets["attn_probs"].clamp_min(1e-8),
                    reduction="batchmean",
                )
                total = task_loss + kl_prior_loss + 0.6 * soft_motif_kl + 0.3 * feat_loss + 0.3 * lat_attn_loss
            else:
                total = task_loss + kl_prior_loss

            if not torch.isfinite(total):
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            total.backward()
            grad_norm = nn.utils.clip_grad_norm_(params, 5.0)
            if not torch.isfinite(grad_norm):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
        return student

    s_scratch = train_student(h_dim=16, z_dim=8, depth=6, enable_kd=False)
    s_kd_width = train_student(h_dim=16, z_dim=8, depth=6, enable_kd=True)   # 砍宽度保 6 跳深度
    s_kd_depth = train_student(h_dim=32, z_dim=16, depth=3, enable_kd=True)  # 仅 3 跳局部感受野 (< 6 跳)

    # 3. 独立测试集定量评测（附带 3 跳局部 Oracle 基线对照，100% 对照真实测试集 Ground Truth！）
    print(f"{'模型配置':<28} | {'参数量':>8} | {'全序列精确重构率':>14} | {'6跳协同属性准确率':>16}")
    print("-" * 78)
    for title, model in [
        ("Teacher (H=64, D=16, L=6)", teacher),
        ("Scratch Width-Pruned (No KD)", s_scratch),
        ("KD Width-Pruned (H=16, L=6)", s_kd_width),
        ("KD Depth-Pruned (H=32, L=3)", s_kd_depth),
    ]:
        model.eval()
        with torch.no_grad():
            out = model(test_m, edge_src, edge_dst, perturb=False)
            pred_motifs = out["motif_logits"].argmax(dim=-1)
            exact_seq_acc = (pred_motifs == test_m).all(dim=-1).float().mean().item()
            prop_acc = (out["prop_logits"].argmax(dim=-1) == test_y).float().mean().item()
            n_params = sum(p.numel() for p in model.parameters())
            print(f"{title:<28} | {n_params:>8,} | {exact_seq_acc * 100:>13.1f}% | {prop_acc * 100:>15.1f}%")


if __name__ == "__main__":
    run_distillation_and_pruning_ablation()
```

> **消融实验核心现象与第一性原理验证**：
> 1. **蒸馏收益待运行检验**：Scratch 与 KD 的宽度相同，可比较蒸馏贡献；结果应报告多种子及训练成本，不能在未运行或教师未学会任务时预告显著跃升。
> 2. **理论边界**：独立端点标签下，仅读根节点且深度小于6的模型总体 Bayes准确率为1/3；有限测试准确率可上下波动。这个结论不保证6层网络可学会模3，也不适用于引入全局读出的架构。
> 3. **PyTorch `F.kl_div` 参数顺序规范**：在代码中调用 `F.kl_div(input, target, reduction="batchmean")` 计算前向散度 $D_{\text{KL}}(P_{\text{teacher}} \,\|\, Q_{\text{student}})$ 时，**第一个参数 `input` 必须传入学生的对数概率 `F.log_softmax(s / T, dim=-1)`，第二个参数 `target` 传入教师的普通概率 `F.softmax(t / T, dim=-1)`**，对二维 [样本,类别] 张量可用 `batchmean`；序列/注意力张量需按有效步骤或查询行归一化并处理 padding（若误用默认 `"mean"` 会额外除以类别总数 $V$，导致软标签梯度再被人为缩小 $V$ 倍）。

---

### 14.3.6 分子与生物大分子生成模型压缩的六大前沿演进方向

在离线四通道蒸馏基础上，工业级药物生成与蛋白质设计大模型的压缩技术正沿着以下六个前沿方向持续深化：

1. **渐进式助教级联蒸馏（Progressive / Teacher-Assistant Distillation）**：
   当目标压缩比极高（如将数亿参数的基础分子大模型压缩至 10% 以下嵌入移动端或超高通量对接内循环）时，师生之间巨大的容量鸿沟（Capacity Gap）会导致窄学生无法直接消化复杂教师分布。通过引入多级“助教模型（Teacher Assistants）”，沿 **$100\% \text{ 教师} \rightarrow 75\% \text{ 助教}_1 \rightarrow 50\% \text{ 助教}_2 \rightarrow 25\% \text{ 终极学生}$** 的平缓阶梯逐级蒸馏，每一步仅吸收温和的维度压缩，可显著突破单步极限压缩比（工程上需监控多级传递的累积分布漂移）。
2. **跨化学子空间多教师集成蒸馏（Multi-Teacher Ensemble Distillation）**：
   分别在激酶抑制剂库、GPCR 配体库、共价弹头库及天然产物库上训练多个专精教师模型，在统一词表输出概率空间（或经显式对齐映射后的共享表征空间；注意各自独立训练的原始潜坐标具有旋转任意性，不可未经对齐直接求算术平均）中加权融合多教师监督信号，蒸馏入**单一紧凑学生模型**，使单个轻量级生成器兼收多领域专家的骨架覆盖广度。
3. **量化感知蒸馏（Quantization-Aware Knowledge Distillation, QAT + KD）**：
   知识蒸馏削减了张量元素个数，而**数值量化（Quantization）**进一步将每个权重的存储位宽从 32 位浮点数（`FP32`）压缩至 8 位整数（`INT8`）或 4 位整数（`INT4`），在蒸馏基础上**对被量化权重的理想存储再减少约4–8倍；激活、缓存、量化元数据与内核支持决定整机收益**。由于自回归图生成对步间舍入误差极其敏感，直接训练后量化（PTQ）易引发后期成键分布漂移，工业部署通常在学生蒸馏前向传播中插入伪量化算子（Fake-Quantization），利用教师软信号补偿低比特截断误差。
4. **靶点与 ADMET 性质导向的任务特化蒸馏（Task-Specific Property-Guided Distillation）**：
   在实际新药立项中，下游优化往往只聚焦于特定靶点口袋与特定类药性质窗口（如中枢神经系统药物要求高血脑屏障透过率与低分子量）。在蒸馏总损失中并入靶点亲和力打分器或 QED/溶解度预测头的**辅助监督损失（Auxiliary Property Losses）**，可引导有限的学生潜空间容量优先高保真刻画目标药效流形，主动舍弃无关化学暗区。
5. **硬件延迟感知的神经架构搜索（Latency-Aware Neural Architecture Search, NAS）**：
   以目标推理 GPU/NPU 上的实测毫秒延迟（而非单纯参数量）作为硬约束，通过可微架构搜索（DARTS）或进化搜索自动为原子层、附着接口层与基序树层分配最优的非均匀隐藏层宽度组合，寻优“生成质量-实测吞吐率”帕累托前沿。
6. **深层多头注意力与几何等变关系蒸馏（Equivariant & Attention-Map Distillation）**：
   随着三维等变分子生成模型（如 Equivariant Diffusion / Flow Matching）与蛋白质序列-结构联合生成大模型成为主流，除了匹配标量特征与注意力权重矩阵外，进一步对三维原子坐标间的 $SE(3)$-不变距离矩阵与等变矢量场方向执行蒸馏（如一致性蒸馏 Consistency Distillation 将千步扩散去噪采样压缩为 **1–4 步单次生成**），正在将三维分子构象生成速度推向实时交互级。

---

### 14.3.7 自回归策略蒸馏中的暴露偏差复合误差（$\mathcal{O}(T\epsilon) \to \mathcal{O}(T^2\epsilon)$）与在线交互校正

为什么在固定真实分子前缀（Teacher Forcing）上把师生逐步条件 KL 散度降到极低，仍不能保证压缩学生接入强化学习（RL）闭环从头自由解码时维持同等终局性能？这源于序列决策理论著名的**状态分布偏移与复合误差放大定理（Ross & Bagnell, 2010）**：
1. **离线行为克隆的二次方复合误差边界**：设生成完整分子需历经 $T$ 步基序/附着扩展决策。离线蒸馏仅在教师（或真实训练集）访问的前缀状态分布 $d_{\pi_T}$ 上约束单步模仿误差 $\mathbb{E}_{s \sim d_{\pi_T}}[D_{\text{TV}}(\pi_S(\cdot\mid s) \parallel \pi_T(\cdot\mid s))] \le \epsilon$。然而在推理期自由采样时，学生一旦在第 $t$ 步以概率 $\epsilon$ 选出一个教师极少选用的陌生支链状态 $s_{t+1} \notin \operatorname{supp}(d_{\pi_T})$，后续所有步全部滑入训练期未曾校准的分布外状态，最坏情形下累积轨迹回报落差按步数**二次方 $\mathcal{O}(T^2 \epsilon)$** 放大（而若能在学生实际访问的状态分布 $d_{\pi_S}$ 上控制误差，则仅按线性 $\mathcal{O}(T\epsilon)$ 增长）！
2. **DAgger 式学生轨迹在线重标注与全链路实测准则**：因此将压缩学生部署至 RL 先导优化内循环前，推荐：① 采用 **On-Policy 轨迹蒸馏（类似 DAgger）**——让学生自行从先验采样生成一批中间前缀状态，交由冻结教师在学生实际踩到的前缀上重新计算软标签分布进行纠偏训练；② 在完全相同的预言机查询预算下对比师生自由生成的终局可行分子比例、去重高分母核数、OOV 失败率与端到端墙钟吞吐（同时谨记教师自身的代理打分偏好亦非湿实验真值，线性投影头仅提供训练期子空间对齐而不能突破低维瓶颈的信息论上限）。

此外，在前节 7 节点合成链基准中，由于首尾端点词元独立且词表容量为 3 的整数倍，任何仅从根节点 `0` 读出且消息传递深度 `< 6` 的局部编码器，其条件后验分布严格退化为均匀三分类，**$1/3 \approx 33.3\%$ 是精确的信息论贝叶斯最优准确率上限**（有限测试集经验准确率围绕该值做二项抽样波动；若额外引入整图全局求和池化或绝对位置泄漏则会旁路该局部性限制）。在真实分子评估中，应同步汇报“有效分子 / 全部采样尝试”与“有效分子 / 未触发词表异常返回字符串”双口径合法率，并在统一硬件、批大小与化学过滤规则下分开核算编码、解码、RDKit 校验与预言机耗时。

## 核心知识全景复盘与工程避坑核查清单

- [ ] **按相同数据与预算选型**：比较序列、图与基序模型的合法率、多样性、表达覆盖和实际成本；SELFIES或HierVAE的结构约束不保证所有指标更优。分解规则、词表与预训练张量化器须匹配。
- [ ] **高温软标签 KL 散度三要素核查**：手写蒸馏损失调用 `F.kl_div` 时逐项确认：① 第一个参数传入学生的对数概率 `F.log_softmax(student_logits / T, dim=-1)`，第二个参数传入教师的普通概率 `F.softmax(teacher_logits / T, dim=-1)`；② 显式声明 `reduction="batchmean"`；③ **结果末尾必须乘上温度平方 `(T * T)`**，在高温近似下补偿主要的 $1/T^2$ 梯度缩放；有限温度下仍需校准损失权重。
- [ ] **伪标签与评价目标分开**：教师伪标签可用于训练；留出集上的教师一致性只衡量模仿效果。分子重构、合法率与生成多样性可用相应计算指标评价；若声称改善真实活性或安全性，则需要独立实验标签或明确标注证据等级的外部验证。各类评价均需防止训练实体、化学系列和未来信息泄漏，并将选型集与最终测试集分开。
- [ ] **压缩需验证感受野与任务收益**：共享消息迭代减少主要节省计算；宽度减少可降参数。按任务比较深度/宽度与实际延迟，并用自由生成及RL预算评价验证投影蒸馏收益。
- [ ] **训练数值稳定性与初始化双保险**：① 检查退火函数 `compute_beta()` 是否已包含目标系数，严禁在总损失中二次重复乘以常数目标权重；② 同步加装 `loss.backward()` 前的 `torch.isfinite(loss)` 检查与 `backward()` 后的 `torch.isfinite(grad_norm)` 梯度范数有限性检查，防止有限损失产生非有限梯度或 `0.0 * Inf -> NaN` 毒化全网参数；③ 初始化无残差串行归一化层一维张量时严格区分 `"bias"`（置 `0`）与缩放权重（置 `1`）。

## 阅读自测

**基序、附着和原子层各自编码什么？**

基序层编码片段及其关系，附着层区分连接选择，原子层保留更细的局部化学环境。解码时这些决策有先后依赖。

**教师对非首选类别的分布传递什么信息？**

软分布还表达非首选类别之间的相对偏好。温度改变分布平滑程度，类别语义对齐后学生才可模仿。

**在线、离线和伪标签蒸馏时，哪一部分保持固定？**

离线蒸馏固定教师，在线方案可以更新教师或同伴。无标签输入可由教师提供软目标，但评价实际任务仍需相应真值。

**在双前向训练时，哪些路径允许梯度流回教师？**

学生接受生成、软分布或中间表示的损失；固定教师的表示应停止梯度。训练期投影是学生侧对齐的可学习参数。

**学生节省的是权重存储、训练开销还是实测推理时间？**

参数数目只决定同精度下的权重存储。激活、投影、批大小、采样过程和设备还会影响训练开销与实测吞吐。

**如何用三分类例子验证教师和学生的参数量与输出对齐？**

两层线性网络的权重和偏置分别相加可得 2,307 与 579 个推理参数；16 到 64 维投影的 1,088 个参数只在训练时使用。
