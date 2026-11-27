# 第 10 章：从头分子设计的深度生成模型——自编码器、变分自编码器与循环退火

> **本章核心定位**：本章介绍从头分子设计的确定性自编码器、VAE、序列解码与循环 KL 退火，并给出用于理解和验证的 PyTorch 实现。连续潜变量可供 BO 或 RL 搜索；但连续的是模型参数和输出概率，离散解码后的分子结构、性质和可合成性均须另行验证。本章实现是教学原型，不能仅凭历史基准称为已验证的工业系统。

---

## 本章知识体系导览

1. **寻找定制分子：化学空间挑战、生成范式与潜空间强化学习（10.1 节）**：$10^{60}$ 类药化学空间规模与高通量筛选（HTS）、基于结构的理性药物设计（SBDD）及多参数协同优化（MPO）的固有瓶颈；连续分子潜空间的压缩-组织-解码机理；序列级策略梯度（REINVENT）与潜空间强化学习（MOLRL）的形式化对比；奖励黑客（Reward Hacking）成因与五重工业级防护机制。
2. **构建分子世界（10.2 节）**：潜空间质量目标、SELFIES 的语义约束、字符分词与基础自编码器、He 初始化和 MOSES 指标，以及经验编码分布与采样先验不匹配的问题。
3. **创造连续化学宇宙：变分自编码器（VAE）、ELBO 严格推导与循环退火（10.3 节）**：从确定性坐标点到重叠高斯分布云 $q_\phi(\mathbf{z}\mid\mathbf{x})$；343 个 USAN 标注获批药物在二维潜空间中的流形聚类实证；**证据下界（ELBO）双路径严格推导**、对角高斯闭式 KL 散度逐项积分推导、反向 KL（模态寻优）与前向 KL（模态覆盖）非对称性证明；**重参数化技巧（Reparameterization Trick）** 路径导数推导；**后验坍缩（Posterior Collapse）** 互信息机理、**循环 KL 退火（Cyclical Annealing）** 分段调度方程、**自由比特（Free Bits）** 截断与监控指标（困惑度 Perplexity、每维 KL 与活跃维度数 Active Units）。
4. **序列分子结构深度建模：BPTT 雅可比谱分析、GRU 门控机制、Seq2Seq 潜拼接与 SPE 子结构分词（10.4 节）**：循环神经网络时间展开、**随时间反向传播（BPTT）雅可比矩阵连乘与梯度消失/爆炸奇异值分析**；**门控循环单元（GRU）** 重置门 $\mathbf{r}_t$ 与更新门 $\mathbf{z}_t$ 四方程推导及加性恒等梯度通路证明；双向打包 GRU 编码器与 4 层单向潜拼接 GRU 解码器；教师强制（Teacher Forcing）、移位对齐规范、暴露偏差、词丢弃（Word Dropout）与温度采样（Temperature Sampling）；**SMILES 对编码（SPE）** 化学子结构归纳偏置；完整自包含 **`VAE-CYC`** PyTorch 实现、潜空间插值与噪声扰动连续性评估及故障诊断指南。

---

## 10.1 寻找定制分子：化学空间挑战、生成范式与潜空间强化学习

### 10.1.1 浩瀚化学空间与传统研发范式的三重瓶颈

药物发现的本质是一个**多约束条件下的分子结构寻优问题**：寻找或设计一个兼具高靶点亲和力、高选择性、理想药代动力学特征与临床安全性的小分子化学实体。然而，满足类药理化规则的潜在有机小分子所构成的**化学空间（Chemical Space）** 规模预计超过 **$10^{60}$ 个化合物**。这一数量级远超地球上所有实验室算力与湿实验通量的穷举极限。

面对这一组合爆炸空间，传统药物发现方法存在三重结构性瓶颈：
1. **高通量筛选（High-Throughput Screening, HTS）的实体库存边界**：物理筛选百万级化合物库高度受限于现有商业目录或历史馆藏化合物的结构覆盖面，成本高昂且难以触及全新母核骨架（Novel Scaffolds）。
2. **理性药物设计（Rational Design / SBDD）的串行迭代瓶颈**：依托靶点蛋白三维结构指导配体修饰虽然精准，但高度依赖药物化学家的个体经验，受制于漫长的 **“设计—合成—测试—分析（Design-Make-Test-Analyze, DMTA）”** 实验周期。
3. **多参数协同优化（Multi-Parameter Optimization, MPO）的组合断崖**：发现具有初步生物活性的苗头化合物（Hit）后，将其推进为临床候选物必须**同时优化**效价（Potency）、水溶性（Solubility）、代谢稳定性、膜通透性及低脱靶毒性（ADMET）。传统先导化合物优化通过在离散分子图上逐个增删原子或替换官能团来合成类似物（Analogues），本质上是在非连续图空间做高维组合搜索，极易陷入“提升靶点亲和力却破坏水溶性或引发肝毒性”的局部拉锯。

**从头分子设计（*De Novo* Molecular Design）** 旨在突破“从已有分子库中被动挑选”的局限，直接从零生成同时满足多重成药约束的全新分子结构。

---

### 10.1.2 生成模型与分子潜空间：从离散分子图编辑到连续流形导航

深度生成模型通过在大规模分子语料上开展自监督学习，掌握原子价态连接规则、芳香共轭体系与稳定官能团分布规律，赋能两大核心任务：
1. **从头分子生成（*De Novo* Generation）**：采样生成现有数据库中未曾收录的全新化学结构与新颖环系骨架；
2. **定向性质优化（Property Optimization）**：在连续表征空间中沿性质梯度方向平滑移动，定向产出满足特定理化指标或靶点活性阈值的候选分子。

#### 分子潜空间的数学映射与“压缩地图”机理
设离散分子空间为 $\mathcal{X}$（如合法 SMILES 字符串集合或分子图集合），潜空间生成模型引入一对参数化映射——**编码器 $\text{Enc}_\phi: \mathcal{X} \to \mathcal{Z}$** 与 **解码器 $\text{Dec}_\theta: \mathcal{Z} \to \mathcal{X}$**，其中潜空间 $\mathcal{Z} \subseteq \mathbb{R}^D$（典型维度 $D \in [32, 128]$）是一个低维连续欧氏空间：
- **编码压缩**：编码器学习有限维表征；是否保留足够的结构、立体化学与性质信息取决于数据、模型和目标，不能由潜维数直接断言。
- **语义组织**：训练可能使部分结构或性质相近的分子聚集，但先验匹配本身不保证这种对应。应在留出分子上测量潜距离与结构/性质距离的关系，并检查无效区域和重复解码。
- **潜空间搜索**：新坐标可能解码为已有分子、重复分子或无效串。沿可微性质代理的梯度移动可提出候选，但离散解码后的结构与实测性质未必平滑或改善，需记录合法率、唯一率、约束满足率和独立验证结果。

> **工程边界认知**：$10^{60}$ 是依赖元素、大小和类药约束的数量级估计，不能当作统一可枚举全集；潜空间搜索能否节省查询需实测，仍需可合成性、多样性及实验验证。

---

### 10.1.3 靶向生成的强化学习引导：REINVENT、MOLRL 与奖励黑客防护

无条件预训练生成模型掌握了通用类药化学语法，但并不知晓特定研发管线的靶点需求。引入**强化学习（Reinforcement Learning, RL）** 可将多目标成药性评分转化为奖励信号，引导生成分布向目标化学子空间迁移。当前主流技术路线分为两类：

1. **序列级自回归策略梯度路线（REINVENT 范式）**：
   将预训练自回归分子语言模型直接视作策略网络 $\pi_\theta(x_t \mid x_{<t})$，状态 $s_t = x_{<t}$ 为已生成的前缀词元序列，动作 $a_t = x_t \in \mathcal{V}$ 为选择下一个化学词元。完整生成分子 $\mathbf{x} = (x_1, \dots, x_T)$ 后，由多目标评分函数给出奖励 $R(\mathbf{x}) \in [0, 1]$。为防止策略网络遗忘基础化学语法，优化目标通过锚定预训练先验对数似然 $\log p_{\text{prior}}(\mathbf{x})$ 构造增广似然损失：
   $$\mathcal{L}_{\text{REINVENT}}(\theta) = \left[ \log p_{\text{prior}}(\mathbf{x}) + \sigma_{\text{RL}} R(\mathbf{x}) - \log \pi_\theta(\mathbf{x}) \right]^2$$
   $\sigma_{\mathrm{RL}}$ 调节奖励相对先验对数似然的强度，越大通常越偏向高奖励，并非“先验锚定越强”。常见实现从当前策略采样，对奖励和增广目标停止梯度后回归对数似然；这不是对含参数化采样分布的平方损失期望求完整导数。其与显式 KL 正则策略目标的区别见10.4.6节。

2. **潜空间连续强化学习路线（MOLRL — *Molecule Optimization with Latent Reinforcement Learning* 范式）**：
   将预训练完成的变分自编码器（即 **`VAE-CYC`**）权重完全冻结，把连续潜空间 $\mathcal{Z} \subset \mathbb{R}^D$ 直接建模为马尔可夫决策过程（MDP）的**连续状态环境**：
   - **状态**：仅当转移、奖励和终止都只依赖当前潜向量及动作时可写为 $s_t=z_t$。有限预算、起始分子相似性、历史新颖性惩罚或最佳分数奖励要求加入剩余步数、起始分子和相应历史摘要；否则应视作部分可观测或非平稳问题。
   - **动作空间 $\mathcal{A} \subset \mathbb{R}^D$**：轻量级策略网络 $\pi_\psi(\mathbf{a}_t \mid \mathbf{z}_t)$ 输出连续位移向量 $\mathbf{a}_t = \Delta\mathbf{z}_t$，执行状态转移 $\mathbf{z}_{t+1} = \mathbf{z}_t + \Delta\mathbf{z}_t$；
   - **解码评估与策略梯度回传**：冻结解码器将新坐标还原为分子序列 $\mathbf{x}_{t+1} = \text{Dec}_\theta(\mathbf{z}_{t+1})$，由多参数性质评估器计算标量奖励 $r_t = R(\mathbf{x}_{t+1})$，进而通过策略梯度算法（如 PPO）优化期望折扣回报 $J(\psi) = \mathbb{E}_{\pi_\psi}\!\left[\sum_{t=0}^{H-1} \gamma^t R(\text{Dec}_\theta(\mathbf{z}_{t+1}))\right]$；采用 SAC 时还需加入策略熵项，目标不再只有上式。冻结权重只避免参数遗忘；策略仍可能进入预训练潜分布低密度区域并解码出非法或无效分子。潜空间搜索是否比离散编辑更省 oracle 查询，必须在相同预算和约束下比较。

![图 10.1：基于潜空间强化学习（Latent RL / MOLRL）的靶向分子生成系统全景](images/book_pdf/p0467_img1_oid13668.png)

> **图 10.1 核心机制解析**：靶向生成闭环包含三个紧密耦合的阶段——（左）输入分子经编码器压缩为潜空间坐标点；（中）RL 智能体在连续潜空间内提出优化位移，驱动轨迹向“高生物活性（Active）”与“无毒性（Non-toxic）”交集区域演进；（右至底）解码器将优化后的潜向量还原为新颖分子结构，性质预测模块计算综合奖励并反馈更新智能体策略。

#### 强化学习靶向生成的工程陷阱：奖励黑客（Reward Hacking）与五重护栏
RL 通过有限数据与近似优化提高所定义的期望回报，并不保证找到全局最优分子。代理奖励与实际研发目标不一致时，优化会放大误差，形成奖励黑客问题：
- **代理误差被优化放大**：优化器可能偏向预测器过度乐观的结构区域，得到计算高分但实验无效的候选。分布外或罕见结构本身不等于不稳定或对抗分子；应结合适用域、独立模型和实验识别误差，而非以新颖性直接否定候选。
- **工业级多目标奖励体系的五重显式护栏（Explicit Guards）**：
  1. **合成可及性（SA Score）与逆合成路线门控**：将合成可及性评分或自动逆合成规划器（如 AiZynthFinder）纳入乘性权重或硬阈值，优先识别合成风险；SA Score 与规划器均不能保证实际合成成功；
  2. **新颖性与内部多样性（Internal Diversity）激励**：统计已生成高分骨架频次并施加重复惩罚（如记忆桶机制 Memory Bucket），防止策略坍缩（Mode Collapse）到单一骨架上微改甲基反复刷分；
  3. **结构警报复核**：PAINS、Brenk 和 Lilly 规则提供风险线索，需结合测定方式与项目机制处理；共价药物中的亲电基团可为有意设计，不能一律否决。记录警报和复核规则，再设项目特定的约束或惩罚。
  4. **结构相似性信任域约束（Similarity Radius Constraint）**：在围绕特定已知先导系列开展优化时，约束生成分子与起始母核的摩根指纹 Tanimoto 相似度满足 $T(\mathbf{x}, \mathbf{x}_0) \ge \tau_{\min}$（如 $\tau_{\min} = 0.4$），限制结构偏移；该阈值不能保证留在预测模型的适用域，活性悬崖与指纹混叠仍可能出现；
  5. **DMTA 湿实验终审闭环**：将计算高分分子定位为待验证的科学假说短名单（Testable Shortlist），通过湿实验反馈数据迭代重训代理预测器（主动学习闭环）。

---

## 10.2 构建分子世界：潜空间五大性质、SELFIES 形式文法、基础自编码器与 MOSES 基准

潜空间质量是 RL 效果的一个条件；奖励可靠性、动作设计、探索方式和查询预算同样关键。

### 10.2.1 优质分子潜空间的五大核心数学性质

以下五项是需要经验检验的设计目标，不是 VAE 自动满足的数学定理。尤其是离散图输出不具备通常意义的可微性，未经监督的潜轴也不可唯一识别。

1. **有效性（Validity —— 先验采样坐标解码为合法分子）**：
   按潜空间先验分布采样 $\mathbf{z} \sim p(\mathbf{z})$，解码输出 $\text{Dec}_\theta(\mathbf{z})$ 必须满足原子化合价、环闭合配对与芳香性规则（能被 RDKit 无报错解析为合法 `Mol` 对象）。若潜空间充斥非法区域，无效动作需要明确的终止或惩罚规则；即使奖励不可微，策略梯度仍可计算，但大量相同的失败奖励会使有效学习信号稀少。
2. **重构保真度（Reconstruction Accuracy —— 编码-解码闭环无损锚定）**：
   对于任意真实类药分子 $\mathbf{x} \sim p_{\text{data}}(\mathbf{x})$，经编码再解码所得分子 $\hat{\mathbf{x}} = \text{Dec}_\theta(\text{Enc}_\phi(\mathbf{x}))$ 应与原分子精确一致或保持极高的结构相似度（如 ECFP4 指纹 Tanimoto 相似度趋近 $1.0$）。由于优化算法仅能观测并操控潜向量 $\mathbf{z}$，唯有高重构保真度才能保证 $\mathbf{z}$ 是真实分子结构的忠实代理（Faithful Proxy）。
3. **连续平滑性（Continuity / Smoothness —— 局部微扰对应渐进化学修饰）**：
   检查局部潜扰动下的合法率、唯一率、结构相似度和性质变化；连续 logits 不保证离散 argmax/采样输出连续。结构与潜距离的双向对应也不是同一个条件。
4. **完备性（Completeness —— 消除凸包与高密度区内的“结构空洞”）**：
   在多组分子间测试线性和球面插值的有效率，不能由有限路径推出整个凸包无空洞。标准 SLERP 公式要求非零、同半径且非对跖端点；后验均值不一定位于半径 $\sqrt D$ 的高斯典型球壳。本章实现对方向插值并线性插值半径，对零向量或近对跖向量明确回退线性路径。
5. **解耦性（Disentanglement —— 正交潜轴对齐独立理化因子）**：
   希望表征支持可控性质变化，但分子量、脂溶性、极性和氢键数在真实化学空间中存在耦合；旋转潜坐标可保持同样生成分布，无监督目标不能自动识别唯一的“性质轴”。

---

### 10.2.2 分子线性表征的语法博弈：SMILES 脆弱性 vs. SELFIES 语义约束形式文法

将三维/二维分子图送入序列生成模型前，必须将其序列化为一维离散符号串。序列表示法的内在形式文法直接决定了生成模型面临的语法壁垒。

#### （1）SMILES 的上下文敏感语法脆弱性（Syntax Fragility）
SMILES（Simplified Molecular Input Line Entry System）虽紧凑直观，但属于**非局部上下文敏感语言**，极易因单字符偏差导致整条序列彻底报废：
- **非局部括号配对依赖**：支链开括号 `(` 必须在任意长度的子串后遇到严格配对的闭括号 `)`，一旦漏写、多写或错位，解析立即失败；
- **长程环闭合标记匹配**：成环数字（如苯 `c1ccccc1` 中的两个 `1`）跨距可达数十个字符，若成环标记孤立悬空，或两端原子之间已存在共价键/超出剩余价态，则触发环闭合异常；
- **局部原子化合价冲突**：SMILES 词表本身不携带化合价状态约束，自回归解码器一旦在羰基氧后误接双键（如 `CC=O=C`）或在饱和叔丁基碳上再挂取代基（五价碳），便违反基础共价键理论。

若固定序列长度为 $L=36$，并假设每个字符独立地以 $p_{\text{char}}=0.994$ 的概率预测正确，则整串完全正确的概率为 $0.994^{36}\approx80.5\%$。这只是独立同分布假设下的示意计算，不是整串准确率的通用上限；平均长度也不能直接代替变长序列的长度分布。实际错误相关，教师强制与自由生成的前缀分布不同，且错误字符串仍可能表示另一种合法分子，因此字符准确率、精确重构率和生成合法率必须分别测量。

#### （2）SELFIES（Self-Referencing Embedded Strings）：受约束的带状态派生形式文法
SELFIES（Krenn 等）通过词元语义约束减少不完整分支、成环与超价错误。在受支持的语义字母表、固定约束配置与解码器版本下，鲁棒性结论针对其形式分子图规则；任意损坏字符串、控制符组合、空图或后续 RDKit 操作不能一概宣称100%成功。形式合法性也不等于三维稳定性、可合成性或药理有效性。

| 语法设计维度 | SMILES 表示法 | SELFIES 状态机形式文法 | 对深度生成模型的影响 |
| :--- | :--- | :--- | :--- |
| **基本词元原子性** | 裸字母、数字与括号混排（如 `C`, `=`, `(`, `1`） | 所有词元统一封装为方括号标准符号（如 `[C]`, `[=C]`, `[Branch1]`, `[Ring1]`） | 消除半截方括号或孤立修饰符导致的词法错误 |
| **支链拓扑表示** | 依赖左右括号配对 `(...)` 界定支链起止 | **自引用长度编码**：`[Branch1]` 紧跟的下一个词元被**重载映射为数值索引 $L$**，精确指定支链包含的符号数量 $L+1$，完全无需闭括号 | 彻底根除未闭合括号引发的语法崩溃 |
| **环系闭合表示** | 成对数字标记 `1...1`，单侧缺失即报错 | **自引用回溯距离编码**：`[Ring1]` 紧跟的词元被**重载为数值索引 $Q$**，表示从当前原子沿生成历史向前回溯 $Q+1$ 个原子尝试成键闭环 | 彻底根除孤立成环数字错误；若目标原子价态已满则自动忽略该环指令 |
| **化合价守恒机制** | 无内置状态约束，易生成五价碳或三价氧 | **确定性派生状态转换表（Derivation State Machine）**：全程维护当前悬挂价态数 $s \in \{0, 1, 2, 3, \dots\}$；读取请求键级 $b_{\text{req}}$ 的新原子 $X$（最大价态 $v_X$）时，实际成键数强制裁剪为 $b = \min(b_{\text{req}}, s, v_X)$，并将下一状态更新为 $s' = v_X - b$；一旦 $s'=0$（如接入一价氟 `[F]`）则自动终结当前链分支 | **受支持字母表及固定语义规则下的形式价键保证**；仍检查非空图、RDKit 兼容性、稳定性与合成可及性 |

下面通过一段完全自包含的 Python 实验代码，直观展示阿司匹林在 SMILES 与 SELFIES 之间的双向转换，并对比对两种序列施加随机三处词元替换后的化学合法率差异：

```python
import random
from rdkit import Chem, RDLogger

# 保留 RDKit 解析告警；批量实验可在局部 rdBase.BlockLogs 上下文中抑制。

def compare_smiles_vs_selfies_robustness(smiles: str = "CC(=O)OC1=CC=CC=C1C(=O)O", n_trials: int = 200):
    """对比 SMILES 与 SELFIES 在随机词元突变下的分子合法率（Validity）"""
    try:
        import selfies as sf
    except ImportError:
        print("未检测到 selfies 库，可通过 `pip install selfies` 安装后运行完整对比。")
        return

    if n_trials < 1 or not smiles:
        raise ValueError("n_trials 须为正且输入不得为空")
    # 1. 阿司匹林双向无损转换演示
    asp_selfies = sf.encoder(smiles)
    decoded_smiles = sf.decoder(asp_selfies)
    canon_orig = Chem.CanonSmiles(smiles)
    canon_dec = Chem.CanonSmiles(decoded_smiles)
    assert canon_orig == canon_dec, "SELFIES 往返转换分子图不一致"

    sf_tokens = list(sf.split_selfies(asp_selfies))
    alphabet = sorted(list(sf.get_semantic_robust_alphabet()))
    smiles_chars = sorted(list(set(smiles)))

    if min(len(smiles), len(sf_tokens)) < 3:
        raise ValueError("三处替换要求两种表示均至少有三个词元")
    # 2. 随机三处替换；两种表示的词表和长度不同，不能解释为相同化学扰动强度
    rng = random.Random(42)
    valid_smiles_mut, valid_selfies_mut = 0, 0

    for _ in range(n_trials):
        # (a) SMILES 随机字符替换
        s_list = list(smiles)
        for pos in rng.sample(range(len(s_list)), k=3):
            s_list[pos] = rng.choice(smiles_chars)
        if Chem.MolFromSmiles("".join(s_list)) is not None:
            valid_smiles_mut += 1

        # (b) SELFIES 随机词元替换（从完整语义鲁棒字母表中随机抽样）
        t_list = sf_tokens.copy()
        for pos in rng.sample(range(len(t_list)), k=3):
            t_list[pos] = rng.choice(alphabet)
        mut_mol = Chem.MolFromSmiles(sf.decoder("".join(t_list)))
        if mut_mol is not None and mut_mol.GetNumAtoms() > 0:
            valid_selfies_mut += 1

    print(f"原始阿司匹林 SMILES : {smiles}")
    print(f"对应 SELFIES 序列   : {asp_selfies}")
    print(f"SELFIES 词元数      : {len(sf_tokens)}")
    print(f"3 处随机突变合法率 -> SMILES: {valid_smiles_mut / n_trials:.1%} | SELFIES: {valid_selfies_mut / n_trials:.1%}")

compare_smiles_vs_selfies_robustness()
```

> **为什么在构建与诊断深度生成架构时，依然要深入剖析 SMILES 与子结构分词（SPE）？**  
> SELFIES 的形式约束可能使不使用潜变量的解码器仍取得很高的合法率，因此 Validity 不能单独诊断后验坍缩、潜空间连续性或分子多样性。SMILES 的合法率同样混合了表示、语法学习与采样协议的影响；应分别测量重构、潜变量利用、自由生成和性质变化。将 `VAE-CYC` 迁移到 SELFIES 需要重建语料和词表、调整嵌入及输出层并重新训练，还需核验语义约束、控制词元和空输出；替换分词器不能直接复用原权重，也不保证全部下游化学校验通过。

---

### 10.2.3 确定性基础分子自编码器（`BasicAutoencoder`）架构与方差守恒初始化推导

自编码器通过编码器将序列表征映射为潜向量，再由解码器重构输出。有限维瓶颈限制表征维数，但实数向量和高容量网络仍可能记忆训练样本；应通过留出集重构和生成评估检验泛化。

![图 10.2：应用于分子结构的基础自编码器核心组件与重构损失闭环](images/book_pdf/p0471_img1_oid13812.png)

> **图 10.2 核心机制解析**：输入分子 $X$ 经编码器逐层降维至潜向量瓶颈层（Latent Vector），再经解码器对称扩张还原为重构分子 $X'$。红色虚线箭头所示的**重构损失（Reconstruction Loss）** 度量 $X$ 与 $X'$ 之间的逐词元交叉熵差异，作为驱动网络学习紧凑分子表征的唯一监督信号。

#### （1）字符级分子分词器 `Vocab` 与多字符原子占位符碰撞防御
构建序列模型的第一步是将 SMILES 字符串无损转化为整数索引序列：
1. **双字符/多字符化学符号归一化（`char_map`）**：SMILES 中的卤素氯 `Cl`、溴 `Br` 以及吡咯氮 `[nH]`、显式氢 `[H]` 由多个字符构成。若直接按单字母切分，网络需额外学习 `'C'` 后跟 `'l'` 并非碳原子而是氯原子。为此，在分词前将其映射为单字符占位符：`{'Cl': 'Q', 'Br': 'W', '[nH]': 'X', '[H]': 'Y'}`，解码时执行逆替换。
   - **关键化学安全断言（`_assert_placeholders_unused`）**：在元素周期表中，`W`（钨 Tungsten）与 `Y`（钇 Yttrium）本身就是合法的过渡金属元素符号！倘若待处理分子库中包含金属有机配合物（如 `[W]` 或 `[Y]`），解码阶段逆替换会悄无声息地将钨篡改为溴 `Br`、将钇篡改为氢 `[H]`，引发静默分子结构污染。因此必须在构建词表时全库扫描，一旦发现原始字符串含有保留占位符立即显式抛出异常。
2. **四大特殊控制词元契约（固定索引 `0..3`）**：
   - `<pad>` (`0`)：填充词元，将同一批次内变长序列对齐至固定长度 `max_length`；
   - `<sos>` (`1`)：序列起始符（Start of Sequence），作为自回归解码第 0 步的触发输入；
   - `<eos>` (`2`)：序列终止符（End of Sequence），指示分子生成完毕（**工程铁律**：完整序列容量必须至少等于最长分子词元数加 2（移位输入长度则少 1），否则截断操作会切掉末尾的 `<eos>`，导致解码器在推理时永远无法学会主动停止生成！）；
   - `<unk>` (`3`)：未知词元（Out-of-Vocabulary），兜底未登录字符或用于训练期的词丢弃正则化。

#### （2）可学习词嵌入层（Embedding Layer）相比独热编码的两大数学优势
获得词元整数序列后，通过嵌入查找表 $\mathbf{E} \in \mathbb{R}^{V \times d_{\text{emb}}}$（`nn.Embedding(vocab_size, embed_dim, padding_idx=0)`）将每个离散索引 $v \in \{0, \dots, V-1\}$ 映射为连续实数向量 $\mathbf{e}_v \in \mathbb{R}^{d_{\text{emb}}}$（图 10.3）：

![图 10.3：将分子 SMILES 转换为稠密连续向量表征的三步流水线](images/book_pdf/p0477_img1_oid13938.png)

> **图 10.3 核心机制解析**：（1）分词器将输入 SMILES 拆解为含 `<sos>` 与 `<eos>` 的词元序列；（2）词表字典将每个词元映射为唯一整数 ID；（3）形状为 $30 \times 128$ 的可学习嵌入矩阵将离散 ID 转换为 128 维稠密连续向量后送入编码器。

与稀疏的**独热编码（One-Hot Encoding，$\mathbf{o}_v \in \{0,1\}^V$）** 相比，稠密词嵌入具备两项本质优势：
1. **避免显式独热张量**：查表与 $o_v^\top E$ 完全等价，参数量同为 $Vd_{\mathrm{emb}}$；索引避免构造长度 $V$ 的独热输入，但读取向量仍需 $O(d_{\mathrm{emb}})$ 工作。
2. **学习任务相关几何**：嵌入允许不同词元具有不同距离，但化学语义聚类并无保证；独热输入接一个可学习线性层也能学习同一表征。

#### （3）高倍率沙漏压缩、掩码交叉熵损失与 Kaiming 初始化方差守恒严格推导
在 `BasicAutoencoder` 中，形状为 $(B, L_{\max}, d_{\text{emb}})$ 的嵌入序列被展平为一维向量 $\mathbf{h}^{(0)} \in \mathbb{R}^{B \times (L_{\max} \cdot d_{\text{emb}})}$：
- **200:1 至 300:1 的高倍率瓶颈压缩**：当 $L_{\max} = 100, d_{\text{emb}} = 128, D = 64$ 时，展平输入包含 $12,800$ 个浮点数，经 `[512, 256]` 两级全连接层（配 `ReLU + BatchNorm1d + Dropout(0.1)`）压缩为仅 **64 个浮点数**的潜向量 $\mathbf{z}$，表征维数之比为 **$200:1$**（当 $L_{\max}=150$ 时输入为 $19,200$ 维，维数比为 **$300:1$**，模型总参数量约 $1,228.8$ 万）。
- **镜像解码与忽略填充位的序列交叉熵损失**：解码器沿 `[256, 512]` 逆向扩张并重塑为对数几率张量 $\mathbf{O} \in \mathbb{R}^{B \times L_{\max} \times V}$。在每个非填充时间步 $t$ 上，模型求解 $V$ 类分类问题，损失函数定义为屏蔽 `<pad>`（`ignore_index=0`）的平均负对数似然：
  $$\mathcal{L}_{\text{recon}}(\mathbf{O}, \mathbf{y}) = -\frac{1}{\sum_{b=1}^{B}\sum_{t=1}^{L_{\max}} \mathbb{I}(y_{b,t} \neq 0)} \sum_{b=1}^{B}\sum_{t=1}^{L_{\max}} \mathbb{I}(y_{b,t} \neq 0) \log \frac{\exp(O_{b, t, y_{b,t}})}{\sum_{v=1}^{V} \exp(O_{b, t, v})}$$
- **Kaiming（He）均匀初始化方差守恒推导**：设第 $l$ 层线性变换为 $\mathbf{u}^{(l)} = \mathbf{W}^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}$，初始偏置 $\mathbf{b}^{(l)} = \mathbf{0}$，权重 $W_{ij}^{(l)}$ 独立同分布且均值为 $0$，非线性激活为 $\mathbf{a}^{(l)} = \text{ReLU}(\mathbf{u}^{(l)}) = \max(\mathbf{0}, \mathbf{u}^{(l)})$。由于对称零均值预激活分布经 ReLU 截断负半轴后，输出二阶矩恰好减半：$\mathbb E[(a^{(l)})^2] = \frac12\mathbb E[(u^{(l)})^2]$，但 $\operatorname{Var}(a)=\mathbb E[a^2]-(\mathbb E[a])^2$ 并非简单减半。考察反向传播梯度 $\frac{\partial \mathcal{L}}{\partial \mathbf{u}^{(l-1)}} = (\mathbf{W}^{(l)})^\top \frac{\partial \mathcal{L}}{\partial \mathbf{u}^{(l)}} \odot \mathbb{I}(\mathbf{u}^{(l-1)} > 0)$，设第 $l$ 层输出维度为 $n_{\text{out}} = \text{fan\_out}$，为使相邻层反向传播梯度方差保持恒定（即 $\text{Var}\!\left(\frac{\partial \mathcal{L}}{\partial u^{(l-1)}}\right) = \text{Var}\!\left(\frac{\partial \mathcal{L}}{\partial u^{(l)}}\right)$，避免逐层衰减 $1.0 \to 0.1 \to 0.01 \to 0.001$ 导致神经元死亡或指数爆炸），必须满足：
  $$\frac{1}{2} \, n_{\text{out}} \cdot \text{Var}\!\left(W^{(l)}\right) = 1 \implies \text{Var}\!\left(W^{(l)}\right) = \frac{2}{\text{fan\_out}}$$
  对于对称均匀分布 $W \sim \mathcal{U}(-c, +c)$，其方差为 $\text{Var}(W) = \frac{1}{2c}\int_{-c}^{c} w^2 dw = \frac{c^2}{3}$。联立两式解得采样边界 $c$：
  $$\frac{c^2}{3} = \frac{2}{\text{fan\_out}} \implies c = \underbrace{\sqrt{2}}_{\text{ReLU 增益 (gain)}} \times \sqrt{\frac{3}{\text{fan\_out}}} = \sqrt{\frac{6}{\text{fan\_out}}}$$
  当 `fan_out=256` 时边界约为0.1531。上述方差传播结论使用独立性及门激活近似，只保持尺度，不把实际梯度方差固定为1；BatchNorm、Dropout、不同层宽和训练后的相关性都会改变传播。隐藏 ReLU 层使用 He 初始化，输出和潜线性头使用 Xavier；前向尺度优先时可选 `fan_in`。

下面给出完整的字符级 `Vocab`、抽象基类 `AbstractMolecularAutoencoder` 与 `BasicAutoencoder` 的自包含 PyTorch 实现：

```python
from abc import ABC, abstractmethod
from collections import Counter
from functools import wraps
import inspect
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_IDX = 0


def evaluating(fn):
    """调用期间进入 eval，退出时逐模块恢复原始状态。"""
    @wraps(fn)
    def wrapped(model, *args, **kwargs):
        modes = [(m, m.training) for m in model.modules()]
        model.eval()
        try:
            return fn(model, *args, **kwargs)
        finally:
            for module, training in modes:
                module.training = training
    return wrapped


class Vocab:
    """面向分子序列自编码器的无损字符级 SMILES 分词词表"""

    def __init__(self, smiles_list: Optional[List[str]] = None):
        self.char_map = {"Cl": "Q", "Br": "W", "[nH]": "X", "[H]": "Y"}
        self.special_tokens = ["<pad>", "<sos>", "<eos>", "<unk>"]
        self.char_to_idx: Dict[str, int] = {}
        self.idx_to_char: Dict[int, str] = {}
        self.vocab_size = 0
        self._token_counts: Counter = Counter()
        self.pad_idx, self.sos_idx, self.eos_idx, self.unk_idx = 0, 1, 2, 3
        if smiles_list:
            self.build_vocab(smiles_list)

    def _apply_substitutions(self, smiles: str, sub_map: Dict[str, str]) -> str:
        for src, dst in sub_map.items():
            smiles = smiles.replace(src, dst)
        return smiles

    def _assert_placeholders_unused(self, smiles_list: List[str]) -> None:
        """防御检查：确保原始 SMILES 不包含保留占位符（如金属钨 W、钇 Y），防止逆解码静默篡改分子"""
        placeholders = set(self.char_map.values())
        for smi in smiles_list:
            if isinstance(smi, str):
                hit = placeholders.intersection(smi)
                if hit:
                    raise ValueError(f"原始 SMILES 含有保留占位符 {hit}（样本: {smi!r}），请更换占位符或改用子结构分词器。")

    def build_vocab(self, smiles_list: List[str]) -> None:
        if not smiles_list:
            raise ValueError("构建词表的 SMILES 列表不能为空。")
        self._assert_placeholders_unused(smiles_list)
        self._token_counts.clear()
        all_chars = set()
        for smi in smiles_list:
            if isinstance(smi, str) and smi.strip():
                proc = self._apply_substitutions(smi, self.char_map)
                all_chars.update(proc)
                self._token_counts.update(proc)

        vocab_chars = self.special_tokens + sorted(all_chars)
        self.char_to_idx = {ch: idx for idx, ch in enumerate(vocab_chars)}
        self.idx_to_char = {idx: ch for ch, idx in self.char_to_idx.items()}
        self.vocab_size = len(vocab_chars)

    def encode(self, smiles: str, add_special_tokens: bool = True) -> List[int]:
        self._assert_placeholders_unused([smiles])
        proc = self._apply_substitutions(smiles, self.char_map)
        unknown = set(proc) - self.char_to_idx.keys()
        if unknown:
            raise ValueError(f"输入含词表外字符: {unknown}")
        tokens = [self.sos_idx] if add_special_tokens else []
        tokens.extend(self.char_to_idx.get(ch, self.unk_idx) for ch in proc)
        if add_special_tokens:
            tokens.append(self.eos_idx)
        return tokens

    def decode(self, tokens: List[int], skip_special_tokens: bool = True) -> str:
        chars = []
        for tok in tokens:
            if tok == self.unk_idx or tok not in self.idx_to_char:
                return ""  # 不得静默删去未知原子而构成另一种分子
            if tok == self.eos_idx:
                break
            if skip_special_tokens and tok in (self.pad_idx, self.sos_idx):
                continue
            ch = self.idx_to_char.get(tok, "")
            if ch and ch not in self.special_tokens:
                chars.append(ch)
        rev_map = {v: k for k, v in self.char_map.items()}
        return self._apply_substitutions("".join(chars), rev_map)

    def __len__(self) -> int:
        return self.vocab_size


class AbstractMolecularAutoencoder(nn.Module, ABC):
    """分子自编码器统一抽象接口，兼容确定性自编码器与循环退火变分自编码器"""

    @abstractmethod
    def encode(self, x: torch.Tensor):
        pass

    @abstractmethod
    def decode(self, *args, **kwargs) -> torch.Tensor:
        pass

    @abstractmethod
    def forward(self, *args, **kwargs):
        pass

    @abstractmethod
    def loss_function(self, *args, **kwargs) -> Dict[str, torch.Tensor]:
        pass

    @abstractmethod
    def generate_from_latent(self, z: torch.Tensor, vocab=None, **kwargs) -> List[str]:
        pass

    @torch.no_grad()
    @evaluating
    def interpolate_molecules(self, x1: torch.Tensor, x2: torch.Tensor,
                              steps: int = 10, vocab=None,
                              mode: str = "linear") -> List[List[str]]:
        """在两个输入分子的潜表示（VAE 取后验均值 mu）之间执行欧氏线性插值 (linear) 或球面线性插值 (slerp) 并逐步解码"""
        self.eval()
        if steps < 2 or mode not in {"linear", "slerp"}:
            raise ValueError("steps 须至少为 2，mode 须为 linear 或 slerp")
        enc1, enc2 = self.encode(x1), self.encode(x2)
        z1 = enc1[0] if isinstance(enc1, tuple) else enc1
        z2 = enc2[0] if isinstance(enc2, tuple) else enc2
        path = []
        for alpha in np.linspace(0.0, 1.0, steps):
            if mode == "slerp":
                # 非零且不近对跖时插值方向；其他情形明确回退线性，避免不唯一球弧。
                r1, r2 = z1.norm(dim=-1, keepdim=True), z2.norm(dim=-1, keepdim=True)
                u1, u2 = z1 / r1.clamp_min(1e-8), z2 / r2.clamp_min(1e-8)
                dot = (u1 * u2).sum(dim=-1, keepdim=True).clamp(-1, 1)
                omega = torch.acos(dot.clamp(-1 + 1e-7, 1 - 1e-7))
                direction = (torch.sin((1-alpha)*omega)*u1 + torch.sin(alpha*omega)*u2) / torch.sin(omega).clamp_min(1e-8)
                direction = F.normalize(direction, dim=-1)
                spherical = direction * ((1-alpha)*r1 + alpha*r2)
                regular = (r1 > 1e-8) & (r2 > 1e-8) & (dot > -0.9999) & (dot < 0.9999)
                z_interp = torch.where(regular, spherical, (1-alpha)*z1 + alpha*z2)
                if alpha == 0.0:
                    z_interp = z1
                elif alpha == 1.0:
                    z_interp = z2

            else:
                z_interp = (1.0 - alpha) * z1 + alpha * z2
            generation_kw = {"greedy": True} if "greedy" in inspect.signature(self.generate_from_latent).parameters else {}
            path.append(self.generate_from_latent(z_interp, vocab=vocab, **generation_kw))
        return path


class BasicAutoencoder(AbstractMolecularAutoencoder):
    """确定性全连接分子自编码器：用于验证高倍率序列重构与揭示确定性潜空间的采样失效现象"""

    def __init__(self, vocab_size: int, latent_dim: int = 64, max_length: int = 150,
                 embed_dim: int = 128, hidden_dims: Optional[List[int]] = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256]
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.max_length = max_length
        self.embed_dim = embed_dim
        self.hidden_dims = hidden_dims

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)

        # 沙漏编码器：(max_length * embed_dim) -> 512 -> 256 -> latent_dim
        enc_layers: List[nn.Module] = []
        in_dim = embed_dim * max_length
        for h_dim in hidden_dims:
            enc_layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(0.1),
            ])
            in_dim = h_dim
        enc_layers.append(nn.Linear(in_dim, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # 镜像解码器：latent_dim -> 256 -> 512 -> (max_length, vocab_size)
        dec_layers: List[nn.Module] = []
        in_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            dec_layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(0.1),
            ])
            in_dim = h_dim
        dec_layers.extend([
            nn.Linear(in_dim, vocab_size * max_length),
            nn.Unflatten(1, (max_length, vocab_size)),
        ])
        self.decoder = nn.Sequential(*dec_layers)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if module is self.encoder[-1] or module is self.decoder[-2]:
                    nn.init.xavier_uniform_(module.weight)
                else:
                    nn.init.kaiming_uniform_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.1)
                # 关键防御：nn.init.normal_ 会覆写第 0 行，必须显式将 <pad> 嵌入行重新清零！
                # 否则 padding_idx 冻结第 0 行梯度后，固定随机噪声将永久污染所有短于 max_length 的分子。
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].fill_(0.0)

    def _pad_or_truncate(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.size()
        if L > self.max_length:
            if torch.any(x[:, self.max_length:] != PAD_IDX):
                raise ValueError("序列超长，不能截断化学词元或 EOS")
            return x[:, :self.max_length]
        if L < self.max_length:
            pad = torch.full((B, self.max_length - L), PAD_IDX, dtype=torch.long, device=x.device)
            return torch.cat([x, pad], dim=1)
        return x

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self._pad_or_truncate(x)
        # 采用 .reshape() 兼容切片截断后非连续内存张量
        flat_emb = self.embedding(x).reshape(x.size(0), -1)
        return self.encoder(flat_emb)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z

    def loss_function(self, recon: torch.Tensor, target: torch.Tensor,
                      z: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        target = self._pad_or_truncate(target)
        if not torch.any(target != PAD_IDX):
            raise ValueError("目标中没有非填充词元")
        recon_loss = F.cross_entropy(
            recon.reshape(-1, self.vocab_size),
            target.reshape(-1),
            ignore_index=PAD_IDX,
        )
        with torch.no_grad():
            perplexity = torch.exp(recon_loss).clamp(max=1000.0)
        return {"loss": recon_loss, "recon_loss": recon_loss, "perplexity": perplexity}

    @torch.no_grad()
    @evaluating
    def generate_from_latent(self, z: torch.Tensor, vocab: Optional[Vocab] = None, **kwargs) -> List[str]:
        self.eval()
        logits = self.decode(z).clone()
        if vocab is not None:
            logits[..., [vocab.pad_idx, vocab.sos_idx, vocab.unk_idx]] = -torch.inf
        pred_ids = torch.argmax(logits, dim=-1)
        if vocab is None:
            return [row.cpu().tolist() for row in pred_ids]
        return [vocab.decode(ids) if vocab.eos_idx in ids else ""
                for ids in pred_ids.cpu().tolist()]
```

---

### 10.2.4 MOSES 分子生成基准八大评估指标与确定性自编码器的“孤岛困境”

#### （1）MOSES（Molecular Sets）基准数据集与八大评估指标数学定义
为客观衡量分子生成模型的综合能力，业界广泛采用 **MOSES（Molecular Sets）** 标准基准（Polykovskiy et al., 2020）：
- **数据集与适用范围**：MOSES 基于 ZINC Clean Leads 的约193.7万分子，训练集1,584,663条，随机测试集及骨架测试集各176,074条。其元素、分子量、可旋转键及其他过滤规则限定了评估分布；应以对应 MOSES 版本的数据准备脚本为准，不把示例统计范围或 SA 分数当作普适类药标准。
- **八大生成评估指标完整数学定义**：设模型采样生成 $N$ 条字符串构成集合 $G$，经 RDKit 校验合法并规范化后的分子多重集为 $G_{\text{valid}}$，去重集合为 $G_{\text{unique}} = \text{set}(G_{\text{valid}})$，训练集为 $T$，参考测试集为 $R$：
  1. **有效率（Validity $\uparrow$）**：检验模型对化学价键与序列语法的掌握率：
     $$\text{Validity}(G) = \frac{|G_{\text{valid}}|}{|G|}$$
  2. **唯一率（Uniqueness@$k$ $\uparrow$）**：取前 $k$ 个（通常取 $k = 1,000$ 或 $10,000$）合法生成分子 $G_{\text{valid}}^{(k)}$，度量不重复比例，防止模型退化为反复输出单一高频分子的“复读机”：
     $$\text{Unique@}k = \frac{|\text{set}(G_{\text{valid}}^{(k)})|}{|G_{\text{valid}}^{(k)}|}$$
     合法样本不足 $k$ 时报告实际分母，分母为零时未定义；本节代码对空生成集的0仅为接口约定。
  3. **新颖率（Novelty $\uparrow$）**：度量去重后的合法生成分子中**未曾出现在训练集 $T$ 中**的全新分子占比，检验模型是在泛化创造还是死记硬背训练集：
     $$\text{Novelty}(G_{\text{unique}}, T) = 1 - \frac{|G_{\text{unique}} \cap T|}{|G_{\text{unique}}|}$$
  4. **内部多样性（Internal Diversity, $\text{IntDiv}_p$ $\uparrow$）**：基于摩根指纹（ECFP4，半径 2，2048 位）成对 Tanimoto 相似度 $T(m_1, m_2)$ 计算生成集内部的结构分散度（标准评估取 $p=1$ 与 $p=2$）：
     $$\text{IntDiv}_p(G_{\text{valid}}) = 1 - \left( \frac{1}{|G_{\text{valid}}|^2} \sum_{m_1, m_2 \in G_{\text{valid}}} T(m_1, m_2)^p \right)^{1/p}$$
     若发生模式坍缩（Mode Collapse），生成分子彼此高度雷同，$T(m_1, m_2) \to 1 \implies \text{IntDiv}_p \to 0$。
  5. **Fréchet ChemNet 距离（FCD $\downarrow$，越低越好）**：化学生成领域的分布级黄金指标。将生成集 $G_{\text{valid}}$ 与真实参考集 $R$ 分别输入预训练多任务生物活性预测深度网络 **ChemNet**，提取倒数第二层 512 维隐激活向量，拟合多元高斯分布 $\mathcal{N}(\boldsymbol{\mu}_G, \boldsymbol{\Sigma}_G)$ 与 $\mathcal{N}(\boldsymbol{\mu}_R, \boldsymbol{\Sigma}_R)$，计算两个高斯分布之间的 2-Wasserstein（Fréchet）距离平方：
     $$\text{FCD}(G_{\text{valid}}, R) = \|\boldsymbol{\mu}_G - \boldsymbol{\mu}_R\|_2^2 + \text{Tr}\!\left(\boldsymbol{\Sigma}_G + \boldsymbol{\Sigma}_R - 2\left(\boldsymbol{\Sigma}_G \boldsymbol{\Sigma}_R\right)^{1/2}\right)$$
     FCD 能够敏锐捕捉生成分子在官能团组成、理化性质乃至隐含生物活性谱上与真实类药分子的全局分布偏差。
  6. **最近邻相似度（Similarity to a Nearest Neighbor, SNN $\uparrow$）**：计算每个生成分子在参考测试集 $R$ 中最相似分子的 ECFP4 Tanimoto 相似度均值：
     $$\text{SNN}(G_{\text{valid}}, R) = \frac{1}{|G_{\text{valid}}|} \sum_{m_G \in G_{\text{valid}}} \max_{m_R \in R} T(m_G, m_R)$$
     SNN 衡量对参考集的指纹接近程度；它本身既不证明类药性，也不能区分合理系列优化与简单复制，需与新颖率、多样性和任务收益联合报告。
  7. **BRICS 片段分布相似度（Fragment Similarity, Frag $\uparrow$）**：利用 RDKit 的 BRICS 逆合成断键规则切分分子，统计生成集与参考集内各化学片段的出现频次向量 $\mathbf{c}_{\text{frag}}(G_{\text{valid}})$ 与 $\mathbf{c}_{\text{frag}}(R)$，计算余弦相似度：
     $$\text{Frag}(G_{\text{valid}}, R) = \frac{\langle \mathbf{c}_{\text{frag}}(G_{\text{valid}}), \mathbf{c}_{\text{frag}}(R) \rangle}{\|\mathbf{c}_{\text{frag}}(G_{\text{valid}})\|_2 \cdot \|\mathbf{c}_{\text{frag}}(R)\|_2}$$
  8. **Bemis-Murcko 骨架分布相似度（Scaffold Similarity, Scaf $\uparrow$）**：剥离分子侧链保留核心环系与连接链（Bemis-Murcko Scaffolds），计算骨架频次向量 $\mathbf{c}_{\text{scaf}}(G_{\text{valid}})$ 与 $\mathbf{c}_{\text{scaf}}(R)$ 的余弦相似度：
     $$\text{Scaf}(G_{\text{valid}}, R) = \frac{\langle \mathbf{c}_{\text{scaf}}(G_{\text{valid}}), \mathbf{c}_{\text{scaf}}(R) \rangle}{\|\mathbf{c}_{\text{scaf}}(G_{\text{valid}})\|_2 \cdot \|\mathbf{c}_{\text{scaf}}(R)\|_2}$$
     在骨架留出集上计算 Scaf 可反映与该参考分布的骨架重合程度；它不是新骨架发现数、可合成性或活性外推成功率。无环骨架和重复片段的计数口径必须固定。

下面提供一套零外部文件依赖、直接基于 RDKit 与 SciPy 实现的 MOSES 核心评估指标自包含计算套件：

```python
from collections import Counter
from typing import Dict, List
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import BRICS
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator


def compute_moses_core_metrics(generated_smiles: List[str],
                               train_smiles: List[str],
                               ref_smiles: List[str]) -> Dict[str, float]:
    """计算 MOSES 风格的生成质量指标（片段/骨架统计与过滤口径须与官方实现逐项对齐后才能比较）：Validity, Uniqueness, Novelty, IntDiv1/2 (按 MOSES 标准含对角自相似项), SNN, Frag, Scaf 与零外部权重依赖的指纹高斯 Fréchet 距离替代量 (Frechet_FP_Dist；官方 FCD 需额外加载预训练 ChemNet 倒数第二层激活)"""
    gen_mols, valid_canon = [], []
    for s in generated_smiles:
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None and m.GetNumAtoms() > 0:
            gen_mols.append(m)
            valid_canon.append(Chem.MolToSmiles(m, canonical=True))

    validity = len(valid_canon) / max(1, len(generated_smiles))
    if not valid_canon:
        return {"Validity": 0.0, "Uniqueness": 0.0, "Novelty": 0.0,
                "IntDiv1": float("nan"), "IntDiv2": float("nan"), "SNN": float("nan"),
                "Frag": float("nan"), "Scaf": float("nan"), "Frechet_FP_Dist": float("nan")}

    unique_set = set(valid_canon)
    uniqueness = len(unique_set) / len(valid_canon)
    train_canon = {Chem.CanonSmiles(s) for s in train_smiles if Chem.MolFromSmiles(s) is not None}
    novelty = 1.0 - len(unique_set & train_canon) / len(unique_set)

    # 摩根指纹 (ECFP4, radius=2, 2048 bits)
    fp_gen = GetMorganGenerator(radius=2, fpSize=2048)
    gen_fps = [fp_gen.GetFingerprint(m) for m in gen_mols]
    ref_mols = [Chem.MolFromSmiles(s) for s in ref_smiles]
    ref_mols = [m for m in ref_mols if m is not None]
    ref_fps = [fp_gen.GetFingerprint(m) for m in ref_mols]
    if not ref_fps:
        raise ValueError("SNN / 分布相似度要求参考集至少包含一个有效分子")

    # IntDiv1 & IntDiv2
    sum_sim, sum_square = 0.0, 0.0
    for fp in gen_fps:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, gen_fps))
        sum_sim += sims.sum()
        sum_square += np.square(sims).sum()
    int_div1 = 1.0 - float(sum_sim / len(gen_fps)**2)
    int_div2 = 1.0 - float(np.sqrt(sum_square / len(gen_fps)**2))

    # SNN (最近邻相似度)
    snn = float(np.mean([max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps)) for fp in gen_fps]))

    # 余弦相似度辅助函数 (用于 Frag 与 Scaf)
    def cosine_counter_sim(c1: Counter, c2: Counter) -> float:
        keys = list(set(c1.keys()) | set(c2.keys()))
        if not keys:
            return 0.0
        v1 = np.array([c1[k] for k in keys], dtype=np.float64)
        v2 = np.array([c2[k] for k in keys], dtype=np.float64)
        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
        return float(np.dot(v1, v2) / denom) if denom > 0 else 0.0

    # Frag (BRICS 片段余弦相似度) & Scaf (Bemis-Murcko 骨架余弦相似度)
    frag_g = Counter(f for m in gen_mols for f in BRICS.BRICSDecompose(m))
    frag_r = Counter(f for m in ref_mols for f in BRICS.BRICSDecompose(m))
    scaf_g = Counter(MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in gen_mols)
    scaf_r = Counter(MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in ref_mols)

    # 高斯 Fréchet 距离闭式计算算子 (与 FCD 顶层 Wasserstein-2 矩阵方程完全一致)
    def frechet_gaussian_distance(feats_g: np.ndarray, feats_r: np.ndarray) -> float:
        mu_g, mu_r = np.mean(feats_g, axis=0), np.mean(feats_r, axis=0)
        cov_g = np.atleast_2d(np.cov(feats_g, rowvar=False)) + 1e-6 * np.eye(feats_g.shape[1])
        cov_r = np.atleast_2d(np.cov(feats_r, rowvar=False)) + 1e-6 * np.eye(feats_r.shape[1])
        vals, vecs = np.linalg.eigh(cov_g)
        sqrt_g = (vecs * np.sqrt(np.maximum(vals, 0))) @ vecs.T
        middle = sqrt_g @ cov_r @ sqrt_g
        trace_root = np.sqrt(np.maximum(np.linalg.eigvalsh((middle + middle.T) / 2), 0)).sum()
        value = np.sum((mu_g - mu_r)**2) + np.trace(cov_g + cov_r) - 2*trace_root
        return float(max(value, 0.0))

    fp_arr_g = np.array([fp_gen.GetFingerprintAsNumPy(m) for m in gen_mols], dtype=np.float64)
    fp_arr_r = np.array([fp_gen.GetFingerprintAsNumPy(m) for m in ref_mols], dtype=np.float64)
    frechet_fp = frechet_gaussian_distance(fp_arr_g, fp_arr_r) if len(gen_mols) > 1 and len(ref_mols) > 1 else float("nan")

    return {
        "Validity": validity, "Uniqueness": uniqueness, "Novelty": novelty,
        "IntDiv1": int_div1, "IntDiv2": int_div2, "SNN": snn,
        "Frag": cosine_counter_sim(frag_g, frag_r),
        "Scaf": cosine_counter_sim(scaf_g, scaf_r),
        "Frechet_FP_Dist": frechet_fp,
    }
```

#### （2）`BasicAutoencoder` 实验表现与“孤岛地图（Map of Isolated Islands）”本质剖析
在完整 MOSES 训练集上训练收敛的 `BasicAutoencoder`（18 个 Epoch、235,239 步梯度更新，验证集交叉熵损失降至 `0.0254`）在测试集上呈现出极其鲜明的两极分化表现：
- **重构性能优异**：单词元分类准确率 **Token Accuracy = `0.994`**，合法分子重构率 **Valid Reconstruction Rate = `0.882`（88.2%）**，Canonical SMILES 精确完全匹配率 **Exact Match Rate = `0.847`（84.7%，仅在输入与输出统一规范化为 Canonical SMILES 时具有严格拓扑等价意义）**，重构分子与原分子的平均 ECFP4 **Tanimoto 相似度 = `0.870`**。这显示该配置具有较高的经验重构能力，不能证明所有类药分子拓扑均可无损表示。
- **潜空间插值断裂**：成对分子潜向量线性插值路径上相邻解码分子的平均相似度 **Interpolation Smoothness = `0.360`**，表明已知分子连线中间充斥结构突变与非法字符。
- **先验采样与重构的分母不同。** 按这里的配置，从标准正态先验发起 1,000 次解码，归档评估没有得到有效分子。评估程序只把返回字符串的调用纳入有效率分母，空集合返回 0，并在没有合法字符串时也将唯一率记为 0。按本节 Unique@$k$ 的数学定义，合法集合为空时唯一率未定义。复核时应分别记录尝试数、返回数、有效数和不同规范结构数。

按附录的监控方法，困惑度是非填充词元平均交叉熵的指数。若每一步给正确词元的概率都为 $1/4$，平均交叉熵为 $\ln 4$，困惑度为 4。它描述给定正确前缀时下一词元的预测质量。自由生成时模型要读回自己刚生成的词元，一个早期错误会改变后续上下文。比较使用字符与子词的模型时，词元单位也随之改变；应另报每分子的结构重构率和先验采样有效率。

**为何字符重构准确率高达 99.4% 的模型，从标准正态先验采样生成有效率却是 0%？**  
根源在于确定性自编码器的纯重构目标 $\mathcal{L}_{\text{recon}}$ **仅在训练集编码点集上施加监督，而对潜空间 $\mathcal{Z} = \mathbb{R}^D$ 的经验聚合分布形态与尺度没有任何约束**：
1. **任意尺度漂移与流形空洞（Aggregate Distribution Mismatch）**：若编码器将全体训练分子映射至远离原点的若干孤立簇团（例如坐标范数在 $30 \sim 80$ 之间，或塌缩在低维曲面上），仅对这些编码点调优的解码器虽然在全空间 $\mathbb{R}^D$ 上都有数学定义，但在训练编码簇团之外的广阔空白区（“无人区 Terra Incognita”）从未接受过合法 SMILES 语法监督，一旦输入落入空白区，自回归解码极易产生未闭合括号或未配对成环数字而导致有效率骤跌（注：并非由于“有限训练点集勒贝格测度为零”本身在逻辑上推出合法率必为 $0$，而是经验编码支撑区与采样先验高概率区严重错位所致）。
2. **高维高斯分布的“肥皂泡薄壳集中定律（Gaussian Annulus / Soap-Bubble Phenomenon）”**：理解高维潜空间采样还须严格区分**点概率密度极值**与**区域概率质量分布**——对于 $D$ 维标准正态先验 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_D)$，虽然单点概率密度函数 $p(\mathbf{z}) = (2\pi)^{-D/2}\exp(-\|\mathbf{z}\|_2^2 / 2)$ 仍在原点 $\mathbf{z} = \mathbf{0}$ 处取得唯一最大值，但其平方欧氏范数服从自由度为 $D$ 的卡方分布 $\|\mathbf{z}\|_2^2 = \sum_{i=1}^D z_i^2 \sim \chi_D^2$，满足：
   $$\mathbb{E}\big[\|\mathbf{z}\|_2^2\big] = D, \qquad \mathbb{E}\big[\|\mathbf{z}\|_2\big] \approx \sqrt{D - \tfrac{1}{2}}, \qquad \text{Std}\big(\|\mathbf{z}\|_2\big) \approx \frac{1}{\sqrt{2}} \approx 0.707$$
   由于 $D$ 维球壳体积元正比于 $r^{D-1}\,\mathrm{d}r$，当 $D = 64$ 时，几乎全部先验采样概率质量都高度集中在半径 **$\|\mathbf{z}\|_2 \approx \sqrt{64} = 8.0 \pm 1.4$** 的极薄超球面壳层上，而靠近原点的小球 $\|\mathbf{z}\|_2 \le 2$ 内的概率质量不足 $10^{-15}$！因此，唯有通过显式分布正则化（如变分自编码器 VAE 的先验 KL 约束、最大均值差异的水准对齐 WAE，或对抗自编码器 AAE）将训练分子的后验概率云平滑铺满标准正态先验的典型高概率壳层，先验随机采样才能稳定生成合法新分子。

---

## 10.3 创造连续化学宇宙：变分自编码器（VAE）、ELBO 严格推导与循环退火

### 10.3.1 核心范式跃迁：从确定性孤立坐标点到重叠高斯概率云

VAE 保留了编码器—瓶颈潜空间—解码器的主体拓扑，但对**编码输出形态**与**训练损失函数**实施了两项根本性改造（图 10.4）：

![图 10.4：变分自编码器（VAE）的概率编码器、重参数化采样与双目标损失架构](images/book_pdf/p0929_img1_oid29421.png)

> **图 10.4 核心机制解析**：编码器预测对角高斯参数，训练通过重参数化样本优化期望重构和 KL。它鼓励后验采样点可重构，并在信息保留与先验匹配间折中，不保证整片邻域解码相同或消灭全部无效区域。

#### 实证视觉对比：343 条含药理词干标注获批药物记录的二维潜空间流形
将 343 条带有通用名药理词干标注（对应去盐归并后的 242 个唯一活性母体分子，涵盖 `-tinib` 激酶抑制剂、`-olol` $\beta$-受体阻滞剂、`-cillin` 青霉素类等家族）的获批药物制剂记录分别编码至二维潜空间（$D=2$），直观展现了确定性自编码器与循环退火变分自编码器（`VAE-CYC`）的流形组织天壤之别（图 10.5、图 10.6 与图 10.7）：

![图 10.5：343 个 FDA 获批药物（按 USAN 药理词干着色）在 BasicAutoencoder（左）与 VAE-CYC（右）二维潜空间中的分布对比](images/book_pdf/p0930_img1_oid29444.png)

![图 10.6：FDA 获批药物在潜空间中的 USAN 词干聚类与平滑流形分布](images/repo_figures/figures/ch10/publication_fda_latents.png)

![图 10.7：分子潜空间全局连续密度与性质平滑过渡分布](images/repo_figures/figures/ch10/publication_latent_space.png)

> **图 10.5–图 10.7 核心流形对比解析**：  
> - **确定性 `BasicAutoencoder`**：此图显示这组编码的尺度和类别混合情况，不能只凭二维散点断言所有插值均失败。
> - **概率化 `VAE-CYC`**：此图显示部分样本更集中且出现类别聚集。高斯支撑是整个欧氏空间而非 $[-3,3]^2$；后验均值散点或其 KDE 也不等于聚合后验或全空间有效率，不能证明 RL 的策略收益。

---

### 10.3.2 变分推断核心数学：证据下界（ELBO）双路径推导与对角高斯闭式 KL 散度积分推导

#### （1）证据下界（Evidence Lower Bound, ELBO）双路径严格推导
设潜变量生成过程为：先从先验分布采样 $\mathbf{z} \sim p(\mathbf{z})$，再由解码器条件分布生成分子 $\mathbf{x} \sim p_\theta(\mathbf{x}\mid\mathbf{z})$。最大似然估计要求最大化观测分子 $\mathbf{x}$ 的对数边际似然（对数证据 Log Evidence）：
$$\log p_\theta(\mathbf{x}) = \log \int_{\mathcal{Z}} p_\theta(\mathbf{x}, \mathbf{z}) \, d\mathbf{z} = \log \int_{\mathcal{Z}} p_\theta(\mathbf{x}\mid\mathbf{z}) p(\mathbf{z}) \, d\mathbf{z}$$
由于解码器 $p_\theta(\mathbf{x}\mid\mathbf{z})$ 是高度非线性的深度神经网络，上述关于 $\mathbf{z} \in \mathbb{R}^D$ 的高维积分无闭式解析解（Intractable），亦导致真实后验分布 $p_\theta(\mathbf{z}\mid\mathbf{x}) = \frac{p_\theta(\mathbf{x}\mid\mathbf{z})p(\mathbf{z})}{p_\theta(\mathbf{x})}$ 不可直接计算。变分推断引入由编码器参数化的**可计算近似后验分布 $q_\phi(\mathbf{z}\mid\mathbf{x})$** 来逼近真实后验 $p_\theta(\mathbf{z}\mid\mathbf{x})$：

- **路径一：精确对数证据恒等分解（揭示变分近似间隙）**  
  由于 $\log p_\theta(\mathbf{x})$ 不依赖于积分变量 $\mathbf{z}$，且 $\int_{\mathcal{Z}} q_\phi(\mathbf{z}\mid\mathbf{x}) d\mathbf{z} = 1$，结合条件概率乘法公式 $p_\theta(\mathbf{x}, \mathbf{z}) = p_\theta(\mathbf{z}\mid\mathbf{x}) p_\theta(\mathbf{x})$ 可得精确恒等式：
  $$\begin{aligned}
  \log p_\theta(\mathbf{x}) &= \int_{\mathcal{Z}} q_\phi(\mathbf{z}\mid\mathbf{x}) \log p_\theta(\mathbf{x}) \, d\mathbf{z} = \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}\!\left[\log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{p_\theta(\mathbf{z}\mid\mathbf{x})}\right] \\
  &= \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}\!\left[\log \left(\frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})} \cdot \frac{q_\phi(\mathbf{z}\mid\mathbf{x})}{p_\theta(\mathbf{z}\mid\mathbf{x})}\right)\right] \\
  &= \underbrace{\mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}\!\left[\log \frac{p_\theta(\mathbf{x}\mid\mathbf{z}) p(\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\right]}_{\mathcal{L}_{\text{ELBO}}(\theta, \phi; \mathbf{x})} + \underbrace{D_{\text{KL}}\!\left(q_\phi(\mathbf{z}\mid\mathbf{x}) \parallel p_\theta(\mathbf{z}\mid\mathbf{x})\right)}_{\ge \, 0 \text{（Gibbs 不等式保证非负）}}
  \end{aligned}$$
  该恒等式深刻揭示了两层含义：第一，由于真实后验 KL 散度恒非负，$\mathcal{L}_{\text{ELBO}}(\theta, \phi; \mathbf{x})$ 是 $\log p_\theta(\mathbf{x})$ 的下界（当且仅当 $q_\phi(\mathbf{z}\mid\mathbf{x}) = p_\theta(\mathbf{z}\mid\mathbf{x})$ 时等号成立）；第二，对编码器参数 $\phi$ 最大化 $\mathcal{L}_{\text{ELBO}}$（此时左侧 $\log p_\theta(\mathbf{x})$ 关于 $\phi$ 为常数），等价于最小化近似后验与真实后验之间的 KL 散度 $D_{\text{KL}}(q_\phi(\mathbf{z}\mid\mathbf{x}) \parallel p_\theta(\mathbf{z}\mid\mathbf{x}))$！

- **路径二：严格凹函数 Jensen 不等式推导（拆解可计算重构项与先验正则项）**  
  利用对数函数 $\log(\cdot)$ 的严格凹性，直接应用 Jensen 不等式 $\log \mathbb{E}_{q}[Y] \ge \mathbb{E}_{q}[\log Y]$：
  $$\begin{aligned}
  \log p_\theta(\mathbf{x}) &= \log \int_{\mathcal{Z}} q_\phi(\mathbf{z}\mid\mathbf{x}) \frac{p_\theta(\mathbf{x}\mid\mathbf{z}) p(\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})} \, d\mathbf{z} \\
  &\ge \int_{\mathcal{Z}} q_\phi(\mathbf{z}\mid\mathbf{x}) \log \frac{p_\theta(\mathbf{x}\mid\mathbf{z}) p(\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})} \, d\mathbf{z} \\
  &= \underbrace{\mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}\!\left[\log p_\theta(\mathbf{x}\mid\mathbf{z})\right]}_{\text{期望重构对数似然}} - \underbrace{D_{\text{KL}}\!\left(q_\phi(\mathbf{z}\mid\mathbf{x}) \parallel p(\mathbf{z})\right)}_{\text{近似后验与先验的 KL 散度}} \triangleq \mathcal{L}_{\text{ELBO}}(\theta, \phi; \mathbf{x})
  \end{aligned}$$

在神经网络训练中，我们将最大化 ELBO 转化为**最小化带权负 ELBO**（即引入平衡系数 $\beta_t \ge 0$ 的广义 $\beta$-VAE 目标）：
$$\mathcal{L}_{\text{VAE}}(\theta, \phi; \mathbf{x}, t) = \underbrace{-\mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}\!\left[\log p_\theta(\mathbf{x}\mid\mathbf{z})\right]}_{\mathcal{L}_{\text{recon}}\text{（序列交叉熵重构损失）}} + \beta_t \, \underbrace{D_{\text{KL}}\!\left(q_\phi(\mathbf{z}\mid\mathbf{x}) \parallel p(\mathbf{z})\right)}_{\mathcal{L}_{\text{KL}}\text{（潜空间分布正则化项）}}$$
> **损失归一化**：序列求和后按分子平均的重构损失与逐分子 KL 都以 nats/molecule 计，标准负 ELBO 对应 $\beta=1$。若交叉熵改为所有非填充词元的平均，批内 $\bar L=N_{\mathrm{tokens}}/B$，则 $L_{\mathrm{token}}+\beta_{\mathrm{code}}K=(L_{\mathrm{seq}}+\bar L\beta_{\mathrm{code}}K)/\bar L$。这是批内换算；变长批次使有效权重变化，不能推出某个固定的“必须使用”权重区间。$\beta\ne1$ 及 Free Bits 修改后一般不再是标准 ELBO。

#### （2）对角高斯分布闭式 KL 散度的逐项积分严格推导
首先推导一般性结论：设两个 $D$ 维对角协方差高斯分布分别为 $q(\mathbf{z}) = \prod_{i=1}^D \mathcal{N}(z_i; \mu_{1,i}, \sigma_{1,i}^2)$ 与 $p(\mathbf{z}) = \prod_{i=1}^D \mathcal{N}(z_i; \mu_{2,i}, \sigma_{2,i}^2)$。因各分量相互独立，联合分布对数比等于各分量对数比之和，且边缘密度积分为 $1$，故多维 KL 散度精确分解为 $D$ 个一维高斯 KL 散度之和。对于第 $i$ 维（简记 $q_i = \mathcal{N}(\mu_1, \sigma_1^2), p_i = \mathcal{N}(\mu_2, \sigma_2^2)$），利用二阶中心矩性质 $\mathbb{E}_{q_i}[(z - \mu_1)^2] = \sigma_1^2$ 以及展开式 $\mathbb{E}_{q_i}[(z - \mu_2)^2] = \mathbb{E}_{q_i}[(z - \mu_1 + \mu_1 - \mu_2)^2] = \sigma_1^2 + (\mu_1 - \mu_2)^2$：
$$\begin{aligned}
D_{\text{KL}}(q_i \parallel p_i) &= \int_{-\infty}^{+\infty} q_i(z) \left[ \log \left(\frac{1}{\sqrt{2\pi\sigma_1^2}} \exp\!\left(-\frac{(z-\mu_1)^2}{2\sigma_1^2}\right)\right) - \log \left(\frac{1}{\sqrt{2\pi\sigma_2^2}} \exp\!\left(-\frac{(z-\mu_2)^2}{2\sigma_2^2}\right)\right) \right] dz \\
&= \frac{1}{2}\log\frac{\sigma_2^2}{\sigma_1^2} - \frac{1}{2\sigma_1^2}\mathbb{E}_{q_i}\!\left[(z-\mu_1)^2\right] + \frac{1}{2\sigma_2^2}\mathbb{E}_{q_i}\!\left[(z-\mu_2)^2\right] \\
&= \frac{1}{2}\left( \log\frac{\sigma_2^2}{\sigma_1^2} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{\sigma_2^2} - 1 \right)
\end{aligned}$$
现将标准正态先验 $\mu_{2,i} = 0, \sigma_{2,i}^2 = 1$ 与编码器预测后验 $\mu_{1,i} = \mu_i, \sigma_{1,i}^2 = \sigma_i^2$ 代入并对全部 $D$ 维求和，记网络直接输出的无约束对数方差为 $\text{logvar}_i \triangleq \log(\sigma_i^2) \in (-\infty, +\infty)$（从而 $\sigma_i^2 = \exp(\text{logvar}_i) > 0$），即得无需蒙特卡洛抽样、零方差的**闭式解析解**：
$$D_{\text{KL}}\!\left(\mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2)) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I})\right) = \frac{1}{2}\sum_{i=1}^{D} \left(\sigma_i^2 + \mu_i^2 - \log(\sigma_i^2) - 1\right) = -\frac{1}{2}\sum_{i=1}^{D} \left(1 + \text{logvar}_i - \mu_i^2 - \exp(\text{logvar}_i)\right)$$

**闭式公式四项的几何力学分工**：
1. **二次向心势 $\frac{1}{2}\mu_i^2$**：等价于对潜均值施加 $L_2$ 正则引力，阻止编码器将不同分子的后验中心推向无穷远处以逃避邻域重叠，把整张化学地图锚定在原点附近；
2. **对数排斥势 $-\frac{1}{2}\log(\sigma_i^2)$**：当编码器企图将概率云压缩为确定性单点（$\sigma_i^2 \to 0^+$）退化回基础自编码器时，$-\log(\sigma_i^2) \to +\infty$ 产生无穷大排斥惩罚，强制赋予每个分子非零的邻域体积；
3. **方差约束项 $\frac{1}{2}\sigma_i^2$**：防止不确定性云团无界膨胀；标量函数 $g(v) = v - \log v - 1$ 在 $(0, +\infty)$ 上严格凸，$g'(v) = 1 - \frac{1}{v} = 0 \iff v = \sigma_i^2 = 1$ 为唯一全局极小点；
4. **常数校准项 $-\frac{1}{2}$**：确保当且仅当 $\mu_i = 0$ 且 $\sigma_i^2 = 1$ 时，$D_{\text{KL}} = 0$。

#### （3）KL 散度的非对称方向性：变分间隙的反向 KL 本质与模态寻优 vs. 模态覆盖机理
KL 散度不满足交换律：$D_{\text{KL}}(Q \parallel P) \neq D_{\text{KL}}(P \parallel Q)$。在 VAE 中需同时看清两层 KL 关系：第一，ELBO 路径一恒等式 $\log p_\theta(\mathbf{x}) = \mathcal{L}_{\text{ELBO}} + D_{\text{KL}}(q_\phi(\mathbf{z}\mid\mathbf{x}) \parallel p_\theta(\mathbf{z}\mid\mathbf{x}))$ 决定了变分推断对编码器 $\phi$ 的优化等价于用受限单峰对角高斯族 $Q = q_\phi(\mathbf{z}\mid\mathbf{x})$ 在**反向 KL（Reverse / Exclusive KL）** 意义下逼近可能复杂多峰的真实后验 $P = p_\theta(\mathbf{z}\mid\mathbf{x})$；第二，ELBO 路径二拆分出的正则项则是 $D_{\text{KL}}(q_\phi(\mathbf{z}\mid\mathbf{x}) \parallel p(\mathbf{z}))$（若无重构项单独最小化任一方向的后验—先验 KL，全局极小点均为 $q = p$；加入重构项后才形成信息保留与先验紧凑性的折中）。

当用受限单峰分布族 $G(\mathbf{z})$ 去逼近多峰目标分布 $M(\mathbf{z})$ 时，两个方向的被积函数权重点展现出截然相反的几何偏好：
1. **反向 KL（Reverse KL，$D_{\text{KL}}(G \parallel M) = \int G(\mathbf{z})\log\frac{G(\mathbf{z})}{M(\mathbf{z})}\,\mathrm{d}\mathbf{z}$ —— 零强制 / 模态寻优 Mode-Seeking）**：期望关于近似分布 $G(\mathbf{z})$ 求取。凡是目标密度极低（$M(\mathbf{z}) \to 0^+$）而近似分布赋予显著质量（$G(\mathbf{z}) > 0$）的区域，$\log\frac{G(\mathbf{z})}{M(\mathbf{z})} \to +\infty$ 会施加严厉惩罚，迫使单峰 $G(\mathbf{z})$ 收缩锁定到多峰目标的某一个高密度主峰内部（“宁缺毋滥”的零强制性 Zero-Forcing；注：高斯分布本身在 $\mathbb{R}^D$ 上处处严格为正，收缩体现为方差减小而非有限球硬截断）；
2. **前向 KL（Forward / Inclusive KL，$D_{\text{KL}}(M \parallel G) = \int M(\mathbf{z})\log\frac{M(\mathbf{z})}{G(\mathbf{z})}\,\mathrm{d}\mathbf{z}$ —— 零规避 / 模态覆盖 Mass-Covering，等价于最大似然估计）**：期望关于真实分布 $M(\mathbf{z})$ 求取。凡是真实分布存在样本质量（$M(\mathbf{z}) > 0$）的地方，近似分布绝不敢趋近于零（否则 $\log\frac{M(\mathbf{z})}{G(\mathbf{z})} \to +\infty$），迫使单峰 $G(\mathbf{z})$ 拉宽方差横跨所有峰以覆盖全部概率质量，代价是在两峰之间的低密度山谷处也铺上了较高的概率密度（下方代码用设定的窄/宽单峰高斯与三峰混合高斯直观图解这两类形状特征）。

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


def plot_kl_asymmetry():
    """可视化对比反向 KL（模态寻优 Mode-Seeking）与前向 KL（模态覆盖 Mode-Covering）的惩罚分布机理"""
    z = np.linspace(-8.0, 8.0, 1000)
    # 构造三峰混合高斯作为多模态参考分布 M(z)，单峰高斯作为近似分布 G(z)
    m_dist = (stats.norm.pdf(z, -4.0, 0.8) + stats.norm.pdf(z, 0.0, 0.8) + stats.norm.pdf(z, 4.0, 0.8)) / 3.0
    g_seeking = stats.norm.pdf(z, 0.0, 0.8)    # 手工设定较窄高斯示意局部模式；尾部仍有正密度，并非优化结果
    g_covering = stats.norm.pdf(z, 0.0, 3.5)   # 手工设定较宽高斯示意模式覆盖；低目标密度不等于非法分子

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    configs = [
        (axes[0], g_seeking, "反向 KL: D_KL(G || M) — 模态寻优 (Mode-Seeking)"),
        (axes[1], g_covering, "前向 KL: D_KL(M || G) — 模态覆盖 (Mode-Covering)"),
    ]
    for ax, g_pdf, title in configs:
        ax.fill_between(z, m_dist, alpha=0.3, color="#6C8EBF", label="多模态目标分布 M(z)")
        ax.fill_between(z, g_pdf, alpha=0.3, color="#A20025", label="单峰高斯近似 G(z)")
        ax.plot(z, m_dist, color="#6C8EBF", lw=2)
        ax.plot(z, g_pdf, color="#A20025", lw=2)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("潜空间坐标 z")
        ax.set_ylabel("概率密度")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig
```

---

### 10.3.3 重参数化技巧（Reparameterization Trick）：打通随机采样节点的反向传播

在计算期望重构损失 $\mathcal{L}_{\text{recon}}(\theta, \phi) = -\mathbb{E}_{\mathbf{z} \sim q_\phi(\mathbf{z}\mid\mathbf{x})}[\log p_\theta(\mathbf{x}\mid\mathbf{z})]$ 时，关于解码器参数 $\theta$ 的梯度可直接交换积分与求导号；但关于编码器参数 $\phi$ 的梯度 $\nabla_\phi \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}[f(\mathbf{z})]$ 却面临积分分布本身依赖 $\phi$ 的难题：
- **普通 sample 与梯度估计**：分布对象的 `sample()` 通常不保留路径梯度；重参数化的 `rsample()` 可以保留。score-function 估计器仍有效，但常有更高方差，可用基线等降方差，不能断言几乎无法收敛。
- **重参数化路径导数变换（Pathwise Derivative Estimator）**：利用高斯分布的位置-尺度平移不变性，将随机源抽离为计算图旁路的**无参数标准正态噪声输入 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$**，把潜变量 $\mathbf{z}$ 改写为关于 $(\boldsymbol{\mu}, \text{logvar})$ 的确定性光滑仿射映射：
  $$\boldsymbol{\sigma} = \exp\!\left(\frac{1}{2}\text{logvar}\right), \qquad \mathbf{z}(\phi, \boldsymbol{\epsilon}) = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
  此时根据变量替换定理，$\nabla_\phi \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}[f(\mathbf{z})] = \mathbb{E}_{\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})}[\nabla_\phi f(\mathbf{z}(\phi, \boldsymbol{\epsilon}))]$。对于单次前向采样固定的 $\boldsymbol{\epsilon}$，链式法则梯度畅通无阻：
  $$\frac{\partial \mathcal{L}_{\text{recon}}}{\partial \boldsymbol{\mu}} = \frac{\partial \mathcal{L}_{\text{recon}}}{\partial \mathbf{z}}, \qquad \frac{\partial \mathcal{L}_{\text{recon}}}{\partial (\text{logvar})} = \frac{\partial \mathcal{L}_{\text{recon}}}{\partial \mathbf{z}} \odot \left(\frac{1}{2}\exp\!\left(\frac{1}{2}\text{logvar}\right) \odot \boldsymbol{\epsilon}\right)$$
- **训练期与推理期的双模切换规范**：在训练模式（`model.train()`）下启用带噪采样 $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\boldsymbol{\epsilon}$ 以强迫解码器学习邻域一致性；而在重构评测、分子编码分析与潜空间线性插值模式（`model.eval()`）下，直接返回近似对角高斯后验的确定性均值（也是该高斯的模态，但不是真实后验 MAP） $\mathbf{z} = \boldsymbol{\mu}$，消除随机采样抖动，确保表征可复现且精确指向分子概率云的核心。

---

### 10.3.4 序列 VAE 的头号病灶：后验坍缩（Posterior Collapse）、循环 KL 退火与自由比特

#### （1）后验坍缩（Posterior Collapse / KL Vanishing）的互信息机理
将数据集上的平均 KL 正则项做期望分解（Hoffman & Johnson ELBO Surgery 恒等式），记聚合后验为 $q_\phi(\mathbf{z}) = \mathbb{E}_{p_{\text{data}}(\mathbf{x})}[q_\phi(\mathbf{z}\mid\mathbf{x})]$，则：
$$\mathbb{E}_{p_{\text{data}}(\mathbf{x})}\!\left[D_{\text{KL}}\!\left(q_\phi(\mathbf{z}\mid\mathbf{x}) \parallel p(\mathbf{z})\right)\right] = \underbrace{I_q(\mathbf{x}; \mathbf{z})}_{\text{输入分子与潜变量的互信息}} + \underbrace{D_{\text{KL}}\!\left(q_\phi(\mathbf{z}) \parallel p(\mathbf{z})\right)}_{\text{聚合后验与先验的边缘匹配度}}$$
可见，最小化 $\beta D_{\text{KL}}(q_\phi(\mathbf{z}\mid\mathbf{x}) \parallel p(\mathbf{z}))$ 在拉近聚合后验与先验的同时，**也在显式惩罚输入分子 $\mathbf{x}$ 与潜变量 $\mathbf{z}$ 之间的互信息 $I_q(\mathbf{x}; \mathbf{z})$**！当解码器是高容量的自回归序列网络（如深层 GRU）时，这一张力在训练早期极易诱发灾难性的**后验坍缩**：
1. **早期梯度失衡**：训练刚启动时，编码器随机初始化，$\mathbf{z}$ 尚未编码有效化学结构；而将 KL 散度降为零却有一条毫无阻力的捷径——编码器对一切分子统一输出 $\boldsymbol{\mu}(\mathbf{x}) \equiv \mathbf{0}, \text{logvar}(\mathbf{x}) \equiv \mathbf{0}$，瞬间拿到 $\mathcal{L}_{\text{KL}} = 0$。
2. **强自回归解码器的旁路捷径**：在教师强制训练下，自回归解码器每步都能直接读取真实的上一时刻词元 $x_{t-1}$。解码器发现仅靠局部 $n$-gram 自回归历史 $p_\theta(x_t \mid x_{<t})$ 就能将重构损失降到较低水平，而读取含噪的 $\mathbf{z}$ 反而干扰预测，于是将通往 $\mathbf{z}$ 的权重全部压零。
3. **锁死局部陷阱**：一旦解码器切断对 $\mathbf{z}$ 的依赖，$\frac{\partial \mathcal{L}_{\text{recon}}}{\partial \mathbf{z}} \approx \mathbf{0}$，编码器彻底失去把化学信息重新写入 $\mathbf{z}$ 的重构梯度动力，最终定格在 $q_\phi(\mathbf{z}\mid\mathbf{x}) \equiv \mathcal{N}(\mathbf{0}, \mathbf{I})$ 且 $I_q(\mathbf{x}; \mathbf{z}) = 0$ 的死锁状态——潜空间沦为与生成分子毫无关联的摆设。

#### （2）循环 KL 退火（Cyclical KL Annealing —— `VAE-CYC` 核心调度机制）
单调 warm-up 与循环退火均为可比较的训练策略，没有前者必失败、后者必成功的保证。令 $T_{\mathrm{total}}=E_{\max}\,\mathrm{len}(\mathrm{train\_loader})$，周期长度 $L_c=\lfloor T_{\mathrm{total}}/M\rfloor\ge1$，相位 $\tau_t=((t-1)\bmod L_c)/L_c$，爬坡比例 $R\in(0,1]$，则调度为：
$$\beta_t = \begin{cases} \dfrac{\tau_t}{R} \, \beta_{\max}, & 0 \le \tau_t \le R \quad \text{（线性递增探索期：优先打磨重构与特征注入）} \\[8pt] \beta_{\max}, & R < \tau_t < 1 \quad \text{（恒定高位平台期：收紧流形连续性与先验对齐）} \end{cases}$$

**渐进式热启动打磨机理（Iterative Warm-Start Refinement）**：
- **第 1 周期**：$\beta_t$ 从 $0$ 起步，模型作为无约束自编码器率先打通 $\mathbf{x} \to \mathbf{z} \to \hat{\mathbf{x}}$ 信息通路，随后的平台期首次将点云聚拢为粗粒度连续流形；
- **后续周期**：重置权重会重新减弱 KL 压缩，但沿用的潜空间质量取决于前期训练；循环次数需通过独立验证确定，不能保证高互信息与平滑性同时改善。

#### （3）自由比特（Free Bits）逐维保底截断与实时坍缩监控指标
1. **Free Bits 逐维信息免税阈值**：为防止潜空间中部分维度在平台期被单独压零，引入自由比特阈值 $\lambda_{\text{fb}} > 0$（如 $\lambda_{\text{fb}} \in [0.1, 0.25]$ nats）。先沿批次维度 $B$ 求第 $i$ 个潜分量的平均 KL 散度 $\bar{k}_i = \frac{1}{B}\sum_{b=1}^B D_{\text{KL}}(q_\phi(z_i\mid\mathbf{x}^{(b)}) \parallel \mathcal{N}(0,1))$，再施加铰链下界截断：
   $$\mathcal{L}_{\text{KL}}^{\text{FB}} = \sum_{i=1}^{D} \max\!\left(\lambda_{\text{fb}}, \; \bar{k}_i\right)$$
   当第 $i$ 维平均 KL 跌破 $\lambda_{\text{fb}}$ 时，$\max(\lambda_{\text{fb}}, \bar{k}_i) \equiv \lambda_{\text{fb}}$ 对模型参数的次梯度精确为 **$0$**，优化器立即停止继续压缩该维度，使该维度在阈值以下不再受到 KL 项的压缩梯度；它并不强制实际 KL 或互信息大于该阈值。
2. **训练动态健康度三大监控指标**：
   - **序列困惑度**：$\mathrm{PPL}=\exp(L_{\mathrm{token}})$，在相同分词及前缀评估协议下比较。它可能随 KL 调度变化，但反相震荡既非必要也非充分的健康信号；坍缩诊断需检查原始 KL、后验均值变异和打乱/替换潜变量后的性能变化。
   - **每维平均 KL（`kl_per_dim`）**：$\frac{1}{B \cdot D}\sum_{b=1}^B \sum_{i=1}^D D_{\text{KL}, b, i}$，消除潜空间维度 $D$ 缩放影响；
   - **活跃维度数（Active Units vs. KL-Active Dimensions 双指标核查）**：工程上常统计满足 $\bar{k}_i > \lambda_{\text{fb}}$ 的 **KL 超阈值维度数（`kl_active_dims`）** $\sum_{i=1}^D \mathbb{I}(\bar{k}_i > \lambda_{\text{fb}})$；但需警惕一种隐蔽退化——若编码器对所有分子输出非零常数偏移 $\mu_i(\mathbf{x}) \equiv c \neq 0$，虽然 $\bar{k}_i \ge \frac{1}{2}c^2 > \lambda_{\text{fb}}$，该维度携带的分子互信息仍为零！因此必须联合监控 Burda 等人定义的标准**后验均值方差活跃单元数（`au_active_units`）**：
     $$\text{AU} = \sum_{i=1}^{D} \mathbb{I}\!\left(\text{Var}_{\mathbf{x} \sim p_{\text{data}}}\!\bigl(\mu_{\phi, i}(\mathbf{x})\bigr) > \delta\right) \qquad (\text{标准阈值 } \delta = 0.01)$$
     AU 的阈值依赖坐标尺度和估计样本量；没有“超过50%才编码信息”的通用标准。单批 AU 也不是全验证集 AU，应额外在固定留出集汇总。

---

## 10.4 序列分子结构深度建模：RNN、BPTT、GRU、Seq2Seq 潜拼接与 SPE 子结构分词

VAE 引入概率潜变量和先验匹配，但不会自动解决连续性。展平 MLP 保留绝对位置，缺少的是序列参数共享及变长归纳偏置，并非丢失顺序信息。

在化学表征中，线性顺序直接决定共价拓扑：乙醇 `CCO`（$\text{CH}_3\text{CH}_2\text{OH}$，液态质子性溶剂）与二甲醚 `COC`（$\text{CH}_3\text{OCH}_3$，常温气态醚）包含完全相同的原子集合（2 个碳、1 个氧、6 个隐式氢），仅因原子排列顺序不同便构成理化性质迥异的构造异构体。展平 MLP 对每个绝对坐标位置分配独立权重，既缺乏平移不变性，难以自然适配任意长度分子，学习跨位置成环与括号关系往往需要更多数据和参数。为此，`VAE-CYC` 采用专门面向序列结构设计的**门控循环神经网络（GRU）** 重构编码器与解码器。

---

> **Free Bits 与互信息**：$\mathbb E_x D_{\mathrm{KL}}(q(z\mid x)\Vert p(z))=I_q(X;Z)+D_{\mathrm{KL}}(q(z)\Vert p(z))$。因此非零平均 KL 也不必代表编码了输入信息；例如所有输入共享同一偏移高斯时互信息仍为零。Free Bits 中的 `max(KL, floor)` 给损失设下限，不给真实 KL 设下限，应同时检查跨样本后验均值方差、改变潜变量后的生成差异和重构退化。

### 10.4.1 循环神经网络（RNN）的序列记忆机制与时间展开

循环神经网络（Recurrent Neural Network, RNN）在每个时间步 $t \in \{1, \dots, T\}$ 维护一个动态更新的**隐藏状态向量（Hidden State, $\mathbf{h}_t \in \mathbb{R}^{d_h}$）** 作为内部工作记忆（图 10.8）。以解析乙酸 `"CC(=O)O"` 为例：网络读取首字符 `'C'` 记录主链起点；读取第二个 `'C'` 建立碳碳单键上下文；遇到 `'('` 与 `'='` 获知从二号碳引出双键支链；读取 `'O'` 与 `')'` 完成羰基支链闭合并回归二号碳主干；最终读取末尾 `'O'` 时，依托 $\mathbf{h}_{t-1}$ 累积的完整前缀状态，准确判定该氧原子是以单键连接在二号碳上的羧羟基氧。

![图 10.8：循环神经网络处理咖啡因分子 SMILES 序列的折叠视图（左）与按时间步展开视图（右）](images/book_pdf/p0491_img1_oid14375.png)

> **图 10.8 核心机制解析**：左侧为带自反馈环的折叠视图（Rolled View）；右侧为沿序列长度 $T$ 展开的计算图（Unrolled View）。展开后的 RNN 等价于一个深度为 $T$ 层的神经网络，但**所有时间步严格共享同一组参数矩阵 $(\mathbf{W}_{xh}, \mathbf{W}_{hh}, \mathbf{W}_{hy})$**。每一步循环单元融合当前词元输入 $\mathbf{x}_t$ 与上一步记忆 $\mathbf{h}_{t-1}$，输出当前预测 $\mathbf{y}_t$ 并将更新后的记忆 $\mathbf{h}_t$ 传递至下一时刻。

![图 10.9：单步简单 RNN 单元的内部仿射变换与非线性激活结构](images/book_pdf/p0494_img1_oid14460.png)

> **图 10.9 核心机制解析**：在单个时间步内，简单 RNN 单元对当前词嵌入 $\mathbf{x}_t \in \mathbb{R}^{d_x}$ 与前序隐状态 $\mathbf{h}_{t-1} \in \mathbb{R}^{d_h}$ 执行仿射组合并施加双曲正切非线性激活 $\tanh(\cdot)$，将状态值严格约束在 $(-1, 1)$ 区间内：
> $$\mathbf{h}_t = \tanh\!\left(\mathbf{W}_{xh}\mathbf{x}_t + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h\right), \qquad \mathbf{y}_t = \mathbf{W}_{hy}\mathbf{h}_t + \mathbf{b}_y$$
> 作为**分子编码器**时，遍历完整条序列后的末端隐状态 $\mathbf{h}_T$ 浓缩了整张分子图的全局摘要；作为**自回归解码器**时，由潜向量初始化 $\mathbf{h}_0$ 并从起始符 `<sos>` 出发逐步预测下一词元直至输出 `<eos>`。

---

### 10.4.2 BPTT 梯度消失与爆炸的严格雅可比谱分析与门控循环单元（GRU）

#### （1）随时间反向传播（BPTT）的雅可比矩阵连乘与长程化学语法失忆
在解析 `CC(C)CC(=O)NC1=CC=C(C=C1)O` 时，网络须关联相隔多个词元的两次环标记 `1`；具体位置随分词改变。该结构是酰胺示例，不应误标为布洛芬酰胺。

设序列末端第 $T$ 步的损失分量为 $\mathcal{L}_T$，考察其对早期第 $t$ 步隐状态 $\mathbf{h}_t$（$t \ll T$）的反向传播梯度。由多元微积分链式法则，梯度需连续右乘 $T - t$ 个单步状态转移雅可比矩阵 $\mathbf{J}_k = \frac{\partial \mathbf{h}_k}{\partial \mathbf{h}_{k-1}}$：
$$\frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_t} = \frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_T} \mathbf J_T\mathbf J_{T-1}\cdots\mathbf J_{t+1}$$
记第 $k$ 步预激活向量为 $\mathbf{u}_k = \mathbf{W}_{xh}\mathbf{x}_k + \mathbf{W}_{hh}\mathbf{h}_{k-1} + \mathbf{b}_h$。因 $\frac{d}{du}\tanh(u) = 1 - \tanh^2(u) \in (0, 1]$，采用分子布局（Numerator Layout）写出精确单步雅可比矩阵及其谱范数（最大奇异值 $\sigma_{\max}$）上界：
$$\mathbf{J}_k = \frac{\partial \mathbf{h}_k}{\partial \mathbf{h}_{k-1}} = \text{diag}\!\left(\mathbf{1} - \mathbf{h}_k \odot \mathbf{h}_k\right) \mathbf{W}_{hh} \implies \left\|\mathbf J_T\cdots\mathbf J_{t+1}\right\|_2 \le \prod_{k=t+1}^{T} \underbrace{\left\|\text{diag}\!\left(\mathbf{1} - \mathbf{h}_k \odot \mathbf{h}_k\right)\right\|_2}_{\le \, 1} \cdot \left\|\mathbf{W}_{hh}\right\|_2 \le \left(\sigma_{\max}(\mathbf{W}_{hh})\right)^{T - t}$$
由此揭示简单 RNN 的两类病态动力学：
1. **梯度消失（Vanishing Gradients）**：当循环权重矩阵最大奇异值 $\sigma_{\max}(\mathbf{W}_{hh}) < 1$，或隐状态落入 $\tanh$ 两端饱和区导致 $1 - h_{k,i}^2 \to 0$ 时，雅可比连乘范数随跨度 $T - t$ 呈指数级衰减（例如有效收缩因子为 $0.8$ 时，跨越 $50$ 个字符后梯度衰减至 $0.8^{50} \approx 1.43 \times 10^{-5}$）。远端成环闭合或右括号的误差信号传回开环处时已微弱至数值噪声水平，导致长分子成环与括号匹配频繁出错。
2. **梯度爆炸**：雅可比乘积可能沿部分方向增长。$\|W_{hh}\|_2>1$ 只是允许增长，非充分条件；谱半径结论需近似恒定的线性动力学及梯度投影等条件。梯度裁剪限制单次更新，不能修复全部长期信用分配问题。

#### （2）门控循环单元（GRU）：双门控状态调控与加性恒等梯度通路证明
**门控循环单元（Gated Recurrent Unit, GRU）**引入由 Sigmoid 函数 $\sigma(u) = (1 + e^{-u})^{-1} \in (0, 1)$ 驱动的**重置门（Reset Gate）**与**更新门（Update Gate）**，在维持紧凑参数规模的同时从结构上打通长程记忆（图 10.10）：

![图 10.10：门控循环单元（GRU）内部信息流、重置门与更新门方程架构](images/book_pdf/p0496_img1_oid14539.png)

> **图 10.10 核心机制解析**：给定当前词嵌入 $\mathbf{x}_t \in \mathbb{R}^{d_x}$ 与上一时刻隐状态 $\mathbf{h}_{t-1} \in \mathbb{R}^{d_h}$，GRU 在时间步 $t$ 执行四步耦合运算：
> 1. **重置门 $\mathbf{r}_t \in (0, 1)^{d_h}$（控制构造新候选特征时对过往局部状态的遗忘比例）**：
>    $$\mathbf{r}_t = \sigma\!\left(\mathbf{W}_{ir}\mathbf{x}_t + \mathbf{W}_{hr}\mathbf{h}_{t-1} + \mathbf{b}_r\right)$$
>    *化学语法对应*：当序列从酯基跨越至苯环起点（如 `"CC(=O)Oc1ccccc1"` 读到 `'c1'`）时，负责局部官能团计数的维度令 $r_{t,i} \to 0$ 以清空旧局部上下文；而在遍历环内共轭原子期间令 $r_{t,i} \to 1$ 保持环内连贯性。
> 2. **更新门 $\mathbf{z}_t \in (0, 1)^{d_h}$（控制新候选状态覆写长期工作记忆的比例）**：
>    $$\mathbf{z}_t = \sigma\!\left(\mathbf{W}_{iz}\mathbf{x}_t + \mathbf{W}_{hz}\mathbf{h}_{t-1} + \mathbf{b}_z\right)$$
>    *化学语法对应*：当遇到支链左括号 `'('` 或成环数字 `'1'` 时，负责追踪未闭合括号深度与挂起环编号的记忆通道令 $z_{t,i} \to 0$，将该通道状态原封不动锁存穿透整个中间子结构，直至遇到匹配的 `')'` 或第二个 `'1'` 时才令 $z_{t,i} \to 1$ 更新释放。
> 3. **候选隐状态 $\tilde{\mathbf{h}}_t \in (-1, 1)^{d_h}$（经重置门调制后的当前步特征提炼）**：
>    $$\tilde{\mathbf{h}}_t = \tanh\!\left(\mathbf{W}_{ih}\mathbf{x}_t + \mathbf{W}_{hh}\left(\mathbf{r}_t \odot \mathbf{h}_{t-1}\right) + \mathbf{b}_h\right)$$
> 4. **凸组合线性插值状态更新 $\mathbf{h}_t$（提供加性梯度通路）**：
>    $$\mathbf{h}_t = \left(\mathbf{1} - \mathbf{z}_t\right) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

**加性恒等梯度高速公路证明与计算复杂度分析**：
- 对状态更新方程求关于 $\mathbf{h}_{t-1}$ 的单步雅可比矩阵：
  $$\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}} = \text{diag}\!\left(\mathbf{1} - \mathbf{z}_t\right) + \text{diag}\!\left(\mathbf{z}_t\right)\frac{\partial \tilde{\mathbf{h}}_t}{\partial \mathbf{h}_{t-1}} + \text{diag}\!\left(\tilde{\mathbf{h}}_t - \mathbf{h}_{t-1}\right)\frac{\partial \mathbf{z}_t}{\partial \mathbf{h}_{t-1}}$$
  加性项提供保存梯度的可能，但门的导数项、候选状态通路和跨步乘积仍影响最终梯度。门对应括号/成环记忆只是直观解释，未做探针或干预实验时不能宣称特定通道已学到该机制。
- **3 倍循环计算开销的精确核算**：刨除两者完全相同的隐状态到词表输出投影矩阵 $\mathbf{W}_{hy}$ 后，简单 RNN 单元内部仅含 **2 个权重矩阵**（$\mathbf{W}_{xh}, \mathbf{W}_{hh}$），而 GRU 单元内部包含 **6 个权重矩阵**（重置门 $\mathbf{W}_{ir}, \mathbf{W}_{hr}$、更新门 $\mathbf{W}_{iz}, \mathbf{W}_{hz}$、候选态 $\mathbf{W}_{ih}, \mathbf{W}_{hh}$）。因此相同隐藏维度下，GRU 单步循环层的主权重矩阵参数量与矩阵乘法工作量约为简单 RNN 的 **$3$ 倍**；门激活、逐元素运算、偏置实现和硬件融合会改变实际耗时，以可控的算力代价换取了决定性的长程分子语法记忆能力。

```python
import torch
import torch.nn as nn


class GRUCell(nn.Module):
    """单时间步门控循环单元（GRU）显式实现：清晰呈现 6 组核心内部权重矩阵与双门控更新机制"""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        # 1. 重置门线性映射 (Input-to-Reset & Hidden-to-Reset)
        self.W_ir = nn.Linear(input_dim, hidden_dim, bias=False)
        self.W_hr = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b_r = nn.Parameter(torch.zeros(hidden_dim))
        # 2. 更新门线性映射 (Input-to-Update & Hidden-to-Update)
        self.W_iz = nn.Linear(input_dim, hidden_dim, bias=False)
        self.W_hz = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b_z = nn.Parameter(torch.zeros(hidden_dim))
        # 3. 候选隐状态线性映射 (Input-to-Candidate & Hidden-to-Candidate)
        self.W_ih = nn.Linear(input_dim, hidden_dim, bias=False)
        self.W_hh = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b_h = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        r_t = torch.sigmoid(self.W_ir(x_t) + self.W_hr(h_prev) + self.b_r)
        z_t = torch.sigmoid(self.W_iz(x_t) + self.W_hz(h_prev) + self.b_z)
        h_tilde = torch.tanh(self.W_ih(x_t) + self.W_hh(r_t * h_prev) + self.b_h)
        return (1.0 - z_t) * h_prev + z_t * h_tilde
```

---

> **【工程实现深潜：教科书 `reset-before` GRU 与 PyTorch `nn.GRU`（cuDNN `reset-after`）的代数差异及算子融合原理】**  
> 跨框架复现或迁移序列生成权重时，必须严格区分两种常见 GRU 变体约定：  
> 1. **Cho et al. (2014) 原始 `reset-before` 形式（上方教学 `GRUCell` 实现）**：先对上一时刻隐状态逐元素门控屏蔽 $\mathbf{r}_t \odot \mathbf{h}_{t-1}$，再做矩阵乘法 $\tilde{\mathbf{h}}_t = \tanh\!\big(\mathbf{W}_{ih}\mathbf{x}_t + \mathbf{W}_{hh}(\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_h\big)$，且状态插值定义为 $\mathbf{h}_t = (\mathbf{1} - \mathbf{z}_t)\odot\mathbf{h}_{t-1} + \mathbf{z}_t\odot\tilde{\mathbf{h}}_t$（$\mathbf{z}_t \to 1$ 代表完全写入新候选态）；  
> 2. **PyTorch `nn.GRU` / cuDNN 工业标准 `reset-after` 形式**：将重置门移至矩阵乘法之后——$\tilde{\mathbf{n}}_t = \tanh\!\big(\mathbf{W}_{in}\mathbf{x}_t + \mathbf{b}_{in} + \mathbf{r}_t \odot (\mathbf{W}_{hn}\mathbf{h}_{t-1} + \mathbf{b}_{hn})\big)$，且更新方程反向定义为 $\mathbf{h}_t = (\mathbf{1} - \mathbf{z}_t)\odot\tilde{\mathbf{n}}_t + \mathbf{z}_t\odot\mathbf{h}_{t-1}$（此时 $\mathbf{z}_t \to 1$ 代表完全保留旧记忆）。**为什么 cuDNN 选择 `reset-after`？** 因为不依赖 $\mathbf{r}_t$ 即可将全部三个门对 $\mathbf{h}_{t-1}$ 的线性变换 $[\mathbf{W}_{hr}; \mathbf{W}_{hz}; \mathbf{W}_{hn}]\mathbf{h}_{t-1}$ 打包合并为**单次高吞吐大矩阵乘法（Fused GEMM）**，GPU 硬件利用率显著更高！两者表达能力相当，但权重张量与独立双偏置 $(\mathbf{b}_{ih}, \mathbf{b}_{hh})$ 不可直接互抄；同时注意完整跨步雅可比仍包含门激活导数路径，门控结构大幅缓解而非在任意病态参数与无限序列长度下绝对消灭梯度衰减。

### 10.4.3 Seq2Seq 分子变分架构：双向打包编码、每时间步潜向量拼接解码与采样策略

#### （1）多层双向 GRU 概率编码器与变长填充打包（Sequence Packing）
在编码阶段，整个输入分子序列 $(x_1, \dots, x_T)$ 完整可见。单向网络阅读前半段分子时无法预知下游的成环闭合或远端吸电子基团，而**双向 GRU（Bidirectional GRU）** 同时维护从左向右的前向子网络与从右向左的后向子网络（图 10.11 与图 10.12）：
- 每个时间步 $t$ 的双向输出拼接了前向与后向上下文 $\mathbf{h}_t = [\mathbf{h}_t^{(f)} \oplus \mathbf{h}_t^{(b)}] \in \mathbb{R}^{2d_h}$ 并送入下一层双向模块；
- 编码结束时，提取顶层（第 $L_{\text{enc}} = 2$ 层）前向末端状态 $\mathbf{h}_T^{(f)} \in \mathbb{R}^{d_h}$ 与后向末端状态 $\mathbf{h}_1^{(b)} \in \mathbb{R}^{d_h}$ 拼接为全局分子表征 $\mathbf{h}_{\text{enc}} = [\mathbf{h}_T^{(f)} \oplus \mathbf{h}_1^{(b)}] \in \mathbb{R}^{2d_h}$（当 $d_h=512$ 时为 $1024$ 维），再经两个并行线性头 `fc_mu` 与 `fc_logvar` 投影得到潜高斯分布参数 $\boldsymbol{\mu}, \text{logvar} \in \mathbb{R}^D$；
- 针对批次内的变长分子，通过 `nn.utils.rnn.pack_padded_sequence` 精确按有效长度 `lengths` 跳过所有末尾 `<pad>` 步，既节省无效循环计算，更防止前向末端隐状态在滑过一长串零向量填充区时发生记忆衰减。

![图 10.11：用于 SMILES 编码的多层双向循环神经网络前向与后向信息流](images/book_pdf/p0501_img1_oid14708.png)

> **图 10.11 核心机制解析**：输入序列 $(x_0, x_1, \dots, x_T)$ 同步流经顶排前向链（左 $\to$ 右）与底排后向链（右 $\to$ 左），各步拼接双向隐状态 $\mathbf{h}_t = [\mathbf{h}_t^{(f)}, \mathbf{h}_t^{(b)}]$ 向上传递，使每一个原子词元的隐表示同时融合全分子的前驱与后继拓扑约束。

![图 10.12：VAE-CYC 的多层双向 GRU 概率编码器与重参数化潜向量生成全流程](images/book_pdf/p0505_img1_oid14770.png)

> **图 10.12 核心机制解析**：分子结构转换为词元序列并经嵌入层稠密向量化后，由多层双向编码器提炼并拼接双向末端隐状态，经线性层投影出高斯均值与对数方差参数，最终结合标准正态随机噪声通过重参数化技巧输出连续潜向量 $\mathbf{z}$。

#### （2）4 层单向 GRU 解码器与每时间步潜向量拼接（Latent Concatenation）
自回归生成按时间顺序逐词元推进，未来词元尚未生成，故**解码器必须采用单向因果结构（4 层单向 GRU）** 以防未来信息泄露。

在传统 Seq2Seq VAE 中，潜向量 $\mathbf{z}$ 仅用于初始化解码器第 0 步隐状态 $\mathbf{h}_0$。随着自回归生成步数增加，初始隐状态携带的全局分子蓝图会被近期生成的局部词元迅速冲刷殆尽，导致长序列后半段脱离潜向量控制并诱发后验坍缩。**`VAE-CYC` 采用双重潜信息注入机制缓解这一信息瓶颈（图 10.13）**：
1. **跨层隐状态热启动**：通过线性层 `latent_to_hidden` 将 $\mathbf{z} \in \mathbb{R}^D$ 映射并重塑为 $(L_{\text{dec}}, B, d_h) = (4, B, 512)$，同时初始化全部 4 层单向 GRU 的起始记忆；
2. **每时间步潜向量显式拼接（Latent Concatenation）**：将潜向量 $\mathbf{z}$ 沿时间轴复制扩展为 $(B, L, D)$，在**每一个时间步 $t$** 与当前输入词嵌入 $\mathbf{e}_t \in \mathbb{R}^{d_{\text{emb}}}$ 直接拼接后喂入第 1 层 GRU：
   $$\mathbf{x}_t^{\text{dec}} = \left[\mathbf{e}_t \oplus \mathbf{z}\right] \in \mathbb{R}^{d_{\text{emb}} + D}$$
   如此一来，无论生成推进到第几个原子，解码器在每一步都能零损耗地直接读取完整的全局潜向量 $\mathbf{z}$，大幅提升重构精度与潜空间对生成结构的控制力。

![图 10.13：VAE-CYC 的 4 层单向 GRU 解码器——初始隐状态热启动、每时间步潜向量拼接与教师强制](images/book_pdf/p0506_img1_oid14789.png)

> **图 10.13 核心机制解析**：潜向量 $\mathbf{z}$ 一方面经线性投影初始化全部 4 层单向 GRU 的初始隐状态 $\mathbf{h}_{-1}^{(1..4)}$，另一方面在每个时间步与当前输入词嵌入拼接作为第 1 层输入；各层隐状态逐级向上传递，顶层隐状态 $\mathbf{h}_t^{(4)}$ 经输出线性层映射为词表对数几率（Logits），再经 Softmax 转换为下一词元概率分布以重构分子 $X'$。

#### （3）教师强制移位对齐契约、暴露偏差、词丢弃与温度采样
1. **教师强制（Teacher Forcing）与移位对齐契约（严防双重移位错误）**：
   - 训练期若把解码器上一步自身预测错误的词元回喂给下一步，早期一步失误便会使后续整条轨迹偏离真实分子，造成梯度剧烈震荡。**教师强制**在训练期每一步始终喂入真实前序词元。
   - **序列单次移位对齐规范**：设完整分词序列为 $\mathbf{s} = [\texttt{<sos>}, c_1, c_2, \dots, c_K, \texttt{<eos>}]$。数据集构造时直接切分右移输入序列 $\mathbf{x} = \mathbf{s}_{:-1} = [\texttt{<sos>}, c_1, \dots, c_K]$ 与左移目标序列 $\mathbf{y} = \mathbf{s}_{1:} = [c_1, \dots, c_K, \texttt{<eos>}]$。在模型 `forward` 中，**必须直接将 $\mathbf{x}$ 送入解码器**，使得第 $i$ 个位置读取 $x_i$ 后输出的 Logits 恰好预测 $y_i$（特别地，第 $0$ 步读取 `<sos>` 预测首词元 $c_1$）。切忌在模型内部对已移位的 `target` 再次执行切片 `target[:, :-1]` 与 `target[:, 1:]`——这种隐蔽的 **“双重移位（Double-Shift）”错误**尽管张量维度能够对齐不报错，却会把起始符 `<sos>` 从解码器训练输入中彻底剔除，导致解码器在训练中从未学过“给定 `<sos>` 和 $\mathbf{z}$ 如何预测第一个化学词元”，进而造成推理生成全面错位！
2. **暴露偏差（Exposure Bias）与词丢弃正则化（Word Dropout）**：
   教师强制导致训练期（始终看真实历史）与自回归推理期（只能看自身生成历史）之间存在分布差异，即**暴露偏差**。通过在训练期对输入序列施加概率为 $p_{\text{wd}} \in [0.1, 0.2]$ 的**词丢弃（Word Dropout）**——随机将部分位置的词元替换为 `<unk>`——一方面模拟残缺上下文增强容错恢复力，另一方面削弱局部自回归捷径，倒逼模型充分利用潜向量 $\mathbf{z}$。
3. **温度采样（Temperature Sampling）多样性调控**：
   推理生成第 $t$ 步时，设顶层输出原始词表得分为 $\mathbf{o}_t \in \mathbb{R}^V$，引入采样温度 $T > 0$ 缩放后执行多项式抽样：
   $$P(x_t = v \mid x_{<t}, \mathbf{z}; T) = \frac{\exp(o_{t, v} / T)}{\sum_{v'=1}^{V} \exp(o_{t, v'} / T)}$$
   - **$T \to 0^+$（低温聚焦 / 贪心解码极限）**：放大最高分词元优势，降低词元随机性，但不保证整分子合法率最高；并列最大值的极限仍需指定规则；
   - **$T = 1.0$（模型条件分布采样）**：忠实复现模型习得的条件概率分布；
   - **$T > 1.0$（高温探索模式，如 $T \in [1.2, 1.5]$）**：平滑分布熵以激励生成罕见新颖骨架，但过高温度会显著抬升语法错误率。
4. **自适应截断采样策略（Top-$k$ vs. Top-$p$ 核采样 Nucleus Sampling）在化学语法保护中的独特优势**：
   全局恒定温度 $T$ 面临一个固有矛盾——SMILES 序列中不同位置的真实条件熵悬殊极大：在芳香环取代分支点（如 `c1cc(` 之后），接 `-F`、`-Cl`、`-OMe`、`-CH3` 等十余种词元均化学合法（高熵时刻）；而在闭环或闭合支链括号的关键语法点（如必须输出配对右括号 `)` 或闭合环号 `1` 的低熵确定性时刻），哪怕只有 $0.5\%$ 的长尾残余概率抽中错误字符，整条分子就会立即沦为非法废串！
   - **Top-$k$ 截断采样**：仅保留概率排名前 $k$ 的词元重归一化抽样——缺陷是固定 $k$ 在确定性语法位点仍会强行混入 $k-1$ 个非法语法词元，而在高熵化学衍生位点又可能截断合理的第 $k+1$ 种官能团；
   - **Top-$p$ 核采样（Nucleus Sampling，Holtzman et al. 2020，常取 $p \in [0.90, 0.95]$）**：将词表按概率降序排列，动态截取累积概率首次达到阈值 $p$ 的最小核心词元集 $\mathcal{V}_t^{(p)} = \arg\min_{\mathcal{S} : \sum_{v \in \mathcal{S}} P_t(v) \ge p} |\mathcal{S}|$ 再重归一化抽样。在必选闭环位点 $P_t(\texttt{'1'}) = 0.98 > p$ 时，核心集自动收缩为单元素 $|\mathcal{V}_t^{(p)}| = 1$ **零失误锁死合法语法**；而在高熵取代基位点则自动张开容纳多种多样化药效基团，兼顾高合法率与化学多样性！

---

### 10.4.4 注入强化学归纳偏置：SMILES 对编码（SPE / 化学子结构 BPE）

在决定生成模型上限的诸多要素中，数据表征的**归纳偏置（Inductive Bias）** 往往比单纯堆叠网络层数更具杠杆效应。

#### （1）字符级分词的弱归纳偏置痛点
字符级词表虽仅有约 28 个符号，但单个字符几乎不具备独立化学功能语义：网络不得不把苯环 `'c1ccccc1'` 拆作 8 个孤立字母，耗费大量迭代去死记硬背基础环闭合与官能团拼写；过长的序列同时加重了双向编码器的信息压缩负担，进一步加剧后验坍缩。

#### （2）SMILES 对编码（SPE）算法原理与 $3.2\times$ 序列压缩红利
**SMILES Pair Encoding（SPE，Li & Fourches, 2021）** 将字节对编码（Byte-Pair Encoding, BPE）引入化学序列，在大规模规范化类药分子库（如 170 万经去盐、中和与同位素标准化的 ChEMBL 分子）上挖掘高频化学子结构词表（典型规模约 3,000 个词元）：
1. **原子级正则预切分（Atom-Level Pre-tokenization）**：利用化学正则表达式预先锁定 `[C@@H]`、`[nH]`、`Cl`、`Br`、`%10` 等多字符原子符号，防止在双字母元素中间发生非法截断；
2. **高频相邻词元对迭代合并（Iterative Pair Merging）**：统计全语料所有相邻词元对 $(u, v)$ 的共现频次，将最高频对（如 `('c', 'c') -> 'cc'`，继而 `('C', '(=O)') -> 'C(=O)'`）合并为单一新词元加入词表并更新语料，循环执行直至达到目标词表容量或最低频次阈值；
3. **最长子结构词元化**：分词时按学习到的合并优先级序列将任意 SMILES 转化为化学子结构词元串。

以阿司匹林 `CC(=O)OC1=CC=CC=C1C(=O)O` 为例：
- **字符级分词需 26 个词元**（含 `<sos>` 与 `<eos>`）；
- **SPE 子结构分词仅需 8 个词元（序列长度压缩 $3.2\times$）**，此特定词表下的切分包含官能团及芳环字符串片段，实际词数依赖已学习规则：
  $$\texttt{<sos>} \;\longrightarrow\; \underbrace{\texttt{CC(=O)O}}_{\text{乙酰氧基}} \;\longrightarrow\; \underbrace{\texttt{C1=}\quad \texttt{CC=}\quad \texttt{CC}\quad \texttt{=C1}}_{\text{苯环共轭骨架片段}} \;\longrightarrow\; \underbrace{\texttt{C(=O)O}}_{\text{羧基}} \;\longrightarrow\; \texttt{<eos>}$$

**切换至子结构分词的三大核心收益**：
- **词表归纳偏置**：高频连续片段可减少重复字符建模，但子词不一定是完整官能团，词表也不保证拼接后的结构合法。
- **序列长度与计算权衡**：SPE 常缩短序列，但更大的输出词表增加 Softmax 成本；吞吐收益依赖模型、硬件和批次，不能由单个分子的压缩比推导。
- **潜变量利用需消融检验**：子词改变预测任务及序列长度，可能影响坍缩，但没有自动增加潜信息利用的保证。

下面实现一个**零外部文件依赖、完全自包含且支持从任意内存 SMILES 语料直接训练化学子结构 BPE 词表（同时兼容 `SmilesPE` 内存流）** 的分词器 `SubstructureBPEVocab`：

```python
from collections import Counter
import io
import re
from typing import Dict, List, Tuple

# 标准 SMILES 原子级预分词正则表达式（显式将双字母卤素 Br/Cl 置于单字母 B/C 之前，并完整保护方括号原子与双位成环符 %10-%99）
SMILES_ATOM_REGEX = re.compile(
    r"(\[[^\]]+\]|Br|Cl|B|C|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)


class SubstructureBPEVocab:
    """自包含化学子结构分词器（SPE / 化学版 BPE）：支持内存语料直接训练合并规则，无需任何外部词表文件"""

    def __init__(self, smiles_corpus: List[str], num_merges: int = 200, min_freq: int = 2):
        self.special_tokens = ["<pad>", "<sos>", "<eos>", "<unk>"]
        self.pad_idx, self.sos_idx, self.eos_idx, self.unk_idx = 0, 1, 2, 3
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self.token_to_idx: Dict[str, int] = {}
        self.idx_to_token: Dict[int, str] = {}
        self.vocab_size = 0
        self._fit_bpe(smiles_corpus, num_merges=num_merges, min_freq=min_freq)

    @staticmethod
    def atom_pretokenize(smiles: str) -> List[str]:
        tokens = SMILES_ATOM_REGEX.findall(smiles)
        if "".join(tokens) != smiles:
            raise ValueError(f"SMILES 原子级预分词发现未覆盖字符，请检查输入规范性: {smiles!r}")
        return tokens

    def _fit_bpe(self, smiles_corpus: List[str], num_merges: int, min_freq: int) -> None:
        # 1. 统计语料中各唯一 SMILES 的频次并做原子级初始切分
        word_counts = Counter(s.strip() for s in smiles_corpus if isinstance(s, str) and s.strip())
        tokenized_seqs: Dict[str, List[str]] = {
            smi: self.atom_pretokenize(smi) for smi in word_counts
        }
        base_atoms = sorted({tok for seq in tokenized_seqs.values() for tok in seq})

        # 2. 迭代统计最高频相邻词元对并执行合并
        for rank in range(num_merges):
            pair_counts: Counter = Counter()
            for smi, freq in word_counts.items():
                seq = tokenized_seqs[smi]
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += freq
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_freq:
                break

            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = rank
            merged_sym = best_pair[0] + best_pair[1]

            # 在语料中合并该最优词元对
            for smi, seq in tokenized_seqs.items():
                new_seq, i = [], 0
                while i < len(seq):
                    if i < len(seq) - 1 and (seq[i], seq[i + 1]) == best_pair:
                        new_seq.append(merged_sym)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                tokenized_seqs[smi] = new_seq

        # 3. 构建固定契约索引词表：特殊词元 (0..3) + 原子词元 + 子结构合并词元
        all_tokens = list(self.special_tokens)
        for tok in base_atoms + [a + b for a, b in self.merges]:
            if tok not in all_tokens:
                all_tokens.append(tok)
        self.token_to_idx = {tok: idx for idx, tok in enumerate(all_tokens)}
        self.idx_to_token = {idx: tok for tok, idx in self.token_to_idx.items()}
        self.vocab_size = len(all_tokens)
        self.char_to_idx = self.token_to_idx
        self.idx_to_char = self.idx_to_token

    def tokenize_substructures(self, smiles: str) -> List[str]:
        """按已学习的合并优先级序列切分任意新 SMILES"""
        seq = self.atom_pretokenize(smiles)
        while len(seq) >= 2:
            candidates = [
                (self.merge_ranks[(seq[i], seq[i + 1])], i)
                for i in range(len(seq) - 1)
                if (seq[i], seq[i + 1]) in self.merge_ranks
            ]
            if not candidates:
                break
            _, best_pos = min(candidates)  # 优先执行最早学到的高频化学子结构合并
            pair = (seq[best_pos], seq[best_pos + 1])
            new_seq, i = [], 0
            while i < len(seq):
                if i < len(seq) - 1 and (seq[i], seq[i + 1]) == pair:
                    new_seq.append(pair[0] + pair[1])
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            seq = new_seq
        return seq

    def encode(self, smiles: str, add_special_tokens: bool = True) -> List[int]:
        sub_tokens = self.tokenize_substructures(smiles)
        unknown = set(sub_tokens) - self.token_to_idx.keys()
        if unknown:
            raise ValueError(f"输入含词表外原子或子词: {unknown}")
        ids = [self.sos_idx] if add_special_tokens else []
        ids.extend(self.token_to_idx.get(t, self.unk_idx) for t in sub_tokens)
        if add_special_tokens:
            ids.append(self.eos_idx)
        return ids

    def decode(self, indices: List[int], skip_special_tokens: bool = True) -> str:
        pieces = []
        for idx in indices:
            if idx == self.unk_idx or idx not in self.idx_to_token:
                return ""
            if idx == self.eos_idx:
                break
            if skip_special_tokens and idx in (self.pad_idx, self.sos_idx):
                continue
            tok = self.idx_to_token.get(idx, "")
            if tok and tok not in self.special_tokens:
                pieces.append(tok)
        return "".join(pieces)

    @classmethod
    def build_smilespe_from_rules(cls, merge_rules_text: str):
        """可选接口：若环境已安装 SmilesPE 库，可直接通过内存文本流 io.StringIO 构造 SPE_Tokenizer"""
        from SmilesPE.tokenizer import SPE_Tokenizer
        return SPE_Tokenizer(io.StringIO(merge_rules_text))

    def __len__(self) -> int:
        return self.vocab_size
```

---

### 10.4.5 集大成架构 `VAE-CYC` 完整自包含实现、定量对比与潜空间连续性验证

把重构、随机生成和插值分成三次测验。用已知分子编码后解码，检验输入信息保留了多少。绕开编码器从先验取样，检验生成。再在两个已知编码之间取中间点，逐点检查生成图、相邻结构和所关心的性质。`CCO` 与 `OCC` 表示同一个乙醇分子，逐字符比较却不同。因此若所问的是结构重构，应先用相同规则规范化并保留所需立体信息；若所问的是词元学习，则继续报告原字符串指标。

#### （1）`VAECYC` 模型、数据集、训练引擎与潜空间连续性评估完整可运行实现
下面将 `VAECYC` 主模型（融合**双向打包 GRU 编码、重参数化、4 层每时间步潜拼接单向 GRU 解码、词丢弃、循环 KL 退火、自由比特与持久化步数缓冲**）、`SMILESDataset`、内存快照 `Trainer` 以及潜空间平滑度/连续性定量评估函数整合为一套零外部文件依赖、可直接端到端执行的 PyTorch 代码体系：

```python
import copy
import inspect
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from rdkit import Chem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator


class VAECYC(AbstractMolecularAutoencoder):
    """循环 KL 退火与每时间步潜向量拼接变分自编码器（VAE-CYC）完整实现"""

    def __init__(self, vocab, latent_dim: int = 64, max_length: int = 80,
                 embed_dim: int = 128, hidden_dim: int = 512,
                 encoder_num_layers: int = 2, encoder_bidirectional: bool = True,
                 encoder_dropout: float = 0.2, decoder_num_layers: int = 4,
                 decoder_dropout: float = 0.2, max_kl_weight: float = 0.3,
                 n_cycles: int = 8, cycle_ratio: float = 0.7,
                 word_dropout: float = 0.1, free_bits: float = 0.1,
                 max_epochs: int = 12, dataset_size: int = 1584663, batch_size: int = 256):
        super().__init__()
        self.vocab = vocab
        self.vocab_size = vocab.vocab_size
        self.latent_dim = latent_dim
        self.max_length = max_length
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.encoder_num_layers = encoder_num_layers
        self.encoder_bidirectional = encoder_bidirectional
        self.decoder_num_layers = decoder_num_layers
        self.max_kl_weight = max_kl_weight
        self.n_cycles = n_cycles
        if not 0 < cycle_ratio <= 1 or n_cycles < 1:
            raise ValueError("cycle_ratio 须在 (0,1]，n_cycles 须为正")
        self.cycle_ratio = cycle_ratio
        if not 0 <= word_dropout < 1 or free_bits < 0 or max_kl_weight < 0:
            raise ValueError("word_dropout 须在 [0,1)，free_bits 与 KL 权重须非负")
        if min(max_epochs, dataset_size, batch_size) < 1 or max_length < 2:
            raise ValueError("训练规模须为正，max_length 须至少为 2")
        self.word_dropout = word_dropout
        self.free_bits = free_bits
        self.max_epochs = max_epochs
        self.dataset_size = dataset_size
        self.batch_size = batch_size

        # 1. 共享词嵌入层与 2 层双向 GRU 编码器
        self.embedding = nn.Embedding(self.vocab_size, embed_dim, padding_idx=vocab.pad_idx)
        self.encoder = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=encoder_num_layers,
            batch_first=True,
            bidirectional=encoder_bidirectional,
            dropout=encoder_dropout if encoder_num_layers > 1 else 0.0,
        )
        enc_out_dim = hidden_dim * (2 if encoder_bidirectional else 1)
        self.fc_mu = nn.Linear(enc_out_dim, latent_dim)
        self.fc_logvar = nn.Linear(enc_out_dim, latent_dim)

        # 2. 潜向量隐状态热启动投影 + 4 层每时间步潜拼接单向 GRU 解码器
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim * decoder_num_layers)
        self.decoder = nn.GRU(
            input_size=embed_dim + latent_dim,
            hidden_size=hidden_dim,
            num_layers=decoder_num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=decoder_dropout if decoder_num_layers > 1 else 0.0,
        )
        self.output_projection = nn.Linear(hidden_dim, self.vocab_size)

        # 3. 注册持久化训练步数缓冲区：随 state_dict 自动保存与恢复，确保中断续训时循环退火相位无缝衔接
        self.register_buffer("step_count", torch.tensor(0, dtype=torch.long))
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for name, param in self.named_parameters():
            if "embedding" in name:
                nn.init.normal_(param, mean=0.0, std=0.1)
            elif "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)  # Sigmoid/Tanh 门控网络匹配 Xavier 均匀初始化
            elif "bias" in name:
                nn.init.zeros_(param)
        if self.embedding.padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[self.embedding.padding_idx].fill_(0.0)

    def encode(self, x: torch.Tensor,
               lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.size(0)
        if lengths is None:
            lengths = (x != self.vocab.pad_idx).sum(dim=1)
        embedded = self.embedding(x)
        if lengths is not None:
            embedded = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
        _, hidden = self.encoder(embedded)
        if self.encoder_bidirectional:
            # 分离层维度与方向维度: (num_layers * 2, B, H) -> (num_layers, 2, B, H)
            hidden = hidden.reshape(self.encoder_num_layers, 2, B, self.hidden_dim)
            top_h = hidden[-1]
            combined = torch.cat([top_h[0], top_h[1]], dim=1)  # (B, 2 * H)
        else:
            combined = hidden[-1]
        return self.fc_mu(combined), self.fc_logvar(combined)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + torch.randn_like(std) * std
        return mu

    def decode(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B, L = x.size()
        h_init = self.latent_to_hidden(z).reshape(B, self.decoder_num_layers, self.hidden_dim)
        h_init = h_init.transpose(0, 1).contiguous()  # (num_layers, B, H)
        embedded = self.embedding(x)                  # (B, L, embed_dim)
        z_exp = z.unsqueeze(1).expand(B, L, self.latent_dim)
        dec_input = torch.cat([embedded, z_exp], dim=2)  # 每时间步拼接潜向量 z
        out, _ = self.decoder(dec_input, h_init)
        return self.output_projection(out)            # (B, L, vocab_size)

    def forward(self, x: torch.Tensor, target: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training:
            self.step_count += 1
        # 编码器始终读取完整未损坏序列以生成干净的潜表征 z；词丢弃 (Word Dropout) 专门施加于解码器教师强制输入 x_dec（同时保护 <pad> 与 <sos>），削弱局部自回归捷径以迫使解码器依赖 z！
        mu, logvar = self.encode(x, lengths)
        z = self.reparameterize(mu, logvar)
        x_dec = x
        if self.training and self.word_dropout > 0.0:
            drop_mask = (
                (torch.rand_like(x.float()) < self.word_dropout)
                & (x != self.vocab.pad_idx)
                & (x != self.vocab.sos_idx)
            )
            x_dec = x.masked_fill(drop_mask, self.vocab.unk_idx)
        # x_dec 是右移序列 encoded[:-1]（以 <sos> 起始），直接喂入解码器与左移序列 target = encoded[1:] 逐位对齐
        logits = self.decode(x_dec, z)
        return logits, mu, logvar

    def get_kl_weight(self) -> float:
        total_steps = ((self.dataset_size + self.batch_size - 1) // self.batch_size) * self.max_epochs
        cycle_steps = total_steps // max(1, self.n_cycles)
        if cycle_steps < 1:
            return self.max_kl_weight
        progress = ((max(1, self.step_count.item()) - 1) % cycle_steps) / cycle_steps
        if progress <= self.cycle_ratio:
            return float(min((progress / self.cycle_ratio) * self.max_kl_weight, self.max_kl_weight))
        return float(self.max_kl_weight)

    def loss_function(self, logits: torch.Tensor, target: torch.Tensor,
                      mu: torch.Tensor, logvar: torch.Tensor,
                      kl_weight_override: Optional[float] = None) -> Dict[str, torch.Tensor]:
        if not torch.any(target != self.vocab.pad_idx):
            raise ValueError("目标中没有非填充词元")
        if logits.shape[:2] != target.shape:
            raise ValueError(f"解码输出长度 ({logits.size(1)}) 与目标序列长度 ({target.size(1)}) 不一致。")
        recon_loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            target.reshape(-1),
            ignore_index=self.vocab.pad_idx,
            reduction="mean",
        )
        # 逐样本逐维度闭式对角高斯 KL 散度: shape = (B, D)
        kl_elementwise = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        if self.free_bits > 0.0:
            kl_dim_mean = kl_elementwise.mean(dim=0)
            fb_floor = torch.tensor(self.free_bits, device=kl_dim_mean.device, dtype=kl_dim_mean.dtype)
            kl_loss = torch.maximum(kl_dim_mean, fb_floor).sum()
        else:
            kl_loss = kl_elementwise.sum(dim=1).mean()

        beta_t = self.get_kl_weight() if kl_weight_override is None else float(kl_weight_override)
        total_loss = recon_loss + beta_t * kl_loss
        with torch.no_grad():
            perplexity = torch.exp(recon_loss).clamp(max=1000.0)
            kl_active_dims = (
                (kl_elementwise.mean(dim=0) > self.free_bits).sum().float()
                if self.free_bits > 0.0 else (kl_elementwise.mean(dim=0) > 0.01).sum().float()
            )
            # Burda et al. 标准活跃单元数 AU: 跨样本后验均值方差 Var_x(mu_i(x)) > 0.01
            au_active_units = (
                (mu.var(dim=0, unbiased=False) > 0.01).sum().float()
                if mu.size(0) > 1 else torch.tensor(float("nan"), device=mu.device)
            )
        return {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "kl_weight": torch.tensor(beta_t, device=mu.device),
            "perplexity": perplexity,
            "kl_per_dim": kl_elementwise.mean(),
            "active_dims": au_active_units,
            "kl_active_dims": kl_active_dims,
        }

    @torch.no_grad()
    @evaluating
    def generate_from_latent(self, z: torch.Tensor, vocab=None,
                             max_length: Optional[int] = None,
                             temperature: float = 1.0,
                             greedy: bool = False) -> List[str]:
        self.eval()
        vocab = vocab or self.vocab
        max_len = self.max_length if max_length is None else max_length
        if max_len < 1 or not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("max_length 须为正，temperature 须有限且为正")
        generated: List[str] = []

        for i in range(z.size(0)):
            seq = [vocab.sos_idx]
            cur_z = z[i : i + 1]
            h = self.latent_to_hidden(cur_z).reshape(1, self.decoder_num_layers, self.hidden_dim)
            h = h.transpose(0, 1).contiguous()

            for _ in range(max_len):
                cur_tok = torch.tensor([[seq[-1]]], dtype=torch.long, device=z.device)
                dec_in = torch.cat([self.embedding(cur_tok), cur_z.unsqueeze(1)], dim=2)
                out, h = self.decoder(dec_in, h)
                step_logits = self.output_projection(out)[0, 0].clone()
                step_logits[[vocab.pad_idx, vocab.sos_idx, vocab.unk_idx]] = -torch.inf
                if greedy or temperature <= 1e-5:
                    next_tok = int(torch.argmax(step_logits).item())
                else:
                    probs = F.softmax(step_logits / temperature, dim=0)
                    next_tok = int(torch.multinomial(probs, num_samples=1).item())
                seq.append(next_tok)
                if next_tok == vocab.eos_idx:
                    break
            generated.append(vocab.decode(seq) if seq[-1] == vocab.eos_idx else "")
        return generated


class SMILESDataset(Dataset):
    """为教师强制预对齐右移输入与左移目标的分子序列数据集"""

    def __init__(self, smiles_list: List[str], vocab, max_length: int = 80):
        self.vocab = vocab
        self.max_length = max_length
        self.encoded_data: List[List[int]] = []
        self.valid_smiles: List[str] = []

        for smi in smiles_list:
            if isinstance(smi, str) and smi.strip():
                toks = vocab.encode(smi)
                if len(toks) <= max_length + 1:
                    self.encoded_data.append(toks)
                    self.valid_smiles.append(smi)
        if not self.encoded_data:
            raise ValueError(f"编码后无有效样本留存，请增大 max_length（当前为 {max_length}）。")

    def __len__(self) -> int:
        return len(self.encoded_data)

    def __getitem__(self, idx: int) -> Dict:
        toks = self.encoded_data[idx]
        inp, tgt = toks[:-1], toks[1:]
        inp_pad = (inp + [self.vocab.pad_idx] * (self.max_length - len(inp)))[: self.max_length]
        tgt_pad = (tgt + [self.vocab.pad_idx] * (self.max_length - len(tgt)))[: self.max_length]
        return {
            "input": torch.tensor(inp_pad, dtype=torch.long),
            "target": torch.tensor(tgt_pad, dtype=torch.long),
            "length": min(len(inp), self.max_length),
            "smiles": self.valid_smiles[idx],
        }


class MolecularTrainer:
    """支持 BasicAutoencoder 与 VAECYC 双架构、内置梯度裁剪、早停与活跃潜维度监控的训练器"""

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 device: torch.device, gradient_clip_val: float = 2.0,
                 early_stopping_patience: int = 10):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.gradient_clip_val = gradient_clip_val
        self.patience = early_stopping_patience
        self.best_val_loss = float("inf")
        self.best_state_dict = None
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [], "perplexity": [], "kl_weight": [], "active_dims": []
        }

    def _forward_and_loss(self, batch: Dict, eval_mode: bool = False) -> Dict[str, torch.Tensor]:
        inp = batch["input"].to(self.device)
        tgt = batch["target"].to(self.device)
        lengths = batch["length"]
        if isinstance(self.model, VAECYC):
            logits, mu, logvar = self.model(inp, tgt, lengths=lengths)
            # 验证集模型选择固定在恒定参考权重 max_kl_weight 下评估，防止早停机制偏向周期起点 beta_t ≈ 0 的未正则化快照！
            override_w = self.model.max_kl_weight if eval_mode else None
            return self.model.loss_function(logits, tgt, mu, logvar, kl_weight_override=override_w)
        recon, z = self.model(inp)
        return self.model.loss_function(recon, tgt, z)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, num_epochs: int) -> Dict[str, List[float]]:
        if num_epochs < 1 or len(train_loader) == 0 or len(val_loader) == 0:
            raise ValueError("训练轮数和两个 DataLoader 均须非空")
        if isinstance(self.model, VAECYC):
            # 以实际批次数确定周期，兼容 drop_last；完整续训须恢复同一调度配置。
            self.model.dataset_size = len(train_loader) * self.model.batch_size
            self.model.max_epochs = num_epochs
        no_improve = 0
        for epoch in range(num_epochs):
            self.model.train()
            tr_loss, tr_ppl, tr_act = 0.0, 0.0, 0.0
            for batch in train_loader:
                self.optimizer.zero_grad()
                out = self._forward_and_loss(batch, eval_mode=False)
                if not torch.isfinite(out["loss"]):
                    raise ValueError("训练损失非有限，请检查输入与 logvar")
                out["loss"].backward()
                if self.gradient_clip_val > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)
                self.optimizer.step()
                tr_loss += out["loss"].item()
                tr_ppl += out["perplexity"].item()
                tr_act += out.get("active_dims", torch.tensor(0.0)).item()

            self.model.eval()
            va_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    val_loss = self._forward_and_loss(batch, eval_mode=True)["loss"]
                    if not torch.isfinite(val_loss):
                        raise ValueError("验证损失非有限")
                    va_loss += val_loss.item()

            n_tr, n_va = max(1, len(train_loader)), max(1, len(val_loader))
            avg_tr, avg_va = tr_loss / n_tr, va_loss / n_va
            self.history["train_loss"].append(avg_tr)
            self.history["val_loss"].append(avg_va)
            self.history["perplexity"].append(tr_ppl / n_tr)
            if isinstance(self.model, VAECYC):
                self.history["kl_weight"].append(self.model.get_kl_weight())
                self.history["active_dims"].append(tr_act / n_tr)

            if avg_va < self.best_val_loss:
                self.best_val_loss = avg_va
                self.best_state_dict = copy.deepcopy(self.model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)
        return self.history


@torch.no_grad()
@evaluating
def evaluate_latent_manifold(model: AbstractMolecularAutoencoder, vocab,
                             smiles_list: List[str], device: torch.device,
                             noise_levels: Optional[List[float]] = None,
                             num_steps: int = 15) -> Tuple[float, Dict[float, List[float]]]:
    """定量评测潜空间线性插值平滑度（Interpolation Smoothness）与多尺度累积噪声扰动连续性曲线"""
    if noise_levels is None:
        noise_levels = [0.1, 0.25, 0.5]
    if num_steps < 1 or any(not np.isfinite(s) or s < 0 for s in noise_levels):
        raise ValueError("步数须为正，噪声尺度须有限非负")
    fp_gen = GetMorganGenerator(radius=2, fpSize=2048)

    def tanimoto_sim(s1: str, s2: str) -> float:
        m1 = Chem.MolFromSmiles(s1) if s1 else None
        m2 = Chem.MolFromSmiles(s2) if s2 else None
        if m1 is None or m2 is None:
            return 0.0
        return float(DataStructs.TanimotoSimilarity(fp_gen.GetFingerprint(m1), fp_gen.GetFingerprint(m2)))

    model.eval()
    # 1. 成对分子线性插值相邻步平均 Tanimoto 平滑度
    interp_scores = []
    for i in range(min(15, len(smiles_list)) - 1):
        t1, t2 = vocab.encode(smiles_list[i]), vocab.encode(smiles_list[i + 1])
        if max(len(t1) - 1, len(t2) - 1) > model.max_length:
            continue
        x1 = torch.tensor([t1[:-1]], dtype=torch.long, device=device)
        x2 = torch.tensor([t2[:-1]], dtype=torch.long, device=device)
        path = model.interpolate_molecules(x1, x2, steps=10, vocab=vocab)
        adj_sims = [
            tanimoto_sim(path[k][0], path[k + 1][0])
            for k in range(len(path) - 1)
            if path[k] and path[k + 1]
        ]
        if adj_sims:
            interp_scores.append(float(np.mean(adj_sims)))

    # 2. 潜空间累积高斯布朗游走 z_k = z_{k-1} + N(0, sigma^2 I) 连续性衰减曲线
    has_greedy = "greedy" in inspect.signature(model.generate_from_latent).parameters
    extra_kw = {"greedy": True} if has_greedy else {}
    continuity_curves: Dict[float, List[float]] = {}

    for sigma in noise_levels:
        step_buckets: List[List[float]] = [[] for _ in range(num_steps)]
        for smi in smiles_list[:50]:
            toks = vocab.encode(smi)
            if len(toks) - 1 > model.max_length:
                continue
            x_in = torch.tensor([toks[:-1]], dtype=torch.long, device=device)
            enc_out = model.encode(x_in)
            z_cur = (enc_out[0] if isinstance(enc_out, tuple) else enc_out).clone()
            for step in range(num_steps):
                z_cur = z_cur + torch.randn_like(z_cur) * sigma
                decoded = model.generate_from_latent(z_cur, vocab=vocab, **extra_kw)
                if decoded:
                    step_buckets[step].append(tanimoto_sim(smi, decoded[0]))
        continuity_curves[sigma] = [float(np.mean(b)) if b else float("nan") for b in step_buckets]

    return (float(np.mean(interp_scores)) if interp_scores else float("nan")), continuity_curves


def run_vaecyc_end_to_end_demo() -> Dict[str, object]:
    """纯内存端到端串联验证：化学子结构 BPE 压缩 -> VAECYC 循环退火训练 -> 先验采样生成 -> 潜空间插值与噪声连续性评测"""
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 构造典型类药分子内联语料（涵盖芳环、酯基、羧基、酰胺、磺酰胺、卤代芳烃等常见药效团）
    seed_molecules = [
        "CC(=O)OC1=CC=CC=C1C(=O)O",          # 阿司匹林
        "CC(=O)NC1=CC=C(O)C=C1",             # 对乙酰氨基酚
        "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",     # 布洛芬
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",      # 咖啡因
        "CC1=CC=C(C=C1)S(=O)(=O)N",          # 对甲苯磺酰胺
        "COC1=CC=C(CC(=O)O)C=C1",            # 对甲氧基苯乙酸
        "ClC1=CC=C(C=C1)C(=O)NC2=CC=CC=C2",  # 氯代苯甲酰苯胺
        "CCOC(=O)C1=CC=C(N)C=C1",            # 苯佐卡因
    ]
    corpus = seed_molecules * 32  # 扩增样本用于快速闭环演示

    # 1. 验证字符级分词 vs 子结构 BPE 分词压缩率
    char_vocab = Vocab(corpus)
    bpe_vocab = SubstructureBPEVocab(corpus, num_merges=40, min_freq=4)
    aspirin = seed_molecules[0]
    c_toks, s_toks = char_vocab.encode(aspirin), bpe_vocab.encode(aspirin)
    assert bpe_vocab.decode(s_toks) == aspirin, "子结构分词往返解码不一致"

    # 2. 构建数据集与轻量级 VAECYC 实例（确保总步数 >= n_cycles）
    train_ds = SMILESDataset(corpus[:224], bpe_vocab, max_length=32)
    val_ds = SMILESDataset(corpus[224:], bpe_vocab, max_length=32)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = VAECYC(
        vocab=bpe_vocab, latent_dim=16, max_length=32, embed_dim=64, hidden_dim=128,
        encoder_num_layers=2, decoder_num_layers=2, max_kl_weight=0.2,
        n_cycles=2, cycle_ratio=0.6, word_dropout=0.1, free_bits=0.1,
        max_epochs=6, dataset_size=len(train_ds), batch_size=32,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    trainer = MolecularTrainer(model, optimizer, device=device, gradient_clip_val=2.0)
    history = trainer.fit(train_loader, val_loader, num_epochs=6)

    # 3. 从标准正态先验采样生成分子并评测潜空间平滑度
    z_prior = torch.randn(32, model.latent_dim, device=device)
    sampled_smiles = model.generate_from_latent(z_prior, temperature=0.8)
    smoothness, cont_curves = evaluate_latent_manifold(
        model, bpe_vocab, seed_molecules, device=device, noise_levels=[0.1, 0.25], num_steps=5
    )
    return {
        "aspirin_compression_ratio": len(c_toks) / len(s_toks),
        "final_val_loss": history["val_loss"][-1],
        "sampled_examples": sampled_smiles[:3],
        "interp_smoothness": smoothness,
        "continuity_sigma_0.1": cont_curves[0.1],
    }
```

> **核心工程实现要点提炼**：
> 1. **模型快照与完整续训不同**：`step_count` 随模型快照保存，但完整续训还需 optimizer、随机数状态、采样器、已完成 epoch 和不变的退火配置。本示例 Trainer 用于一次 fit 的教学流程，并未实现完整断点恢复；历史损失是批次均值的平均，变长批次下也非全语料 token PPL。
> 2. **CUDA 可复现性**：严格确定性支持依赖 PyTorch、CUDA/cuDNN 版本及具体算子。应按环境配置并记录；`warn_only=True` 允许继续执行不确定算子，不提供严格复现保证。
> 3. **调度与超参数**：按实际 DataLoader 批次数计算训练步数，周期至少包含一次更新。潜维度、KL 权重、Free Bits、词丢弃和周期数均需验证集调参；本章默认值是示例配置，不是随数据规模成立的缩放定律。

#### （2）定量基准对决：`BasicAutoencoder` vs. `VAE-CYC`

下表汇总了完整 MOSES 训练集上两套代表性架构配置的历史评测结果（注意：从基础自编码器升级至 `VAE-CYC` 同时改变了子结构分词词表、循环编解码主干与循环 KL 退火正则，因此跨行差异反映的是整体系统配置表现而非单一模块的孤立因果增益；同时有限采样规模下的 `0.0%` 或 `100.0%` 观测比例不等同于总体精确概率）。

**表 10.1：确定性基础自编码器与循环退火变分自编码器在 MOSES 测试集上的全方位指标对比**

| 模型架构 | 重构词元准确率 (Token Acc $\uparrow$) | 重构指纹相似度 (Tanimoto $\uparrow$) | 合法重构率 (Valid Recon $\uparrow$) | **随机先验采样有效率 (Validity $\uparrow$)** | **生成唯一率 (Uniqueness $\uparrow$)** | **潜空间插值平滑度 (Interp Smoothness $\uparrow$)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BasicAutoencoder`（字符级 + MLP）** | 0.994 | 0.870 | 0.882 | **0.000** | 无合法样本（程序填 0） | 0.360 |
| **`VAE-CYC`（SPE + 双向/潜拼接 GRU）** | **0.996** | **0.910** | **0.913** | **0.865 (86.5%)** | **1.000 (100.0%)** | **0.790** |

`VAE-CYC` 不仅将重构指纹相似度与合法重构率双双推高至 **91% 以上**，更将随机先验采样生成有效率从 **0.0% 跃升至 86.5%（且生成样本 100% 唯一无重复）**，同时潜空间线性插值平滑度从 `0.360` 大幅提升至 **`0.790`**。

#### （3）潜空间流形连续性的双重实验验证：线性/球面插值与多尺度噪声扰动

![图 10.14：VAE-CYC 潜空间线性插值实验——沿天然产物相似性评分（NP-likeness）梯度平滑演化的新分子序列](images/book_pdf/p0945_img1_oid29879.png)

> **图 10.14 核心机制解析**：图示一条按 NP-likeness 着色的插值路径。需逐点检查合法性、规范化去重和实际 NP 分数；图示路径不能证明每个坐标均生成新分子、所有属性单调或全空间无空洞。

![图 10.15：VAE-CYC 潜空间在多尺度累积高斯噪声扰动下的结构相似度平滑衰减曲线](images/book_pdf/p0946_img1_oid29907.png)

> **图 10.15 核心机制解析**：对测试集分子起始潜向量施加多步累积高斯扰动 $\mathbf{z}_k = \mathbf{z}_{k-1} + \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$（对比 $\sigma \in \{0.1, 0.25, 0.5\}$ 三档步长），度量每一步解码分子与起始分子的平均 ECFP4 Tanimoto 相似度。在局部探索尺度（$\sigma = 0.1$）下，结构相似度随步数呈极其平缓的渐进式衰减而非断崖式崩塌，提示已测试邻域的结构变化较缓；它没有检验性质奖励的平滑性、策略收敛或多目标优化收益。

#### （4）分子序列 VAE 常见训练故障诊断与超参数处方速查表

**表 10.2：分子变分自编码器典型失效模式、监控特征与工程调优处方**

| 典型失效模式 | 核心监控指标异常表现 | 根因诊断方法 | 工程修复与调优处方 |
| :--- | :--- | :--- | :--- |
| **后验坍缩** | 原始 KL 很小，或改变/打乱潜变量几乎不影响生成与重构 | 联合检查留出集 AU、原始 KL 和潜变量干预；Free Bits 后的损失含下限，不能据它判断真实 KL | 比较退火、词丢弃、解码容量和潜拼接消融；不存在通用50% AU 或固定 PPL 周期诊断阈值 |
| **生成有效率偏低（Low Validity）** | 在固定采样协议下，Validity 低于预设项目基线 | 统计 RDKit 报错类别（未闭合环数字、未配对括号或超价原子），区分长程依赖、训练分布与采样温度的影响 | 对照增加解码容量、降低温度与约束解码，联合检查合法率和多样性；SELFIES 或图层级表示需要重新训练。Scheduled Sampling 改变训练前缀分布，但一般不再优化一致的最大似然目标，不能视为必然改善生成质量的修复 |
| **生成模式坍缩（Mode Collapse）** | 固定采样协议下 Validity 高但 Unique@K 或内部多样性低 | 联合检查潜变量干预、训练/后验覆盖、原始 KL 和解码温度；仅编码均值聚簇不足以定位原因 | 按验证集消融潜维度、KL 调度、解码器及采样温度，避免预设通用维度或权重区间；同时监控重构与先验生成 |

---

### 10.4.6 从生成模型到强化学习策略：目标、信用分配与预算协议

**先确定需要优化的回报。** 对自回归分子生成，令 $s_t=(c,x_{<t},H-t)$，其中 $c$ 为靶点与设计约束，动作是合法下一词元，转移是追加词元；`<eos>`、不可恢复的无效状态或长度上限触发终止。仅完整分子获得终局奖励，其余步为零，通常取有限时域 $\gamma=1$，避免无意偏好更短分子。动作掩码后必须重新归一化概率，并在采样和训练时使用同一动作集合；截断或解码失败也计入尝试分母。前缀奖励若依赖历史去重缓存，状态还需包含相应历史摘要，或明确这是历史相关的非平稳训练目标。

在固定评分器和初始状态分布下，令 $J=\mathbb E[\sum_{t<T}\gamma^t r_t]$、$G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k$，则轨迹 $\tau$ 的策略梯度可写为

$$\nabla_\psi J=\mathbb E_{\tau\sim\pi_\psi}\left[\sum_{t<T}\gamma^t\nabla_\psi\log\pi_\psi(a_t\mid s_t)\bigl(G_t-b(s_t)\bigr)\right].$$

这里按完整轨迹逐步求和，因此在 $\gamma<1$ 时保留外层 $\gamma^t$；上述终局分子设计取 $\gamma=1$ 时该因子消失。实现 score-function 损失时，应对回报/优势估计停止梯度，基线可用独立损失拟合。

基线 $b$ 不依赖当前动作时可降低方差；离散 SMILES 解码和奖励无需可微。连续潜动作的 PPO/SAC 也不要求梯度穿过 RDKit，但需要定义动作范围、边界处理、固定解码协议和终止规则。SAC 的最大熵目标还含熵项，不能把它与无熵的期望回报完全等同。若部署目标是预算内最佳分子，逐步重复支付 $R(x_t)$ 会奖励在同一高分分子附近停留；可改为终局最佳值，或在 $\gamma=1$ 下用 $B_{t+1}-B_t$，其中 $B_t$ 是迄今最佳可行分数。这样累计奖励望远镜求和为最终改进，并需把 $B_t$ 纳入状态。一般势函数塑形采用 $\gamma\Phi(s_{t+1})-\Phi(s_t)$，保持最优策略的结论还要求匹配折扣和终止边界。

**先验约束与 VAE 的 KL 是不同对象。** 分子分布层面的一个明确目标为

$$J_\lambda(\pi)=\mathbb E_{x\sim\pi}[R(x)]-\lambda D_{\mathrm{KL}}(\pi(x)\Vert p_{\mathrm{prior}}(x)),\quad \lambda>0.$$

在共同支持集和归一化常数有限的条件下，其不受参数化限制的最优分布为 $\pi^*(x)\propto p_{\mathrm{prior}}(x)\exp(R(x)/\lambda)$。对相同终止协议的自回归轨迹，链式法则把轨迹 KL 展开为策略访问状态下的逐步条件 KL；不同 SMILES 轨迹可能对应同一分子图，所以轨迹 KL 与去重分子图分布的 KL 仍需区分。VAE 中的 $D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z))$ 约束的是编码后验，不能替代策略对先验的约束。REINVENT 的增广对数似然平方损失是特定的采样优化代理目标，不能仅凭“含先验”就与上述 KL 正则目标、PPO 的 clipped objective 或单调策略改进保证画等号。

- **`REINVENT` 增广对数似然（Augmented Log-Likelihood，Olivecrona et al. 2017）的精确方程与防模式坍缩桶记忆**：
  工业界应用极广的分子强化学习引擎 `REINVENT` 直接用冻结的预训练自回归语言模型作为先验锚点 $p_{\text{prior}}(\tau)$，对代理策略 $\pi_\psi(\tau)$ 采出的词元序列轨迹 $\tau$ 定义**增广目标对数似然** $\log \pi_{\text{aug}}(\tau) \triangleq \log p_{\text{prior}}(\tau) + \sigma R(\tau)$（标量系数 $\sigma > 0$ 平衡奖励强度与化学先验似然），并最小化在线采样平方误差：
  $$\mathcal{L}_{\text{REINVENT}}(\psi) = \mathbb{E}_{\tau \sim \text{sg}[\pi_\psi]} \!\left[ \Big( \underbrace{\log p_{\text{prior}}(\tau) + \sigma R(\tau)}_{\text{增广目标（停止梯度）}} - \log \pi_\psi(\tau) \Big)^2 \right]$$
  对参数 $\psi$ 求导（注意期望采样分布停止梯度 `sg`）得单样本更新方向：$\nabla_\psi \mathcal{L} = -2\big(\log p_{\text{prior}}(\tau) + \sigma R(\tau) - \log \pi_\psi(\tau)\big)\nabla_\psi \log \pi_\psi(\tau)$。注意由于 $\log p_{\text{prior}}(\tau) + \sigma R(\tau)$ 未减去未知的对数配分函数常数 $\log Z = \log \sum_{\tau'} p_{\text{prior}}(\tau')e^{\sigma R(\tau')}$，严格零损失在数学上无法对全部轨迹同时达成，长时间迭代仍会向单一高分母核坍缩——为此生产级 `REINVENT` 强制耦合两大外围稳定器：① **高分经验回放池（Experience Replay）** 缓解遗忘稀有高分骨架；② **基于 Bemis-Murcko 骨架桶计数惩罚的多样性过滤器（Diversity Filter, DF）**——一旦某一化学母核累计产出超过 $M_{\text{bucket}}$（如 `25`）个高分衍生分子，后续再落入该母核桶的轨迹奖励强制归零 $R(\tau) \leftarrow 0$，逼迫策略持续跨越壁垒搜寻全新专利母核！

**模型收益须在独立证据上成立。** 固定训练数据版本、奖励归一化、oracle、动作约束、种子和预算，比较预训练直接采样加筛选、随机/进化搜索、潜空间 BO 和 RL。同时报告每次尝试的合法率、去重率、满足全部约束的命中数、best-so-far 曲线、多样性和成本。奖励中的 SA、QED、预测亲和力与模型分歧都是代理；独立检验应优先采用实验标签或具有不同误差来源的评价，并按化学系列或时间留出。在线重训 oracle 时记录版本并分段报告，否则不同轮次的奖励上升可能只来自评分尺度变化。

> **VAE 代码的评估边界**：示例以每个非填充词元的平均重构交叉熵加每分子的 KL 构造训练目标，其尺度不同于按分子求序列对数似然的标准负 ELBO；$\beta$ 会随分词和长度分布改变含义。验证阶段用后验均值解码也是确定性重构代理，并非对 $q(z\mid x)$ 积分的 ELBO 估计。8 个种子分子的重复语料演示只检验训练链路，不提供未见分子泛化证据。表10.1同时改变词表、架构和正则化，不能据此归因某一模块的独立收益；历史数值须配套数据快照、权重与评估脚本才能复现。相邻步 Tanimoto 高也可能来自重复解码，应同时报告路径唯一率、端点重构率和实际性质变化。

## 10.5 本章核心知识全景复盘与工程避坑清单

### 1. 深度分子生成模型三阶段架构演进全景对比

**表 10.3：从确定性全连接自编码器到序列 `VAE-CYC` 的技术演进脉络**

| 演进阶段 | 分子分词策略 | 编码器与解码器主干 | 潜空间分布与正则机制 | 核心表现与适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **阶段一：`BasicAutoencoder`** | 字符级词表 | 展平 MLP | 无显式采样先验约束 | 本次历史配置重构较好，但高斯先验采样失败；并非所有确定性自编码器必然失败 |
| **阶段二：朴素序列 VAE** | 字符级 `Vocab` | 循环编码器 + 仅用 $\mathbf{z}$ 初始化 $\mathbf{h}_0$ 的自回归循环解码器 | 对角高斯云 $\mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$ + 固定或单调升温 $\beta \mathcal{L}_{\text{KL}}$ | 建立连续可采样先验支撑集，但在冗长字符序列与强自回归解码器双重压力下**极易陷入后验坍缩（$I_q(\mathbf{x};\mathbf{z}) \to 0$）** |
| **阶段三：`VAE-CYC`** | SPE/BPE | 双向编码、逐步潜拼接解码 | 循环退火、Free Bits、词丢弃 | 历史指标见表10.1；需消融和独立预算实验检验对 RL 的实际收益 |

### 2. 分子生成建模实战避坑清单（Engineering Checklist）

- [ ] **特殊词元契约锁定与 `<pad>` 嵌入行清零**：所有分词器统一固定 `<pad>=0, <sos>=1, <eos>=2, <unk>=3`；凡对 `nn.Embedding(..., padding_idx=0)` 执行自定义随机初始化（如 `nn.init.normal_`）后，必须显式调用 `weight[0].fill_(0.0)` 恢复零向量，防止被冻结梯度的随机非零填充噪声污染短序列编码。
- [ ] **双字符金属符号碰撞检查与 `<eos>` 截断保护**：采用字符占位符替换方案时务必校验原始分子库不含同符号重金属元素（如钨 `W`、钇 `Y`）；设定 `max_length` 时预留 `<sos>` 与 `<eos>` 位置，绝不允许截断操作丢弃 `<eos>` 终止符。
- [ ] **严守单次移位对齐，杜绝教师强制“双重移位”**：当 `Dataset` 已输出右移 `input = tokens[:-1]`（`<sos>` 开头）与左移 `target = tokens[1:]`（`<eos>` 结尾）时，模型 `forward` 内必须直接以 `input` 作为解码器输入并与 `target` 逐位计算交叉熵，严禁在 `forward` 和 `loss_function` 中再次切片移位。
- [ ] **评估异常显式暴露，禁止裸 `except` 静默吞错**：在编写潜空间连续性与插值评估循环时，切勿使用无日志的裸 `except Exception: continue`——参数名拼写偏差或序列超长若被静默吞没，会把“代码异常无数据”伪装成“模型潜空间得分为 0.0”的虚假结论。
- [ ] **区分训练随机态与推理确定态**：重构基准评测、化学空间降维可视化及成对分子潜空间插值前，务必切换 `model.eval()` 并采用后验均值 $\boldsymbol{\mu}$ 作为分子坐标，消除重参数化采样噪声对流形几何测量的干扰。

## 阅读自测

**为什么无有效输出时条件唯一率的分母为零？**

合法集合为空时，以合法数为分母的唯一率是 0/0。程序填 0 便于汇总，应同时报告有效数，避免解释成重复生成同一个分子。

**变分编码器的重构项和 KL 项各约束什么？**

重构项约束给定潜编码时对数据的解释能力；KL 项惩罚后验与先验的偏离。两项的相对尺度取决于对词元和分子的归一化。

**循环网络的梯度如何沿序列传播，门控怎样改变传播路径？**

反向传播要沿时间步累乘局部雅可比。门控提供保留与更新状态的不同路径，改善长程梯度传递条件。

**SPE 怎样改变词表、序列长度及比较的计算预算？**

常见片段合并为子词会增大词表、缩短序列。比较方法时须固定数据并说明训练预算，词元单位变化后困惑度不能直接横比。

**用正确前缀评估下一词元和完整自由生成，各测到了什么？**

教师强制下的指标评价正确前缀条件下的下一词元。自由生成会把自己的错误继续送回模型，应用整串或结构指标检查。

**怎样把词元交叉熵转为困惑度，再与自由生成作比较？**

非填充词元的平均交叉熵取指数给出困惑度。比较先验采样时应另统计尝试、返回、有效和唯一结构数。
