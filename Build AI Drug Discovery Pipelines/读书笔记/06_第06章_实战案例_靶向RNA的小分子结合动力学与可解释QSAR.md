# 第 6 章：实战案例——靶向 RNA 的小分子结合动力学与可解释 QSAR

> **本章核心脉络**：本章面向前沿且样本极度稀缺的**小分子靶向 RNA 药物研发（以 48 个 HIV-1 TAR RNA 配体为精细模式系统）**与**大规模 RNA 优势化学空间边界解析（近 8 万个 ROBIN vs. BindingDB 分子）**两大递进场景，串联起从底层物理构象特征到可解释机器学习的完整闭环：首先通过**生理 pH 窗口质子化/互变异构枚举（Protomer Search）+ 距离几何构象生成（ETKDGv3）+ 分子力场能量最小化（UFF/MMFF94）+ 玻尔兹曼统计热力学加权（Boltzmann Weighting）**提取高保真三维描述符；随后结合**表面等离子体共振（SPR）结合动力学参数（$k_{\text{on}}, k_{\text{off}}, K_D$）对数正态化、两阶段冗余特征精炼、主成分分析（PCA 奇异值分解）降维与 Kennard-Stone 代表性采样算法（KSA）**构建无偏建模基底；接着遵循 **OECD 监管级 QSAR 五准则**与 **Topliss 经验法则**构建全显著多元线性回归方程，并通过帽子矩阵**杠杆值（Leverage）与 Williams 图**严格界定适用域；最后深入推导**梯度提升机（XGBoost）二阶泰勒展开目标与精确分裂增益公式**，对比局部有限差分偏导数在树模型上的阶梯失效机制，并用博弈论 **SHAP / TreeSHAP** 解密驱动小分子选择性结合 RNA 的结构设计规律。

---

## 本章知识体系导览

1. **靶向 RNA 药物发现与三维分子特征工程（6.1 节）**：RNA 靶点长期被视为“难成药”的三大生物物理壁垒、HIV-1 反式激活响应元件（TAR RNA）与 Tat 蛋白转录延伸调控机制、48 个配体五大化学家族拆解；0D/1D/2D/3D 分子描述符四级体系、生理 pH 窗口下的质子化与互变异构空间搜索（`dimorphite-dl` + RDKit）、距离几何与 ETKDGv3 构象采样、分子内张力四大物理来源、力场优化（UFF/MMFF94）与玻尔兹曼热力学加权平均公式及三维描述符三大工程陷阱；SPR 光学传感原理与结合动力学/热力学参数（$k_{\text{on}}, k_{\text{off}}, K_D$）。
2. **数据精炼、Kennard-Stone 代表性划分与 PCA 降维（6.2 节）**：动力学常数自然对数变换的四大数理统计价值、近常量与高共线性描述符两阶段迭代清洗及防泄漏规范；小样本下随机划分的坍缩风险与 **Kennard-Stone 算法（KSA）** 伪逆稳健马氏距离/欧氏距离分步推导；维度灾难（统计稀疏性 vs. 计算复杂度）与非均匀性祝福、**PCA 协方差特征分解与 SVD 奇异值分解等价性证明**、保留主成分数 $k$ 的三种启发式判据（Kaiser 特征值准则、累计解释方差比 PVE 准则、碎石图拐点准则）。
3. **OECD 规范 QSAR 建模工作流与适用域 Williams 图诊断（6.3 节）**：LASSO $L_1$ 正则化初筛 + **Topliss 经验法则**约束下的穷举多元线性回归（MLR）子集寻优、回归系数双侧 $t$ 检验与 $p$ 值推导；Hansch 抛物线方程与 Free-Wilson 取代基加和模型双源流、OECD QSAR 五大监管验证准则；帽子矩阵（Hat Matrix）**杠杆值 $h_i = \tilde{\mathbf{x}}_i^\top(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{x}}_i$**、迹恒等式 $\operatorname{tr}(\mathbf{H}) = p+1$、警戒阈值 $h^* = 3(p+1)/n$、内部学生化残差与 **Williams 图四象限物理诊断**。
4. **梯度提升机（XGBoost）与模型无关可解释性 SHAP（6.4 节）**：ROBIN（2,003 个 RNA 结合物）vs. BindingDB（77,678 个蛋白质结合物）化学空间判别任务；Bagging 与 Boosting 的方差-偏差对偶、**XGBoost 二阶泰勒展开目标函数、正则化闭式最优叶权重 $w_j^* = -\frac{G_j}{H_j+\lambda}$ 与精确分裂增益公式推导**、内置三大全局重要性（Gain / Coverage / Frequency）；中心差分局部偏导数的双误差权衡及其在分段常数树模型上的失效机制、合作博弈论 **Shapley 值精确公式与四大唯一性公理、TreeSHAP 多项式时间加速机制**，以及四大核心可视化（全局蜂群图、队列柱状图、单分子瀑布图、非线性依赖与交互散点图）。

![图 6.1：靶向 RNA 小分子结合动力学 QSAR 建模与可解释性分析端到端全流程架构](images/book_pdf/p0233_img1_oid7544.png)

> **【图解与核心机制剖析】**  
> 纵向三级流水线清晰串联了小样本动力学精细建模与大样本化学空间判别的九大技术模块：  
> 1. **结构表征层（Structure，浅粉色）**：从二维连接表出发，探索生理 pH 下的质子化/互变异构空间（Protomer Search Space）与三维构象采样（Conformer Sampling），经分子力场（Force Fields）能量最小化后做玻尔兹曼热力学加权平均（Boltzmann Averaging），再经方差与相关性检验精炼描述符；  
> 2. **生物活性层（Activity，中粉色）**：围绕靶向 RNA 化学空间收集配体，利用表面等离子体共振（SPR）实验测定结合速率 $k_{\text{on}}$、解离速率 $k_{\text{off}}$ 与平衡解离常数 $K_D$ 并完成对数正态化转换；  
> 3. **建模与机理解释层（Modeling & Interpretation，深酒红色）**：先经 PCA 降维与 Kennard-Stone 算法（KSA）完成均匀空间覆盖划分，再用 LASSO 初筛特征，分别构建可解释线性 QSAR 方程与梯度提升树（XGBoost），通过内外部验证与适用域（Applicability Domain）审查可靠性，最终运用模型专属特征重要性、局部敏感性分析与博弈论 Shapley 值（SHAP）指导结构优化。

---

## 6.1 小分子靶向 RNA 结合：生物学机制、三维描述符与 SPR 动力学

### 6.1.1 为什么靶向 RNA 既极具战略价值又困难重重？HIV-1 TAR RNA 模式系统

传统小分子药物研发长期聚焦于**蛋白质靶点**；然而人类基因组中仅约 $1.5\%$ 的序列编码蛋白质，而广泛基因组区域可观察到转录；“被转录”不等于已证明具有功能，各研究的转录比例也依测定与阈值而异。小分子特异性结合目标 RNA 结构基序后，可通过多重机制干预疾病进程：
- **竞争性阻断致病性 RNA–蛋白质相互作用（RNA-Protein Interaction）**；
- **变构调控前体 mRNA 的可变剪接模式（Alternative Splicing）**（例如治疗脊髓性肌萎缩症 SMA 的口服小分子获批药物利司扑兰 Risdiplam）；
- **诱导病理性 RNA 降解或选择性抑制原癌基因 mRNA 核糖体翻译**。

尽管前景广阔，设计高选择性、高亲和力的**靶向 RNA 类药小分子**面临三大根本性生物物理壁垒：
1. **缺乏深埋疏水结合口袋**：不同于球状蛋白质普遍具备界限分明、深邃且富含非极性侧链的疏水活性腔，RNA 磷酸二酯骨架表面携带高密度负电荷且高度亲水溶剂化，极少形成传统意义上的封闭疏水口袋。
2. **单体化学组成高度同质，选择性极难保障**：蛋白质由 20 种侧链理化性质千差万别的氨基酸组装而成；而 RNA 仅由 **4 种化学结构高度相近的核糖核苷酸（A、U、G、C）** 构成，高度相似的茎环（Stem-loop）、内环（Internal loop）与膨出区（Bulge）二级结构基序在整个细胞转录组中反复重现，极易引发脱靶结合。
3. **剧烈的构象动态柔性与高分辨率实验数据稀缺**：RNA 在溶液中时刻在多个低能构象态之间动态互变（Conformational Interconversion），瞬态结合腔随热涨落开合。这不仅制约了复合物晶体结构解析，也导致高质量公开结合动力学数据集规模极小——**提示在小样本下评估三维与静电特征的增量价值，同时保留二维基线**。

#### HIV-1 反式激活响应元件（TAR RNA）模式系统与 48 配体数据集
作为检验靶向 RNA QSAR 方法论的标准模式系统（Cai et al., 2022），**HIV-1 反式激活响应元件（Transactivation Response element, TAR RNA）** 具有明确的抗病毒机理：
- **生物学功能与抗病毒机制**：HIV-1 TAR RNA 是位于每一条新生 HIV-1 病毒转录本 **5' 端、长约 59 个核苷酸（59 nt）** 的高度保守茎环发夹结构（典型HIV-1 TAR含UCU三核苷酸膨出区，序列应以具体构建体为准）。病毒编码的 **Tat（Trans-Activator of Transcription）反式激活蛋白**必须结合 TAR RNA 膨出区，才能招募宿主正性转录延伸因子复合物（P-TEFb）启动病毒基因组的高效全长转录。**利用小分子高亲和力占据 TAR RNA 茎环并阻断 TAR–Tat 复合物组装，可提出抑制转录的机制假说，仍需细胞递送、选择性与抗病毒实验验证**。
- **48 个多样化配体的五大化学家族构成**：实验集囊括了 48 个具有完整动力学测定的代表性小分子（含 29 个已知 TAR 配体与 19 个靶向其他 RNA 基序的优势骨架分子），横跨五大结构类别：

| 化学家族缩写与名称 | 样本数 | 核心化学结构特征与核酸识别机制 |
| :--- | :---: | :--- |
| **AG — 氨基糖苷类（Aminoglycosides）** | 9 | 多氨基修饰的亲水多糖类抗生素（如新霉素 B、巴龙霉素、妥布霉素），天然结合细菌核糖体 16S rRNA，富含质子化伯胺正电荷但分子量偏大、跨膜性弱 |
| **DMA — 二甲基阿米洛利类（Dimethyl amilorides）** | 17 | 含吡嗪甲酰胍核心母核的小分子衍生物，兼具杂环氢键供受体网络与胍基正电锚点，对 RNA 茎环膨出区呈现可调选择性 |
| **DPF — 二苯基呋喃类（Diphenyl furans）** | 12 | 以五元呋喃环为中心桥联两个苯环并携带脒基侧链，兼具弧形平面共轭 $\pi$-堆积能力与大/小沟静电识别活性 |
| **DMZ — 双脒那秦类（Diminazenes）** | 3 | 对称芳香三氮烯二脒类抗寄生虫药骨架，高碱性双端脒基赋予强效核酸沟槽结合能力 |
| **Nucleic Acid Dyes — 核酸荧光染料** | 7 | 嵌入或沟槽结合双链/茎环核酸并在结合后产生荧光增强的芳香杂环分子 |

---

### 6.1.2 分子结构表征：0D–3D 描述符体系、质子化/互变异构搜索与三维构象玻尔兹曼加权

这里有两套描述符来源。研究者报告的 QSAR 系数对应 MOE 产生的结构状态、构象和描述符。开放工具示例用 RDKit 等实现同类处理；即使输入 SMILES 相同，互变规则、电荷模型、构象选择和描述符定义也可能改变同名特征的数值。复核论文回归表要保留原列及单位。换工具后应在相同分子上先逐列比较，再重新拟合并在原划分上评价。直接把新描述符代入旧系数，得到的偏差同时含有表示变化与模型误差。

在仅有 48 个样本的小数据建模中，平面二维指纹难以分辨可旋转侧链折叠与质子化电荷空间排布。为此，必须沿着分子在生理缓冲液中真实存在的两个物理自由度展开系统采样：**微观质子化/互变异构空间（Protomer Space）**与**三维构象空间（Conformer Space）**。

#### （1）0D / 1D / 2D / 3D 分子描述符四级体系对比

| 描述符维度 | 所需几何与拓扑输入 | 典型代表特征示例 | 物理优势、计算代价与构象敏感性 |
| :--- | :--- | :--- | :--- |
| **0D 描述符** | 仅分子式（元素种类与原子计数） | 分子量（`MolWt`）、重原子总数、氮原子计数（`a_nN`）、卤素计数 | 计算极快、与连接拓扑和三维构象完全无关；无法区分任何同分异构体 |
| **1D 描述符** | 官能团片段列表或整体计数属性 | 氢键供体数（`nHBDon` / `a_don`）、氢键受体数、碱性原子数（`a_base`）、摩尔折射率碎片加和 | 化学物理直觉清晰，但丢失官能团之间的拓扑与空间相对位置 |
| **2D 描述符** | 二维分子连接图 $G=(V,E)$ | Wiener 指数、Kier-Hall 路径连接性指数（`Xp-0d`, `Xp-2d`）、部分电荷加权图特征值（`GCUT_PEOE_0`）、电拓扑状态指数（`SssNH`, `MINssCH2`）、电荷分段范德华面积（`PEOE_VSA`） | **对三维旋转与构象变化严格不变**，计算快且数值高度稳健；无法分辨三维空间折叠形状差异 |
| **3D 描述符** | 含显式氢的原子三维笛卡尔坐标 $\{(x_a, y_a, z_a)\}$ | 主转动惯量（PMI）、回旋半径、非球形度、3D-MoRSE 衍射信号（`Mor01m`）、三维分子相互作用场表面/体积矩（`vsurf_*`）、溶剂化能（`E_sol`）、面外弯曲能（`E_oop`） | 精细刻画三维立体轮廓、亲疏水极值分布与偶极空间取向；**对所选三维构象与质子化态高度敏感，需构象采样与力场优化** |

#### （2）第一维搜索：对齐实验缓冲液 pH 的质子化与互变异构空间（Protomer Search Space）
**微观质子化/互变异构体（Protomers）** 是指同一母体分子因**质子化电离状态（Protonation state，得失 $\text{H}^+$ 改变形式电荷）** 或**互变异构（Tautomerization，质子迁移伴随共轭单双键重排）** 差异而形成的微观物种集合。二者在热力学上紧密耦合：杂环氮原子质子化带正电后常驱动环内双键重排以离域稳定正电荷，反之互变异构也会显著改变邻近位点的 $\text{p}K_a$。

- **对齐实验测定 pH 窗口**：由于 HIV-1 TAR RNA 的 SPR 实验在近似生理缓冲液（$\text{pH } 7.4$）中测定，我们调用基于子结构规则与经验 pKa 范围的质子化枚举工具 `dimorphite-dl` 在 **$\text{pH } \in [6.4, 8.4]$** 生理窗口内枚举规则允许的候选质子化态（不保证穷尽热力学显著物种），再对**每一个质子化态**调用 RDKit `TautomerEnumerator` 枚举互变异构体并按规范化 SMILES 去重（例如含 6 个氨基的新霉素 B 在该 pH 窗口内处于部分氨基临界电离区，可枚举出 65 种微观态；48 个配体合计展开为约 1,500 个微观 Protomers）：

```python
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from dimorphite_dl import protonate_smiles

def enumerate_protomers_in_ph_window(
    smiles_list: list[str], ph_min: float = 6.4, ph_max: float = 8.4, max_variants: int = 128
) -> dict[int, list[Chem.Mol]]:
    """在实验测定对应的生理 pH 窗口 [6.4, 8.4] 内联合枚举微观质子化态与互变异构体"""
    tautomer_enumerator = rdMolStandardize.TautomerEnumerator()
    molecule_variants: dict[int, list[Chem.Mol]] = {}

    for idx, smi in enumerate(smiles_list):
        if Chem.MolFromSmiles(smi) is None:
            continue

        # 步骤 1：预测目标 pH 窗口内的全部合理电离质子化 SMILES
        protonated_list = protonate_smiles(
            smi, ph_min=ph_min, ph_max=ph_max, max_variants=max_variants, label_states=False
        )

        # 步骤 2：对每种质子化态进一步枚举互变异构体，并以 Canonical SMILES 严格去重
        variants, seen_canonical = [], set()
        for prot_smi in protonated_list:
            prot_mol = Chem.MolFromSmiles(prot_smi)
            if prot_mol is None:
                continue
            for taut_mol in tautomer_enumerator.Enumerate(prot_mol):
                if taut_mol is None:
                    continue
                can_smi = Chem.MolToSmiles(taut_mol, canonical=True, isomericSmiles=True)
                if can_smi not in seen_canonical:
                    seen_canonical.add(can_smi)
                    variants.append(taut_mol)

        molecule_variants[idx] = variants
    return molecule_variants
```

#### （3）第二维搜索：三维构象空间（Conformer Search Space）、ETKDGv3 与分子力场优化
固定连接拓扑与质子化状态后，分子仍可绕**可旋转单键（Rotatable Bonds）**扭转而呈现众多**构象异构体（Conformers）**。

![图 6.2：艾司奥美拉唑（Esomeprazole）的单一三维构象（左）与基于苯并咪唑母核刚性叠合对齐的 10 个构象系综（右）](images/book_pdf/p0238_img1_oid7682.png)

> **【图解与核心机制剖析】**  
> 左图为艾司奥美拉唑的单一三维球棍构象；右图固定其苯并咪唑稠环母核做最小二乘刚体叠合（使用原子序数通用 SMARTS `c1[#7]c2ccccc2[#7]1` 匹配母核，可同时兼容中性 `[nH]` 互变异构体与去质子化阴离子 `[n-]` 而不发生匹配空集错误）——可见通过中央亚磺酰基连接链的单键旋转，右侧甲氧基吡啶环在三维空间扫出宽广的扇形包络面。

![图 6.3：小分子配体特定低能三维活性构象与靶点结合位点之间的立体几何及静电互补示意](images/book_pdf/p0240_img1_oid7720.png)

> **【图解与核心机制剖析】**  
> 不同三维构象具有不同的分子内势能（Energy Level）与表面电荷排布。唯有同时满足“自身分子内张力能足够低（热力学可布居）”与“空间几何/非共价相互作用与靶点口袋高度互补”的**生物活性构象（Bioactive Conformation）**，才能驱动高效结合。

对于含 $B$ 根可旋转单键的分子，若按 $10^\circ$ 网格暴力穷举扭转角需评估 $36^B$ 个构象。RDKit 采用高效的**距离几何结合实验扭转角知识（ETKDGv3）+ 分子力场局部最小化**四步生成策略：
1. **构建原子对距离上下界矩阵（Distance Bounds Matrix）**：依据二维连接图、共价键长、键角及非键范德华接触半径确定任意原子对 $(i, j)$ 的最大距离上界 $u_{ij}$ 与最小距离下界 $l_{ij}$；
2. **三角不等式边界平滑（Triangle-Bounds Smoothing）**：遍历所有原子三元组 $(i, j, k)$ 迭代收紧距离上下界以满足欧氏空间三角不等式 $u_{ij} \le u_{ik} + u_{kj}$，剪除几何自相矛盾区间；
3. **随机距离采样与三维坐标嵌入（3D Embedding）**：在 $[l_{ij}, u_{ij}]$ 内随机采样距离矩阵并通过度量矩阵特征分解嵌入 $\mathbb{R}^3$；
4. **ETKDGv3 晶体扭转偏好修正与经典力场几何清理（Force-Field Minimization）**：
   - **ETKDGv3 核心机制**（Riniker & Landrum, 2015）：纯距离几何常导致芳环翘曲或二面角反常。ETKDG 在嵌入精修阶段融入了从**剑桥晶体结构数据库（CSD）**统计归纳的数千种**实验扭转角势能偏好（Experimental Torsion, ET）**与**基础立体化学几何约束（Basic Knowledge, K，强制芳环平面性与三键共线性）**，并针对大环与小环构象做了专项强化。
   - **分子内张力能（Molecular Strain）的四大物理组成**：① **空间位阻冲撞（Steric clash）**：非键原子间距小于范德华半径之和引发泡利排斥；② **键角弯曲张力（Angle strain）**：键角偏离理想杂化轨道夹角（如 $sp^3$ 碳的 $109.5^\circ$）；③ **扭转二面角张力（Torsional strain）**：单键旋转处于重叠式能垒峰顶；④ **环张力（Ring strain）**：小环或笼状桥环强迫键长/键角形变。
   - **力场最小化与 $+3\text{ kcal/mol}$ 低能截断（MMFF94 vs. UFF）**：调用 **MMFF94（Merck 分子力场，针对有机类药分子精细参数化）** 或 **UFF（元素覆盖较广，但仍须检查具体原子类型参数）** 执行能量最小化，剔除未收敛构象及高于本次采样最低势能3.0 kcal/mol的构象。此阈值是计算预算选择，较高能构象并非必然非物理，也可能被结合稳定。

#### （4）三维描述符的力场玻尔兹曼近似加权与防溢出分层实现
在绝对温度 $T$ 下，对于**同一共价连接与质子化状态（同一微观 Protomer）**的构象集合，工程上常以经典分子力场最小化势能 $E_i$（单位 $\text{kcal/mol}$）近似构造**玻尔兹曼构象权重（Boltzmann-like Conformer Weighting）**。设构象 $i$ 的势能为 $E_i$、其上计算的某一三维描述符为 $A_i$，则该 Protomer 的构象加权描述符均值 $\langle A \rangle_{\text{prot}}$ 为：

$$\langle A \rangle_{\text{prot}} = \sum_{i} w_i A_i, \qquad w_i = \frac{\exp\!\left(-\dfrac{E_i}{R T}\right)}{\sum_{j} \exp\!\left(-\dfrac{E_j}{R T}\right)} = \frac{\exp\!\left(-\dfrac{E_i - E_{\min}}{R T}\right)}{\sum_{j} \exp\!\left(-\dfrac{E_j - E_{\min}}{R T}\right)}$$

其中**摩尔气体常数 $R \approx 1.9872 \times 10^{-3}\text{ kcal}\cdot\text{mol}^{-1}\cdot\text{K}^{-1}$**（注意能量以摩尔量纲 $\text{kcal/mol}$ 计，分母应配气体常数 $R T$ 而非单粒子玻尔兹曼常数 $k_B T$）；在实验温度 $T = 295\text{ K}$ 下，$R T \approx 0.586\text{ kcal/mol}$。
- **物理近似边界与防溢出数值设计**：当 $\Delta E = E_i - E_{\min} = 3.0\text{ kcal/mol}$ 时，相对权重衰减为 $\exp(-3.0 / 0.586) \approx 0.006$（不足最低能构象的 $0.6\%$）；最右侧等式利用分子分母同乘 $\exp(E_{\min}/RT)$ 将指数自变量平移至 $\le 0$ 区间（最大项恒为 $\exp(0)=1$），消除浮点溢出风险。**统计力学近似说明**：真空经典力场最小化势能 $E_i$ 忽略了水相溶剂化自由能、局部势阱振动构象熵以及对称旋转异构体简并度，因此上式属于工程上广泛采用的**气相势能玻尔兹曼近似加权**，不等同于严格溶液自由能配分函数平均。

```python
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors3D

def generate_low_energy_conformers(
    protomers: list[Chem.Mol], num_confs: int = 20, energy_window_kcal: float = 3.0
) -> tuple[list[Chem.Mol], dict[int, list[float]]]:
    """利用 ETKDGv3 采样三维构象，经 UFF 力场最小化后保留 +3 kcal/mol 窗口内的收敛构象"""
    if num_confs < 1 or not np.isfinite(energy_window_kcal) or energy_window_kcal < 0:
        raise ValueError("构象数须为正，能量窗口须为有限非负值")
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xF00D
    params.numThreads = 4

    valid_protomers: list[Chem.Mol] = []
    protomer_energies: dict[int, list[float]] = {}

    for source_index, prot in enumerate(protomers):
        if prot is None:
            continue
        mol_h = Chem.AddHs(prot)  # 必须显式加氢！缺失显式氢会导致氢键空间取向与立体位阻严重失真
        conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))
        if not conf_ids:
            continue

        if not AllChem.UFFHasAllMoleculeParams(mol_h):
            continue
        try:
            uff_results = AllChem.UFFOptimizeMoleculeConfs(mol_h)
        except Exception:
            continue

        # uff_results 元素为 (converged_flag, energy_kcal)；converged_flag == 0 表示梯度收敛
        converged_energies = {
            cid: float(energy)
            for cid, (conv, energy) in zip(conf_ids, uff_results)
            if conv == 0 and np.isfinite(energy)
        }
        if not converged_energies:
            continue

        # 先收集全部超阈值构象 ID 再统一移除，防止边遍历边修改内部构象容器引发错位
        cutoff_e = min(converged_energies.values()) + energy_window_kcal
        for cid in conf_ids:
            if cid in converged_energies and converged_energies[cid] <= cutoff_e:
                continue
            mol_h.RemoveConformer(cid)

        kept_ids = [c.GetId() for c in mol_h.GetConformers()]
        if kept_ids:
            p_idx = len(valid_protomers)
            mol_h.SetIntProp("_SourceProtomerIndex", source_index)
            valid_protomers.append(mol_h)
            protomer_energies[p_idx] = [converged_energies[cid] for cid in kept_ids]

    return valid_protomers, protomer_energies

def compute_boltzmann_weighted_3d_descriptors(
    protomers_with_confs: list[Chem.Mol],
    protomer_energies: dict[int, list[float]],
    temperature: float = 295.0,
    protomer_fractions: list[float] | None = None,
) -> dict[str, float]:
    """分层计算 RDKit 3D 几何描述符：
    1. 先在每个同一拓扑微观 Protomer 内部按平移势能 exp(-(E - E_min)/(RT)) 计算构象加权均值（严禁跨不同质子化态直接混池比较 UFF 绝对势能！）；
    2. 再按外部给定的溶液微观物种摩尔分数 protomer_fractions（未提供时退化为等权算术平均）跨 Protomer 聚合。
    """
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("温度必须为有限正数，单位 K")
    n_protomers = len(protomers_with_confs)
    if protomer_fractions is None:
        p_weights = np.ones(n_protomers, dtype=float)
    else:
        p_weights = np.asarray(protomer_fractions, dtype=float)
        if p_weights.shape != (n_protomers,):
            raise ValueError("物种分数须与传入的构象分子列表逐项对应")
    if n_protomers == 0:
        return {}
    if not np.isfinite(p_weights).all() or np.any(p_weights < 0) or p_weights.sum() <= 0:
        raise ValueError("物种分数须有限非负且总和为正")
    p_weights = p_weights / p_weights.sum()
    rt = 1.98720425864083e-3 * temperature  # kcal/mol
    per_protomer_means: list[dict[str, float]] = []

    for p_idx, mol_h in enumerate(protomers_with_confs):
        confs = list(mol_h.GetConformers())
        energies = np.asarray(protomer_energies.get(p_idx, []), dtype=float)
        if not confs or energies.shape != (len(confs),) or not np.isfinite(energies).all():
            raise ValueError(f"物种 {p_idx} 的构象与有限能量必须一一对应；不可静默删除后错配物种分数")
        conf_descs = [Descriptors3D.CalcMolDescriptors3D(mol_h, confId=c.GetId()) for c in confs]
        w_conf = np.exp(-(energies - energies.min()) / rt)
        w_conf /= w_conf.sum()
        keys = list(conf_descs[0].keys())
        per_protomer_means.append({
            k: float(sum(w * d[k] for w, d in zip(w_conf, conf_descs)))
            for k in keys
        })

    if not per_protomer_means:
        return {}

    keys = list(per_protomer_means[0].keys())
    return {
        k: float(sum(pw * pm[k] for pw, pm in zip(p_weights, per_protomer_means)))
        for k in keys
    }
```

> **【三维描述符与 SPR 实验数据的工程应用边界】**  
> 1. **跨质子化/互变异构态的经典力场绝对能量不可比**：不同质子化态（原子总数相差 $\text{H}^+$）或互变异构体（共价单双键重排）之间的经典分子力场绝对势能不含成键离解能与溶剂质子化学势，绝不可跨 Protomer 直接混入同一个玻尔兹曼分母；必须如上式先在各微观 Protomer 内部做构象加权，再按溶液 $\text{p}K_a$ 推算的 Henderson-Hasselbalch 摩尔分数做二层加权。  
> 2. **切勿重复计算构象不变的 2D 描述符，并补齐 SPR 实验伪影质控**：2D 描述符仅依赖连接图，计算一次即可；同时在解读 SPR $k_{\text{on}}/k_{\text{off}}$ 标签时需核查表面芯片固定密度过高引发的**传质限制（Mass-transport limitation）与配体再结合伪影（Rebinding）**，并始终与强二维拓扑基线对照量化三维特征的真实增量收益。

---

> **构象与物种索引契约**：优化器只保留收敛、能量有限且落入能量窗口的构象。返回的每个分子通过 `_SourceProtomerIndex` 保存其原始物种位置；若某物种生成失败，外部摩尔分数必须按该映射重新对齐，并报告被排除的总物种分数。加权函数要求传入列表、能量表、物种分数逐项对应，缺失构象会报错。对剩余物种重归一化得到的是条件平均，无法替代完整溶液系综。ETKDG 提供的局部极小构象及其重复次数也不是平衡布居；势阱熵、溶剂化和物种间耦合电离仍需额外模型。

### 6.1.3 生物活性测定：表面等离子体共振（SPR）与结合动力学参数

小分子配体 $\text{L}$ 与固定在传感器表面的靶点 HIV-1 TAR RNA（$\text{R}$）之间的可逆双分子结合反应遵循：

$$\text{R} + \text{L} \underset{k_{\text{off}}}{\overset{k_{\text{on}}}{\rightleftharpoons}} \text{RL}$$

三个核心动力学与热力学实验终点定义如下：
1. **结合速率常数 $k_{\text{on}}$（Association Rate Constant，单位 $\text{M}^{-1}\cdot\text{s}^{-1}$）**：度量游离配体与靶点扩散碰撞、跨越去溶剂化与构象重排能垒形成复合物的速率（越大结合越快）。
2. **解离速率常数**：在单步一级解离模型下，平均驻留时间为 $\tau=1/k_{\mathrm{off}}$，解离半衰期为 $\ln2/k_{\mathrm{off}}$。体内靶点占有率还受再结合、药物暴露及靶点周转影响。
3. **平衡解离常数 $K_D$（Equilibrium Dissociation Constant，单位 $\text{M}$）**：当缔合速率 $k_{\text{on}}[\text{R}][\text{L}]$ 等于解离速率 $k_{\text{off}}[\text{RL}]$ 时：

$$K_D = \frac{[\text{R}][\text{L}]}{[\text{RL}]} = \frac{k_{\text{off}}}{k_{\text{on}}}, \qquad \Delta G^\circ = RT \ln(K_D/C^\circ),\quad C^\circ=1\,\mathrm M$$

$K_D$ 越小，结合吉布斯自由能 $\Delta G^\circ$ 越负，热力学结合亲和力越强。

![图 6.4：表面等离子体共振（SPR）光学传感机制与实时结合-解离传感曲线（Sensorgram）解析](images/book_pdf/p0248_img1_oid7928.png)

> **【图解与核心机制剖析】**  
> - **光学传感原理（左图）**：将生物素化靶点 RNA 固定在镀金传感芯片表面，偏振光经棱镜全内反射激发金膜表面等离子体波，在特定共振角处产生反射光强极小暗带。当流动相中的小分子结合到固定化 RNA 上时，界面纳米薄层质量增加引起局部**折射率（Refractive Index）** 微变，共振暗带角实时偏移并转化为响应单位（RU）时间曲线。  
> - **三阶段动力学拟合（右图）**：① **结合相（Association）**：持续通入配体溶液，响应信号呈指数爬升，拟合曲率与浓度关系求得 $k_{\text{on}}$；② **稳态平衡平台（Equilibrium）**：正逆速率相等，曲线趋平；③ **解离相（Dissociation）**：切换纯缓冲液冲洗芯片，复合物单指数衰减解离，直接拟合衰减时间常数求得 $k_{\text{off}}$，并由比值 $k_{\text{off}}/k_{\text{on}}$ 交叉验证 $K_D$。

![图 6.5：48 个 HIV-1 TAR RNA 配体在双对数动力学平面 $(k_{\text{on}}, k_{\text{off}})$ 上的分布图谱](images/book_pdf/p0249_img1_oid7952.png)

> **【图解与核心机制剖析】**  
> 横轴 $k_{\text{on}}$ 跨越 4 个数量级（$10^2 \sim 10^6\text{ M}^{-1}\text{s}^{-1}$），纵轴 $k_{\text{off}}$ 跨越逾 2 个数量级（$<10^{-2} \sim >10^0\text{ s}^{-1}$），双对数坐标下斜率为 $+1$ 的对角平行线代表等亲和力等值线 $K_D = k_{\text{off}}/k_{\text{on}}$（越靠近右下角亲和力越强）。多电荷氨基糖苷类（AG）聚集在极快结合区，而二甲基阿米洛利（DMA）与二苯基呋喃（DPF）覆盖了宽广的动力学梯度——这种多簇不均匀分布要求数据划分必须兼顾全家族覆盖。

---

## 6.2 数据精炼、Kennard-Stone 代表性划分与 PCA 降维

在 48 个 HIV-1 TAR RNA 配体的 435 维 2D/3D 描述符矩阵上，依次执行**响应变量对数正态化 $\rightarrow$ 两阶段冗余特征精炼 $\rightarrow$ PCA 正交降维 $\rightarrow$ Kennard-Stone 代表性划分**。

### 6.2.1 响应变量自然对数变换与两阶段冗余特征精炼

#### （1）对动力学与热力学常数取自然对数（$\ln K_D, \ln k_{\text{on}}, \ln k_{\text{off}}$）的四大统计物理依据
1. **纠正严重右偏长尾分布**：将跨越数个数量级的原始浓度/速率压缩至均匀对称的线性区间，防止微摩尔/毫摩尔级弱结合样本在最小二乘损失中产生主导杠杆；
2. **方差齐性化（Homoscedasticity）**：生物测定通常具有近似恒定的相对百分比误差，取对数可将乘性比例噪声转化为加性噪声；其高斯性与方差齐性仍是额外假设；
3. **热力学平衡（Van 't Hoff 方程）与过渡态动力学（Eyring–Polanyi 方程）的物理化学统一**：
   - **热力学基态自由能关系**：在恒定绝对温度 $T$ 与标准态参考浓度 $C^\circ = 1\text{ mol/L}$ 下，平衡解离常数 $K_D = k_{\text{off}} / k_{\text{on}}$ 的自然对数与标准结合吉布斯自由能 $\Delta G_{\text{bind}}^\circ$ 严格呈线性正比：
     $$\Delta G_{\text{bind}}^\circ = RT \ln\!\left(\frac{K_D}{C^\circ}\right) = \Delta H_{\text{bind}}^\circ - T\Delta S_{\text{bind}}^\circ$$
   - **过渡态活化能垒与靶点驻留时间（Residence Time, $\tau = 1/k_{\text{off}}$）药理学原理**：根据 **Eyring–Polanyi 过渡态理论**，结合速率常数 $k_{\text{on}}$ 与解离速率常数 $k_{\text{off}}$ 由结合反应坐标上最高过渡态能垒（$\Delta G_{\text{on}}^\ddagger$ 与 $\Delta G_{\text{off}}^\ddagger$）指数控制：
     $$k_{\text{on}} = \frac{\kappa k_B T}{h}(C^\circ)^{-1}\exp\!\left(-\frac{\Delta G_{\text{on}}^\ddagger}{RT}\right), \qquad k_{\text{off}} = \frac{\kappa k_B T}{h}\exp\!\left(-\frac{\Delta G_{\text{off}}^\ddagger}{RT}\right)$$
     其中 $k_B$ 为玻尔兹曼常数，$h$ 为普朗克常数，$\kappa \in (0, 1]$ 为透射系数；两边取对数相减恰好还原热力学恒等式 $\Delta G_{\text{bind}}^\circ = \Delta G_{\text{on}}^\ddagger - \Delta G_{\text{off}}^\ddagger$。这一分解揭示了现代先导化合物优化的核心规律：**平衡常数 $K_D$ 仅取决于游离态与结合态的基态能量差，而决定体内药效持久度的药物-靶点驻留时间 $\tau = 1/k_{\text{off}}$ 则完全受控于解离活化能垒 $\Delta G_{\text{off}}^\ddagger$**！两个 $K_D$ 同为 $10\text{ nM}$ 的 HIV-1 TAR RNA 配体，若配体 A 通过静电长程吸引实现“快结合-快解离”（低 $\Delta G_{\text{on}}^\ddagger$、低 $\Delta G_{\text{off}}^\ddagger$，如部分多电荷氨基糖苷），而配体 B 诱导 RNA 凸环（Bulge）构象重排锁合形成高能过渡态屏障（高 $\Delta G_{\text{on}}^\ddagger$、高 $\Delta G_{\text{off}}^\ddagger$），两者的靶上驻留时间可相差 $10 \sim 100$ 倍，因此在对数域分别独立建模 $\ln K_D$、$\ln k_{\text{on}}$ 与 $\ln k_{\text{off}}$ 能捕获纯亲和力模型丢失的动力学构效信息（注：用分子描述符线性回归拟合 $\ln K_D$ 或 $\ln k_{\text{off}}$ 本质上是线性自由能关系 LFER 的经验近似，基团协同构象耦合与去溶剂化熵焓补偿会使真实势能面偏离严格基团加和性）。
4. **残差诊断**：对数变换不保证响应或残差正态，也不保证方差齐性；需检查拟合残差，并为零值、检出限与截断测量选择适当模型。

![图 6.6：原始动力学/热力学目标变量（左列）与自然对数变换后目标变量（右列）的核密度分布对比](images/book_pdf/p0250_img1_oid7972.png)

> **【图解与核心机制剖析】**  
> 左列原始尺度下几乎全部样本挤压在最左侧单柱内并拖出极长右尾；经自然对数变换后（右列 $\ln K_D, \ln k_{\text{on}}, \ln k_{\text{off}}$），三项终点均转化为平滑、单峰对称的类正态分布。

#### （2）两阶段近常量与多重共线性特征精炼算法
面对 48 个样本对应 435 个描述符的典型 $p \gg n$ 高维小样本态势，执行两步清洗：
- **阶段一（剔除近常量低信息特征）**：若某描述符在超过 **$80\%$** 的样本上取完全相同的数值，直接移除（剔除 99 列）；
- **阶段二（迭代瓦解 $|r_{jk}| > 0.95$ 强共线性团块）**：计算特征间皮尔逊相关系数绝对值矩阵 $|R|$（对角线置零），当存在 $|r| > 0.95$ 时循环执行：
  - **多边共线枢纽优先移除**：找出当前高度共线邻居数最多的特征列 $j^*$；若其共线度数 $> 2$，直接删除 $j^*$ 以单步瓦解多对共线性；
  - **成对共线按目标相关性择优**：若最高共线度数 $\le 2$，对比共线特征对 $(j_1, j_2)$ 与响应变量 $y$ 的相关性绝对值，删除相关性较弱者。

> **⚠️ 严防预处理数据泄漏（Data Leakage）的工程铁律**：凡是读取响应变量 $y$（如上述成对共线择优）甚至统计样本均值/方差/特征间相关性的预处理算子，在规范管线中**必须在训练/测试集切分之后、仅在训练集（Training Set）内部拟合选出保留特征名列表，再直接投影测试集**；若在切分前用全量样本的目标变量筛选特征，会引入乐观选择偏置。

---

### 6.2.2 代表性数据划分：Kennard-Stone 算法（KSA）数学原理与实现

在仅含 48 个分子（其中双脒那秦类仅 3 例、染料类仅 7 例、氨基糖苷类仅 9 例）的多家族小数据集上，普通随机切分极易把某个稀有化学家族全部划入测试集，导致模型训练适用域缺失而陷入盲目外推。**Kennard-Stone 算法（KSA，1969）** 通过确定性贪心 **MaxMin（最大化最小距离）空间填充策略**，优先覆盖指定距离下相互分离的点，但不保证每个家族均覆盖或测试点全部落在训练凸包内：

1. **几何距离定义**：支持标准欧氏距离 $d_E(\mathbf{x}_i, \mathbf{x}_j) = \|\mathbf{x}_i - \mathbf{x}_j\|_2$ 或消除量纲与残余协方差的**伪逆稳健马氏距离**：
   $$d_M(\mathbf{x}_i, \mathbf{x}_j) = \sqrt{(\mathbf{x}_i - \mathbf{x}_j)^\top \boldsymbol{\Sigma}^+ (\mathbf{x}_i - \mathbf{x}_j)}$$
   其中 $\boldsymbol{\Sigma}^+$ 为样本协方差矩阵的 **Moore-Penrose 广义伪逆**（当样本数 $N$ 小于或接近维度 $d$ 时协方差矩阵秩亏奇异，使用伪逆 `np.linalg.pinv` 可彻底杜绝奇异矩阵求逆崩溃）。
2. **种子点初始化**：选取距离数据集几何中心 $\bar{\mathbf{x}} = \frac{1}{N}\sum_{i=1}^N \mathbf{x}_i$ 最远的边界样本 $i_1 = \arg\max_i d(\mathbf{x}_i, \bar{\mathbf{x}})$（或全集距离最远点对）初始化已选集合 $\mathcal{S} = \{i_1\}$；
3. **MaxMin 贪心迭代扩展**：在每一步中，对每个未入选样本 $i \in \mathcal{R} = \{1,\dots,N\}\setminus\mathcal{S}$ 计算其到当前已选集 $\mathcal{S}$ 的**最近邻距离** $\min_{s \in \mathcal{S}} d(\mathbf{x}_i, \mathbf{x}_s)$，挑选该最近邻距离最大的样本并入 $\mathcal{S}$：
   $$i_{\text{next}} = \arg\max_{i \in \mathcal{R}} \left( \min_{s \in \mathcal{S}} d(\mathbf{x}_i, \mathbf{x}_s) \right)$$
   循环执行直至 $|\mathcal{S}| = M$。

![图 6.7：Kennard-Stone 算法在包含 10 个高斯簇的 1,000 点合成数据集上均匀抽取 100 个代表性样本（红叉）](images/book_pdf/p0254_img1_oid8042.png)

> **【图解与核心机制剖析】**  
> 蓝色圆点构成 10 个疏密不一的二维样本簇，深红色 `x` 为 KSA 选出的 100 个代表点。KSA 不会像随机抽样那样遗漏稀疏边缘簇或在稠密中心扎堆冗余采样，而是**自动在全部 10 个簇的边界极值点与内部核心均匀布点**，改善指定数据池内的覆盖；这是依赖全集X的实验设计，不能视作独立同分布或新系列外部评估。

---

### 6.2.3 对抗维度灾难：主成分分析（PCA）数学推导与主成分数 $k$ 的三大判据

#### （1）维度灾难（Curse of Dimensionality）的统计本质与非均匀性祝福
若直接在近 200 维描述符空间中对 48 个分子计算欧氏距离运行 KSA，将遭遇典型的**维度灾难**：
- **区分计算复杂度与统计稀疏性**：成对距离计算的时间复杂度仅为 $\mathcal{O}(N^2 d)$（随维度 $d$ 仅线性增长，算力上毫无压力）；**真正的指数级灾难发生在统计几何层面**——维持恒定采样密度所需的样本量按 $c^d$ 指数爆炸，48 个点在 200 维超立方体中极端稀疏，任意两点距离趋向同质化（距离集中效应 Distance Concentration），导致几何邻近性失效。
- **非均匀性祝福（Blessing of Non-uniformity）**：分子理化描述符并非独立充满整个 200 维空间，而是紧密聚集在由体积、电荷、极性、氢键与刚性等少数物理自由度张成的低维线性流形附近。

![图 6.8：二维数据集中高方差信息主轴 $x_1$ 与近零方差噪声轴 $x_2$ 的正交投影降维](images/book_pdf/p0256_img1_oid8104.png)

![图 6.9：PCA 通过正交旋转原始坐标系，对齐最大方差长轴（PC1 实线）与正交残余方差短轴（PC2 虚线）](images/book_pdf/p0257_img1_oid8135.png)

> **【图解与核心机制剖析】**  
> 图 6.8 中数据沿 $x_2$ 轴几乎无涨落，直接投影至 $x_1$ 轴几乎无损；图 6.9 中原始变量 $x_1, x_2$ 强线性相关呈倾斜椭圆分布，**主成分分析（PCA）** 通过刚体正交旋转将坐标轴对准椭圆主轴（PC1 捕获最大方差，PC2 正交捕获次大方差），从而安全截断高阶噪声维。

#### （2）PCA 协方差特征分解与奇异值分解（SVD）等价性严格证明
设样本矩阵 $\mathbf{X} \in \mathbb{R}^{n \times p}$（此处 $n=48, p \approx 197$）：
1. **Z-Score 列标准化**：将每列减去均值除以标准差化为零均值、单位方差矩阵 $\tilde{\mathbf{X}}$（消除分子量与电荷等跨数量级量纲统治效应），样本协方差矩阵为 $\mathbf{S} = \frac{1}{n-1}\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}} \in \mathbb{R}^{p \times p}$（若缩放采用ddof=1，总方差 $\operatorname{tr}(\mathbf S)=p$；StandardScaler采用ddof=0，对非常量列得到 $pn/(n-1)$）。
2. **拉格朗日乘子法求最大方差投影轴**：寻找单位向量 $\mathbf{v}_1$（$\mathbf{v}_1^\top\mathbf{v}_1 = 1$）最大化投影方差 $\operatorname{Var}(\tilde{\mathbf{X}}\mathbf{v}_1) = \mathbf{v}_1^\top \mathbf{S}\mathbf{v}_1$。对 $\mathcal{L}(\mathbf{v}_1, \lambda_1) = \mathbf{v}_1^\top\mathbf{S}\mathbf{v}_1 - \lambda_1(\mathbf{v}_1^\top\mathbf{v}_1 - 1)$ 求梯度置零得特征方程：
   $$\mathbf{S}\mathbf{v}_j = \lambda_j \mathbf{v}_j, \qquad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p \ge 0$$
   正交单位特征向量 $\mathbf{v}_j$ 即第 $j$ 主成分载荷（Loadings），特征值 $\lambda_j$ 精确等于第 $j$ 主成分解释的样本方差。
3. **SVD 数值等价性与秩上界**：当 $p > n$ 时，直接对中心标准化矩阵作薄奇异值分解 $\tilde{\mathbf{X}} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$（秩 $r \le \min(n-1, p) = 47$），代入 $\mathbf{S}$ 得：
   $$\mathbf{S} = \mathbf{V}\left(\frac{\boldsymbol{\Sigma}^2}{n-1}\right)\mathbf{V}^\top \implies \lambda_j = \frac{\sigma_j^2}{n-1}, \qquad \mathbf{Z}_k = \tilde{\mathbf{X}}\mathbf{V}_k = \mathbf{U}_k \boldsymbol{\Sigma}_k$$
   第 $j$ 主成分的**解释方差比（PVE）** 与前 $k$ 维累计解释方差比为 $\text{PVE}_j = \frac{\lambda_j}{\sum_{m=1}^p \lambda_m}$、$\text{CumPVE}(k) = \sum_{j=1}^k \text{PVE}_j$。

#### （3）确定保留主成分维度 $k$ 的三大经典准则

![图 6.10：确定最优主成分保留数 $k$ 的三大判据对比——Kaiser 特征值准则（左）、累计解释方差比 PVE 准则（中）与碎石图拐点准则（右）](images/book_pdf/p0258_img1_oid8170.png)

> **【图解与核心机制剖析】**  
> 蓝色菱形标出了三种准则在 $\ln K_D$ 描述符集上选出的截断维数 $k$：  
> 1. **Kaiser 特征值大于 1 准则（左图，$k = 15$）**：标准化后单个原始变量方差为 $1$，仅保留解释力超过单个原始变量（即 $\lambda_j \ge 1$）的主成分；  
> 2. **累计解释方差比准则（中图，$k = 32$）**：设定保留 **$99\%$ 输入总方差**（`PCA(n_components=0.99)`），将近 200 维特征有损压缩至 **$32$ 维正交主成分空间**执行 KSA 划分（**方法学边界注意**：① 保留 $99\%$ 输入协方差并不保证无损保留与目标响应 $Y$ 强相关的低方差方向；② **严禁在 $d \ge N - 1$ 的高维全秩空间中直接计算样本协方差伪逆马氏距离**——当中心化矩阵秩为 $N-1$ 时，任意两样本间的伪逆马氏平方距离恒退化为同一常数 $2(N-1)$，使距离排序彻底失效，故马氏 KSA 要求特征维数严格小于 $N-1$ 或改用正则化收缩协方差；③ KSA 构造的是**覆盖式内插评估集**——通过将极值边界点优先收入训练集，测试点天然倾向落在训练凸包内部，评价的是训练化学空间内的插值精度而非面向全新化学家族的外推泛化，且若在全集特征上运行 PCA/KSA 则仅允许使用无标签输入 $\mathbf{X}$、严禁触碰测试标签 $\mathbf{y}$）；  
> 3. **碎石图肘部法则（Scree Plot Elbow，右图，$k = 4 \sim 9$）**：在单主成分方差贡献陡降转平缓的折点处截断，适合低维可视化探索。

![图 6.11：基于 32 维 PCA + Kennard-Stone 划分后的训练集/测试集在 (PC1, PC2) 平面分布（左）及三项动力学响应变量分布一致性核查（右）](images/book_pdf/p0261_img1_oid8209.png)

> **【图解与核心机制剖析】**  
> - **左图（结构空间均匀镶嵌）**：PC1（$28.77\%$）与 PC2（$21.70\%$）合计解释 50.47% 的描述符方差。落在同一投影区域的分子仍可能在其他轴上相距很远。KSA 所用距离的维度和缩放应另行注明；解释方差也不能直接当作对动力学标签的解释率。36 个训练分子（红圆）与 12 个测试分子（蓝菱形）均匀覆盖全部象限与边缘轮廓；  
> - **右图（活性空间无偏对齐）**：箱线图与散点叠加证实，训练集与测试集在 $\ln K_D, \ln k_{\text{on}}, \ln k_{\text{off}}$ 上的中位数、四分位距与极值范围高度一致。

```python
import numpy as np
import pandas as pd
from scipy.spatial import distance
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances

def refine_descriptors_train_only(
    X_train_df: pd.DataFrame,
    y_train: pd.Series,
    redundancy_threshold: float = 0.80,
    correlation_threshold: float = 0.95,
) -> list[str]:
    """严格仅在训练集上执行两阶段冗余与共线性特征精炼，返回保留列名列表以防测试集泄漏"""
    if not X_train_df.index.equals(y_train.index):
        raise ValueError("训练特征与响应索引须一致，避免相关系数按标签错位对齐")
    if not np.isfinite(X_train_df.to_numpy(dtype=float)).all() or not np.isfinite(y_train.to_numpy(dtype=float)).all():
        raise ValueError("描述符与响应须先完成训练期缺失处理并保证有限")
    # 阶段 1：剔除单一取值占比超过 80% 的近常量特征
    keep_cols = [
        c for c in X_train_df.columns
        if X_train_df[c].value_counts(normalize=True).max() <= redundancy_threshold
    ]
    work_df = X_train_df[keep_cols].copy()

    # 阶段 2：迭代瓦解 |r| > 0.95 的强共线性特征簇
    corr_mat = work_df.corr().abs()
    corr_values = corr_mat.to_numpy(copy=True)
    np.fill_diagonal(corr_values, 0.0)
    corr_mat = pd.DataFrame(corr_values, index=corr_mat.index, columns=corr_mat.columns)

    while corr_mat.gt(correlation_threshold).any().any():
        high_corr_neighbors = {c: corr_mat.index[corr_mat[c] > correlation_threshold].tolist() for c in corr_mat}
        degrees = pd.Series({c: len(neighbors) for c, neighbors in high_corr_neighbors.items()})
        hub_col = degrees.idxmax()
        if degrees[hub_col] == 0:
            break

        if degrees[hub_col] > 2:
            drop_col = hub_col  # 优先拔除连接 >2 个特征的共线枢纽
        else:
            partner_col = high_corr_neighbors[hub_col][0]
            r_hub = abs(work_df[hub_col].corr(y_train))
            r_partner = abs(work_df[partner_col].corr(y_train))
            drop_col = hub_col if r_hub < r_partner else partner_col

        corr_mat = corr_mat.drop(index=drop_col, columns=drop_col)
        work_df = work_df.drop(columns=[drop_col])

    return list(work_df.columns)

def kennard_stone_split(X: np.ndarray, n_select: int, metric: str = "mahalanobis") -> list[int]:
    """Kennard-Stone 代表性采样算法（含高维伪逆马氏距离等距退化保护与欧氏距离模式）"""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1 or not np.isfinite(X).all():
        raise ValueError("X 须为至少两行、一列的有限二维矩阵")
    if metric not in {"mahalanobis", "euclidean"}:
        raise ValueError("metric 只支持 mahalanobis 或 euclidean")
    n_total, n_dim = X.shape
    if not (1 <= n_select <= n_total):
        raise ValueError("n_select 必须满足 1 <= n_select <= N")
    centroid = X.mean(axis=0, keepdims=True)

    if metric == "mahalanobis":
        if n_dim >= n_total - 1:
            raise ValueError(
                f"样本数 N={n_total}、维度 d={n_dim} 满足 d >= N-1，若中心化秩达 N-1 则伪逆马氏距离退化为常数；本示例保守拒绝该高维设置，请先降维至 d < N-1 或改用 metric='euclidean'"
            )
        cov = np.atleast_2d(np.cov(X, rowvar=False))
        inv_cov = np.linalg.pinv(cov)
        init_dists = distance.cdist(X, centroid, "mahalanobis", VI=inv_cov).ravel()
    else:
        inv_cov = None
        init_dists = euclidean_distances(X, centroid).ravel()

    selected = [int(np.argmax(init_dists))]
    remaining = [i for i in range(n_total) if i != selected[0]]

    for _ in range(1, n_select):
        if metric == "mahalanobis":
            d_mat = distance.cdist(X[remaining], X[selected], "mahalanobis", VI=inv_cov)
        else:
            d_mat = euclidean_distances(X[remaining], X[selected])
        min_dists = d_mat.min(axis=1)
        chosen = remaining[int(np.argmax(min_dists))]
        selected.append(chosen)
        remaining.remove(chosen)

    return selected
```

---

## 6.3 OECD 规范 QSAR 建模、适用域（AD）与 Williams 图诊断

> **小样本推断边界**：经典 OLS 斜率 t 检验要求设计矩阵满列秩、正残差自由度，以及对应误差模型。经过 LASSO、穷举子集和显著性门槛筛选后的 p 值只是描述性诊断，不再具有未选择情形的名义一类错误控制。本章子集排序使用逐样本折外预测构造 $Q^2=1-\sum_i(y_i-\hat y_i^{\mathrm{OOF}})^2/\sum_i(y_i-\bar y)^2$；它不同于各折 $R^2$ 的简单平均，且最优子集的选择分数仍偏乐观。评估完整选模流程需另设外层划分，所有监督相关性筛选也必须在相应训练折内拟合。

### 6.3.1 稀疏可解释 QSAR 工作流：LASSO 初筛 + Topliss 法则约束穷举多元线性回归

在仅 **36 个训练样本**对应近 200 个精炼特征的场景下，$\mathbf{X}^\top\mathbf{X}$ 严重秩亏不可逆，直接拟合普通最小二乘（OLS）存在无穷多过拟合解。为此采用 **“LASSO $L_1$ 稀疏压缩候选池 $\rightarrow$ Topliss 启发式上限下穷举无收缩 OLS 子集 + 全系数显著性过滤”** 两步建模策略：

1. **第一步（LASSO 交叉验证稀疏初筛）**：求解带 $L_1$ 惩罚的目标 $\min_{\boldsymbol{\beta}} \frac{1}{2n_{\text{train}}}\|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \alpha\|\boldsymbol{\beta}\|_1$，在 $\alpha \in [10^{-6}, 10^2]$ 的 1,000 个对数网格点上通过 5 折交叉验证锁定最优 $\alpha^*$，提取非零系数对应的候选特征池（$\ln k_{\text{on}}$ 筛出 21 个，$\ln k_{\text{off}}$ 筛出 12 个，$\ln K_D$ 筛出 28 个）。
2. **第二步（Topliss 经验法则与统计显著性穷举寻优）**：由于 LASSO 会对回归系数幅值产生向零收缩偏置，我们在候选池内穷举大小 $r \ge 2$ 的无收缩 OLS 子集（选模后不保证无偏），并严格执行四重过滤：
   - **Topliss 经验法则（Topliss Rule of Thumb）**：线性 QSAR 模型中**样本数与自变量个数之比必须满足 $n_{\text{train}} / p \ge 5$**，否则在高维特征池中极易靠偶然相关性拼出虚假高 $R^2$（对于 $n_{\text{train}} = 36$，描述符上限为 $\lfloor 36/5 \rfloor = 7$，如 21 选 $2\sim 7$ 共枚举 $198,418$ 个子集模型）；
   - **拟合与选型阈值**：仅以训练拟合及训练内部折外 $Q^2$ 筛选候选，不用最终测试集挑模型。给定候选池的内部CV仍不覆盖候选池产生过程，完整流程需外层评估。
   - **全体斜率系数双侧 $t$ 检验显著（$\forall j,\; p_j < 0.05$）**：设残差自由度 $\text{dof} = n - p - 1$，无偏均方误差 $\text{MSE} = \frac{1}{\text{dof}}\sum_{i=1}^n (y_i - \hat{y}_i)^2$，增广设计矩阵 $\tilde{\mathbf{X}} = [\mathbf{1}_n, \mathbf{X}_{\text{sub}}]$，则第 $j$ 个特征系数的标准误、$t$ 统计量与双侧 $p$ 值为：
     $$\operatorname{SE}(\hat{\beta}_j) = \sqrt{\text{MSE} \cdot \left[ (\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}})^{-1} \right]_{j+1, j+1}}, \qquad t_j = \frac{\hat{\beta}_j}{\operatorname{SE}(\hat{\beta}_j)}, \qquad p_j = 2 \Big( 1 - F_{t(\text{dof})}\big(|t_j|\big) \Big)$$
   - **奥卡姆剃刀原则**：按验证性能择优，平局时优先保留特征数最少的精简方程。

#### HIV-1 TAR RNA 三大动力学/热力学线性 QSAR 方程及其生物物理机理

| 预测终点 | 标准化描述符空间显式线性 QSAR 方程 | 外部 $Q^2$ | 入选描述符驱动 RNA 结合的物理化学机制解读 |
| :--- | :--- | :---: | :--- |
| **$\ln K_D$**<br>（平衡解离常数） | $\ln K_D = -11.80 + 1.39\,\text{E\_sol} + 0.60\,\text{GCUT\_PEOE\_0} - 0.67\,\text{vsurf\_EWmin1} + 0.95\,\text{vsurf\_ID4}$ | **0.88** | `E_sol`（溶剂化能，$+1.39$）：去水化壳自由能代价越高，$\ln K_D$ 越大（结合越弱）；`GCUT_PEOE_0`（部分电荷加权图距离特征值）与 `vsurf_EWmin1` / `vsurf_ID4`（三维亲水能量极值与疏水作用矩）共同决定平衡复合物稳定性 |
| **$\ln k_{\text{on}}$**<br>（缔合速率常数） | $\ln k_{\text{on}} = 9.24 - 0.87\,\text{E\_oop} - 0.66\,\text{GCUT\_PEOE\_0} + 0.57\,\text{h\_pKb} - 1.73\,\text{vsa\_other} + 0.50\,\text{vsurf\_DD23} + 0.57\,\text{vsurf\_DW12} - 1.29\,\text{vsurf\_IW3}$ | **0.79** | `h_pKb` 的正系数仅是模型内条件关联，须核查软件定义及缩放；通常 pKb 越大碱性越弱，不能直接解释为“更强碱促进结合”。`E_oop` 的负系数同样不是构象能垒的独立因果测量。 |
| **$\ln k_{\text{off}}$**<br>（解离速率常数） | $\ln k_{\text{off}} = -2.67 - 0.80\,\text{a\_base} - 1.04\,\text{a\_nN} + 0.55\,\text{vsurf\_DD13}$ | **0.67** | `a_base`（碱性原子数，$-0.80$）与 `a_nN`（氮原子总数，$-1.04$）均呈**显著负系数**：**氮原子、氢键供体与碱性中心越多，配体在 TAR 茎环膨出区编织的多齿氢键与盐桥锚定网络越牢固，解离速率 $k_{\text{off}}$ 越慢（靶点驻留时间 $\tau = 1/k_{\text{off}}$ 显著延长）！** |

> **⚠️ 选择后推断偏置（Post-Selection Inference Bias）与嵌套验证铁律**：  
> 1. **警惕选择后名义 $p$ 值的乐观假象**：在同一份 36 样本训练集上先用 LASSO 依赖标签筛选特征池、再穷举 $198,418$ 个候选子集并按 $p_j < 0.05$ 过滤后，最终留存 OLS 方程虽在固定子集意义上无收缩，但其估计系数与名义双侧 $t$ 检验 $p$ 值已受到多重比较“赢家诅咒”污染——**不再自动具备预设固定模型下的无偏性与真实 $0.05$ 第一类错误率控制**（Topliss 经验比 $n/p \ge 5$ 仅是限制自由度的启发式约束，不能消除在百余候选特征中穷举带来的多重检验膨胀）。因此表列方程应定位于**探索性机理假说生成**；若需严格的系数显著性推断，须依赖独立留出确认集、样本拆分或选择后推断（Selective Inference）校正。  
> 2. **严禁拿测试集 $Q^2_{\text{test}}$ 挑选子集**：枚举候选模型时必须采用**双层嵌套交叉验证（Nested Cross-Validation，且内层包含相关性清洗与 LASSO 初筛全流程）**，仅凭内层 $Q^2_{\text{CV}}$ 锁定特征子集，最后在独立外部测试集或按化学家族留出的分组验证集上汇报泛化表现。

---

### 6.3.2 QSAR 六十年双源流（Hansch & Free-Wilson）与 OECD 五大监管验证准则

1. **Hansch 抛物线物理有机方程（1964）**：将产生等量生物效应所需浓度 $C$ 的负对数表示为疏水性 $\log P$ 与 **Hammett 电子效应常数 $\sigma$** 的二次多项式：
   $$\log\!\left(\frac{1}{C}\right) = a \log P - b (\log P)^2 + c \sigma + d \quad (b > 0)$$
   负二次项 $-b(\log P)^2$ 深刻刻画了跨膜转运的极性双刃剑：$\log P$ 过低无法穿透脂质膜，$\log P$ 过高则水溶性崩塌或滞留膜内无法释放至靶点，故生物活性随 $\log P$ 呈开口向下的抛物线单峰关系。
2. **Free-Wilson 取代基指示变量加和模型（1964）**：围绕共享母核的同系物表，用二值指示变量 $X_{ij} \in \{0, 1\}$ 编码第 $i$ 个取代位点安装第 $j$ 种官能团：
   $$\text{Activity} = \mu + \sum_{i}\sum_{j} a_{ij} X_{ij}$$
   无需预计算理化描述符即可直接量化每个位点基团替换的净活性增量 $a_{ij}$。
3. **OECD 监管级 QSAR 模型五大黄金原则**（用于评价QSAR模型适用性；ICH M7等具体场景另有适用范围和专家评估要求）：
   - **准则 1：明确定义的实验终点（Defined endpoint）**（统一实验测定协议与单位）；
   - **准则 2：无歧义的透明数学算法（Unambiguous algorithm）**；
   - **准则 3：明确量化的适用域（Defined domain of applicability）**；
   - **准则 4：内部拟合优度、稳健性与外部预测力的完备统计度量（$R^2, Q^2_{\text{CV}}, Q^2_{\text{ext}}$）**；
   - **准则 5：机理解释（如可能，Mechanistic interpretation, if possible）**——警惕因数据集采样偏差造成的伪因果捷径特征。

---

### 6.3.3 适用域（Applicability Domain）：帽子矩阵杠杆值、学生化残差与 Williams 图推导

#### （1）帽子矩阵（Hat Matrix）、杠杆值 $h_i$ 与警戒阈值 $h^* = 3(p+1)/n$ 严格推导
设含全 $1$ 截距列的增广特征矩阵为 $\tilde{\mathbf{X}} = [\mathbf{1}_n, \mathbf{X}] \in \mathbb{R}^{n \times (p+1)}$，代入 OLS 闭式解得预测向量：

$$\hat{\mathbf{y}} = \tilde{\mathbf{X}}(\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top \mathbf{y} = \mathbf{H}\mathbf{y}$$

实对称幂等投影矩阵 $\mathbf{H} = \tilde{\mathbf{X}}(\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top$（满足 $\mathbf{H}^\top = \mathbf{H}$ 且 $\mathbf{H}^2 = \mathbf{H}$）称为**帽子矩阵（Hat Matrix）**，其对角元 $h_i = H_{ii}$ 即样本 $i$ 的**杠杆值（Leverage）**：

$$h_i = \tilde{\mathbf{x}}_i^\top (\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}})^{-1} \tilde{\mathbf{x}}_i \in \left[\frac{1}{n},\, 1\right]$$

- **马氏距离几何意义**：$h_i = \frac{1}{n} + \frac{1}{n-1} d_M^2(\mathbf{x}_i, \bar{\mathbf{x}})$，直接度量分子 $\mathbf{x}_i$ 偏离训练集描述符质心的平方马氏距离；同时 $\frac{\partial \hat{y}_i}{\partial y_i} = h_i$ 度量了该观测点对自身拟合值的牵引权重。
- **迹恒等式与警戒杠杆线 $h^*$**：由矩阵迹的循环置换不变性 $\operatorname{tr}(\mathbf{AB}) = \operatorname{tr}(\mathbf{BA})$：
  $$\sum_{i=1}^{n} h_i = \operatorname{tr}(\mathbf{H}) = \operatorname{tr}\!\left((\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}})^{-1}(\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}})\right) = \operatorname{tr}(\mathbf{I}_{p+1}) = p + 1$$
  故样本平均杠杆值为 $\bar{h} = \frac{p+1}{n}$；行业规范取平均杠杆的 3 倍作为**结构外推警戒阈值（Warning Leverage）**：
  $$h^* = \frac{3(p + 1)}{n}$$
  应使用实际拟合样本数。若训练集为36，p=3/4/7对应 $h^*=0.3333/0.4167/0.6667$。下方历史图使用48作分母得到0.25/0.3125/0.50，与36训练+12测试协议不一致，不能直接套用；代码按训练行数计算。

#### （2）训练集内部学生化残差 vs. 独立测试点预测标准化残差与 Williams 图四象限诊断
这里必须严格区分**参与拟合回归超平面的训练点**与**未参与拟合的独立外部测试点**两者的误差方差结构：
- **训练样本内部学生化残差**：因训练残差向量 $\mathbf{e} = (\mathbf{I} - \mathbf{H})\mathbf{y}$ 的协方差为 $\sigma^2(\mathbf{I} - \mathbf{H})$，第 $i$ 个训练点的残差方差被自牵引作用压缩为 $\sigma^2(1 - h_i)$，故除以 $\sqrt{\text{MSE}\cdot(1 - h_i)}$：
  $$r_i^{\text{train, std}} = \frac{y_i - \hat{y}_i}{\sqrt{\text{MSE} \cdot (1 - h_i)}}$$
- **独立新测试样本预测标准化残差（严禁误套 $1 - h_{\text{new}}$！）**：对于独立于训练集的新观测 $y_{\text{new}} = \tilde{\mathbf{x}}_{\text{new}}^\top \boldsymbol{\beta} + \varepsilon_{\text{new}}$，预测误差 $y_{\text{new}} - \tilde{\mathbf{x}}_{\text{new}}^\top \hat{\boldsymbol{\beta}}$ 同时叠加了新样本自身的测量噪声 $\sigma^2$ 与训练参数估计方差 $\sigma^2 h_{\text{new}}$（此处 $h_{\text{new}} = \tilde{\mathbf{x}}_{\text{new}}^\top(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{x}}_{\text{new}}$ 对于域外分子甚至可以 $> 1$！），故其精确预测误差方差为 **$\sigma^2(1 + h_{\text{new}})$**：
  $$r_{\text{new}}^{\text{pred, std}} = \frac{y_{\text{new}} - \hat{y}_{\text{new}}}{\sqrt{\text{MSE} \cdot (1 + h_{\text{new}})}}$$

以横轴绘制杠杆值 $h_i$（竖直警戒线 $h^*$）、纵轴绘制学生化残差 $r_i^{\text{std}}$（水平异常线 $\pm 3$），即构成 **Williams 适用域诊断图**：

| Williams 图象限区域 | 数学边界判据 | 结构与活性诊断物理内涵 |
| :--- | :--- | :--- |
| **安全适用域内（In-AD Core）** | $h_i \le h^*$ 且 $\lvert r_i^{\text{std}}\rvert \le 3$ | 结构位于训练特征流形核心内插区且残差正常，该诊断未标记异常；不构成可靠性或域内保证 |
| **好高杠杆训练点 / 外推待测点** | $h_i > h^*$ 且 $\lvert r_i^{\text{std}}\rvert \le 3$ | **结构离群点（X-outlier）**：若属训练样本（如图 6.12a 中的双脒那秦 `DMZ-p8`），能稳固延展回归超平面斜率；若属新预测分子，则属域外结构外推，须标记低置信度警告 |
| **响应异常点 / 活性悬崖** | $h_i \le h^*$ 且 $\lvert r_i^{\text{std}}\rvert > 3$ | **活性离群点（Y-outlier）**：结构处于核心域内但实测活性严重偏离线性预测，提示实验测定异常或遭遇局部微结构跳变的**活性悬崖（Activity Cliff）** |
| **坏高杠杆破坏点** | $h_i > h^*$ 且 $\lvert r_i^{\text{std}}\rvert > 3$ | **高危扭曲点（Bad High-Leverage）**：结构偏远且严重偏离趋势，会强行拽歪整条回归超平面，须核查实验原始记录或改用鲁棒/非线性模型 |

![图 6.12a：$\ln k_{\text{off}}$ 线性 QSAR 模型的适用域 Williams 图诊断（警戒杠杆线 $h^* = 0.25$，残差界 $\pm 3$）](images/book_pdf/p0267_img1_oid8328.png)

![图 6.12b：$\ln K_D$ 线性 QSAR 模型的适用域 Williams 图诊断（警戒杠杆线 $h^* = 0.3125$）](images/repo_figures/figures/ch06/williams_lnKD.png)

![图 6.12c：$\ln k_{\text{on}}$ 线性 QSAR 模型的适用域 Williams 图诊断（警戒杠杆线 $h^* = 0.50$）](images/repo_figures/figures/ch06/williams_lnkon.png)

> **【图解与三模型 Williams 图联合剖析】**  
> - **$\ln k_{\text{off}}$ 模型（图 6.12a，$h^*=0.25$）**：全部 12 个测试集分子（蓝圆）与 35 个训练集分子（红圆）均稳居安全适用域矩形框内；仅右侧 $h_i \approx 0.49$ 处有 1 个高杠杆训练样本 `DMZ-p8`（全集仅 3 例 DMZ 骨架且多氮强碱性特征突出），其学生化残差近乎 $0$，属典型的“好高杠杆锚点”。  
> - **KD与kon图**：图上低杠杆只说明在所用描述符/训练矩阵下未越过启发式门槛，不证明所有测试分子处于完整训练化学空间的内插域。

```python
import itertools
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import r2_score

def compute_ols_slope_pvalues(model: LinearRegression, X_sub: np.ndarray, y: np.ndarray) -> np.ndarray:
    """显式构造含全 1 截距列的增广设计矩阵，精确计算各斜率系数的双侧 t 检验 p 值"""
    n, p = X_sub.shape
    dof = n - p - 1
    if dof <= 0 or not model.fit_intercept:
        raise ValueError("经典斜率 t 检验要求含截距且残差自由度为正")
    residuals = y - model.predict(X_sub)
    mse = float(np.sum(residuals ** 2) / dof)
    X_design = np.column_stack([np.ones(n), X_sub])
    if np.linalg.matrix_rank(X_design) != p + 1 or mse <= 0:
        raise ValueError("设计矩阵须满列秩且残差方差为正；否则经典 t 检验未定义")
    cov_beta = mse * np.linalg.inv(X_design.T @ X_design)
    slope_se = np.sqrt(np.clip(np.diag(cov_beta)[1:], np.finfo(float).tiny, None))
    t_stats = model.coef_ / slope_se
    return 2.0 * stats.t.sf(np.abs(t_stats), dof)

def exhaustive_topliss_mlr_search(
    X_train: np.ndarray, y_train: np.ndarray, candidate_indices: list[int], r2_min: float = 0.70
):
    """在训练集内部基于 Topliss 经验法则 (p <= floor(n/5)) 与交叉验证 Q^2_CV 搜索全显著稀疏线性 QSAR 方程"""
    n_train = len(y_train)
    max_p = min(n_train // 5, len(candidate_indices))
    X_pool = X_train[:, candidate_indices]
    best_q2_cv, best_model, best_cols, best_pvals = -np.inf, None, None, None

    for r in range(2, max_p + 1):
        for combo in itertools.combinations(range(X_pool.shape[1]), r):
            X_sub = X_pool[:, combo]
            model = LinearRegression().fit(X_sub, y_train)
            if r2_score(y_train, model.predict(X_sub)) <= r2_min:
                continue
            try:
                pvals = compute_ols_slope_pvalues(model, X_sub, y_train)
            except ValueError:
                continue
            if not np.all(pvals < 0.05):
                continue
            oof = cross_val_predict(LinearRegression(), X_sub, y_train, cv=5)
            sst = float(np.sum((y_train - np.mean(y_train)) ** 2))
            q2_cv = 1.0 - float(np.sum((y_train - oof) ** 2)) / sst if sst > 0 else -np.inf
            if q2_cv > r2_min and q2_cv > best_q2_cv:
                best_q2_cv, best_model = q2_cv, model
                best_cols = [candidate_indices[i] for i in combo]
                best_pvals = pvals

    return best_model, best_cols, best_q2_cv, best_pvals

def compute_and_plot_williams(
    model: LinearRegression, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray
):
    """基于训练集增广协方差基准精确计算训练/测试集杠杆值与内部学生化残差并绘制 Williams 图"""
    n_tr, p = X_train.shape
    X_tr_des = np.column_stack([np.ones(n_tr), X_train])
    X_te_des = np.column_stack([np.ones(len(y_test)), X_test])
    if not model.fit_intercept or n_tr <= p + 1 or np.linalg.matrix_rank(X_tr_des) != p + 1:
        raise ValueError("本 Williams 诊断要求含截距、满列秩且残差自由度为正")
    gram_inv = np.linalg.inv(X_tr_des.T @ X_tr_des)

    h_train = np.einsum("ij,jk,ik->i", X_tr_des, gram_inv, X_tr_des)
    h_test  = np.einsum("ij,jk,ik->i", X_te_des, gram_inv, X_te_des)

    res_train = y_train - model.predict(X_train)
    res_test  = y_test - model.predict(X_test)
    mse_train = float(np.sum(res_train ** 2) / (n_tr - p - 1))

    std_res_train = res_train / np.sqrt(np.clip(mse_train * (1.0 - h_train), 1e-12, None))
    # 独立外部测试点的预测误差方差严格为 sigma^2 * (1 + h_new)，绝不可误用 (1 - h_test)！
    std_res_test  = res_test / np.sqrt(np.clip(mse_train * (1.0 + h_test), 1e-12, None))
    h_star = 3.0 * (p + 1) / n_tr

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(h_train, std_res_train, c="#B22222", label="Train", alpha=0.85)
    ax.scatter(h_test, std_res_test, c="#1F4E79", marker="D", label="Test", alpha=0.9)
    ax.axvline(h_star, color="k", linestyle="--", label=f"h* = {h_star:.3f}")
    ax.axhline(3.0, color="gray", linestyle=":")
    ax.axhline(-3.0, color="gray", linestyle=":")
    ax.set_xlabel("Leverage (h)")
    ax.set_ylabel("Standardized Residuals")
    ax.legend()
    return fig, h_train, std_res_train, h_test, std_res_test, h_star
```

---

## 6.4 梯度提升机（GBM / XGBoost）与模型无关可解释性（SHAP）

在仅 48 个样本的线性体系上，4 变量精简线性方程（测试集 $R^2 \approx 0.83\sim 0.88$）优于复杂树集成（`XGBRegressor` 测试集 $R^2 \approx 0.788$）；然而一旦进入**数万级化合物、特征存在剧烈非线性阶跃阈值与高阶耦合**的广义化学空间分类问题，**梯度提升决策树（XGBoost）** 便展现出统治分子表格数据的强大威力。

### 6.4.1 探索广义 RNA 结合化学空间：ROBIN vs. BindingDB 判别建模

下述ROBIN与BindingDB任务首先区分两种来源的已报道配体。它可产生RNA结合相关假说，但并非直接监督的RNA相对蛋白选择性分类：
- **正负样本构成（1:39 强不平衡）**：
  - **正类（RNA Binders，$y=1$）**：来自核酸结合小分子库 **ROBIN** 经小分子微阵列实验验证的 **2,003 个 RNA 结合化合物**；
  - **负类（Protein Binders，$y=0$）**：来自 **BindingDB** 的 **77,678 个已知蛋白质结合配体**（总计 **79,681 个分子**，正类占比仅 **$2.51\%$**）。
- **1,670 维 Mordred 2D+3D 描述符鲁棒清洗管线**：对原始计算的 1,826 维 Mordred 描述符，首先剔除缺失率超过 $40\%$ 的不稳定特征列，随后将几何奇异产生的 `±inf` 统一转为 `NaN` 并按训练集各列中位数（Median）稳健插补，最终保留 **1,670 维连续/离散分子描述符**。
- **10 折分层交叉验证 AUPRC 跨范式对比**（随机盲猜基线为正类比例 $0.0251$）：
  - $L_1$ 正则化 LASSO 逻辑回归：$\text{AUPRC} = \mathbf{0.37}$；
  - 多层感知机深度神经网络（MLP）：$\text{AUPRC} = \mathbf{0.78}$；
  - **梯度提升树 `XGBClassifier`**：默认配置直接斩获 **$\text{AUPRC} = \mathbf{0.791 \sim 0.868}$**！
  - **模型比较边界**：所列为特定数据、划分与调参下的结果，不能据此证明树模型普遍优于MLP，或把每个树切分阈值解释为物理相变。

---

### 6.4.2 梯度提升机与 XGBoost 核心数学原理完整推导

#### （1）并行装袋（Bagging）vs. 串行提升（Boosting）的偏差-方差对偶

![图 6.13：并行装袋集成（Parallel Ensemble / Bagging，降方差）与串行提升集成（Sequential Ensemble / Boosting，降偏差）的架构对比](images/book_pdf/p0273_img1_oid8471.png)

> **【图解与核心机制剖析】**  
> - **并行集成（上图，如随机森林）**：通过 Bootstrap 独立并行训练多棵深层“低偏差、高方差”强树，靠预测平均抵消方差（Reduce Variance）；  
> - **串行集成（下图，如梯度提升树）**：串行接力训练多棵浅层“高偏差、低方差”弱回归树（如 `max_depth=3~6`），第 $t$ 棵树专门拟合前 $(t-1)$ 棵累加预测的函数空间负梯度伪残差 $r_{it} = -\left[\frac{\partial \mathcal{L}(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)}\right]_{F=F_{t-1}}$，通过步长收缩 $F_t(\mathbf{x}) = F_{t-1}(\mathbf{x}) + \eta f_t(\mathbf{x})$ 增加表达能力；提升也可能增大方差并过拟合。

#### （2）XGBoost 二阶泰勒展开目标、正则化叶权重与精确分裂增益推导
设前 $(t-1)$ 轮累积原始输出（Logits）为 $\hat{y}_i^{(t-1)}$，第 $t$ 轮待学习的回归树记为 $f_t(\mathbf{x}) = w_{q(\mathbf{x})}$（路由函数 $q: \mathbb{R}^d \to \{1,\dots,T\}$ 将分子映射至 $T$ 个叶节点之一，$\mathbf{w} \in \mathbb{R}^T$ 为叶节点分值）：

1. **带显式树结构复杂度惩罚的优化目标**：
   $$\mathcal{L}^{(t)} = \sum_{i=1}^{n} l\!\left(y_i,\, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\right) + \Omega(f_t), \qquad \Omega(f_t) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$
   其中 $\gamma T$ 惩罚叶节点个数（等价于预剪枝最小增益门槛），$\frac{1}{2}\lambda \|\mathbf{w}\|_2^2$ 对叶节点输出施加 $L_2$ 收缩平滑。
2. **函数空间二阶牛顿-泰勒展开**：在 $\hat{y}_i^{(t-1)}$ 处展开至二阶导数项并略去无关常数项 $l(y_i, \hat{y}_i^{(t-1)})$：
   $$\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{n} \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$
   其中一阶梯度 $g_i = \partial_{\hat{y}^{(t-1)}} l(y_i, \hat{y}_i^{(t-1)})$，二阶海森曲率 $h_i = \partial^2_{\hat{y}^{(t-1)}} l(y_i, \hat{y}_i^{(t-1)})$（对于二元交叉熵损失，令 $p_i = \sigma(\hat{y}_i^{(t-1)})$，则 $g_i = p_i - y_i$，$h_i = p_i(1 - p_i) > 0$）。
3. **按叶节点归并样本求闭式最优叶权重 $w_j^*$**：记落入叶节点 $j$ 的样本集为 $I_j = \{i \mid q(\mathbf{x}_i) = j\}$，令叶内梯度和 $G_j = \sum_{i \in I_j} g_i$、曲率和 $H_j = \sum_{i \in I_j} h_i$，目标函数解耦为 $T$ 个独立二次型之和：
   $$\tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^{T} \left[ G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2 \right] + \gamma T$$
   对 $w_j$ 求导置零 $G_j + (H_j + \lambda)w_j = 0$，解得闭式最优叶权重与对应最小结构损失：
   $$w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \tilde{\mathcal{L}}^{(t)*}(q) = -\frac{1}{2}\sum_{j=1}^{T} \frac{G_j^2}{H_j + \lambda} + \gamma T$$
4. **精确节点分裂增益公式（Exact Split Gain）**：将父节点样本集 $I = I_L \cup I_R$ 切分为左子集 $I_L$ 与右子集 $I_R$ 时，二阶代理目标的减少量为（一般不等于原非二次损失的精确减少）：
   $$\mathcal{G}_{\text{split}} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma$$
   当最大 $\mathcal{G}_{\text{split}} \le 0$ 时，分裂带来的损失改善不足以抵消新增叶节点的复杂度惩罚 $\gamma$，自动停止分裂。

#### （3）XGBoost 三种内置全局特征重要性的口径分歧

![图 6.14：ROBIN vs. BindingDB 分类 XGBoost 模型的三大内置全局特征重要性排名（左：Gain 平均增益；中：Coverage 平均覆盖度；右：Frequency 分裂频次）](images/book_pdf/p0275_img1_oid8552.png)

> **【图解与核心机制剖析】**  
> 1. **Gain（平均分裂增益，左图）**：特征在所有分裂节点上贡献的平均 $\mathcal{G}_{\text{split}}$，衡量训练代理目标上的平均改善，不等于独立测试贡献或因果重要性（榜首为三维质量衍射特征 `Mor01m`、拓扑路径连接性指数 `Xp-0d` / `Xp-2d` 与五元杂环数 `n5HRing`）；  
> 2. **Coverage（平均二阶曲率覆盖度，中图）**：受该特征分裂影响的样本曲率权重 $H_j$ 均值（越靠近根节点覆盖度越高）；  
> 3. **Frequency / Weight（分裂总频次，右图）**：特征在全林节点中被选作切分条件的总次数（高基数连续变量常在树底端被反复微调切分，导致频次虚高但每次增益极小）。  
> 三种指标不仅排序彼此冲突，而且均丢失了**作用方向正负号**，更无法对单个候选分子给出个体化结构改造指引。

---

> **SHAP与系数的解释契约**：Shapley唯一性针对已定义的联盟价值函数成立；条件期望、边缘干预和tree-path-dependent模式对应不同游戏。TreeSHAP的精确性只针对所选游戏与数值实现，不能消除背景样本偏差。下表动力学系数也是模型内关联；尤其h_pKb须先查软件定义，通常pKb增大表示碱性减弱，不能仅凭列名将正系数解释为“更强碱、更快结合”。三套独立动力学回归还应检查 $\ln K_D=\ln k_{\mathrm{off}}-\ln k_{\mathrm{on}}$ 的单位一致性，必要时联立建模。

### 6.4.3 模型无关可解释性：有限差分偏导数的失效陷阱与 SHAP 博弈论精确归因

#### （1）中心有限差分偏导数及其在分段常数树模型上的数学失效
对单个分子 $\mathbf{x}$ 的第 $j$ 个特征施加 $\pm \delta$ 微扰，中心差分公式为：

$$\frac{\partial f(\mathbf{x})}{\partial x_j} \approx \frac{f(\mathbf{x} + \delta \mathbf{e}_j) - f(\mathbf{x} - \delta \mathbf{e}_j)}{2\delta}$$

对光滑函数作三阶泰勒展开可知，其**截断近似误差为 $\mathcal{O}(\delta^2)$**，而浮点或随机舍入误差 $\epsilon$ 经除以 $2\delta$ 后放大为**数值计算误差 $\mathcal{O}(\epsilon / \delta)$**（步长 $\delta$ 过大会引入非线性截断偏差，过小则会引爆舍入噪声）。

![图 6.15：对单个 RNA 结合分子执行中心差分（$\delta = 0.05$）筛选出的局部差分导数 $> 0.01$ 描述符](images/book_pdf/p0278_img1_oid8652.png)

> **【分段常数树模型上的有限差分陷阱剖析】**  
> 图中 1,670 个特征里逾 1,650 个特征的差分导数精确为 $0$！根本原因在于：**决策树集成在数学上是分段常数阶梯函数（Piecewise-Constant Step Function）**——在每个轴对齐超矩形叶区域内部函数值恒定不变，真实偏导数几乎处处严格为 $0$，仅在分裂阈值超平面上呈不可导跳变。因此在树模型上算有限差分，测量的并非斜率，而是“任意选定的步长 $\pm\delta$ 是否恰好跨过了某道分裂墙”，对 $\delta$ 极度敏感且缺乏全局一致性。可选用基于合作博弈论的 **SHAP**，并明确背景分布及特征依赖假设。

#### （2）合作博弈论 Shapley 值与 TreeSHAP 精确算法

![图 6.16：以咖啡因原子计数描述符为例图解描述符联盟（A）、单一子集边际贡献（B）与遍历全部子集加权求得 Shapley 值（C）](images/book_pdf/p0280_img1_oid8682.png)

> **【图解与核心机制剖析】**  
> 由于分子特征间普遍存在非线性协同耦合（子图 B 单看全集减去某特征无法代表其在其他特征组合下的贡献），子图 C 枚举了所有不含特征 1 的子集 $S \subseteq \{2,3,4\}$（共 $2^{4-1}=8$ 对联盟差值），按随机入场排列概率加权平均得到公平的 **Shapley 值 $\phi_1$**。

对于 $M = |\mathcal{F}|$ 个特征，特征 $i$ 对分子 $\mathbf{x}$ 预测输出 $f(\mathbf{x})$ 的精确 **Shapley 值**定义为：

$$\phi_i(f, \mathbf{x}) = \sum_{S \subseteq \mathcal{F} \setminus \{i\}} \frac{|S|! \, \big(M - |S| - 1\big)!}{M!} \Big[ f_{S \cup \{i\}}(\mathbf{x}_{S \cup \{i\}}) - f_S(\mathbf{x}_S) \Big]$$

Shapley 值是数学上**唯一**同时满足**局部精确可加性**（$f(\mathbf{x}) = \phi_0 + \sum_{i=1}^M \phi_i(f, \mathbf{x})$，其中 $\phi_0 = \mathbb{E}[f(\mathbf{X})]$）、**对称性**、**虚拟零贡献性**与**多树线性可加性**四条公理的特征归因法则。直接穷举 $2^{1670}$ 个子集在物理上不可能，而专为树集成设计的 **`TreeSHAP`（`shap.TreeExplainer`）** 利用树分枝路径动态规划追踪全部子集组合权重，将**零采样误差的精确 Shapley 值**单样本复杂度从指数级 $\mathcal{O}(T L 2^M)$ 压缩至多项式时间 **$\mathcal{O}(T L D^2)$**（$T$ 为树数，$L$ 为最大叶数，$D$ 为树深）。

> **【深度辨析：`TreeSHAP` 的两类联盟价值函数约定（路径条件期望 vs. 干预边缘期望）】**  
> 公式中联盟输出 $f_S(\mathbf{x}_S)$ 对缺失特征集 $\bar{S} = \mathcal{F}\setminus S$ 的边缘化方式在 `shap.TreeExplainer` 中存在两种严格不同的数学定义：  
> 1. **`feature_perturbation="tree_path_dependent"`（未传入背景数据时的默认模式）**：遇到分裂特征 $j \in \bar{S}$ 未知时，按训练期落入左右子树的样本比例加权分流，近似计算条件期望 $\mathbb{E}[f(\mathbf{X}) \mid \mathbf{X}_S = \mathbf{x}_S]$。速度极快且不会拼接出违背物理约束的“拼贴分子”，但在强共线分子描述符（如 `MW` 与 `LabuteASA`）之间会将预测贡献分摊给模型实际未使用的共线代理特征；  
> 2. **`feature_perturbation="interventional"`（显式传入背景集 `data=X_bg` 时的干预模式）**：打断特征间相关性，严格按背景分布边缘积分 $\mathbb{E}_{\mathbf{X}_{\bar{S}} \sim P_{\text{bg}}}[f(\mathbf{x}_S, \mathbf{X}_{\bar{S}})]$，保证唯有被树节点真正引用分裂的特征才获得非零归因（代价是复杂度升至 $\mathcal{O}(T L N_{\text{bg}})$，且可能评估化学上不可实现的特征组合点）。汇报分子 SHAP 归因时应明确所采用的扰动模式。

#### （3）四大 SHAP 视图解密靶向 RNA 优势化学空间的分子设计法则

![图 6.17：ROBIN vs. BindingDB 判别模型的四大 SHAP 视图——全局蜂群图（左上）、结合物队列分群柱状图（右上）、单分子局部瀑布图（左下）与 `Xp-2d` 非线性依赖及二阶交互散点图（右下）](images/book_pdf/p0284_img1_oid8777.png)

> **【图解与靶向 RNA 药物化学规律深度提炼】**  
> 在对数几率（Log-odds）空间中，$\text{SHAP} > 0$ 推动分子判为 **RNA 结合物**，$\text{SHAP} < 0$ 推动判为 **蛋白质结合物**：  
> 1. **全局蜂群图（左上）**：  
>    - 头号决定因子 **`Xp-2d`（二阶路径连接性指数，表征骨架分支复杂度）**：天蓝色低值点集中分布在右侧 $+0.5 \sim +1.8$ 强正区，表明**低分支度、紧凑平面或细长杆状骨架更易嵌入 RNA 沟槽与碱基堆叠面**；  
>    - 次席因子 **`SssNH`（仲胺 `—NH—` 电拓扑和）与 `SsNH2`（伯胺 `—NH2` 电拓扑和）**：洋红色高值点强烈右推至 $+1.5 \sim +2.4$，印证**富集仲胺/伯胺氢键供体与正电质子化锚点是识别 RNA 磷酸骨架与碱基边缘的核心药效团特征**。  
> 2. **结合物队列分群柱状图（右上）**：对比真实 RNA 结合队列与蛋白质结合队列的平均 $|\text{SHAP}|$，可见 `Xp-2d`（$0.75$ vs $0.36$）与 `SssNH`（$0.49$ vs $0.26$）在 RNA 配体上的驱动强度接近蛋白配体的 2 倍。  
> 3. **单分子局部瀑布图（左下）与数据来源判别边界**：展示某 ROBIN 阳性分子如何从期望对数几率基线 $\mathbb{E}[f(X)] = -4.289$（对应 Sigmoid 变换分值 $\sigma(-4.289) \approx 1.35\%$——注意Sigmoid并非全域凸/凹，一般的期望与非线性变换不可交换；不能在此无条件引用Jensen不等式： $\sigma(\mathbb{E}[f(X)]) \neq \mathbb{E}[\sigma(f(X))]$，故该基线对数几率对应分值不等于样本总体阳性率 $2.51\%$）逐项累加跃升至 $f(x) = +3.326$（模型输出分值 $\sigma(3.326) = \mathbf{96.5\%}$），其中对该个体正向贡献最大的单特征为 `MINssCH2`（$+0.90$）。**科学解释边界**：该分类器的正样本取自小分子微阵列筛选库 ROBIN，负样本取自蛋白质配体库 BindingDB（并未逐一实验证实这 7.7 万个蛋白配体均不结合 RNA，且两库具有不同的化合物来源历史）。因此模型预测的本质是 **“当前抽样下属于 ROBIN 核酸筛选阳性库 vs. BindingDB 蛋白配体库的条件归属分值”**，SHAP 解释的也是这一来源判别模型——若要确证“相对蛋白质的真实靶向 RNA 生物物理选择性”，仍需在来源匹配的化学库上开展平行对标实验（如同步测定 RNA 与脱靶蛋白的 $K_D$ 比值）。  
> 4. **特征依赖与二阶交互散点图（右下）**：揭示了该模型学到的陡峭阈值——当 $\text{Xp-2d} < 13$ 时正向提升预测分值，越过 $\text{Xp-2d} \approx 13$ 后 SHAP 值回落至约 $-0.4$；且在高 `Xp-2d` 区间内，高 `SaasC`（多取代芳香碳，洋红点）进一步压低预测倾向。

```python
import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


class MordredDescriptorCleanerImputer(BaseEstimator, TransformerMixin):
    """防泄漏高维描述符清洗与中位数插补转换器：仅在当前训练折内部统计缺失率阈值与各列中位数！"""

    def __init__(self, max_missing_ratio: float = 0.40):
        self.max_missing_ratio = max_missing_ratio

    def fit(self, X: pd.DataFrame, y=None):
        df_num = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        missing_frac = df_num.isna().mean(axis=0)
        self.kept_columns_ = missing_frac[missing_frac <= self.max_missing_ratio].index.tolist()
        self.medians_ = df_num[self.kept_columns_].median(axis=0).fillna(0.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df_num = pd.DataFrame(X)[self.kept_columns_].apply(pd.to_numeric, errors="coerce")
        df_num = df_num.replace([np.inf, -np.inf], np.nan).fillna(self.medians_)
        return df_num.to_numpy(dtype=np.float32)


def evaluate_and_explain_rna_binder_xgboost(
    raw_df: pd.DataFrame, label_col: str, max_missing_ratio: float = 0.40, max_shap_samples: int = 5000
):
    """将缺失率列筛选与中位数插补严格封装进每折 CV 内部评估 AUPRC，再拟合全量解释管线运行 TreeSHAP"""
    y = raw_df[label_col].to_numpy(dtype=int)
    feat_raw = raw_df.drop(columns=[label_col])

    base_pipe = Pipeline([
        ("cleaner", MordredDescriptorCleanerImputer(max_missing_ratio=max_missing_ratio)),
        ("xgb", XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=42)),
    ])
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    fold_auprcs = []

    for tr_idx, va_idx in cv.split(feat_raw, y):
        # 严格仅在当前训练子折 feat_raw.iloc[tr_idx] 上拟合缺失率过滤与中位数插补！
        fold_pipe = clone(base_pipe).fit(feat_raw.iloc[tr_idx], y[tr_idx])
        va_prob = fold_pipe.predict_proba(feat_raw.iloc[va_idx])[:, 1]
        fold_auprcs.append(float(average_precision_score(y[va_idx], va_prob)))

    print(f"Leak-Free 10-Fold Stratified CV AUPRC: {np.mean(fold_auprcs):.4f} ± {np.std(fold_auprcs):.4f}")

    # 评估协议完成后，在开发集上拟合解释管线并运行多项式时间精确 TreeSHAP
    final_pipe = clone(base_pipe).fit(feat_raw, y)
    cleaner = final_pipe.named_steps["cleaner"]
    final_model = final_pipe.named_steps["xgb"]
    feature_names = cleaner.kept_columns_
    final_model.get_booster().feature_names = feature_names

    if not isinstance(max_shap_samples, (int, np.integer)) or isinstance(max_shap_samples, bool) or max_shap_samples < 1:
        raise ValueError("max_shap_samples 必须为正整数")
    explain_idx = np.random.default_rng(42).choice(
        len(feat_raw), size=min(max_shap_samples, len(feat_raw)), replace=False
    )
    X_clean_sub = cleaner.transform(feat_raw.iloc[explain_idx])
    explainer = shap.TreeExplainer(final_model, feature_perturbation="tree_path_dependent", model_output="raw")
    shap_vals = explainer.shap_values(X_clean_sub)
    base_val = explainer.expected_value

    if isinstance(shap_vals, list):
        shap_vals, base_val = shap_vals[-1], base_val[-1]
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        shap_vals, base_val = shap_vals[..., -1], np.asarray(base_val)[-1]
    assert shap_vals.shape == X_clean_sub.shape

    shap_exp = shap.Explanation(
        values=shap_vals, base_values=base_val, data=X_clean_sub, feature_names=feature_names
    )
    return final_pipe, shap_exp, fold_auprcs
```

---

## 本章核心知识全景复盘与靶向 RNA 计算研发拓展

### 1. AI 赋能 RNA 治疗与小分子靶向研发的五大前沿方向
1. **mRNA 疫苗与治疗性核酸的序列稳定性设计**：利用图神经网络与序列 Transformer 预测单核苷酸水平的水解降解速率，指导高稳定性二级结构密码子优化；
2. **RNA 二级/三级动态结构预测与共折叠**：突破实验晶体结构匮乏瓶颈，直接从序列预测 RNA 构象系综及 RNA-小分子结合模式；
3. **小样本靶点特异性结合动力学（$k_{\text{on}}, k_{\text{off}}, K_D$）QSAR 建模**：依托微观电离/互变异构与三维玻尔兹曼构象加权描述符延长药物靶点驻留时间 $\tau = 1/k_{\text{off}}$；
4. **RNA 优势化学空间（RNA-Privileged Chemical Space）规则挖掘**：借助大规模梯度提升树与 TreeSHAP 定量界定区别于传统蛋白配体的紧凑平面度与胺基静电分布边界；
5. **靶向 RNA 聚焦库的从头分子生成**：将习得的 RNA 偏好描述符与动力学预测器作为引导信号，驱动生成模型定向设计新颖 RNA 结合骨架。

### 2. 实战工程避坑 Checklist
- [ ] **微观质子化态必须对齐实验缓冲液 pH**：切勿直接用中性分子式计算静电与氢键描述符，务必按实验 pH 窗口（如 $\text{pH } 7.4 \pm 1.0$）枚举质子化与互变异构体。
- [ ] **三维嵌入前强制显式加氢（`Chem.AddHs`）并平移能量防溢出**：过滤 $> E_{\min} + 3\text{ kcal/mol}$ 构象时先收集待删 ID 再批量移除；玻尔兹曼指数运算前务必减去 $E_{\min}$。
- [ ] **杜绝预处理与穷举子集选择中的数据泄漏**：相关性特征剔除、标准化与降维必须仅在训练集内拟合；小样本穷举模型选择应采用嵌套交叉验证，严禁拿测试集 $Q^2$ 挑选特征组合。
- [ ] **小样本推断要报告选择过程**：n/p经验比与全斜率p<0.05不能保证可靠性；优先用完整嵌套验证及独立确认。Williams杠杆计算依赖实际训练矩阵和满秩假设。
- [ ] **明确解释对象**：TreeSHAP按指定联盟价值函数分配模型输出；它不恢复真实因果机制。记录raw/probability尺度、背景数据与特征依赖模式。

## 阅读自测

**开放工具生成的描述符是否可以直接代入另一软件拟合的系数？**

先比对同一批分子的特征定义、单位与数值。换软件后重新拟合和验证，才能区分表征变化与回归误差。

**平衡亲和力相同的两种配体能否有不同的驻留时间？**

在简单一对一动力学中，平衡解离常数取决于解离与结合速率之比；同一比值允许不同解离速率，因此驻留时间可以不同。

**Kennard–Stone 的代表性由哪些输入距离决定？**

每次选择离已选集合的最近距离最大的样本。所选描述符、标准化与距离决定覆盖什么空间，不能单凭算法名推断新骨架外推表现。

**两轴可视化保留多少描述符方差？它能否替代全维比较？**

前两轴合计解释 50.47% 的描述符方差。投影重合仍可能隐藏其他维度的距离，也不能由此推出解释了相同比例的响应变异。

**Williams 图的横轴与纵轴各诊断什么？**

杠杆值反映描述符位置相对于拟合样本的外推程度，标准化残差反映已有测量上的拟合偏差。对尚无测量的新分子只有前者易于计算。

**局部归因解释的对象是什么？能否据此识别因果效应？**

SHAP 将给定模型输出相对背景的差异分摊给特征。背景分布、特征相关性和计算约定会影响归因。
