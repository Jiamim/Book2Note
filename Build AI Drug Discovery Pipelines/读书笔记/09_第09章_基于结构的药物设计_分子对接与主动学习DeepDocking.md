# 第 9 章：基于结构的药物设计——分子对接与主动学习 Deep Docking

> **本章核心脉络**：本章将视野从二维拓扑配体空间正式拓展至**三维生物大分子靶点口袋物理空间——基于结构的药物设计（Structure-Based Drug Design, SBDD）**。面对现代按需合成（Synthesis-on-Demand, SoD）超大规模虚拟库动辄数十亿（$10^9 \sim 10^{10}$）分子的物理算力高墙，系统建立起**三维物理模拟（分子对接与自由能微扰）与深度学习主动学习（Active Learning / Deep Docking）** 深度耦合的现代工业体系：首先在 **EGFR 激酶共晶复合物（PDB: `6VHN`）** 上走通从受体七步修复、生理 pH 质子化、可旋转键扭转树编码、AutoDock Vina 网格预计算与蒙特卡洛+BFGS 采样打分，到重对接 $\text{RMSD} \le 2.0\,\text{\AA}$ 验证与 **ProLIF 蛋白-配体相互作用指纹（IFP）** 多维解析的完整闭环；随后在 **VEGFR-2 激酶（PDB: `4AG8`）** 5 万分子基准池上从零实现 **Deep Docking 渐进式主动学习引擎**，严格推导 **UCB / LCB、改进概率 PI 与期望改进（Expected Improvement, $\text{EI}$）高斯解析闭式解**，并通过系统消融实验揭示初始种子与单轮预算的杠杆规律；最后将主动学习范式推进至先导优化阶段的物理精度皇冠——**炼金术自由能微扰（Alchemical Free Energy Perturbation, FEP）** 与模拟协议自动寻优（FEP-PB）。

---

## 本章知识体系导览与工业盲测标杆（CACHE-1 挑战赛）

### 超大规模化学空间下的算力困局与渐进式对接（Progressive Docking）
- **按需合成虚拟库（Synthesis-on-Demand, SoD）的崛起**：商业分子砌块供应商（如 Enamine REAL Space、GalaXi 等）依托高收率平行组合化学反应，维护着**数十亿至数百亿规模的虚拟化合物目录**（这些分子尚未在物理上预先合成，预期可在数周交付周期内尝试平行合成，但具体候选仍存在合成失败率，目录收录不等同于现货库存或 100% 交付保证）。然而传统三维分子对接单分子耗时约数十秒至数分钟 CPU 时间，若暴力穷举对接 $4 \times 10^9$ 个分子将耗费约 1,270–25,400 CPU 核心年（按每分子 10–200 秒估算，尚不含结构制备、失败重试及并行调度开销）。
- **渐进式对接（Progressive Docking）与 CACHE-1 盲测夺冠实证**：
  - **核心范式**：先用一部分分子完成对接，训练代理并通过采集函数选择后续查询。在相同 oracle 和预算下检验找回率与总成本；节省幅度取决于库、代理及采集质量，不能保证用极小预算找到全局最优。
  - **CACHE-1 帕金森病靶点前瞻性湿实验验证**：在针对帕金森病靶标 **LRRK2 WDR 结构域**的首届全球计算苗头发现盲测赛（CACHE-1）中，优胜方案采用基于主动学习的 **Deep Docking** 流水线，将初始 **40 亿（$4\text{B}$）** 分子库浓缩约 $220$ 倍至 **1,790 万（$17.9\text{M}$）** 个预测高分分子 $\rightarrow$ 经自动化机器学习与药物化学规则精筛至 **800** 个分子 $\rightarrow$ 经全原子分子动力学（MD）构象稳定性筛选收敛至 **76** 个分子采购合成，最终在生物物理湿实验中**确证约 10 个全新骨架活性苗头（实测命中率达 $\sim 13\%$）**。

![图 9.1：从单配体物理分子对接到苗头发现主动学习与先导优化自由能微扰的三阶递进架构](images/book_pdf/p0406_img1_oid12092.png)

> **【图解与核心机制剖析】**  
> 三大阶段围绕同一个核心预算分配命题展开——**“当候选分子规模远超算力或合成预算时，下一步该将昂贵的物理评估投向哪几个分子？”**  
> - **第一阶段（9.1 节）**：在 **野生型 EGFR 激酶复合物（PDB: `6VHN`，共晶配体 `LN2057`）** 上完整构建三维结构制备、AutoDock Vina 对接与 ProLIF 相互作用指纹工作流；  
> - **第二阶段（9.2 节）**：在 **血管内皮生长因子受体 2（VEGFR-2 激酶，PDB: `4AG8`）** 50,000 分子对接基准池上实现 **Deep Docking 主动学习闭环**与多因子消融实验；  
> - **第三阶段（9.3 节）**：将主动学习迁移至先导化合物优化阶段的 **炼金术自由能微扰（FEP，单次变换需 4–8 GPU 小时 MD 采样）**，实现多保真度筛选与模拟协议自优化。

---

## 9.1 分子对接：基于结构药物设计的核心基石

### 9.1.1 蛋白质动态构象景观与分子对接的能力边界

#### （1）热力学构象系综与实验晶体结构的“原子模型”本质
- **动态构象系综而非刚性模具**：生理温度溶液中的靶点蛋白质遵循玻尔兹曼分布 $p(\mathbf{R}) \propto e^{-E(\mathbf{R}) / k_B T}$ 在势能面上持续涨落，既包含折叠结构域，也常含有高度柔性的**固有无序区（Intrinsically Disordered Regions, IDRs）** 及配体诱导契合环区（如激酶活化环 DFG 翻转）。
- **晶体结构的固有缺陷与预处理必要性**：X 射线晶体学直接测定的是晶格衍射重构的**电子密度云（Electron-Density Map）**，存入蛋白质结构数据库（PDB）的笛卡尔坐标是将多肽链拟合进电子密度云的**原子模型**。原始 PDB 记录普遍存在四大缺陷：① 柔性环区电子密度弥散导致整段残基缺失（例如 `6VHN` 的 327 个残基中有 **41 个残基未解析缺失**）；② 氢原子因仅含 1 个电子、X 射线散射截面极小而普遍缺席；③ 侧链交替构象（AltLoc）与组氨酸/天冬酰胺侧链翻转歧义；④ 结晶缓冲液添加剂（甘油、聚乙二醇、硫酸根）混杂及晶格堆积伪影。
- **正构位点 vs. 别构位点**：药物既可占据内源底物结合的**正构活性口袋（Orthosteric Site，如激酶 ATP 口袋）**，也可结合远端**别构口袋（Allosteric Site）** 通过构象变构调控催化活性。

#### （2）分子对接工程契约与两大固有失效模式
- **输出分数的真实物理定位**：AutoDock Vina 输出的打分值（量纲标定为 $\text{kcal/mol}$，**数值越负代表预测结合越紧密**）本质上是**经验势函数的启发式排序分值**——既不等于严格统计热力学积分的真实结合自由能 $\Delta G_{\text{bind}}^\circ$，也不等于校准后的结合概率。
- **两大高频失效模式**：① 对质子化态、互变异构体、桥接结构水、金属配位及**刚性受体假设（Rigid-Receptor Assumption）** 高度敏感；② 在偏离训练复合物分布的陌生化学骨架上易产生 **“高张力错误姿态骗取极负虚假高分（Good scores from bad poses）”** 的病理现象。

---

### 9.1.2 分子对接的两大数学子问题：打分函数谱系与混合构象搜索算法

任何分子对接引擎均严格解耦为**结合构象评估打分（Scoring Function）** 与**构象空间搜索采样（Conformational Sampling）** 两大核心子问题：

![图 9.2：基于结构的蛋白-配体分子对接三阶段标准工程管线（输入剥离 -> 结构修复与结合盒构建 -> Vina 采样打分与 ProLIF 相互作用解析）](images/book_pdf/p0410_img1_oid12197.png)

> **【图解与核心机制剖析】**  
> 1. **输入剥离阶段（Input Preparation）**：从共晶复合物中按异质残基名精确剥离纯蛋白受体与共晶配体；  
> 2. **结构制备阶段（Structure Preparation）**：受体端经 **PDBFixer + OpenMM** 修复缺失重原子并按生理 $\text{pH } 7.4$ 加氢，导出刚性 `PDBQT`；配体端经三维嵌入、加氢并由 **Meeko** 构建可旋转单键扭转树导出柔性 `PDBQT`；同时基于共晶配体最小包围盒外扩构建三维搜索空间 `Box`；  
> 3. **对接与指纹解析阶段（Docking & Analysis）**：**AutoDock Vina** 预计算三维探针势能网格（Vina Maps），执行多起点蒙特卡洛+BFGS 局部梯度搜索输出代表性结合姿态，再还原完整键级交由 **ProLIF** 提取原子级蛋白-配体相互作用指纹（IFP）。

#### （1）四大分子对接打分函数流派横向对比与 AutoDock Vina 能量分解公式

| 打分函数流派 | 核心物理/数学原理 | 代表引擎 | 突出优势 | 固有短板 |
| :--- | :--- | :--- | :--- | :--- |
| **分子力场型（Physics / Force-Field）** | 直接求取经典力场（AMBER / CHARMM）Lennard-Jones $12\text{-}6$ 范德华势与库仑静电势之和，常配隐式溶剂修正 | DOCK、AutoDock4 | 物理透明，无特定靶点过拟合 | 气相库仑项易高估极性盐桥，缺少显式构象熵项，计算较慢 |
| **经验回归型（Empirical）** | 将结合能分解为立体吸引/排斥、疏水接触、定向氢键与可旋转键熵罚的线性加权和，系数在实验复合物库（PDBbind）上回归标定 | **AutoDock Vina**、GlideScore、ChemScore | **三维网格插值极快、跨靶点排序稳健** | 对罕见金属配位、卤键或大尺度诱导契合口袋表征受限 |
| **知识统计势型（Knowledge-based）** | 统计晶体库中蛋白-配体原子对径向分布 $g_{ij}(r)$，由**逆玻尔兹曼关系** $w_{ij}(r) = -k_B T \ln \frac{g_{ij}(r)}{g_{\text{ref}}(r)}$ 导出平均力势 | DrugScore、PMF | 隐式吸收去溶剂化与极化效应 | 理想气体参考态近似存在偏差，稀有原子对统计稀疏 |
| **机器学习/深度学习型（ML / DL）** | 基于随机森林、3D-CNN 或 $SE(3)$ 等变图网络学习非线性结合能或姿态置信度 | RF-Score、GNINA、DiffDock、Boltz-2 | 非线性重打分（Rescoring）精度高 | 纯数据驱动模型若缺物理排斥项可能容忍原子碰撞 |

- **AutoDock Vina 经验打分公式与五列能量账本精确验算（Trott & Olson, 2010）**：
  定义原子对表面距离 $s_{ij} = d_{ij} - R_{t_i} - R_{t_j}$，Vina 对**分子间原子对势能 $E_{\text{inter}}(\mathbf{q})$** 与**配体相隔 $\ge 4$ 键的分子内非键势能 $E_{\text{intra}}(\mathbf{q})$** 分别累加双高斯立体吸引项、二次碰撞排斥项、疏水项与氢键项，最终除以与配体活性可旋转键数 $N_{\text{rot}}$ 成正比的构象熵损失分母：
  $$\Delta G_{\text{Vina}}(\mathbf{q}) = \frac{E_{\text{inter}}(\mathbf{q}) + \bigl(E_{\text{intra}}(\mathbf{q}) - E_{\text{intra}}(\mathbf{q}_{\text{best}})\bigr)}{1 + w_{\text{rot}} N_{\text{rot}}}$$
  以 `LN2057` 最优对接构象 Pose 0 的五列实测能量报表（`affinity = -9.246`, `inter = -13.571`, `intra = -1.112`, `torsions = +4.324`, `intra_best_post = -1.112`）逐项核验：
  - 在最优姿态 Pose 0 处，分子内相对形变能差 $E_{\text{intra}} - E_{\text{intra,best}} = -1.112 - (-1.112) = 0$；
  - 有利的口袋-配体分子间吸引能为 `-13.571 kcal/mol`，而冻结配体可旋转单键付出的构象熵惩罚正值项恰好为 `torsions = +4.324 kcal/mol`；
  - 代数和：$-13.571 + 4.324 = \mathbf{-9.247 \approx -9.246\text{ kcal/mol}}$！这从定量方程层面解释了为何柔性长链过多的大分子即便接触点多（`inter` 很负），也会因高昂的 `torsions` 熵罚而丧失净结合亲和力。

#### （2）AutoDock Vina 多起点混合全局-局部搜索算法（MC + BFGS + Metropolis）
含 $N_{\text{rot}}$ 根可旋转键的柔性配体构象空间是一个 **$6 + N_{\text{rot}}$ 维非凸流形**（3 维平移 + 3个旋转自由度（单位四元数用4个分量加单位范数约束表示） + $N_{\text{rot}}$ 个二面角）：
1. **三维探针势能网格预计算（`compute_vina_maps`）**：在搜索盒内以 $0.375\,\text{\AA}$ 间距预先算好所有标准 AutoDock 原子类型的受体场网格，将单次构象能量与解析梯度求值降为 $\mathcal{O}(N_{\text{lig}})$ 三线性插值；
2. **`exhaustiveness` 路并行迭代局部搜索轨迹**：默认 `exhaustiveness=8` 从 8 个独立随机初始位姿并行出发探索；
3. **单步迭代 = 随机突变踢动（Kick）+ BFGS 拟牛顿梯度下山 + Metropolis 判据**：每步随机扰动平移/旋转/扭转自由度后，立即运行基于解析梯度的 **BFGS 拟牛顿局部最小化**滑入最近局部势阱 $\mathbf{q}_{\text{new}}$，并按带有效搜索温度的 **Metropolis 型准则**（此全局—局部优化不是平衡系综采样） 接受或拒绝跳变：
   $$P_{\text{accept}}(\mathbf{q}_{\text{old}}\to\mathbf{q}_{\text{new}})=\min\!\left(1,\exp\!\left[-\frac{E(\mathbf{q}_{\text{new}})-E(\mathbf{q}_{\text{old}})}{\Theta}\right]\right)$$
   这里 $\Theta$ 是与打分同单位的算法温度尺度；若讨论真实摩尔能量的热平衡分布应写 $RT$，而单粒子能量用 $k_BT$。Vina 的扰动与局部极小化用于寻优，不保证采得物理 Boltzmann 系综。
4. **RMSD 聚类输出**：汇总全轨迹极小点，按重原子空间均方根偏差聚类去重后输出前 `num_poses` 个代表性结合模式。

---

### 9.1.3 受体与配体三维结构精细化准备

![图 9.3：野生型 EGFR 激酶催化域与抑制剂 LN2057 的 X 射线共晶复合物（PDB ID: 6VHN，按溶剂可及表面积由白至深蓝着色）](images/book_pdf/p0412_img1_oid12228.png)

> **【图解与核心机制剖析】**  
> 蛋白表面按溶剂可及表面积（ASA）从纯白（深埋疏水核心）至深蓝（暴露水相表面）连续渲染。中央深陷的白色疏水裂隙即为 **EGFR ATP 铰链结合口袋**，棒状配体 **LN2057（PDB 异质组分代码 `QQJ`）** 紧密锚定其中。

#### （1）三维结构制备九大强制核查规范
1. **对齐具体测定条件**：使用实验缓冲液或目标环境的pH，不为胞质、肠腔等强行指定唯一值；局部蛋白环境也会改变pKa。
2. **修复结合口袋周边的缺失重原子与侧链**；
3. **审慎裁决桥接结构水（Bridging Waters）去留**；
4. **完整保留催化或结构必需的配位金属离子（如 $\text{Zn}^{2+}, \text{Mg}^{2+}$）与辅因子**；
5. **消解组氨酸（His）三种质子化互变异构态（HID / HIE / HIP）及 Asn/Gln 酰胺翻转歧义**；
6. **准确理解 Gasteiger 偏电荷在 Vina 中的真实角色**：虽然 AutoDock4 直接用 PDBQT 中的 Gasteiger 偏电荷算库仑项，但 **AutoDock Vina 的经验打分函数实际上完全不读取偏电荷数值列**！然而严谨的质子化与加氢依然生死攸关——因为它直接决定了极性氢的三维朝向以及 PDBQT 中 AutoDock 氢键供体/受体原子类型（如区分芳氮受氢体 `NA` 与非受氢氮 `N`）的指派；
7. **锁定配体立体化学手性中心（$R/S$）与双键几何（$E/Z$）**；
8. **显式捕获三维嵌入与力场优化返回码异常**（拦截全零坐标坏构象）；
9. **拦截超价或非常规元素导致的 PDBQT 原子类型映射失败**。

#### （2）完整工程实现：MDTraj 显式残基剥离 + PDBFixer 七步受体修复 + 高性能 Vina 网格复用引擎

```python
import os
import subprocess
from dataclasses import dataclass
import numpy as np
import pandas as pd
import mdtraj
from rdkit import Chem
from openbabel import pybel
from pdbfixer import PDBFixer
from openmm.app import PDBFile
from vina import Vina
from meeko import MoleculePreparation, PDBQTWriterLegacy

pybel.ob.obErrorLog.SetOutputLevel(0)

@dataclass(frozen=True)
class Point3D:
    x: float
    y: float
    z: float

@dataclass(frozen=True)
class DockingBox:
    center: Point3D
    size: Point3D

# 1. 显式按异质残基三字母代码剥离受体与共晶配体（严禁用 "not protein and not water" 误吞金属离子或甘油！）
def split_complex_by_ligand_resname(
    traj: mdtraj.Trajectory,
    ligand_resname: str,
    keep_heterogen_resnames: tuple[str, ...] = (),
):
    """剥离受体与目标共晶配体；可通过 keep_heterogen_resnames 显式保留催化金属离子 (ZN/MG) 或辅因子 (HEM/FAD/NAD)"""
    het_names = sorted({r.name for r in traj.top.residues if not r.is_protein and not r.is_water})
    if ligand_resname not in het_names:
        raise ValueError(f"目标配体 {ligand_resname} 不在非水异质组分列表 {het_names} 中！")
    ligand_residues = [r for r in traj.top.residues if r.name == ligand_resname]
    if len(ligand_residues) != 1:
        raise ValueError("同名配体出现多次，须先按链和残基号选择单个复合物")
    keep_set = {name.strip() for name in keep_heterogen_resnames if name.strip()} - {ligand_resname}
    receptor_idx = [
        atom.index
        for res in traj.top.residues
        if res.is_protein or (res.name in keep_set)
        for atom in res.atoms
    ]
    ligand_idx = traj.top.select(f"resname {ligand_resname}")
    return traj.atom_slice(receptor_idx), traj.atom_slice(ligand_idx)

# 2. 基于共晶配体坐标构建三维对接包围盒（注意 MDTraj 默认单位为纳米 nm，必须乘 10 转换为埃 Å！）
def build_docking_box_from_ligand(ligand_traj: mdtraj.Trajectory, padding_angstrom: float = 5.0) -> DockingBox:
    if ligand_traj.n_frames < 1 or ligand_traj.n_atoms < 1 or not np.isfinite(padding_angstrom) or padding_angstrom <= 0:
        raise ValueError("配体轨迹须非空，padding须为有限正数（表示尺寸总增量）")
    xyz_angstrom = ligand_traj.xyz[0] * 10.0  # nm -> Å
    min_pt, max_pt = xyz_angstrom.min(axis=0), xyz_angstrom.max(axis=0)
    center = 0.5 * (min_pt + max_pt)
    size   = (max_pt - min_pt) + padding_angstrom  # 双侧各留 padding/2 = 2.5 Å 旋转余量
    return DockingBox(Point3D(*map(float, center)), Point3D(*map(float, size)))

# 3. PDBFixer + OpenMM 七步由粗到细受体三维修复与刚性 PDBQT 生成
class ReceptorLigandPreprocessor:
    def __init__(self, ph: float = 7.4):
        self.ph = ph

    def fix_receptor_pdb(self, raw_pdb_path: str, fixed_pdb_path: str, keep_water: bool = False) -> str:
        """面向无辅因子口袋（如 EGFR/VEGFR-2 ATP 口袋）的标准修复；对金属酶/血红素酶须在写回时拼回必需辅因子与桥联水"""
        fixer = PDBFixer(filename=raw_pdb_path)
        fixer.findMissingResidues()                    # 1. 识别主链序列缺失段
        fixer.findNonstandardResidues()                # 2. 定位硒代甲硫氨酸等修饰残基
        fixer.replaceNonstandardResidues()             # 3. 替换为标准 20 种天然氨基酸
        fixer.removeHeterogens(keepWater=keep_water)   # 4. 清除非蛋白异质组分与游离水（辅因子体系需白名单回填）
        fixer.findMissingAtoms()                       # 5. 检测侧链未解析的缺失重原子
        fixer.addMissingAtoms()                        # 6. 按标准氨基酸模板补全重原子几何坐标
        fixer.addMissingHydrogens(self.ph)             # 7. 按生理 pH 7.4 计算电离态并补齐显式氢
        with open(fixed_pdb_path, "w") as fh:
            PDBFile.writeFile(fixer.topology, fixer.positions, fh)
        return fixed_pdb_path

    def export_rigid_receptor_pdbqt(self, fixed_pdb_path: str, out_pdbqt_path: str) -> None:
        rec_mol = next(pybel.readfile(format="pdb", filename=fixed_pdb_path))
        rec_mol.calccharges(model="gasteiger")
        # 受体开启 rigid 选项 {"r": 无旋转分支树, "c": 保留电荷列, "h": 保留极性氢}
        with pybel.Outputfile(format="pdbqt", filename=out_pdbqt_path, overwrite=True,
                              opt={"r": None, "c": None, "h": None}) as out:
            out.write(rec_mol)

# 4. 一次性预计算全原子势能网格的高吞吐内存零磁盘 I/O Vina 对接引擎
class VinaDockingEngine:
    def __init__(
        self,
        receptor_pdbqt: str,
        box: DockingBox,
        num_poses: int = 9,
        exhaustiveness: int = 8,
        cpu: int = 1,
        seed: int = 42,
    ):
        self.num_poses = num_poses
        self.exhaustiveness = exhaustiveness
        # 同时固定 cpu=1 与显式随机种子 seed，提高相同版本与硬件上的可重复性，不能保证跨平台逐位一致
        self.vina = Vina(sf_name="vina", cpu=cpu, seed=seed, verbosity=0)
        self.vina.set_receptor(receptor_pdbqt)

        # 关键架构优化：在未绑定任何特定配体前一次性预计算全部标准原子类型的 Vina 势能网格！
        # 筛选数万配体时直接查表复用，避免逐分子重复建网格；实际收益依网格、搜索预算和硬件测量。
        self.vina.compute_vina_maps(
            center=[box.center.x, box.center.y, box.center.z],
            box_size=[box.size.x, box.size.y, box.size.z],
        )
        self.call_count = 0

    def dock_rdkit_mol(self, mol_3d_with_h: Chem.Mol) -> pd.DataFrame:
        """直接将含显式氢的 3D RDKit Mol 经 Meeko 内存编码为柔性扭转树 PDBQT 并执行对接"""
        prep = MoleculePreparation()
        setups = prep(mol_3d_with_h)
        if not setups:
            raise ValueError("Meeko 配体扭转树拓扑准备失败")
        pdbqt_str, ok, err = PDBQTWriterLegacy.write_string(setups[0])
        if not ok:
            raise ValueError(f"PDBQT 序列化异常: {err}")

        self.vina.set_ligand_from_string(pdbqt_str)
        self.vina.dock(exhaustiveness=self.exhaustiveness, n_poses=self.num_poses)
        self.call_count += 1
        energies = self.vina.energies(n_poses=self.num_poses)
        return pd.DataFrame(energies, columns=["affinity", "inter", "intra", "torsions", "intra_best_post"])
```

---

### 9.1.4 重对接几何验证（Redocking $\text{RMSD} \le 2.0\,\text{\AA}$）与 ProLIF 相互作用指纹解析

#### （1）`6VHN` 共晶抑制剂 `LN2057` 重对接 9 个代表构象能量账本与四级验证金字塔
在结合盒中心 `(-51.57, 0.78, 23.51) Å`、尺寸 `(11.75, 12.99, 17.70) Å` 内对 `LN2057` 执行重对接，9 个聚类代表姿态能量明细如下：

| 构象排名 | 总打分 `affinity` ($\text{kcal/mol}$) | 分子间能 `inter` | 配体内能 `intra` | 扭转熵罚 `torsions` | 最优内能 `intra_best_post` | 结构热力学解读 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pose 0（最优）** | **`-9.246`** | `-13.571` | `-1.112` | `+4.324` | `-1.112` | **能量断层领先第 2 名达 $0.703\text{ kcal/mol}$（大于第 2 至第 9 名总跨度），在该次搜索中分数最低；不能据0.703 kcal/mol差值确定唯一真实结合态** |
| **Pose 1** | `-8.543` | `-11.782` | `-1.868` | `+3.995` | `-1.112` | 分子间吸引骤减 $1.79\text{ kcal/mol}$，次优局部势阱 |
| **Pose 2 ~ 3** | `-8.531` / `-8.480` | `-12.003` / `-11.860` | `-1.629` / `-1.698` | `+3.990` / `+3.966` | `-1.112` | 局部基团翻转亚稳态 |
| **Pose 4 ~ 7** | `-8.353` $\to$ `-7.958` | `-12.081` $\to$ `-11.056` | `-1.291` $\to$ `-2.159` | `+3.907` $\to$ `+3.722` | `-1.112` | 中低亲和力过渡姿态 |
| **Pose 8（最差）** | **`-7.868`** | `-10.555` | `-2.104` | `+3.680` | `-1.112` | 分子间接触损失逾 $3.0\text{ kcal/mol}$，核心铰链氢键脱落 |

- **原位重对接验证金标准（Redocking $\text{RMSD} \le 2.0\,\text{\AA}$）**：大规模虚拟筛选启动前，必须检验 Top-1 对接姿态相对于共晶实验重原子坐标的原位均方根偏差 $\text{RMSD} = \sqrt{\frac{1}{N_{\text{heavy}}}\sum_{i=1}^{N_{\text{heavy}}}\|\mathbf{r}_i^{\text{dock}} - \mathbf{r}_i^{\text{cryst}}\|_2^2} \le 2.0\,\text{\AA}$（计入苯环对称翻转等价原子映射）。完整后验把关遵循**四级成本递增金字塔**：**① 共晶原位重对接对照** $\rightarrow$ **② 跨打分函数共识重打分（Consensus Rescoring）** $\rightarrow$ **③ 纳秒级显式水分子动力学（MD）短轨迹驻留稳定性检验** $\rightarrow$ **④ 体外生物物理/酶活实验终极确证**。

#### （2）基于 ProLIF 的蛋白-配体相互作用指纹（IFP）多维剖析
标量能量无法直接指示“哪个官能团抓住了哪个残基”。利用 **ProLIF** 对全部 9 个对接构象扫描 9 类非共价作用（疏水接触、氢键供/受体、$\pi\text{-}\pi$ 堆积、阴阳离子盐桥、阳离子-$\pi$ 与范德华接触），可生成跨姿态可比的高分辨率相互作用指纹：

![图 9.3b：LN2057 的 9 个对接构象在 EGFR 口袋各残基上的 ProLIF 相互作用条形码图谱](images/book_pdf/p0923_img1_oid29299.png)

> **【图解与核心机制剖析——跨姿态条形码全景】**  
> 横轴为 Pose 0–8，纵轴为口袋残基：绿色（疏水作用）与橙金色（范德华接触）在 P-loop 疏水夹持位点 **`LEU718.A`**、VAIK 保守位点 **`ALA743.A`** 及铰链区后缘 **`PRO794.A`** 上贯穿全部姿态构成结合底座；而稀缺的深浅蓝色（定向氢键）与品红/紫色（芳环/阳离子-$\pi$ 作用）仅在最优姿态等少数构象中精准点亮，提示不同姿态的接触模式，不能单凭接触计数分解真实自由能。

![图 9.3c：最优对接构象（Pose 0，-9.246 kcal/mol）在 EGFR 铰链口袋内的二维原子级相互作用网络图](images/book_pdf/p0924_img1_oid29314.png)

> **【图解与核心机制剖析——二维药效团网络】**  
> [RCSB 化学组分 QQJ](https://www.rcsb.org/ligand/QQJ) 将 LN2057 标注为含三取代咪唑、氨基吡啶、氟苯和甲氧基苯胺的分子，末端为**丙酰胺 `CCC(=O)N`，不是丙烯酰胺 `C=CC(=O)N`**。因此本例不能据图把 Cys797 邻近接触解释为共价弹头反应；ProLIF 标注描述几何接触，不证明发生共价成键。

![图 9.3d：EGFR 口袋内最优构象 Pose 0（左，-9.246 kcal/mol）与最差构象 Pose 8（右，-7.868 kcal/mol）的三维姿态差异高亮对比](images/book_pdf/p0925_img1_oid29333.png)

> **【图解与核心机制剖析——1.38 kcal/mol 能量鸿沟的微观根源】**  
> 品红色高亮残基精确标示出 Pose 8 相对于 Pose 0 发生相互作用丢失或类型改变的氨基酸位点：核心环系与末端侧链的细微扭转偏斜破坏了多处关键极性与疏水锚点，使分子间作用能从 `-13.571` 劣化至 `-10.555 kcal/mol`。

```python
import prolif as plf
from prolif.plotting.complex3d import Complex3D
from rdkit import Chem, DataStructs

def compute_and_compare_prolif_ifp(poses_sdf_path: str, prepared_receptor_pdb: str):
    """提取多对接姿态的 ProLIF 计数型相互作用指纹，以二值存在/不存在形式计算姿态间 Tanimoto 相似度（返回表仍保留计数）并准备 3D 差异对比对象"""
    poses_suppl = list(plf.sdf_supplier(poses_sdf_path))
    if not poses_suppl:
        raise ValueError("姿态文件为空")
    rdkit_rec = Chem.MolFromPDBFile(prepared_receptor_pdb, removeHs=False)
    if rdkit_rec is None:
        raise ValueError("受体PDB无法解析")
    protein_plf = plf.Molecule.from_rdkit(rdkit_rec)

    ifp = plf.Fingerprint(count=True)
    ifp.run_from_iterable(poses_suppl, protein_plf)
    df_ifp = ifp.to_dataframe(index_col="Pose")

    bitvecs = ifp.to_bitvectors()
    pose_sims_to_top1 = DataStructs.BulkTanimotoSimilarity(bitvecs[0], bitvecs)

    # 工程防坑：三维交互渲染前将蛋白 RDKit 对象中的芳香键重置为单键，避免导出 PDB 时触发未凯库勒化异常
    rec_clean = Chem.Mol(rdkit_rec)
    for atom in rec_clean.GetAtoms():
        atom.SetIsAromatic(False)
    for bond in rec_clean.GetBonds():
        bond.SetIsAromatic(False)
        if bond.GetBondType() == Chem.BondType.AROMATIC:
            bond.SetBondType(Chem.BondType.SINGLE)
    rec_clean.UpdatePropertyCache(strict=False)
    prot_3d = plf.Molecule.from_rdkit(rec_clean)

    best_view  = Complex3D.from_fingerprint(ifp, poses_suppl[0], prot_3d, frame=0)
    worst_view = Complex3D.from_fingerprint(ifp, poses_suppl[-1], prot_3d, frame=len(poses_suppl) - 1)
    return df_ifp, pose_sims_to_top1, best_view.compare(worst_view)
```

---

## 9.2 苗头化合物发现的主动学习引擎：Deep Docking

### 9.2.1 主动学习（Active Learning）的核心思想与五步闭环架构

当直接用物理对接筛选包含数万分子的聚焦库已需耗费数十 CPU 小时、面对数十亿级按需合成库更是寸步难行时，**主动学习（Active Learning）**将模式从“盲目被动全量评估”扭转为**“代理模型引导的序贯自适应采样”**：只对信息增益或潜在结合活性最高的一小撮分子调用昂贵的物理预言机（Oracle），用代理模型降低待评估范围，但未查询分子仍可能包含漏掉的高分候选，淘汰比例与召回需实测。

![图 9.4：面向超大规模结构基虚拟筛选的 Deep Docking 主动学习五步闭环框架](images/book_pdf/p0427_img1_oid12576.png)

> **【图解与五步核心算子剖析】**  
> **① 初始采样（Initial Sampling）** 从海量未标注池 $\mathcal{U}$ 抽取种子子集 $\rightarrow$ **② 预言机对接标注（Oracle Docking）** 计算真实对接得分并汇入已标注集 $\mathcal{L}$ $\rightarrow$ **③ 训练/更新代理模型（Surrogate Training）** 拟合分子指纹到对接分数的映射 $\rightarrow$ **④ 全池分块推理与不确定性估计**输出每个剩余候选分子的预测均值 $\mu(\mathbf{x})$ 与认知标准差 $\sigma(\mathbf{x})$ $\rightarrow$ **⑤ 采集函数优选（Acquisition Selection）** 平衡探索与利用挑出下一批分子送交对接，循环迭代直至预算耗尽。

---

### 9.2.2 代理模型双雄：防爆显存深度网络（`DeepDockingModel`）vs. 极小样本高斯过程（`GPSurrogate`）

1. **百万级筛选池代理网络（`DeepDockingModel`）**：采用 **1,024 维二值 ECFP4（Morgan `radius=2`）** 输入三层全连接网络（$1024 \to 512 \to 256 \to 1$）。隐藏层特意配置高达 **`p = 0.5` 的强 Dropout**，一举兼顾两重使命：① 在主动学习早期仅有数百条标注样本时强力遏制过拟合；② 在推理期开启 **MC Dropout** 时提供充沛的子网集成方差以刻画认知不确定性。工程实现上必须采用**宿主机内存驻留训练 + 固定切片（`chunk_size=1024`）流式上 GPU 推理**，控制候选池推理的显存规模；宿主机仍存全池矩阵，花式索引还会复制，不是完整流式十亿级实现。
2. **极小样本区（5–500 分子）王牌代理：高斯过程回归（`GPSurrogate`）**：当单次预言机评估昂贵到初始仅有几十个分子（如自由能微扰 FEP 或真实化学合成）时，神经网络极易过拟合。**高斯过程（Gaussian Process, GP）** 在函数空间定义先验（推荐 **Matérn 核 $\nu=2.5$ + 观测噪声白核 `WhiteKernel`** ），无需任何蒙特卡洛采样即可由条件高斯分布解析给出给定核、噪声模型及固定超参数下的解析后验均值与方差（实际校准依赖这些假设是否适用）：
   $$\mu(\mathbf{x}_*) = \mathbf{k}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1} \mathbf{y}, \qquad \sigma^2(\mathbf{x}_*) = k(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1} \mathbf{k}_*$$
   因核矩阵求逆复杂度为 $\mathcal{O}(N^3)$ 时间与 $\mathcal{O}(N^2)$ 内存，一种可评估的工程选型是：**标注样本 $N < 2,000$ 时用 GP 冷启动，样本突破数千条后在重新验证不确定性与采集效果后切换到 $\mathcal{O}(N)$ 线性复杂度的深度神经网络代理**。

---

### 9.2.3 初始采样、认知不确定性量化与五大采集函数（含 EI 完整微积分推导）

#### （1）冷启动初始采样：随机抽样 vs. $\mathcal{O}(N)$ 内存惰性 MaxMin 多样性采样
商业化合物库常被少数热门易合成骨架主导，纯随机抽样会产生大量同系物冗余。利用 RDKit `MaxMinPicker.LazyBitVectorPick`（注意底层 C++ 接口要求显式传入 `DataStructs.ExplicitBitVect` 对象列表），可在无需分配 $\mathcal{O}(N^2)$ 距离矩阵的前提下按 $\mathbf{x}_{\text{next}} = \arg\max_{\mathbf{x}\in\mathcal{U}\setminus\mathcal{S}}\min_{\mathbf{s}\in\mathcal{S}} d_T(\mathbf{x}, \mathbf{s})$ 均匀铺满起始化学空间。

#### （2）深度网络的认知不确定性（Epistemic Uncertainty）：MC Dropout vs. Deep Ensembles
- **蒙特卡洛随机失活（MC Dropout）**：推理时保持网络整体为 `eval()`，仅激活 Dropout 子模块，对同一候选池重复执行 $T = 100$ 次带独立随机伯努利掩码的前向传播，以子网预测标准差 $\sigma(\mathbf{x}) = \sqrt{\frac{1}{T}\sum_{t=1}^T (f_{\boldsymbol{\theta}_t}(\mathbf{x}) - \bar{f}(\mathbf{x}))^2}$ 度量认知不确定性（结束后必须在 `finally` 块中恢复模型原始状态！）；
- **深度集成（Deep Ensembles）**：用不同随机种子独立训练 $M = 5 \sim 10$ 个网络，在 `eval()` 模式下以多网预测分歧标准差度量不确定性，常作为强基线，但是否更校准需在目标分布检验，训练成本约随成员数增加。

#### （3）五大采集函数数学全解与最小化期望改进 $\text{EI}(\mathbf{x})$ 闭式解严格推导

> **【关键符号方向铁律：对接与自由能属于最小化问题（More Negative is Better）！】**  
> 同一对接协议下通常以更负的得分排序，但对接分数不是实测结合自由能 $\Delta G$，跨分子尺寸、受体状态或打分协议比较也可能有系统偏差。记当前已标注集 $\mathcal{L}$ 中观测到的**历史最低（最优）得分为 $y^* = \min_{(\mathbf{x}_i, y_i)\in\mathcal{L}} y_i$**，对未标注分子 $\mathbf{x}$ 代理预测服从高斯分布 $Y(\mathbf{x}) \sim \mathcal{N}\bigl(\mu(\mathbf{x}), \sigma^2(\mathbf{x})\bigr)$：

1. **纯贪心利用（Greedy Exploitation）**：$\alpha_{\text{Greedy}}(\mathbf{x}) = -\mu(\mathbf{x}) \iff \arg\min_{\mathbf{x}} \mu(\mathbf{x})$（零采样开销、短期命中猛，但易陷入单一母核局部极小陷阱）；
2. **纯不确定性探索（Pure Exploration）**：$\alpha_{\text{Unc}}(\mathbf{x}) = \sigma(\mathbf{x}) \iff \arg\max_{\mathbf{x}} \sigma(\mathbf{x})$；
3. **置信界准则（最大化 UCB vs. 最小化对偶下置信界 LCB）**：最大化问题取 $\text{UCB}(\mathbf{x}) = \mu(\mathbf{x}) + \beta\sigma(\mathbf{x})$；针对最小化对接能量，“乐观相信高方差分子可能向更负方向突破”对应最小化下置信界 $\text{LCB}(\mathbf{x}) = \mu(\mathbf{x}) - \beta\sigma(\mathbf{x})$，即最大化采集分：
   $$\alpha_{\text{UCB-min}}(\mathbf{x}) = -\mu(\mathbf{x}) + \beta \sigma(\mathbf{x}) \qquad (\beta \ge 0)$$
4. **改进概率（Probability of Improvement, $\text{PI}(\mathbf{x})$）**：度量真实分数比历史最优 $y^*$ 再低至少松弛裕度 $\xi \ge 0$（默认 $\xi = 0.01$）的概率。当 $\sigma(\mathbf{x}) > 0$ 时令标准化改进量 $Z = \frac{y^* - \mu(\mathbf{x}) - \xi}{\sigma(\mathbf{x})}$，并为 $\sigma(\mathbf{x}) = 0$ 单独定义退化点质量概率：
   $$\text{PI}(\mathbf{x}) = \mathbb{P}\bigl(Y(\mathbf{x}) \le y^* - \xi\bigr) = \begin{cases} \Phi(Z) = \dfrac{1}{2}\left[1 + \operatorname{erf}\!\left(\dfrac{Z}{\sqrt{2}}\right)\right], & \sigma(\mathbf{x}) > 0 \\[6pt] \mathbb{I}\!\left(\mu(\mathbf{x}) \le y^* - \xi\right), & \sigma(\mathbf{x}) = 0 \end{cases}$$
   （缺陷：只计破纪录概率而不计破纪录幅度，易偏爱稳拿微小改进的近邻衍生物。）
5. **期望改进（Expected Improvement, $\text{EI}(\mathbf{x})$）高斯解析闭式解推导**：
   同时度量改进概率与条件改进幅度期望 $\text{EI}(\mathbf{x}) = \mathbb{E}_{Y\sim\mathcal{N}(\mu,\sigma^2)}\bigl[\max(0,\; y^* - \xi - Y)\bigr]$：
   $$\text{EI}(\mathbf{x}) = \int_{-\infty}^{y^* - \xi} (y^* - \xi - y)\frac{1}{\sqrt{2\pi}\sigma}\exp\!\left(-\frac{(y - \mu)^2}{2\sigma^2}\right)\mathrm{d}y$$
   作标准化换元 $u = \frac{y - \mu}{\sigma}$（则 $y = \mu + \sigma u,\; \mathrm{d}y = \sigma\,\mathrm{d}u$，积分上限化为 $Z = \frac{y^* - \mu - \xi}{\sigma}$），记标准正态密度 $\phi(u) = \frac{1}{\sqrt{2\pi}}e^{-u^2/2}$、累积分布 $\Phi(Z) = \int_{-\infty}^Z \phi(u)\,\mathrm{d}u$：
   $$\text{EI}(\mathbf{x}) = (y^* - \mu - \xi)\int_{-\infty}^{Z} \phi(u)\,\mathrm{d}u - \sigma \int_{-\infty}^{Z} u\phi(u)\,\mathrm{d}u$$
   利用导数恒等式 $\frac{\mathrm{d}}{\mathrm{d}u}\bigl(-\phi(u)\bigr) = u\phi(u)$，第二项积分为 $-\int_{-\infty}^Z u\phi(u)\,\mathrm{d}u = \bigl[\phi(u)\bigr]_{-\infty}^Z = \phi(Z)$；当 $\sigma(\mathbf{x}) \to 0^+$ 时高斯分布弱收敛至点质量 $\delta_{\mu(\mathbf{x})}$，期望改进连续收敛为确定性改进量 $\max(0,\; y^* - \mu(\mathbf{x}) - \xi)$（注意切不可在 $\sigma = 0$ 时粗暴置零而丢弃确定性更优解！），从而得到**最小化期望改进完整闭式公式**：
   $$\text{EI}(\mathbf{x}) = \begin{cases} \underbrace{\bigl(y^* - \mu(\mathbf{x}) - \xi\bigr)\Phi(Z)}_{\text{利用项 (Exploitation：均值越负越大)}} + \underbrace{\sigma(\mathbf{x})\phi(Z)}_{\text{探索项 (Exploration：不确定性越高越大)}}, & \sigma(\mathbf{x}) > 0 \\[8pt] \max\!\bigl(0,\; y^* - \mu(\mathbf{x}) - \xi\bigr), & \sigma(\mathbf{x}) = 0 \end{cases}, \qquad Z = \frac{y^* - \mu(\mathbf{x}) - \xi}{\sigma(\mathbf{x})}$$

```python
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import norm
from rdkit import DataStructs
from rdkit.SimDivFilters import rdSimDivPickers
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

class DeepDockingSurrogate(nn.Module):
    """支持百万级候选池分块防 OOM 推理与 MC Dropout 不确定性量化的三层代理网络"""
    def __init__(self, input_dim: int = 1024, hidden_dim: int = 512, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_mean_and_std(
        self, X_pool: np.ndarray, device: torch.device, mc_samples: int = 50, chunk_size: int = 1024
    ) -> tuple[np.ndarray, np.ndarray]:
        """分块 MC Dropout 经验均值与总体标准差；mc_samples=0 返回确定性输出与占位零。"""
        X_pool = np.asarray(X_pool, dtype=np.float32)
        if X_pool.ndim != 2 or not np.isfinite(X_pool).all():
            raise ValueError("X_pool 必须为有限二维特征矩阵")
        if not isinstance(mc_samples, (int, np.integer)) or isinstance(mc_samples, bool) or mc_samples < 0 or mc_samples == 1:
            raise ValueError("mc_samples 须为 0（确定性）或至少 2")
        if not isinstance(chunk_size, (int, np.integer)) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError("chunk_size 须为正整数")
        n = len(X_pool)
        mu, sigma = np.empty(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            if mc_samples:
                for module in self.modules():
                    if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
                                           nn.AlphaDropout, nn.FeatureAlphaDropout)):
                        module.train()  # 不更新 BatchNorm 的运行统计量
            with torch.no_grad():
                for s in range(0, n, chunk_size):
                    batch = torch.as_tensor(X_pool[s:s + chunk_size], device=device)
                    mean = np.zeros(len(batch), dtype=np.float64)
                    m2 = np.zeros(len(batch), dtype=np.float64)
                    draws = mc_samples or 1
                    for t in range(1, draws + 1):
                        pred = self(batch).cpu().numpy().ravel().astype(np.float64)
                        delta = pred - mean
                        mean += delta / t
                        m2 += delta * (pred - mean)
                    mu[s:s + len(batch)] = mean
                    sigma[s:s + len(batch)] = np.sqrt(np.maximum(m2 / draws, 0.0))
        finally:
            for module, training in modes:
                module.training = training
        return mu, sigma

def pick_initial_diverse_bitvecs(X_bin: np.ndarray, n_pick: int, seed: int = 42) -> np.ndarray:
    """将二值 NumPy 指纹矩阵转为 RDKit ExplicitBitVect 并运行 O(N) 内存惰性 MaxMin 多样性采样"""
    X_bin = np.asarray(X_bin)
    if X_bin.ndim != 2 or not np.isin(X_bin, [0, 1]).all() or not 1 <= n_pick <= len(X_bin):
        raise ValueError("MaxMin输入须为二值矩阵，选择数须在1到样本数之间")
    n_samples, n_bits = X_bin.shape
    ebvs = []
    for row in X_bin:
        bv = DataStructs.ExplicitBitVect(n_bits)
        bv.SetBitsFromList(np.nonzero(row)[0].tolist())
        ebvs.append(bv)
    picker = rdSimDivPickers.MaxMinPicker()
    return np.asarray(list(picker.LazyBitVectorPick(ebvs, n_samples, n_pick, seed=seed)), dtype=int)

def score_acquisition(
    mu: np.ndarray, sigma: np.ndarray, best_y: float, kind: str = "ei", xi: float = 0.01, beta: float = 2.0
) -> np.ndarray:
    """最小化采集得分；零方差 PI 按非严格改进事件的点质量概率定义。"""
    mu_arr = np.asarray(mu, dtype=np.float64)
    sigma_arr = np.asarray(sigma, dtype=np.float64)
    if mu_arr.shape != sigma_arr.shape or not np.isfinite(mu_arr).all() or not np.isfinite(sigma_arr).all() or np.any(sigma_arr < 0):
        raise ValueError("mu/sigma 须同形、有限，且 sigma 非负")
    if not np.isfinite([best_y, xi, beta]).all() or xi < 0 or beta < 0:
        raise ValueError("best_y 须有限，xi/beta 须有限非负")
    if kind == "greedy":
        return -mu_arr
    if kind == "uncertainty":
        return sigma_arr
    if kind == "ucb":
        return -mu_arr + beta * sigma_arr
    imp = best_y - (mu_arr + xi)
    pos = sigma_arr > 0
    z = np.divide(imp, sigma_arr, out=np.zeros_like(imp), where=pos)
    if kind == "pi":
        return np.where(pos, norm.cdf(z), (imp >= 0.0).astype(np.float64))
    if kind == "ei":
        return np.maximum(0.0, np.where(pos, imp * norm.cdf(z) + sigma_arr * norm.pdf(z), np.maximum(imp, 0.0)))
    raise ValueError(f"未知采集策略: {kind}")

def run_progressive_active_learning(
    X_all: np.ndarray,
    oracle_fn,
    top_ref_indices: set[int],
    n_init: int = 1000,
    n_iters: int = 20,
    batch_budget: int = 100,
    init_method: str = "diverse",
    acq_kind: str = "ei",
    epochs_per_round: int = 10,
    reinit_each_round: bool = False,
    device: torch.device | None = None,
    seed: int = 42,
) -> list[dict[str, float]]:
    """端到端渐进式对接主动学习主引擎（支持热启动微调或每轮重初始化训练，预言机可为 Vina 对接或高精度 FEP）"""
    device = device or torch.device("cpu")
    X_all = np.asarray(X_all, dtype=np.float32)
    if X_all.ndim != 2 or not np.isfinite(X_all).all():
        raise ValueError("X_all 须为有限二维矩阵")
    n_total = len(X_all)
    if not 1 <= n_init <= n_total or n_iters < 0 or batch_budget < 1 or epochs_per_round < 1:
        raise ValueError("初始样本、迭代数、批预算或训练轮数无效")
    if init_method not in {"diverse", "random"} or acq_kind not in {"greedy", "uncertainty", "ucb", "pi", "ei", "random"}:
        raise ValueError("未知初始化或采集策略")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    def query(indices):
        values = np.asarray(oracle_fn(indices), dtype=np.float32)
        if values.shape != (len(indices),) or not np.isfinite(values).all():
            raise ValueError("oracle 必须按请求顺序返回逐分子的有限标量；失败样本需显式处理")
        return values
    pool_idx = np.arange(n_total)

    if init_method == "diverse":
        chosen_pos = pick_initial_diverse_bitvecs(X_all, n_init, seed=seed)
    else:
        chosen_pos = rng.choice(n_total, size=n_init, replace=False)

    labeled_idx = pool_idx[chosen_pos]
    pool_idx = np.delete(pool_idx, chosen_pos)
    y_labeled = query(labeled_idx)

    model = DeepDockingSurrogate(input_dim=X_all.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    history = []

    for round_id in range(n_iters + 1):
        # Step 0 记录初始基线，Step 1..n_iters 记录每轮采集后进展
        found_top = len(set(labeled_idx.tolist()) & top_ref_indices)
        history.append({
            "iteration": round_id,
            "budget_used": len(labeled_idx),
            "best_score": float(y_labeled.min()),
            "top_found": found_top,
        })
        if round_id == n_iters or len(pool_idx) == 0:
            break

        if reinit_each_round:
            model = DeepDockingSurrogate(input_dim=X_all.shape[1]).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # 在累积已标注集上训练/微调代理模型（TensorDataset 驻留宿主机防显存爬坡）
        ds = TensorDataset(
            torch.as_tensor(X_all[labeled_idx], dtype=torch.float32),
            torch.as_tensor(y_labeled[:, None], dtype=torch.float32),
        )
        loader = DataLoader(ds, batch_size=32, shuffle=True)
        model.train()
        for _ in range(epochs_per_round):
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(model(bx.to(device)), by.to(device))
                loss.backward()
                optimizer.step()

        # 全池分块推理并按采集函数挑选 Top-B 分子移交预言机
        if acq_kind == "random":
            acq_scores = rng.random(len(pool_idx))
        else:
            mc_n = 50 if acq_kind != "greedy" else 0
            mu, sigma = model.predict_mean_and_std(X_all[pool_idx], device, mc_samples=mc_n)
            acq_scores = score_acquisition(mu, sigma, best_y=float(y_labeled.min()), kind=acq_kind)
        pick_k = min(batch_budget, len(pool_idx))
        top_local = np.argsort(acq_scores)[::-1][:pick_k]

        new_global_idx = pool_idx[top_local].copy()
        pool_idx = np.delete(pool_idx, top_local)
        new_y = query(new_global_idx)

        labeled_idx = np.concatenate([labeled_idx, new_global_idx])
        y_labeled = np.concatenate([y_labeled, new_y])

    return history
```

#### （4）预言机（The Oracle）工程契约、批量采集同系物扎堆陷阱与多保真度级联
在主动学习闭环中，**预言机（Oracle）** 指接收候选分子索引（或三维结构）并返回高成本“金标准”观测值 $y = \mathcal{O}(\mathbf{x})$ 的黑盒评估引擎。从算法基准测试走向十亿级虚拟库工业投产，必须厘清三项核心工程机制：
1. **离线查表代理预言机（Lookup Proxy Oracle）vs. 在线实时计算/湿实验预言机（Live Oracle）**：
   - **算法研发与消融基准期**：常在已预先完成全集对接的固定基准池（如 VEGFR-2 5 万分子池）上封装确定性 `LookupOracle`，以便在零对接耗时下严格对齐随机种子，开展采集函数、初始采样与批量预算的受控对比；
   - **十亿级真实虚拟筛选期（Live Docking / RBFE Oracle）**：候选池（如 Enamine REAL 数十亿分子）绝不可能预先全量对接，预言机在每轮仅对选出的 $B$ 个分子动态执行 `SMILES -> 质子化/互变异构枚举 -> ETKDG 三维构象生成 -> Meeko PDBQT -> AutoDock-GPU / Vina / FEP`。**关键失败处理契约**：约 $0.5\%\sim 2\%$ 的复杂大环、高张力螺环或含稀有元素分子可能在三维嵌入或对接搜索中超时失败——工程实现**严禁将失败样本静默填为 `0.0 kcal/mol` 或历史均值混入训练集**，而应将其标记为无效状态从候选池隔离，必要时从排序队列顺延递补合法分子以填满当轮硬件并发槽位。
2. **批量主动学习的“同系物扎堆（Batch Redundancy / Analog Clumping）”陷阱与三大去冗余采集策略**：
   前文推导的 $\text{EI}(\mathbf{x})$、$\text{UCB}(\mathbf{x})$ 属于**逐点边际采集函数（Myopic Single-Point Acquisition）**——若直接对百万分子池按 $\text{EI}(\mathbf{x})$ 从高到低截断硬取 `Top-B`（如 $B=250$），由于共享同一优势母核、仅苯环对位相差 $-\text{F}/-\text{Cl}/-\text{CH}_3$ 的数十个同系物在指纹空间紧邻，它们的预测均值 $\mu$ 与不确定性 $\sigma$ 几乎完全相同，会导致整批 250 个名额被 2～3 个化学家族垄断！工业级批量多样化主动学习采用三类解耦机制：
   - **采集分加权聚类 / Tanimoto 排斥球过滤（Diversity-Filtered Top-$kB$）**：先按采集函数初筛前 $5B \sim 10B$ 个高潜候选，再在其中运行 Taylor-Butina 聚类（每簇仅取采集分第 1 名簇心）或贪心相似度排斥（要求新入选分子与当前批已选分子的最大 ECFP4 Tanimoto 相似度 $\le \tau_{\text{div}}$，如 $0.65$），以 $\mathcal{O}(B^2)$ 的极小开销兼顾高期望改进与跨母核探索；
   - **克里金信徒幻觉更新（Kriging Believer / Hallucinated Observations，适用于 GP 代理）**：在批内串行挑选第 $j=1,\dots,B$ 个分子——每选定 $\mathbf{x}_j^*$，暂时假定其真实观测值等于当前预测均值 $\hat{y}_j = \mu(\mathbf{x}_j^*)$ 并增量更新高斯过程协方差矩阵（注：GP 后验方差 $\sigma^2(\mathbf{x})$ **仅依赖已观测特征位置 $\mathbf{X}$ 而不依赖响应值 $\mathbf{y}$**！因此压入虚拟点 $\mathbf{x}_j^*$ 会立即压塌其周围同系物邻域的 $\sigma(\mathbf{x})$，自动迫使第 $j+1$ 步转向其他高不确定性区域）；
   - **局部惩罚法（Local Penalization）**：每选入一个分子 $\mathbf{x}_j^*$，利用代理模型的局部 Lipschitz 常数在其邻域乘以平滑排斥凹陷因子 $\varphi(\|\mathbf{x} - \mathbf{x}_j^*\|)$。
3. **多保真度预言机漏斗（Multi-Fidelity Oracle Hierarchy）**：将粗糙但廉价的低保真度预言机（如刚性 Vina 对接，秒级/分子）与昂贵但精确的高保真度预言机（如诱导契合柔性对接、显式溶剂分子动力学 MM/GBSA、炼金术相对结合自由能 RBFE 乃至湿实验 SPR 检测）串联为多级主动学习或协同克里金（Co-Kriging）残差学习架构——例如用低保真度对接分 $y_{\text{LF}}(\mathbf{x})$ 作为基线先验，让高保真度代理专门学习修正残差 $\Delta(\mathbf{x}) = y_{\text{HF}}(\mathbf{x}) - y_{\text{LF}}(\mathbf{x})$，以百余次高保真计算撬动百万级化学空间排序。

---

### 9.2.4 VEGFR-2（`4AG8`）5 万分子池主动学习实证、实时监控与全因子消融规律

#### （1）15% 预算捕获 73%–100% 全库前百强的算力杠杆实证
在针对抗肿瘤血管生成核心靶点 **VEGFR-2 激酶（PDB: `4AG8`）** 构建的 **50,000 个分子**对接基准池（由全库最高分 5,000 例 + 最低分 5,000 例 + 随机中间 40,000 例分层组成）中，以全库对接得分最低的 **Top-100 对接高分分子（未等同于实验强结合物）** 为盲测寻优目标。采用 `5,000` 个初始样本（$10\%$）+ `10` 轮迭代 $\times$ 每轮 `250` 个分子，累计揭示 **7,500 条预计算对接分数（占库的 15%）**，实测演化轨迹如下：

| 迭代轮次 | 累计评估分子数（占全库比例） | 代表性运行 A 捕获 Top-100 数（最优分） | 代表性运行 B 捕获 Top-100 数（最优分） | 同等预算随机盲筛期望捕获数 |
| :---: | :---: | :---: | :---: | :---: |
| **Step 0（初始池）** | $5,000$ ($10.0\%$) | $4 \sim 10$ | $4 \sim 10$ | $10.0$ |
| **Iteration 1** | $5,250$ ($10.5\%$) | `13` (`-20.57`) | `18` (`-20.596`) | $10.5$ |
| **Iteration 3** | $5,750$ ($11.5\%$) | `32` (`-20.66`) | `45` (`-20.596`) | $11.5$ |
| **Iteration 5** | $6,250$ ($12.5\%$) | `51` (`-20.66`) | `77` (`-20.661`) | $12.5$ |
| **Iteration 8** | $7,000$ ($14.0\%$) | `67` (`-20.66`) | `99` (`-20.661`) | $14.0$ |
| **Iteration 10** | **$7,500$ ($15.0\%$)** | **`73`** (`-20.66`) | **`100`** (`-20.661`) | **$15.0$** |

这张表可以作为一次封闭回放来读。评估者掌握五万条分数，先定义全库前百名；策略在每轮只能看到已经查询的记录。无放回均匀抽 7,500 条，期望找回 $100\times7{,}500/50{,}000=15$ 个。A 找回 73 个、B 找回 100 个，相对于随机期望分别为 4.87 和 6.67 倍。只有掌握全库参考排序时，才可以直接算出这项召回率。在尚未对接的新库上，可以实测调用数、计算时间与后续复测命中率；未查询分子的真实名次仍是未知的。

在长周期主动学习运行中，可通过 `SummaryWriter` 启动 TensorBoard（或 Weights & Biases）实时监控最优得分下探、Top-100 召回攀升、代理网络损失收敛及化学空间覆盖度：

![图 9.5a：在开发环境中选择解释器启动 TensorBoard 监控步骤一](images/book_pdf/p0448_img1_oid13116.png)

![图 9.5b：启动 TensorBoard 实验看板会话步骤二](images/book_pdf/p0448_img2_oid13117.png)

![图 9.5c：挂载实验事件日志目录步骤三](images/book_pdf/p0449_img1_oid13132.png)

![图 9.5d：渐进式对接主动学习的实时监控仪表盘（全局最低对接分、捕获 Top-100 数与跨轮次增量训练损失）](images/book_pdf/p0450_img1_oid13147.png)

![图 9.6：渐进式对接第 3 轮时的化学空间二维 PCA 投影（蓝点为已评估样本，浅灰为剩余候选池）](images/book_pdf/p0451_img1_oid13162.png)

> **【监控读图要点】**：图 9.5d 中 `BestScore` 在第 3–4 轮即命中全库冠军 `-20.66 kcal/mol`，`TopMoleculesFound` 保持陡峭爬升，而增量微调损失从 `~6` 稳步降至 `~2`；图 9.6 中高维稀疏指纹的前两主成分解释方差比仅约 $4.87\%$（$\text{PC1}=2.82\%, \text{PC2}=2.05\%$），生产诊断可搭配 PCA-50 + UMAP 混合投影监控采样是否过早坍缩至单一簇。

#### （2）不同预算配置的回顾性比较与Greedy局限

固定20轮得到下表四组历史结果；它不是3×2完整因子设计，而且总预算不同。不能仅凭最终找回数识别“初始规模”或“单轮预算”的独立效应，应在相同累计预算和多随机种子下比较。

| 实验配置 | 初始样本 $N_{\text{init}}$ | 单轮预算 $B$ | 累计总预算 $N_{\text{tot}}$（占 50K 池比例） | 捕获 Top-100 分子数 | 单位预算发现效率 | 全局最优分 ($\text{kcal/mol}$) | 单轮推理耗时 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`init1000_bud100`（浅蓝线）** | `1000` | `100` | **`3,000` ($6.0\%$)** | **`100 / 100`** | **`0.03333`** | **`-20.6607`** | `2.16` |
| **`init1000_bud20`（浅红线）** | `1000` | `20` | **`1,400` ($2.8\%$)** | `22 / 100` | `0.01571` | `-20.5722` | `2.74` |
| **`init100_bud20`（深红线）** | `100` | `20` | **`500` ($1.0\%$)** | `10 / 100` | `0.02000` | `-20.5963` | `3.10` |
| **`init500_bud20`（深蓝线）** | `500` | `20` | **`900` ($1.8\%$)** | `7 / 100` | `0.00778` | `-20.0262` | `2.90` |

![图 9.7a：四组不同初始样本量与单轮预算组合下的 VEGFR-2 主动学习四维性能对比面板](images/book_pdf/p0455_img1_oid13248.png)

![图 9.7b：高清四维主动学习预算配置对比面板](images/repo_figures/figures/ch09/al_comparison.png)

> **【三大核心实验规律提炼】**  
> 1. **仅评估全库 $6\%$ 即可 $100\%$ 囊括全部百强分子（`init1000_bud100`）**：1,000 个起始分子奠定了充足的跨骨架覆盖，配合每轮 100 个增量反馈，仅耗费 **3,000 次评估（随机盲抽期望仅得 6 个！）即找齐全部 100 个最强分子**，富集倍数高达 **$16.7\times$**！  
> 2. **小步长滞后效应（`init1000_bud20`）**：当单轮增量缩减至 20 个分子时，前 6 轮微弱的新样本不足以重塑神经网络对极端尾部的认知，直至第 7 轮后才进入加速捕获期。  
> 3. **小初始集反超大初始集**：7与10的差异可能来自随机种子、初始覆盖和后续选择路径。没有对应配对消融时，不能确定是“遗漏冠军母核”，也不能证明EI/UCB或MaxMin必需。

以下全套消融诊断图谱进一步从预算曲线、单轮耗时、因子极差重要性（单轮预算极差 `87.0` > 初始样本量极差 `54.0`）、双因子交互热力图及超参数空间 PCA 覆盖度多角度印证了上述规律：

![图 9.7c：各配置随迭代轮次捕获 Top-100 分子数演化曲线](images/repo_figures/artifacts/ch09/al_experiments/plots/top_molecules_vs_iterations.png)

![图 9.7d：各配置随迭代轮次刷新全局最优对接分数轨迹](images/repo_figures/artifacts/ch09/al_experiments/plots/best_score_vs_iterations.png)

![图 9.7e：捕获 Top-100 分子数相对于累计消耗总对接预算的真实效率曲线](images/repo_figures/artifacts/ch09/al_experiments/plots/efficiency_plot.png)

![图 9.7f：单轮全池采集推理耗时随迭代轮次的变化曲线（CPU 仅需 2–3 秒）](images/repo_figures/artifacts/ch09/al_experiments/plots/time_per_iteration.png)

![图 9.7g：超参数对最终捕获百强分子数的组间极差重要性排名](images/repo_figures/artifacts/ch09/al_experiments/factor_importance.png)

![图 9.7h：单轮采集预算与初始样本量的双因子交互热力图](images/repo_figures/artifacts/ch09/al_experiments/interaction_budget_per_iteration_n_initial_samples.png)

![图 9.7i：按采集函数聚合的平均主动学习曲线与标准差阴影带](images/repo_figures/artifacts/ch09/al_experiments/learning_curves/learning_curves_by_acq.png)

![图 9.7j：按初始采样策略聚合的单位预算发现效率演化曲线](images/repo_figures/artifacts/ch09/al_experiments/learning_curves/efficiency_by_init.png)

![图 9.7k：实验超参数网格设计自身的二维 PCA 空间覆盖均匀性审计](images/repo_figures/artifacts/ch09/al_experiments/experiment_diversity.png)

#### （3）主动学习四大典型失效模式与工业黄金处方
1. **有偏初始种子（Biased Seeding）** 误导代理模型全局视野；
2. **过度自信与母核坍缩（Overconfidence & Scaffold Collapse）** 导致纯利用策略锁死单一骨架；
3. **预言机漏洞放大（Oracle Reward Hacking）**：若对接打分函数偏爱超高分子量或多电荷假阳性伪影，主动学习会精准放大该物理漏洞；
4. **分布漂移与预处理错误级联放大**。
- **策略选择**：“前期增加多样性、后期提高利用比例”可作为待验证的调度方案；最优安排取决于剩余预算、噪声、模型校准与目标函数，并无通用切换轮次。MaxMin 用于多样性选择，EI/UCB 同时依赖均值与不确定性，不能统称为纯探索。用相同预算的随机和贪心基线检验收益，再按项目需求安排独立实验与合成验证；分子动力学本身也不能替代活性测定。

---

### 9.2.5 将主动学习、贝叶斯优化与强化学习分开评估

固定候选库上选择下一批对接分子，属于序贯实验设计：若目标是提高全库预测精度，采用主动学习指标；若目标是在预算内找到最优候选，采用黑箱优化或贝叶斯优化指标。本例没有训练通过环境转移获得长期回报的策略，因此不因包含探索项就成为强化学习。批量选取单点 EI 最大值也是启发式，并不等于联合批量 qEI；相关候选会浪费批预算，可比较簇内限额、局部惩罚或联合采集。

建议以规范化后的唯一化学实体为查询单位，缓存相同协议的 oracle 结果。总预算包含初始集、迭代查询、重复测量和失败调用；当前示例记录成功返回的请求数量，oracle 失败时显式停止，部署时需另记失败成本。`top_ref_indices` 仅供回顾性评价，真实前瞻实验不知道全库 Top-K。使用相同初始集合、总预算和多随机种子，对比随机采样、贪心、EI/LCB；报告 best-observed、Top-K 找回率、阈值命中数、骨架多样性及总墙钟成本，不能只画训练损失。

MC Dropout 的均值和标准差来自同一批随机前向样本，代码以逐块在线统计避免 $T\times N$ 存储。该标准差是近似模型分歧，不含完整测定噪声，也不自动构成可信区间；`mc_samples=0` 的零标准差只是确定性模式占位。LCB 的系数 $\beta$ 也不自动给出频率学覆盖率。PI 采用 $Y\le y^*-\xi$ 时，在恰好相等的零方差点概率为 1，但固定相等均值下 $\sigma\to0^+$ 的正态概率为 1/2；此处不能称连续极限。EI 的零方差分支则连续。

当 oracle 有噪声时，最低观测值容易因极值选择偏差而过度乐观；应比较潜在函数后验或 noisy-EI 类采集，预留重复测量预算。优化后的对接高分仍需用未参与选择的实验测定或独立物理证据评估；反复把同一个“独立评分器”反馈给采集算法后，它也成为训练信号。

> **结构与预言机协议补充**：自动补环/加氢不能恢复唯一真实结构；PDBFixer本例会删除异质组分，金属/辅因子口袋不能直接套用。普通Vina不模拟共价键生成，带弹头配体须说明是在评估反应前非共价姿态。重对接RMSD要在同一受体坐标系计算，不能对配体独立对齐后掩盖位置错误；短MD稳定也不证明亲和力。GP公式中的σ应区分潜在函数与含WhiteKernel的观测预测方差，避免将不可消除噪声当作探索收益。下文FEP还需相邻窗口重叠、独立重复、有效样本量和循环闭合检查，电荷变化须考虑有限尺寸/标准态修正。

## 9.3 先导化合物优化的主动学习进阶：自由能微扰（FEP）

进入**先导化合物优化（Lead Optimization）** 阶段后，经验对接打分函数（误差 $2\sim 3\text{ kcal/mol}$）已无法分辨同一母核下相差一个甲基、氟原子或氮原子的近邻同系物活性高低。可考虑在适用系列上使用——**炼金术自由能微扰（Alchemical Free Energy Perturbation, FEP）**。

### 9.3.1 结合自由能热力学与炼金术热力学循环严格推导

1. **为什么 $1.0\text{ kcal/mol}$ 化学精度价值连城？** 由热力学标准结合平衡关系：
   $$\Delta G_{\text{bind}}^\circ = R T \ln\!\left(\frac{K_d}{1\text{ M}}\right) = -2.303 R T \cdot \text{p}K_d$$
   在体外生化测定常用的标准室温 $T = 298.15\text{ K}$（$25\,^\circ\text{C}$）下，$2.303 R T \approx \mathbf{1.364\text{ kcal/mol}}$（而在人体生理温度 $T = 310.15\text{ K}$ 即 $37\,^\circ\text{C}$ 下，$2.303 R T \approx \mathbf{1.419\text{ kcal/mol}}$）——这意味着在 $298.15\text{ K}$ 下**平衡结合自由能每降低约 $1.36\text{ kcal/mol}$，热力学解离常数 $K_d$ 便改善整整 10 倍**（注：从平衡常数 $K_d$ 传导至酶学或细胞水平功能性 $\text{IC}_{50}$ 还受底物竞争浓度 Cheng-Prusoff 关系、细胞膜通透率及游离药物分数调控）。部分基准体系在适用协议下报告约 $1\text{ kcal/mol}$ 的均方根误差，但这并不保证能无误区分每一对近邻同系物；单次变换算力开销随复合物尺寸、$\lambda$ 窗口采样时长与 GPU 代际而异，典型参考量级约为 4–8 GPU 小时。
2. **炼金术热力学循环（Alchemical Thermodynamic Cycle）**：直接模拟配体物理进出深埋口袋收敛极慢；利用吉布斯自由能作为**状态函数的路径无关性**，构造母体分子 $L_A$ 与修饰衍生物 $L_B$ 在水溶液态与蛋白复合物态之间的四态闭合循环：
   $$\begin{array}{ccc}
   P + L_A\text{ (水溶液)} & \xrightarrow{\quad \Delta G_{\text{bind}}(A) \quad \text{[物理结合]} \quad} & P \cdot L_A\text{ (蛋白口袋)} \\[8pt]
   \Big\downarrow {\scriptstyle \Delta G_{\text{solv}}^{\text{alchem}}(A \to B)} & & \Big\downarrow {\scriptstyle \Delta G_{\text{complex}}^{\text{alchem}}(A \to B)} \\[8pt]
   P + L_B\text{ (水溶液)} & \xrightarrow[\quad \Delta G_{\text{bind}}(B) \quad \text{[物理结合]} \quad]{} & P \cdot L_B\text{ (蛋白口袋)}
   \end{array}$$
   由闭合回路自由能变恒为零，导出**相对结合自由能（RBFE）主方程**：
   $$\Delta\Delta G_{\text{bind}}(A \to B) \triangleq \Delta G_{\text{bind}}(B) - \Delta G_{\text{bind}}(A) = \Delta G_{\text{complex}}^{\text{alchem}}(A \to B) - \Delta G_{\text{solv}}^{\text{alchem}}(A \to B)$$
   实现时引入耦合参数 $\lambda \in [0, 1]$ 离散为 12–24 个窗口，构造混合摩尔势能 $U(\mathbf{r}; \lambda)$（工程上对原子生成/湮灭须采用**软核势 Soft-Core Potential** 消除 $\lambda \to 0, 1$ 处的 $r^{-12}$ 范德华排斥无穷大奇点；若涉及净电荷改变还须施加周期性边界条件水盒子有限尺寸静电修正）将 $A$ 在计算机内非物理地“炼金术转化”为 $B$，基础单向微扰满足统计力学 **Zwanzig 指数平均方程**（采用摩尔气体常数 $R = N_A k_B$ 与 $\text{kcal/mol}$ 标度统一）：
   $$\Delta G(\lambda_k \to \lambda_{k+1}) = -R T \ln \left\langle \exp\!\left(-\frac{U(\mathbf{r}; \lambda_{k+1}) - U(\mathbf{r}; \lambda_k)}{R T}\right) \right\rangle_{\lambda_k}$$
   - **相空间重叠瓶颈、双向 BAR / MBAR 最优估计器与闭合回路迟滞度质控**：单向 Zwanzig 方程对极为罕见的低能构象尾部呈指数级敏感——一旦相邻窗口 $\lambda_k$ 与 $\lambda_{k+1}$ 的构象相空间分布重叠不足，有限时长采样会产生严重的系统偏差与高方差。现代工业级 RBFE 引擎（如 OpenFE / FEP+ / pmx）统一采用同时融合正向（$\lambda_k \to \lambda_{k+1}$）与逆向（$\lambda_{k+1} \to \lambda_k$）功分布的 **Bennett 接受率法（BAR）** 或跨全部窗口全局加权的 **多态 BAR（MBAR）** 最小化渐近统计方差（要求相邻窗口相空间重叠矩阵非对角元显著大于 $0.03\sim 0.10$），并在配体转化图（Perturbation Map）中刻意构建闭环（如 $A \to B \to C \to A$），在无需任何湿实验前先审计**闭合回路误差（Cycle-Closure Hysteresis，$\big|\Delta\Delta G_{A\to B} + \Delta\Delta G_{B\to C} + \Delta\Delta G_{C\to A}\big|$，合格阈值通常 $< 0.5\sim 0.8\text{ kcal/mol}$）** 排查蛋白慢环翻转或质子化态采样不足！

#### （3）统计力学深潜：端点发散灾难、软核势（Soft-Core）、Crooks 涨落定理与 BAR 闭式自洽方程及网络平差实现
要真正读懂并排查工业级 FEP 管线异常，必须掌握其底层三大数学齿轮：

1. **为什么不能对混合势能做简单线性插值 $U(\lambda) = (1-\lambda)U_A + \lambda U_B$？（端点发散灾难与 Beutler 软核势）**：
   假设配体 $A \to B$ 在苯环对位新生长出一个甲基（即虚原子在 $\lambda = 0$ 时完全隐形透明、随 $\lambda \to 1$ 逐渐长出范德华体积）。若直接令 Lennard-Jones 势线性插值 $U_{\text{lin}}(\mathbf{r}; \lambda) = \lambda \cdot 4\varepsilon\big[(\sigma/r)^{12} - (\sigma/r)^6\big]$，则在 $\lambda = 0$ 系综中水分子可自由穿过该虚原子的原点位置 $r \to 0$；一旦计算微扰能量差 $\partial U/\partial\lambda$ 或 $\Delta U \propto (\sigma/r)^{12}$，三维球坐标体积元 $4\pi r^2\mathrm{d}r$ 完全压不住 $r^{-12}$ 奇点（$\int_0^{r_0} r^2 \cdot r^{-12}\mathrm{d}r = \infty$），引发灾难性的 **端点奇点发散（Endpoint Catastrophe）**！
   **Beutler 等（1994）软核势（Soft-Core Potential）** 将原子间距非线性平移为依赖于耦合进度的有效软化半径 $r_{\text{eff}}(\lambda) = \big(\alpha_{\text{LJ}}(1-\lambda)^p \sigma^6 + r^6\big)^{1/6}$（对正在生长的新原子，标准参数取 $\alpha_{\text{LJ}} = 0.5,\; p = 1$）：
   $$U_{\text{sc}}^{\text{LJ}}(r; \lambda) = 4\varepsilon\lambda \left[ \frac{1}{\big(\alpha_{\text{LJ}}(1-\lambda) + (r/\sigma)^6\big)^2} - \frac{1}{\alpha_{\text{LJ}}(1-\lambda) + (r/\sigma)^6} \right]$$
   当 $\lambda \in (0, 1)$ 且 $r \to 0$ 时，势能平滑封顶于有限高度 $4\varepsilon\lambda\big[\alpha_{\text{LJ}}^{-2}(1-\lambda)^{-2} - \alpha_{\text{LJ}}^{-1}(1-\lambda)^{-1}\big] < \infty$，彻底根除无穷大排斥奇点！同理，在湮灭一个带偏电荷的极性原子时，必须遵守 **“先退静电偏电荷（Electrostatics Decoupling），再用软核势湮灭范德华排斥壳（vdW Annihilation）”** 的铁律——若先抹去范德华排斥壳而保留裸露点电荷，周围水分子的异号电荷会瞬间坍缩跌入 $r \to 0$ 库仑无穷深势阱导致模拟崩溃！
2. **从 Crooks 涨落定理到 Bennett 接受率法（BAR，1976）最小方差自洽方程**：
   记逆热力学温度 $\beta = (RT)^{-1}$。对于相邻窗口态 $0$（对应 $\lambda_k$）与态 $1$（对应 $\lambda_{k+1}$），定义正向微扰功 $W_F(\mathbf{r}) = U_1(\mathbf{r}) - U_0(\mathbf{r})$（在态 $0$ 系综采样 $n_F$ 帧）与逆向微扰功 $W_R(\mathbf{r}) = U_0(\mathbf{r}) - U_1(\mathbf{r}) = -W_F(\mathbf{r})$（在态 $1$ 系综采样 $n_R$ 帧）。统计力学配分函数恒等式直接给出正逆功分布满足精确的 **Crooks 涨落关系**：
   $$\frac{P_F(W)}{P_R(-W)} = \exp\!\Big(\beta\big(W - \Delta G_{0\to 1}\big)\Big)$$
   Bennett 证明：在所有形如 $\frac{\langle f(W_F)\rangle_0}{\langle f(-W_R)e^{-\beta W_R}\rangle_1} = e^{-\beta\Delta G}$ 的无偏桥接泛函中，令渐近估计方差达到 **Cramér–Rao 理论最小下界** 的最优权函数恰为 **Fermi–Dirac 逻辑斯蒂函数** $f(u) = \big(1 + \exp(u)\big)^{-1}$！令样本数偏移常数为 $C = \ln\frac{n_F}{n_R} - \beta\Delta G_{0\to 1}$，最优自由能差 $\Delta\hat{G}_{\text{BAR}}$ 由以下单调一维自洽方程唯一确定（零求根失败风险）：
   $$\sum_{i=1}^{n_F} \frac{1}{1 + \exp\!\big(\ln(n_F / n_R) + \beta(W_{F, i} - \Delta G)\big)} = \sum_{j=1}^{n_R} \frac{1}{1 + \exp\!\big(\ln(n_R / n_F) + \beta(W_{R, j} + \Delta G)\big)}$$
3. **配体微扰拓扑网络（Perturbation Graph）闭合迟滞审计与加权最小二乘全局平差（DiffNet / MLE）**：
   先导优化需评估 $M$ 个同系物的相对自由能，构建以分子为顶点、双分子炼金术转化为有向边 $e = (u \to v)$（带 BAR 估计边权 $\Delta\Delta\hat{G}_e$ 与渐近不确定度 $\sigma_e$）的稀疏连通图（如 LOMAP 星加环混合拓扑）。因真实节点自由能 $\mathbf{g} = [G_1, \dots, G_M]^\top$ 是路径无关状态函数，可通过融合已知实验锚点 $\{G_a^{\text{exp}}, \sigma_a^{\text{exp}}\}$ 求解精度加权最大似然线性方程组，压低单边随机采样噪声并定位异常损坏边：
   $$\hat{\mathbf{g}}_{\text{MLE}} = \arg\min_{\mathbf{g} \in \mathbb{R}^M} \left[ \sum_{e=(u\to v) \in \mathcal{E}} \left(\frac{(g_v - g_u) - \Delta\Delta\hat{G}_e}{\sigma_e}\right)^2 + \sum_{a \in \mathcal{A}} \left(\frac{g_a - G_a^{\text{exp}}}{\sigma_a^{\text{exp}}}\right)^2 \right]$$

```python
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

GAS_CONST_KCAL = 1.98720425864083e-3  # kcal / (mol * K)

def estimate_zwanzig_and_bar_dg(
    work_forward_kcal: np.ndarray,
    work_reverse_kcal: np.ndarray,
    temperature_k: float = 298.15,
) -> dict[str, float]:
    """
    对比单向 Zwanzig 指数平均 (EXP) 与双向最小方差 Bennett 接受率法 (BAR)：
      - work_forward_kcal: 在态 0 采样的正向微扰能差 U_1(x) - U_0(x) (shape: [n_F])
      - work_reverse_kcal: 在态 1 采样的逆向微扰能差 U_0(x) - U_1(x) (shape: [n_R])
    """
    wf = np.asarray(work_forward_kcal, dtype=np.float64)
    wr = np.asarray(work_reverse_kcal, dtype=np.float64)
    if wf.ndim != 1 or wr.ndim != 1 or len(wf) < 2 or len(wr) < 2 or not (np.isfinite(wf).all() and np.isfinite(wr).all()):
        raise ValueError("正逆微扰功数组必须为长度 >= 2 的一维有限浮点数向量")
    if not np.isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("绝对温度必须为有限正数 (K)")

    rt = GAS_CONST_KCAL * temperature_k
    beta = 1.0 / rt
    n_f, n_r = len(wf), len(wr)
    log_ratio = float(np.log(n_f / n_r))

    # 1. 数值稳定版单向 Zwanzig 估计器 (logsumexp 防指数下溢/上溢)
    dg_exp_fwd = float(-rt * (logsumexp(-beta * wf) - np.log(n_f)))
    dg_exp_rev = float(+rt * (logsumexp(-beta * wr) - np.log(n_r)))

    # 2. 双向精确 BAR 自洽方程单调求根：expit(-z) = 1 / (1 + exp(z))
    def bar_residual(dg: float) -> float:
        lhs = np.sum(expit(-(log_ratio + beta * (wf - dg))))
        rhs = np.sum(expit(-(-log_ratio + beta * (wr + dg))))
        return float(lhs - rhs)

    lo = min(float(np.min(wf)), float(-np.max(wr)), dg_exp_fwd, dg_exp_rev) - 50.0 * rt
    hi = max(float(np.max(wf)), float(-np.min(wr)), dg_exp_fwd, dg_exp_rev) + 50.0 * rt
    dg_bar = float(brentq(bar_residual, lo, hi, xtol=1e-10))

    return {
        "dg_zwanzig_forward_kcal": dg_exp_fwd,
        "dg_zwanzig_reverse_kcal": dg_exp_rev,
        "hysteresis_fwd_rev_kcal": abs(dg_exp_fwd - dg_exp_rev),
        "dg_bar_optimal_kcal": dg_bar,
    }

def reconcile_fep_network_cycle_closure_mle(
    n_ligands: int,
    edges: list[tuple[int, int, float, float]],
    experimental_anchors: dict[int, tuple[float, float]],
) -> dict[str, np.ndarray]:
    """
    配体炼金术微扰图最大似然全局自由能平差与残差迟滞诊断：
      - edges: [(u, v, ddg_uv_kcal, sigma_uv_kcal), ...]，约定 ddg_uv = G_v - G_u
      - experimental_anchors: {lig_idx: (g_exp_kcal, sigma_exp_kcal)}（至少提供 1 个实验参考锚点定零点）
    """
    if n_ligands < 2 or not edges or not experimental_anchors:
        raise ValueError("微扰网络至少需要 2 个配体、1 条边与 1 个参考锚点")
    rows, rhs = [], []
    for u, v, ddg, sig in edges:
        if not (0 <= u < n_ligands and 0 <= v < n_ligands and u != v) or sig <= 0:
            raise ValueError(f"非法微扰边参数: {(u, v, ddg, sig)}")
        row = np.zeros(n_ligands, dtype=np.float64)
        row[u], row[v] = -1.0 / sig, +1.0 / sig
        rows.append(row)
        rhs.append(ddg / sig)
    for idx, (g_exp, sig_exp) in experimental_anchors.items():
        if not (0 <= idx < n_ligands) or sig_exp <= 0:
            raise ValueError(f"非法实验锚点参数: {idx}")
        row = np.zeros(n_ligands, dtype=np.float64)
        row[idx] = 1.0 / sig_exp
        rows.append(row)
        rhs.append(g_exp / sig_exp)

    A = np.vstack(rows)
    b = np.asarray(rhs, dtype=np.float64)
    if np.linalg.matrix_rank(A) < n_ligands:
        raise ValueError("微扰图存在未锚定孤立连通分量，设计矩阵不满列秩！")
    cov_g = np.linalg.inv(A.T @ A)
    g_mle = cov_g @ (A.T @ b)
    edge_closure_residuals = np.array([(g_mle[v] - g_mle[u]) - ddg for u, v, ddg, _ in edges])
    return {
        "node_dg_mle_kcal": g_mle,
        "node_dg_std_kcal": np.sqrt(np.diag(cov_g)),
        "edge_closure_residuals_kcal": edge_closure_residuals,
    }
```

---

### 9.3.2 主动学习赋能 FEP 的双重范式：多保真度先导漏斗与 FEP-PB 协议自优化

![图 9.8：结合 ADMET 过滤与多保真度自由能微扰（FEP）的结构基先导优化主动学习漏斗](images/book_pdf/p0458_img1_oid13338.png)

1. **范式一：多保真度主动学习先导化合物优选漏斗（图 9.8）**：
   - 上游毫秒级 ADMET 与对接模型将数千万枚举衍生物浓缩至 $10^4 \sim 10^6$；
   - 在 `500–1,000` 个多样性种子上运行短时长**中保真度 FEP（Medium-Fidelity FEP，约 1 天集群算力）**；
   - 启动 **高斯过程（GP）+ 期望改进（EI）** 主动学习循环迭代筛选最具潜力的同系物；
   - 对胜出的 Top 500 分子运行长时长**高保真度 FEP（High-Fidelity FEP）** 终审，最终安排候选合成与实验；Top500/约10个等数量是示意预算，不构成获得纳摩尔先导物的保证。
2. **范式二：用主动学习自动调优 FEP 物理协议本身（FEP Protocol Builder, FEP-PB）**：
   FEP协议涉及起始结构、力场、水模型、采样时间、λ路径和物种状态等。可在开发系列上用贝叶斯优化选择协议，但最优开发RMSE存在选择偏差；应以独立系列、重复模拟及收敛诊断确认泛化，不能保证自动达到某个RMSE门槛。

---

## 本章核心知识全景复盘与工程 Checklist

### 1. 三维结构基药物设计与主动学习技术矩阵
| 研发阶段 | 核心方法栈 | 核心数学方程与物理判据 | 单分子算力开销与适用规模 |
| :--- | :--- | :--- | :--- |
| **口袋单配体建模** | AutoDock Vina + ProLIF 相互作用指纹 | $\Delta G_{\text{Vina}} = \frac{E_{\text{inter}} + (E_{\text{intra}} - E_{\text{intra,best}})}{1 + w_{\text{rot}}N_{\text{rot}}}$；MC + BFGS + Metropolis；重对接 $\text{RMSD} \le 2.0\,\text{\AA}$ | $10\text{ s}\sim 2\text{ min}$ / 分子；直接对接 $10^3\sim 10^5$ 库 |
| **十亿级库苗头初筛** | Deep Docking 渐进式主动学习 | MC Dropout / Deep Ensembles 估计 $\sigma(\mathbf{x})$；针对最小化目标，最大化 $\text{EI}(\mathbf{x}) = (y^* - \mu - \xi)\Phi(Z) + \sigma\phi(Z)$ | 代理推理 $<1\text{ ms}$ / 分子；仅对接 $1\%\sim 10\%$ 横扫 $10^7\sim 10^{10}$ 库 |
| **同系物精细先导优化** | 炼金术自由能微扰（FEP）+ GP 主动学习 | $\Delta\Delta G_{\text{bind}} = \Delta G_{\text{complex}}^{A\to B} - \Delta G_{\text{solv}}^{A\to B}$；Zwanzig 方程；化学精度 $\text{RMSE} \approx 1.0\text{ kcal/mol}$ | $4\sim 8\text{ GPU h}$ / 分子；精准优选百级先导同系物 |

### 2. 实战工程避坑 Checklist
- [ ] **显式指定异质残基名剥离共晶配体**：严禁用 `"not protein and not water"` 把金属离子和缓冲液甘油混入结合盒坐标计算；MDTraj 坐标务必乘以 `10.0` 将纳米转换为埃（$\text{\AA}$）。
- [ ] **在绑定任何配体前预计算一次 `compute_vina_maps()`**：杜绝在分子循环内重复构建受体势能网格。
- [ ] **严守最小化改进量方向与 MC Dropout 状态隔离**：对接与自由能越负越优，改进量恒为 `best_y - (mu + xi)`；MC Dropout必须逐模块保存并恢复training标志（仅恢复顶层会破坏混合模式），且全池推理必须分块上卡防止显存溢出。
- [ ] **防范纯 Greedy 骨架坍缩与打分函数奖励黑客**：采用 MaxMin 多样性冷启动配合 EI/UCB 采集，并对头部入选分子强制执行 ProLIF 相互作用合理性审查。

## 阅读自测

**重对接的几何一致性和实际亲和力分别检验什么？**

重对接 RMSD 衡量同一配体在特定受体构象中的姿态恢复；亲和力排序需要针对一组配体的可比实验终点。

**在最小化分数的任务下，期望改进怎样平衡均值与不确定性？**

对最小化任务，改进量来自比当前最好值更低的分数。较低预测均值或足够大的预测不确定性都可能提高期望改进。

**有一张全库预计算表时，怎样在回放中保持未揭示结果不可见？**

只向策略揭示已查询的分数，完整名单封存给评估者。无放回随机抽取 15% 的库，在期望上找到前百名中的 15 个。

**什么情况下可通过热力学循环取得相对结合自由能？**

对于可比的配体变换，分别计算其在复合物环境及溶液环境中的自由能变化，两臂之差给出相对结合自由能；采样和状态定义必须一致。

**交互指纹如何补充 RMSD 的单一几何读数？**

RMSD 汇总几何偏离，交互指纹记录形成哪些残基和相互作用类型。两者都须注明参考姿态和构象。
