# 第 12 章：蛋白质结构预测中的 Transformer、蛋白质语言模型（PLM）与 SimpleFold 全解

> **本章核心脉络**：本章从**蛋白质生物物理学与折叠热力学第一性原理**出发，贯通**自注意力机制与从零构建蛋白质语言模型（PLM）**、**BCR 抗体重链分类与 ESM-2 零样本突变效应预测**，深入解构**基于“苦涩的教训（The Bitter Lesson）”与流匹配（Flow Matching）生成范式的全原子折叠架构 SimpleFold**，并延伸至 **AlphaFold3、Boltz-1/2 全原子共折叠与 RFdiffusion 从头蛋白质设计**的完整前沿谱系。全章涵盖蛋白质四级几何约束、主链二面角拉氏图、三维叠合与免叠合评价体系（Kabsch RMSD / TM-score / GDT-TS / lDDT / pLDDT / PAE）、80 万参数 BERT 式 PLM 完整实现（80/10/10 掩码法则、混合精度防溢出掩码、预热余弦退火）、免疫组库同克隆型防泄漏划分、掩码边缘对数似然比（LLR）与伪困惑度（PPPL）抗体工程闭环，以及 SimpleFold 的直线条件流匹配、AdaLN-Zero、SwiGLU、四维轴向旋转位置编码（4D Axial RoPE）、QK-Norm、跨尺度原子-残基-原子三明治网络、可微 Smooth LDDT 损失、Logit-Normal 时间步重采样与 Euler-Maruyama 随机微分方程采样器。

---

## 本章知识体系全景导览

1. **第一部分：蛋白质生物物理学、折叠热力学与三维结构评估基准（12.1–12.4 节）**
   - 序列-结构“千倍鸿沟”与连体双生难题：正向结构预测（Sequence $\rightarrow$ 3D Structure）与逆向折叠/蛋白质设计（Target Fold $\rightarrow$ Sequence）计算验证飞轮；
   - 四级结构层次、20 种标准氨基酸理化阵营与三大特殊残基（甘氨酸 Gly 极端柔性、脯氨酸 Pro 五元环刚性扭折、半胱氨酸 Cys 共价二硫键装订）；
   - 肽键共振平面性、主链二面角 $(\phi, \psi)$ 与拉氏图（Ramachandran Plot）空间位阻边界，$\alpha$-螺旋（$i \rightarrow i+4$ 局部氢键）与 $\beta$-折叠片（任意跨度非局部氢键）的计算建模分水岭；
   - 利文索尔（Levinthal）组合爆炸悖论（$3^{200} \approx 2.7 \times 10^{95}$）、安芬森（Anfinsen）热力学假说、折叠自由能 $\Delta G = \Delta H - T\Delta S$（疏水塌缩与内部氢键补偿、边缘稳定性 $5\text{–}15\text{ kcal/mol}$）、折叠漏斗动力学与淀粉样原纤维（Amyloid）致病机制；
   - FASTA / PDB / mmCIF 数据表示，Kabsch SVD 刚体叠合、RMSD、TM-score、GDT-TS、免叠合 lDDT / lDDT-$\text{C}_\alpha$ 与自报置信度 pLDDT / PAE，以及 CASP14 与 CAMEO22 双盲评测基准。
2. **第二部分：Transformer 自注意力、从零训练 PLM、BCR 抗体分类与 ESM-2 零样本突变打分（12.5–12.9 节）**
   - 突破循环网络定长上下文瓶颈与图注意力预定义邻域限制：纯编码器（Encoder-Only）Transformer、Q/K/V 缩放点积自注意力方差证明与二硫键配对手算实例、多头注意力、Add & Norm、正余弦位置编码；
   - 从零构建并训练小型 PLM（`ProteinLanguageModel`，25 Token 词表）：BERT 式 15% 掩码与 **80/10/10 混合替换法则**、`-100` 忽略索引交叉熵、线性预热 + 余弦退火、全局梯度裁剪、掩码加权困惑度（Perplexity）与多头注意力分工热力图；
   - 下游监督迁移：**B 细胞受体（BCR）重链病毒靶点分类（HIV-1 vs. SARS-CoV-2）**——带掩码均值池化、窄深架构正则化、三维错误诊断，以及免疫组库**同克隆型/同供体序列泄漏铁律**；
   - **ESM 家族（ESM-1b / ESM-2 / ESMFold）规模涌现规律**与**零样本突变效应预测**——掩码边缘对数似然比（Masked Marginals LLR）、$20 \times N$ 深度突变扫描热力图、伪困惑度（PPPL）多位点上位性冲突拦截，以及治疗性抗体框架区稳定化改造闭环。
3. **第三部分：SimpleFold 架构深度解构 —— 苦涩的教训、流匹配与跨尺度 DiT（12.10–12.14 节）**
   - **AlphaFold2 全模块复盘**（MSA + 模板 $\rightarrow$ Evoformer 三角注意力 $\rightarrow$ IPA 不变点注意力 $\rightarrow$ Recycling）及其在药物研发中的六大能力盲区；
   - **Sutton“苦涩的教训”在结构生物学中的落地**：砍掉外部 MSA、废除 $N\times N$ Pair 表征与 $O(N^3)$ 三角注意力、抛弃定制 $\text{SE}(3)$ 等变层而改用 **$\text{SO}(3)$ 随机三维旋转增强 + 大规模通用 Transformer**；
   - **流匹配（Flow Matching）数学核心**：直线插值路径 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\mathbf{x}_1$、恒定目标速度场 $\mathbf{u}_t = \mathbf{x}_1 - \mathbf{x}_0$ 与条件流匹配损失；
   - **现代扩散 Transformer（DiT）四大基石**：AdaLN-Zero 自适应层归一化零初始化、SwiGLU 门控前馈网、**4D 轴向旋转位置编码（4D Axial RoPE，正交编码参考构象 $x,y,z$ 与残基序号）**、QK-Normalization；
   - **细-粗-细（Atom Encoder $\rightarrow$ Grouping $\rightarrow$ Residue Trunk + ESM-2 $\rightarrow$ Ungrouping + Skip $\rightarrow$ Atom Decoder）** 全自包含 PyTorch 实现；
   - **可微 Smooth LDDT 辅助损失**、两阶段权重调度 $\alpha(t)$、**Logit-Normal 偏向 $t \to 1$ 时间步重采样**、**Euler-Maruyama 随机微分方程（SDE）系综采样**与独立 50 分箱 pLDDT 置信度头。
4. **第四部分：端到端多维几何验证、PLM vs. MSA 范式大比拼与全原子共折叠前沿（12.15–12.17 节）**
   - 靶点 `7ftv_A` 全流程预测与多维几何验真（pLDDT 与真实 $\text{C}_\alpha$ 误差镜像负相关、三维刚体叠合、免叠合距离矩阵与 $8\,\text{\AA}$ 接触图差异诊断）；
   - CAMEO22 与 CASP14 七大模型定量横评：解析 **PLM 单序列 vs. MSA 共进化** 在常规同源覆盖靶点与低同源新颖折叠上的精度表现差异，以及**生成式流形采样 vs. 确定性坐标回归**的评估边界；
   - 全原子生物分子设计前沿：**AlphaFold3**（Pairformer + 全原子 Diffusion 共折叠）、开源权重 **Boltz-1 / Chai-1**、跨越至结合亲和力预测的 **Boltz-2** 以及从头蛋白质设计 **RFdiffusion**。

---

# 第一部分：蛋白质生物物理学、折叠热力学与结构评估基石

## 12.1 序列与结构的千倍鸿沟及连体双生问题

在基于结构的虚拟筛选、变构口袋发现以及肿瘤耐药突变机制解析中， **“三维结构决定生物学功能（Structure Determines Function）”** 是贯穿始终的第一性法则。

### 12.1.1 实验结构解析瓶颈与“千倍序列-结构鸿沟”

三大实验结构生物学支柱各自受制于严苛的物理与成本瓶颈：
1. **X 射线晶体学**：需可结晶且质量足够的样品；成本和周期依蛋白、已有条件与设施差异很大，不宜给出无来源的统一平均费用和周期。
2. **冷冻电镜（Cryo-EM）**：免除结晶步骤、擅长超大复合物，但高端电镜机时昂贵，样品冷冻制片与三维重构门槛高。
3. **核磁共振波谱（NMR Spectroscopy）**：可直接测定溶液态动态构象，但分子量上限受限，难以覆盖常规大尺寸药靶。

实验通量与高通量测序速度的悬殊落差造就了巨大的**序列-结构鸿沟（Sequence-Structure Gap）**：
- **蛋白质结构数据库（PDB）** 累计收录的实验解析三维结构约为 **23 万个**；
- **UniProtKB** 收录的蛋白质序列条目数远超 PDB 实验解析结构数（达数亿量级）；需注意不同数据库的条目并非独特蛋白质实体的一一映射（重复多聚体链、多构象解析记录与序列高度同源冗余均会影响计数），不能简单用总条目比直接折算每个已知结构对应的未知折叠家族数。引用具体规模时应注明各数据库的统计发布版本。
- 尽管计算预测已构建起包含 **2 亿+ 结构的 AlphaFold 数据库（AFDB）** 与 **6.17 亿+ 结构的 ESM 宏基因组图谱（ESM Metagenomic Atlas）**，但计算模型在不同家族与构象状态下的精度差异显著，必须建立严谨的置信度审计与实验闭环意识（例如新冠刺突蛋白早期疫苗设计之所以能借力快速计算结构抢占数周先机，根本前提是此前多年冠状病毒研究积累的**预融合构象稳定化突变策略 Prefusion Spike-Stabilization**与成熟的 mRNA 递送平台）。

### 12.1.2 正向结构预测与逆向蛋白质设计的验证飞轮

蛋白质计算科学围绕一对互逆的“连体双生问题（Conjoined Problems）”展开：
- **正向问题——蛋白质结构预测（Protein Structure Prediction）**：给定一维氨基酸（AA）序列，预测其在生理条件下自发折叠形成的三维原子坐标；
- **逆向问题——蛋白质设计 / 逆向折叠（Protein Design / Inverse Folding）**：给定预期的三维目标几何形状（如定制催化口袋的人工酶或高亲和力微型结合蛋白），反推一条能稳定折叠成该目标形状的全新氨基酸序列。

![图 12.1：正向蛋白质结构预测与逆向蛋白质设计的双向互逆关系及计算自洽验证闭环](images/book_pdf/p0574_img1_oid16838.png)

> **【图解与核心机制剖析】**  
> - **正向映射（上）**：一维氨基酸序列 $\rightarrow$ 三维折叠构象；  
> - **逆向设计（下）**：目标三维骨架形状 $\rightarrow$ 候选氨基酸序列；  
> - **自洽计算过滤**：用独立正向模型预测设计序列并与目标骨架比较，可辅助排序。预测一致不证明该构象为最低自由能态或存在陡峭折叠漏斗；表达、稳定性、结合与功能均需实验，且设计器与验证器共享数据/模型会产生相关误差。

![图 12.2：蛋白质三维折叠拓扑直接塑造生物学功能的三类代表性大分子机器](images/book_pdf/p0575_img1_oid16862.png)

> **【图解与核心机制剖析】**  
> **沙门氏菌 $\alpha_2$-巨球蛋白**利用多结构域笼状排布捕获蛋白酶实现防御；**冠状病毒主蛋白酶（$\text{M}^{\text{pro}}$）** 通过远端残基折叠围成底物特异性切割裂隙（抗病毒小分子核心靶点）；**HIV-1 逆转录酶**折叠成不对称“手指-手掌-拇指”夹持构象以结合病毒核酸模板。

---

## 12.2 蛋白质生物物理学与四级结构化学基础

### 12.2.1 蛋白质结构的四个组织层级

![图 12.3：蛋白质从一维氨基酸序列到多亚基功能复合物的四级结构层次](images/book_pdf/p0576_img1_oid16890.png)

> **【图解与核心机制剖析】**  
> 1. **一级结构（Primary Structure）**：由遗传密码决定的线性氨基酸序列（如 `"MKVLWAALLVTFLAGCQAKV..."`），是纯序列模型的唯一输入；  
> 2. **二级结构（Secondary Structure）**：多肽主链通过内部氢键网络形成的局部规则周期构象，核心为右手 **$\alpha$-螺旋（Alpha-helices）** 与伸展状 **$\beta$-折叠股/片（Beta-strands / Beta-sheets）**；  
> 3. **三级结构（Tertiary Structure）**：单条多肽链内所有螺旋、折叠片与柔性环（Loops / Coils）在三维空间紧密堆积形成的完整全局拓扑（决定疏水核排布与药物结合口袋几何）；  
> 4. **四级结构（Quaternary Structure）**：多条独立多肽链（亚基）通过非共价界面或二硫键组装成的多聚体复合物（如四聚体血红蛋白）。

### 12.2.2 二十种天然氨基酸理化阵营与三大特殊几何残基

本章用20种标准氨基酸表示蛋白质；天然体系还包含硒代半胱氨酸、吡咯赖氨酸及翻译后修饰。除 Gly 外多数标准残基的 $C_\alpha$ 为手性中心，侧链和环境共同影响结构。

| 理化分类维度 | 成员氨基酸（名称与单字母代码） | 侧链化学本质与三维折叠空间偏好 |
| :--- | :--- | :--- |
| **非极性疏水残基（Hydrophobic）** | 亮氨酸（L）、缬氨酸（V）、异亮氨酸（I）、苯丙氨酸（F）、甲硫氨酸（M）、丙氨酸（A）、色氨酸（W） | 脂肪族烃链或芳香环，排斥极性水溶剂；受疏水效应驱动**深埋于蛋白质内部构成致密疏水核（Hydrophobic Core）** |
| **带电荷亲水残基（Charged）** | **正电碱性**：赖氨酸（K）、精氨酸（R）、组氨酸（H）<br>**负电酸性**：天冬氨酸（D）、谷氨酸（E） | 强亲水性，富集于**溶剂暴露表面**；正负侧链配对形成加固局部拓扑的静电**盐桥（Salt Bridges）** |
| **极性不带电残基（Polar Uncharged）** | 丝氨酸（S）、苏氨酸（T）、天冬酰胺（N）、谷氨酰胺（Q）、酪氨酸（Y） | 含羟基（$-\text{OH}$）或酰胺基（$-\text{CONH}_2$），充当定向氢键供/受体，常居表面或酶催化口袋 |
| **特殊残基 1：甘氨酸（Glycine, G）** | 侧链仅为**单个氢原子（$-\text{H}$）** （全残基仅 4 个重原子） | **空间位阻最小、主链构象自由度极高**，专为急剧折返的**紧凑 $\beta$-转角（Tight Turns）** 与狭窄界面而生 |
| **特殊残基 2：脯氨酸（Proline, P）** | 侧链回环并**共价键合至自身主链氮原子**形成五元吡咯烷环 | 锁死主链 $\phi \approx -60^\circ$ 且缺失主链酰胺氢供体，引入**刚性弯折（Rigid Kink）**，是经典的 **“$\alpha$-螺旋终止者”** |
| **特殊残基 3：半胱氨酸（Cysteine, C）** | 侧链含可氧化巯基（$-\text{SH}$） | 序列相距甚远的两个 Cys 在空间靠近时可氧化成键形成强共价**二硫键（Disulfide Bridge，$-\text{S}-\text{S}-$）**，共价锁死三级/四级构象 |

### 12.2.3 二级结构氢键拓扑与“局部 vs. 长程依赖”的架构分水岭

多肽主链上多数非脯氨酸肽键单元携带极性酰胺氢 $\text{N}-\text{H}$（氢键供体）与羰基氧 $\text{C=O}$（氢键受体）：
1. **$\alpha$-螺旋（局部规则依赖）**：右手螺旋每圈跨越 **3.6 个氨基酸**，由**第 $i$ 位羰基氧与第 $i+4$ 位酰胺氢形成规则局部氢键（$i \rightarrow i+4$）**。因其严格局限于 4 残基邻近窗口内，浅层卷积或滑动窗口模型即可较好识别。
2. **$\beta$-折叠片（任意长程非局部耦合）**：多根伸展的 $\beta$-折叠股平行或反平行并排，依靠股间主链侧向氢键稳定。**配对成片的两根 $\beta$-股在一维序列上可相隔数百个残基**——传统局部感受野模型对此束手无策，而 **Transformer 自注意力一步跨越任意序列跨度的 $O(1)$ 路径特性**恰好直击这一长程协同痛点。
3. **环区与内在无序区（Loops & IDRs）**：连接规则二级结构的表面柔性区段（环长本身不能判定 IDR；缺乏单一稳定构象需序列、预测或实验支持），虽几何自由度最高，却是抗体抗原识别区（CDRs）与变构调控位点的核心载体。

### 12.2.4 主链二面角 $(\phi, \psi)$ 与拉氏图（Ramachandran Plot）立体化学边界

由于连接相邻残基的肽键 $\text{C}-\text{N}$ 具部分双键共振性质而被锁定在刚性平面（反式 $\omega \approx 180^\circ$），在固定键长、键角并近似固定肽键二面角的模型下，主链主要由两个二面角描述；真实结构还存在肽键非平面性及顺式构象：**围绕 $\text{N}-\text{C}_\alpha$ 键旋转的 $\phi$ 角**与**围绕 $\text{C}_\alpha-\text{C}$ 键旋转的 $\psi$ 角**。受非键原子范德华排斥半径约束，绝大多数 $(\phi, \psi)$ 组合会引发严重的**空间位阻冲撞（Steric Clash）**：

![图 12.4a：蛋白质主链可旋转二面角（Phi 与 Psi）几何定义及甘氨酸专属拉氏图允许构象分布](images/book_pdf/p0806_img1_oid26023.png)

> **【图解与结构质控价值剖析】**  
> - **左图**：灰色阴影标示刚性共面肽键平面，唯一可自由旋转的主链自由度为 $\Phi$ 与 $\Psi$；  
> - **右图（拉氏图 Ramachandran Plot）**：在 $\Phi, \Psi \in [-180^\circ, +180^\circ]$ 平面上，常规残基主要分布于左上象限 **$\beta$-折叠区（$\Phi \approx -120^\circ, \Psi \approx +120^\circ$）** 与左下象限 **右手 $\alpha$-螺旋区（$\Phi \approx -60^\circ, \Psi \approx -45^\circ$）**（右上象限左手螺旋区对部分非 Gly 残基也可允许，尤其有利于无 $\text{C}_\beta$ 侧链位阻的甘氨酸 Gly 大量驻留）。**检验预测结构全链 $(\Phi_i, \Psi_i)$ 落入拉氏图允许区的比例，是审计一切三维生成/折叠模型局部立体化学质量的必做质控项。**

---

## 12.3 折叠热力学、利文索尔悖论与能量漏斗动力学

### 12.3.1 组合爆炸与利文索尔悖论（Levinthal's Paradox）
- **正向构象空间**：一条仅含 $N = 100$ 个氨基酸的小蛋白，即便将每一个 $\phi_i$ 和 $\psi_i$ 分别粗糙离散为3种状态，主链构象总数也高达 $3^{200} \approx \mathbf{2.7 \times 10^{95}}$；哪怕每皮秒（$10^{-12}\text{ s}$）尝试一种构象，穷举仍需 **$10^{76}$ 年**（宇宙年龄仅 $1.37 \times 10^{10}$ 年），但细胞内真实折叠仅耗时**微秒至秒级**。
- **逆向序列空间**：长 100 个残基的理论可能氨基酸序列多达 $20^{100} \approx \mathbf{1.27 \times 10^{130}}$ 条。

### 12.3.2 安芬森热力学假说、边缘稳定性与折叠漏斗（Folding Funnel）

![图 12.4b：蛋白质折叠吉布斯自由能漏斗景观——从高熵展开态向天然功能态的受导收敛](images/book_pdf/p0581_img1_oid17062.png)

1. **安芬森假说**：对能可逆折叠的蛋白，在规定溶剂、温度和化学条件下，序列包含决定天然构象集合的主要信息。它不是所有细胞蛋白必然独立到达唯一全局最低能结构的定理；伴侣蛋白、配体、膜环境、亚基组装及动力学陷阱均重要。
2. **自由能博弈 $\Delta G_{\text{fold}} = \Delta H - T\Delta S$ 与“疏水塌缩 + 氢键内补偿”机制**：
   - 非极性侧链聚拢深埋形成**疏水核**以释放表面笼状有序水分子（溶剂熵大幅增加），提供折叠的首要热力学驱动力；
   - 伴随疏水核塌缩被一并拖入无水内部的极性主链（$\text{N}-\text{H}$ 与 $\text{C=O}$），通过盘绕成规则 **$\alpha$-螺旋与 $\beta$-折叠片实现内部氢键自我配对**，可补偿部分去溶剂化代价，补偿程度取决于几何和环境；
   - 紧密范德华堆积、盐桥与二硫键可影响焓和熵；贡献符号依环境而变，二硫键还可降低展开态构象熵，抗衡主链折叠付出的构象熵惩罚（$-T\Delta S_{\text{conf}} > 0$）。
3. **边缘稳定性（Marginal Stability）**：部分球状蛋白在特定条件下的折叠稳定自由能差约为 5–15 kcal/mol，具体数值随蛋白、温度和溶液条件变化。它是溶剂、焓熵及多种相互作用抵消后的净差，不能直接换算为几根氢键，也不能单凭净稳定性推出变构柔性或周转速率。
4. **错误折叠、分子间淀粉样聚集相图与“动力学稳定剂（Kinetic Stabilizer）”新药机理**：
   单链折叠漏斗仅描绘了极稀溶液中的分子内（Intramolecular，$\propto [P]^1$）能量面；而在拥挤的细胞质或血浆高蛋白浓度下，局部构象涨落暴露疏水片段的多条多肽链可发生高阶浓度依赖（$\propto [P]^n$）的**分子间成核-延伸组装**，形成由主链氢键垂直于纤维轴贯穿堆叠的**交叉 $\beta$-片层立体拉链（Cross-$\beta$ Steric Zipper / Amyloid Fibrils）**。在超过临界过饱和浓度时，淀粉样原纤维态的摩尔吉布斯自由能**甚至比天然功能折叠态更低**，生理健康态仅靠高耸的成核活化能垒 $\Delta G_{\text{nucl}}^\ddagger$（及分子伴侣 `Hsp70/GroEL` 消耗 ATP 隔离疏水中间态）维持亚稳态动力学存活！阿尔茨海默病（$\text{A}\beta$ / Tau）、帕金森病（$\alpha$-突触核蛋白）与**朊蛋白病（Prions，$\text{PrP}^{\text{Sc}}$ 作为结构模板自催化压低同种天然 $\text{PrP}^{\text{C}}$ 转化能垒！）** 均源于跨过该能垒（其主要神经细胞毒性常来自穿膜破坏稳态的可溶性寡聚体中间态）。这一热力学图景直接催生了重磅小分子新药范式——例如获批治疗转甲状腺素蛋白淀粉样变性心肌病的 **氯苯唑酸（Tafamidis）**：它并非酶抑制剂，而是精准结合天然四聚体 `TTR` 的空载甲状腺素口袋，桥联稳定亚基界面以显著抬高四聚体解离限速能垒 $\Delta G_{\text{dissoc}}^\ddagger$，从源头切断致病错误折叠单体供给！

### 12.3.3 深度学习革命前的三大历史结构预测范式及其物理/进化天花板

在理解 Transformer 与流匹配为何能重塑结构生物学之前，有必要系统复盘传统计算结构生物学探索半个世纪的三条经典技术路线及其固有瓶颈：

| 历史预测范式 | 核心物理/统计思想与代表工具 | 适用条件与核心优势 | 难以逾越的算力或生物学天花板 |
| :--- | :--- | :--- | :--- |
| **1. 基于物理力场的从头分子动力学折叠（Physics-based *Ab Initio* MD）** | 求解牛顿运动方程 $m_i \ddot{\mathbf{r}}_i = -\nabla_{\mathbf{r}_i} U_{\text{FF}}(\mathbf{r})$（AMBER / CHARMM 全原子经验力场 + 显式水分子），追踪多肽链自发折叠轨迹（如专用超算 **Anton**） | 不依赖任何已知同源模板或进化数据库，可直接揭示折叠中间态路径、变构构象系综与热力学自由能面 | **飞秒步长与毫秒折叠的 12 个数量级时间鸿沟**：为解析最快共价键（$\text{C–H / O–H}$）高频振动，数值积分步长被锁死在 $\Delta t = 1\sim 2\text{ fs}$（$10^{-15}\text{ s}$），模拟 $1\text{ ms}$ 折叠需连续迭代 $10^{12}$ 步！即便动用定制芯片超算亦仅限百残基以下快折叠迷你蛋白，且经典固定点电荷力场难以精确平衡极化与溶剂熵 |
| **2. 混合统计势与片段蒙特卡洛组装（Fragment-Assembly Hybrid Methods）** | 从 PDB 已知晶体结构库截取局部 3-mer / 9-mer 主链扭转角片段，结合源自 PDB 残基接触频率的**知识统计势（Knowledge-based Potentials）** 与隐式溶剂物理项执行蒙特卡洛模拟退火（代表：**Rosetta**） | 巧妙绕开局部二级结构连续采样成本，在新颖小结构域从头设计与早期 CASP 自由建模赛道长期领先 | 当序列长度突破 $150\sim 200$ 残基或包含复杂多结构域长程 $\beta$-折叠拓扑时，离散片段随机替换引发全局链尾剧烈摆动，组合搜索空间迅速陷入高维局部极小陷阱 |
| **3. 进化模板比较建模与折叠穿线法（Homology Modeling & Threading）** | **同源建模**（如 MODELLER / SWISS-MODEL）通过 BLAST/HMM 检索高序列一致性已知结构作三维骨架模板；**穿线法**（如 I-TASSER / RaptorX 早期版）将查询序列逐位“穿”入折叠库评估结构环境相容性 | 当 PDB 存在序列一致性 **$> 30\%\sim 40\%$** 的近缘同源晶体模板时，主链精度高且单核分钟级即可完成 | **“暮光区（Twilight Zone，序列一致性 $< 25\%\sim 30\%$）”断崖失效**：一旦查询序列为孤儿蛋白、病毒快速变异表面抗原或人工从头设计序列，序列比对错位与模板缺失导致预测彻底崩盘；同时静态模板倾向于把柔性激活环复制为模板晶体的单一构象 |

正是为了在不依赖同源三维模板的前提下直接从海量无结构标注测序语料中破译长程残基共进化几何约束，领域才完成了向**双向自注意力蛋白质语言模型（PLM）与生成式去噪/流匹配折叠网络**的历史性跃迁。

---

## 12.4 三维结构数据格式、五大评估指标与双盲基准体系

### 12.4.1 三大标准数据格式：FASTA、PDB 与现代 mmCIF
- **FASTA**：`>header` 注释行加单字母氨基酸序列文本；
- **PDB 固定列宽格式**：记录原子名（`N, CA, C, O, CB...`）、残基名、链号、残基号、**埃（$\text{\AA}$）单位三维直角坐标**、占有率及**温度因子 B-factor 列（预测模型普遍复用此列写入逐残基置信度 `pLDDT`）**；
- **mmCIF 键值表格式**：突破传统 PDB 99,999 原子与 62 条链上限的现代结构数据库与全原子共折叠模型默认输出标准。

### 12.4.2 五大核心结构评估指标数学机制对比与完整实现

| 评估指标 | 需否刚体叠合 | 值域与优劣方向 | 数学机制与物理抗干扰特性 |
| :--- | :---: | :---: | :--- |
| **RMSD** | **需叠合**（Kabsch SVD） | $[0, +\infty)\,\text{\AA}$，**越低越好**（$<2.0\,\text{\AA}$ 极佳） | $\sqrt{\frac{1}{N}\sum_{i=1}^N \lVert\mathbf{x}_i - \hat{\mathbf{x}}_i\rVert_2^2}$。**缺陷**：平方项对局部离群极度敏感，末端一条柔性长环摆动即可掩盖核心域的完美重合 |
| **TM-score** | **需叠合** | $(0, 1]$，**越高越好**（$>0.5$ 同折叠拓扑；$>0.7$ 高精度） | $\max_{\mathbf{R},\mathbf{t}} \frac{1}{L}\sum_{i=1}^L \frac{1}{1 + (d_i / d_0(L))^2}$，尺度因子 $d_0(L) = 1.24\sqrt[3]{L - 15} - 1.8$。分式饱和压制局部长环大误差，跨样本比较应注明参考长度、匹配残基数及比对方法 |
| **GDT-TS** | **需叠合** | $[0, 1]$，**越高越好** | 对每个阈值分别寻找较优叠合后，残基距离误差落在 **$1, 2, 4, 8\,\text{\AA}$** 四档容差内的百分比均值 $\frac{1}{4}(P_{<1}+P_{<2}+P_{<4}+P_{<8})$ |
| **lDDT / lDDT-$\text{C}_\alpha$** | **完全免叠合！** | $[0, 1]$，**越高越好** | 检验真值 $15\,\text{\AA}$ 邻域内原子对距离差 $\lvert d_{ij} - \hat{d}_{ij}\rvert$ 落在 **$0.5, 1.0, 2.0, 4.0\,\text{\AA}$** 四档内的平均比例。**不需全局叠合；域间接触改变仍可降低得分** |
| **pLDDT & PAE** | 推理期自报置信度 | $\text{pLDDT}\in[0,100]$ 越高越稳；$\text{PAE}(\text{\AA})$ 越低越稳 | 高 pLDDT 表示相应局部指标预测较好，不保证原子或口袋全部正确；低值也可能来自预测失败；$N\times N$ **预测对齐误差矩阵 PAE** 专门审计跨结构域或跨链界面排布可信度 |

```python
import numpy as np

def kabsch_superimpose_coords(coords_pred: np.ndarray, coords_ref: np.ndarray) -> tuple[np.ndarray, float]:
    """基于 Kabsch 奇异值分解 (SVD) 求解保证右手手性 (det(R)=+1) 的最优 SO(3) 刚体叠合并返回 RMSD"""
    coords_pred, coords_ref = np.asarray(coords_pred, dtype=float), np.asarray(coords_ref, dtype=float)
    if coords_pred.ndim != 2 or coords_pred.shape[1:] != (3,) or coords_pred.shape != coords_ref.shape or len(coords_pred) == 0:
        raise ValueError("坐标须为同形状非空 (N,3) 且原子已一一对应")
    if not np.isfinite(coords_pred).all() or not np.isfinite(coords_ref).all():
        raise ValueError("坐标须有限")
    pred_center = coords_pred.mean(axis=0, keepdims=True)
    ref_center  = coords_ref.mean(axis=0, keepdims=True)
    P = coords_pred - pred_center
    Q = coords_ref  - ref_center

    # 协方差矩阵 SVD 分解，并通过行列式符号修正防止出现翻转氨基酸 L/D 手性的镜像反射！
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T

    aligned_pred = P @ R.T + ref_center
    rmsd = float(np.sqrt(np.mean(np.sum((aligned_pred - coords_ref) ** 2, axis=-1))))
    return aligned_pred, rmsd

def calculate_tm_score(aligned_pred_ca: np.ndarray, ref_ca: np.ndarray,
                       reference_length: int | None = None) -> float:
    """固定叠合与对应关系下的 TM 形式分数，可用参考链全长归一化。"""
    pred, ref = np.asarray(aligned_pred_ca, dtype=float), np.asarray(ref_ca, dtype=float)
    if pred.shape != ref.shape or pred.ndim != 2 or pred.shape[1] != 3:
        raise ValueError("两组坐标须为已配对的 (N, 3) 数组")
    if not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ValueError("匹配坐标须为有限值")
    length = len(ref) if reference_length is None else reference_length
    if not isinstance(length, (int, np.integer)) or length < len(ref) or length < 0:
        raise ValueError("参考长度须为不小于匹配数的非负整数")
    if length == 0:
        return 0.0
    d0 = max(0.5, 1.24 * (max(length, 16) - 15) ** (1.0 / 3.0) - 1.8)
    distances = np.linalg.norm(pred - ref, axis=1)
    return float(np.sum(1.0 / (1.0 + (distances / d0) ** 2)) / length)
```

**叠合前先核对“第 $i$ 个点是谁”。** 两个结构各取到 90 个 Cα 并不保证 90 对残基一一对应。先按链与序列建立比对，处理插入码、缺坐标和替代构象，再从双方都有坐标的位置取一一对应的原子。若参考链长 100、只有 80 个残基参与叠合，报告应写“80/100，匹配区域 RMSD 为多少”。即便这 80 对完全重合，按参考全长归一化的 TM 贡献也只有 $80/100$；按交集求均值会给出 1。上面的函数默认按匹配数归一化，传入 `reference_length=100` 可按全长计算。两者都在给定叠合下求值。

### 12.4.3 两大权威盲测基准：CASP14 与 CAMEO22
- **CASP（两年一届全球盲测锦标赛，如里程碑式的 CASP14）**：收集尚未公开释放坐标的新解析实验结构限时盲测并按结构域人工深度评测，富含缺乏同源模板的高难新颖折叠（Free Modeling）；
- **CAMEO（每周滚动自动化评测，如 CAMEO22）**：利用 PDB 每周六预发布序列至下周三公开坐标的 4 天时间窗口滚动盲测，样本量大、反馈实时，代表常规同源覆盖度药靶分布。

---

# 第二部分：Transformer 自注意力、从零训练蛋白质语言模型（PLM）与生物医学迁移

## 12.5 从循环编码瓶颈走向纯编码器（Encoder-Only）自注意力

### 12.5.1 循环神经网络的定长上下文瓶颈与注意力检索革命

当序列长度从几十个字符的小分子扩展至数百乃至上千个氨基酸的蛋白质多肽链时，顺序循环网络（RNN/GRU）遭遇严重的**定长向量信息压缩瓶颈（Encoding Bottleneck）**：

![图 12.5：序列自编码器的定长瓶颈——整条输入序列被迫挤压进单一固定维度的潜向量](images/book_pdf/p0585_img1_oid17230.png)

![图 12.6：500 个氨基酸的长蛋白序列流经循环编码器——首端残基线索经数百步矩阵迭代被严重稀释遗忘](images/book_pdf/p0586_img1_oid17257.png)

![图 12.7：保留全序列所有中间位置隐藏状态并按行堆叠为可随时按需检索的上下文矩阵](images/book_pdf/p0587_img1_oid17290.png)

![图 12.8：注意力机制五步动态软检索流程（Query 匹配 Keys -> Softmax 归一化权重 -> 加权聚合 Values）](images/book_pdf/p0589_img1_oid17351.png)

> **【图解与核心机制剖析】**  
> 与其强迫最后一个隐藏状态 $h_{500}$ 背负整条链的全部几何线索，不如将全部位置的隐藏状态堆叠为矩阵 $\mathbf{H} \in \mathbb{R}^{L \times d}$（图 12.7），让每个需要做决策的位置发出**查询向量 Query ($\mathbf{q}_j$)**，与全体位置的**键向量 Keys ($\mathbf{K}$)** 做点积匹配并经 Softmax 归一化为概率权重 $\boldsymbol{\alpha}_j$，直接从全体**值向量 Values ($\mathbf{V}$)** 中动态提取专属上下文摘要 $\mathbf{c}_j = \sum_{i=1}^L \alpha_{ji}\mathbf{v}_i$（图 12.8）。

### 12.5.2 从编码器-解码器交叉注意力（Cross-Attention）到纯编码器自注意力（Self-Attention）

在早期神经机器翻译的 Seq2Seq 架构中，注意力最初作为连接两个异构序列的**交叉注意力（Cross-Attention）** 登场：解码器当前时刻状态发出查询 $\mathbf{q}_t^{\text{dec}} = \mathbf{s}_t \mathbf{W}^Q$，去编码器全序列记忆库 $\mathbf{H}^{\text{enc}} \in \mathbb{R}^{L_s \times d}$ 中检索键 $\mathbf{K} = \mathbf{H}^{\text{enc}}\mathbf{W}^K$ 与值 $\mathbf{V} = \mathbf{H}^{\text{enc}}\mathbf{W}^V$（这种非对称跨序列检索同样被现代全原子共折叠网络用于耦合“蛋白质残基流”与“小分子配体原子流”）。

而蛋白质单链性质预测与折叠的核心诉求是**双向无遮挡地解析同一条序列内部任意残基对 $(i, j)$ 之间的长程共进化与三维接触耦合**（例如相隔 180 个残基的两个半胱氨酸配对成二硫键，或正负电残基形成跨螺旋盐桥），完全不需要自左向右的单向因果掩码（Causal Mask）或自回归解码器！将交叉注意力的查询、键、值**全部同源特化为同一条蛋白质序列隐表示矩阵 $\mathbf{X} \in \mathbb{R}^{L \times d_{\text{model}}}$ 的线性投影**，即蜕变为**双向自注意力（Bidirectional Self-Attention）**，并由此构成蛋白质语言模型（如 ESM-2、ProtBERT）统一采用的**纯编码器架构（Encoder-Only Transformer）**（图 12.9）：

![图 12.9：标准编码器-解码器 Transformer 与蛋白质语言模型所采用的纯编码器（左侧双向并行栈）对比](images/book_pdf/p0591_img1_oid17393.png)

### 12.5.3 缩放点积自注意力（Scaled Dot-Product Self-Attention）方差证明与手算推演

给定序列嵌入矩阵 $\mathbf{X} \in \mathbb{R}^{L \times d_{\text{model}}}$，同源线性投影生成 $\mathbf{Q} = \mathbf{X}\mathbf{W}^Q,\; \mathbf{K} = \mathbf{X}\mathbf{W}^K,\; \mathbf{V} = \mathbf{X}\mathbf{W}^V$（$\mathbf{W}^Q, \mathbf{W}^K \in \mathbb{R}^{d_{\text{model}}\times d_k}$）：

$$\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}$$

- **为何必须除以缩放因子 $\sqrt{d_k}$？（方差守恒证明）**：设 $\mathbf{q}, \mathbf{k}$ 各分量独立同分布且均值为 $0$、方差为 $1$，则内积 $\mathbf{q}\cdot\mathbf{k} = \sum_{m=1}^{d_k} q_m k_m$ 的期望为 $0$，而**方差为 $\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = \sum_{m=1}^{d_k} \operatorname{Var}(q_m)\operatorname{Var}(k_m) = d_k$（标准差为 $\sqrt{d_k}$）**！当 $d_k = 64$ 或 $128$ 时，未经缩放的点积幅值过大，会将 Softmax 推入接近 $0$ 或 $1$ 的极端平坦饱和区，引发雅可比矩阵趋零与**梯度消失**；除以 $\sqrt{d_k}$ 精确将点积方差恢复为单位方差 $1$。
- **二硫键长程配对二维（$d_k = 2$）手算实例**：设第 1 位半胱氨酸 $\mathbf{q}_1 = [1, 0]$，三个位点的键分别为 $\mathbf{k}_1 = [1, 0]$（自身）、$\mathbf{k}_2 = [0, 1]$（中间无关残基）、$\mathbf{k}_3 = [0.9, 0.1]$（远端配对半胱氨酸）：
  1. 点积得分：$[1.0,\; 0.0,\; 0.9]$；
  2. 除以 $\sqrt{2} \approx 1.414$ 缩放：$[0.707,\; 0.000,\; 0.636]$；
  3. Softmax 归一化：$\boldsymbol{\alpha}_1 \approx [0.41,\; 0.20,\; 0.38]$——一步跨越任意序列距离将远端半胱氨酸信息 $\mathbf{v}_3$ 强力汇入残基 1 的上下文表征。

### 12.5.4 多头注意力、Add & Norm、前馈网络与多频正余弦位置编码

1. **多头自注意力（MHA）**：$\operatorname{MultiHead}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \operatorname{Concat}(\text{head}_1,\dots,\text{head}_H)\mathbf{W}^O$，令不同头并行分工捕捉局部螺旋氢键、远端 $\beta$-配对与疏水接触；
2. **残差连接与层归一化拓扑（Post-LN vs. Pre-LN 深层梯度动力学辨析）**：
   - **Post-LN（`x_out = LayerNorm(x + Sublayer(x))`，原始 Vaswani 架构及下方 6 层轻量教学代码所采用）**：归一化位于残差主干之上，每经过一层反向传播都必须乘以 `LayerNorm` 的雅可比矩阵，在层数较深（$>24$ 层）且无精细学习率预热（Warmup）时初始输出层梯度过大易致发散；
   - **Pre-LN（`x_out = x + Sublayer(LayerNorm(x))`，ESM-2 33–48 层及现代大模型标配）**：将 `LayerNorm` 移入注意力与前馈残差支路内部，使主干保持纯粹恒等映射 $\frac{\partial \mathbf{x}^{(L)}}{\partial \mathbf{x}^{(l)}} = \mathbf{I} + \sum_{m=l}^{L-1}\frac{\partial \mathcal{F}_m}{\partial \mathbf{x}^{(l)}}$，从根本上保障数十层网络的梯度直通稳定性（顶层输出前额外附加一次末尾 `LayerNorm`）。
3. **正余弦位置编码（Sinusoidal Positional Encoding）破解置换等变盲区**：纯自注意力满足置换等变性（输入重排会使输出按相同置换重排；它不是逐位置输出保持不变），注入多频有界波长向量：
   $$PE_{(\text{pos},\, 2i)} = \sin\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right), \qquad PE_{(\text{pos},\, 2i+1)} = \cos\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right)$$

![图 12.10：离散二进制计数器（左）与连续多频正余弦位置编码（右）的高低频振荡同构示意](images/book_pdf/p0597_img1_oid17677.png)

> **【图解与相对位移线性可表性】**  
> 低维分量高频振荡如同秒针分辨紧邻残基，高维分量超长波长如同表盘时针锚定全链宏观位置；且由和角公式，$\mathbf{PE}(\text{pos}+k)$ 可表示为 $\mathbf{PE}(\text{pos})$ 的固定正交旋转线性变换，便于注意力层还原主链相对跨度 $k$。

---

## 12.6 从零手写并训练蛋白质语言模型（PLM）

### 12.6.1 25 词表蛋白质分词器与混合精度安全 Transformer 完整实现

蛋白质拥有教学用 **25 Token 词表**（未单独编码 U/O/B/Z/X 等非标准或模糊残基）：5 个特殊控制符（`<cls>=0, <pad>=1, <eos>=2, <unk>=3, <mask>=4`）加 **20 种天然氨基酸单字母（索引 `5..24`）**。

```python
import math
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

class ProteinTokenizer:
    """25 词表蛋白质序列分词器：5 个特殊控制符 (0..4) + 20 种天然标准氨基酸 (5..24)"""
    def __init__(self):
        vocab = ["<cls>", "<pad>", "<eos>", "<unk>", "<mask>"] + list("ACDEFGHIKLMNPQRSTVWY")
        self.token_to_index = {tok: i for i, tok in enumerate(vocab)}
        self.index_to_token = {i: tok for i, tok in enumerate(vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_index)  # 25

    @property
    def special_token_ids(self) -> list[int]:
        return [self.token_to_index[t] for t in ("<cls>", "<pad>", "<eos>", "<unk>", "<mask>")]

    @property
    def amino_acid_ids(self) -> list[int]:
        """严格仅返回 20 种真实氨基酸 ID (5..24)，杜绝特殊符号混入 MLM 10% 随机替换分支"""
        specials = set(self.special_token_ids)
        return [i for i in range(self.vocab_size) if i not in specials]

    @property
    def pad_token_id(self) -> int: return self.token_to_index["<pad>"]
    @property
    def mask_token_id(self) -> int: return self.token_to_index["<mask>"]

    def __call__(self, seqs: list[str], padding: bool = True) -> dict[str, torch.Tensor]:
        if not seqs or any(not isinstance(s, str) or not s.strip() for s in seqs):
            raise ValueError("序列批次及每条序列须非空")
        if not padding and len({len(s.strip()) for s in seqs}) > 1:
            raise ValueError("不填充时各序列须等长")
        input_ids, attention_mask = [], []
        max_len = max(len(s.strip()) for s in seqs) if padding else 0
        unk_id = self.token_to_index["<unk>"]
        for raw_seq in seqs:
            seq = raw_seq.strip().upper()
            toks = ["<cls>"] + list(seq) + ["<eos>"]
            if padding:
                toks += ["<pad>"] * (max_len - len(seq))
            input_ids.append([self.token_to_index.get(t, unk_id) for t in toks])
            attention_mask.append([1 if t != "<pad>" else 0 for t in toks])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

def scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """半精度输入以 FP32 累积 logits；全屏蔽查询行返回零权重。"""
    calc_dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    qc, kc, vc = q.to(calc_dtype), k.to(calc_dtype), v.to(calc_dtype)
    # 显式关闭外部 autocast，避免 float() 后 matmul 再被转回 FP16。
    with torch.autocast(device_type=q.device.type, enabled=False):
        logits = (qc @ kc.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        if mask is not None:
            allowed = mask.to(device=q.device, dtype=torch.bool)
            logits = logits.masked_fill(~allowed, torch.finfo(calc_dtype).min)
        attention = torch.softmax(logits, dim=-1)
        if mask is not None:
            attention = attention.masked_fill(~allowed, 0.0)
        values = attention @ vc
    return values.to(v.dtype), attention

class MultiheadSelfAttention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int):
        super().__init__()
        assert embedding_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.qkv_proj = nn.Linear(embedding_dim, 3 * embedding_dim)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

    @staticmethod
    def _expand_mask(mask: torch.Tensor) -> torch.Tensor:
        if mask.ndim == 2:   return mask[:, None, None, :]
        if mask.ndim == 3:   return mask[:, None, :, :]
        return mask

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, return_attention: bool = False):
        B, L, _ = x.shape
        q, k, v = (
            self.qkv_proj(x)
            .reshape(B, L, self.num_heads, 3 * self.head_dim)
            .permute(0, 2, 1, 3)
            .chunk(3, dim=-1)
        )
        if mask is not None:
            mask = self._expand_mask(mask)
        values, attn = scaled_dot_product_attention(q, k, v, mask=mask)
        out = self.out_proj(values.permute(0, 2, 1, 3).reshape(B, L, -1))
        return (out, attn) if return_attention else out

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int, max_length: int = 5000):
        super().__init__()
        pe = torch.zeros(max_length, embedding_dim)
        pos = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(-torch.arange(0, embedding_dim, 2, dtype=torch.float32) / embedding_dim * math.log(1e4))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.pe.shape[1]:
            raise ValueError("序列超过位置编码容量")
        return x + self.pe[:, : x.shape[1], :].to(dtype=x.dtype)

class TransformerEncoderLayer(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiheadSelfAttention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embedding_dim),
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.attention(x, mask)))
        return self.norm2(x + self.dropout(self.ffn(x)))

class TransformerEncoder(nn.Module):
    def __init__(self, num_layers: int, embedding_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(embedding_dim, num_heads, ffn_dim, dropout) for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return x

    def extract_layer_attentions(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> list[torch.Tensor]:
        attns = []
        for layer in self.layers:
            _, attn = layer.attention(x, mask=mask, return_attention=True)
            attns.append(attn)
            x = layer(x, mask)
        return attns

class ProteinLanguageModel(nn.Module):
    """BERT 风格双向蛋白质掩码语言模型（默认 D=128, L=4, H=4, FFN=512 共 799,513 可训练参数）"""
    def __init__(
        self, vocab_size: int = 25, padding_idx: int = 1, embedding_dim: int = 128,
        num_layers: int = 4, num_heads: int = 4, ffn_dim: int = 512, dropout: float = 0.1
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.pe = SinusoidalPositionalEncoding(embedding_dim)
        self.encoder = TransformerEncoder(num_layers, embedding_dim, num_heads, ffn_dim, dropout)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.pe(self.embedding(input_ids))
        x = self.encoder(x, attention_mask)
        return self.lm_head(x)
```

### 12.6.2 掩码语言建模（MLM）的 15% 与 80/10/10 黄金混合腐蚀法则

自监督预训练随机挑选序列中 **15% 的真实氨基酸残基位点**（排除 `<cls>, <pad>, <eos>` 特殊符，未选中位点标签置为 `-100` 由 `CrossEntropyLoss` 忽略），并按 **80 / 10 / 10 比例**施加腐蚀：
- **80% 概率**替换为 `<mask>`；
- **10% 概率**替换为 20 种真实氨基酸中的随机某一种（严格从 `amino_acid_ids = [5..24]` 抽取，严防混入 `<unk>` 或 `<mask>`）；
- **10% 概率**保留原始氨基酸不变（但依然计入交叉熵损失）。
- **设计动机**：混合替换缓解只在 MASK 输入上训练与下游无 MASK 输入之间的差异，但不保证消除分布失配，也不能断言100%遮盖必然使模型退化。80/10/10 是此实现的训练选择，可通过同预算消融比较。

```python
import math
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

def apply_mlm_80_10_10_masking(
    input_ids: torch.Tensor,
    tokenizer: ProteinTokenizer,
    mask_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """跨 CPU/GPU 设备安全的精确 80/10/10 蛋白质掩码语言建模动态腐蚀器"""
    if not math.isfinite(mask_prob) or not 0 <= mask_prob <= 1:
        raise ValueError("mask_prob 须在 [0,1]")
    device = input_ids.device
    labels = input_ids.clone()
    masked_ids = input_ids.clone()

    prob_mat = torch.full(input_ids.shape, mask_prob, device=device)
    special_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for sid in tokenizer.special_token_ids:
        special_mask |= (input_ids == sid)
    prob_mat.masked_fill_(special_mask, 0.0)

    mask_pos = torch.bernoulli(prob_mat).bool()
    labels[~mask_pos] = -100  # PyTorch CrossEntropyLoss 默认 ignore_index=-100

    # 在被选中的 mask_pos 上投掷 [0, 1) 均匀随机数精确切分 80% / 10% / 10% 三分支
    branch_u = torch.rand(input_ids.shape, device=device)
    to_mask_tok = mask_pos & (branch_u < 0.80)
    to_rand_aa  = mask_pos & (branch_u >= 0.80) & (branch_u < 0.90)
    # 剩余 branch_u >= 0.90 的 10% 隐式保持原残基不变

    masked_ids[to_mask_tok] = tokenizer.mask_token_id
    aa_pool = torch.tensor(tokenizer.amino_acid_ids, device=device)
    rand_aas = aa_pool[torch.randint(len(aa_pool), input_ids.shape, device=device)]
    masked_ids[to_rand_aa] = rand_aas[to_rand_aa]
    return masked_ids, labels, mask_pos

def build_warmup_cosine_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int) -> LambdaLR:
    """线性预热 + 余弦退火学习率调度器（按每个训练 Step 更新）"""
    if total_steps < 1 or not 0 <= warmup_steps <= total_steps:
        raise ValueError("总步数须为正，预热步数须在 [0,total_steps]")
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * prog)))
    return LambdaLR(optimizer, lr_lambda)

def run_mlm_epoch(
    model: ProteinLanguageModel, dataloader, optimizer, scheduler, tokenizer: ProteinTokenizer, device: torch.device
) -> tuple[float, float]:
    """执行单轮 MLM 训练并返回精确按掩码 Token 总数加权的平均损失与困惑度 (Perplexity)"""
    model.train()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_nll, total_masked_tokens = 0.0, 0

    for batch in dataloader:
        orig_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        masked_ids, labels, _ = apply_mlm_80_10_10_masking(orig_ids, tokenizer)
        n_tok = int((labels != -100).sum().item())
        if n_tok == 0:
            continue  # 小批次可能无被选词元；不能对全 ignore_index 的均值损失反传

        optimizer.zero_grad()
        logits = model(masked_ids, attn_mask)
        loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
        if not torch.isfinite(loss):
            raise ValueError("MLM 损失非有限")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        n_tok = int((labels != -100).sum().item())
        if n_tok > 0:
            total_nll += loss.item() * n_tok
            total_masked_tokens += n_tok

    if total_masked_tokens == 0:
        raise ValueError("整轮没有 MLM 监督词元，无法报告损失或困惑度")
    avg_nll = total_nll / total_masked_tokens
    return avg_nll, math.exp(avg_nll)
```

### 12.6.3 困惑度收敛、氨基酸理化等价类内化与多头注意力涌现分工
- **困惑度（Perplexity, $\text{PPL} = e^{\mathcal{L}_{\text{avg}}}$）物理直觉**：度量模型在每个遮盖位点平均在多少种氨基酸之间摇摆。若仅在20种氨基酸上归一化，均匀盲猜基线为 **$\text{PPL}_{\text{random}} = 20.0$（准确率 $5\%$）**；在免疫组库序列上训练数轮后，验证集困惑度迅速降至 **`5.81`**，掩码氨基酸恢复准确率跃升至 **`46.3%`**（随机基线的 9 倍以上），且 Top-3 候选天然聚拢在同一理化阵营（如位点候选 `K/R/Q` 中 K/R 为碱性而 Q 为极性中性，疏水核位点输出支链疏水三兄弟 `V/I/L`，紧凑位点输出微体积 `A/G/S`）。

![图 12.11：小型 PLM 顶层四个注意力头在 37 残基蛋白序列上自发涌现的专业化分工热力图](images/book_pdf/p0603_img1_oid17919.png)

> **【图解与四大经典注意力模式剖析】**  
> 1. **主对角亮带（Head 2 / Head 4）**：聚焦紧邻残基，捕获二级结构螺旋/转角局部语法；  
> 2. **贯穿全行的垂直亮条纹（Attention Sink）**：特定全局锚点位被全链所有残基一致关注；  
> 3. **均匀弥散背景**：汇总整条多肽链的宏观氨基酸组成属性；  
> 4. **远离对角线的亮斑**：说明远端词元获得较大注意力；是否对应真实接触或共进化需实验结构、接触探针或干预检验，不能由热图直接断言。

---

## 12.7 下游监督实战：BCR / 抗体重链病毒靶点分类与防泄漏铁律

### 12.7.1 免疫组库抗体筛选场景与“同克隆型/同供体泄漏”高危警示
**B 细胞受体（BCR）** 即膜锚定形式的免疫球蛋白抗体，其重链和轻链的可变区共同参与识别；本例只用重链（尤其 CDR1/2/3）预测病原体抗原（如区分 HIV-1 特异性抗体与 SARS-CoV-2 中和抗体，可变区通常约110–130 AA；接近480 AA 的全重链还含恒定区，建模时需统一范围）。
- **⚠️ 抗体建模第一防坑铁律（严禁普通随机切分）**：**源自同一名患者供体（Donor）或同一 B 细胞体细胞超突变克隆谱系（Clonotype）的抗体序列高度同源（属于近似克隆副本）**！若执行随机 `train_test_split`，姐妹序列横跨训练与测试集会导致模型靠记忆胚系 V/D/J 基因家族获得偏乐观分数；同供体序列不一定同克隆，供体还可能携带批次与队列混杂。**生产评估必须先按序列一致性（如 CD-HIT / MMseqs2 阈值聚类）或按克隆型与供体执行分组隔离划分（Group Split）！**

### 12.7.2 带掩码均值池化分类器与小样本“窄而深”正则化架构

```python
import torch
import torch.nn as nn

class AntibodySequenceClassifier(nn.Module):
    """基于 Transformer 编码器与带填充掩码均值池化的变长蛋白序列分类器"""
    def __init__(
        self, vocab_size: int = 25, padding_idx: int = 1, embedding_dim: int = 64,
        num_layers: int = 8, num_heads: int = 2, ffn_dim: int = 128, dropout: float = 0.05, num_classes: int = 2
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.pe = SinusoidalPositionalEncoding(embedding_dim)
        self.encoder = TransformerEncoder(num_layers, embedding_dim, num_heads, ffn_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.LeakyReLU(),
            nn.Linear(embedding_dim, num_classes),
        )

    @staticmethod
    def masked_mean_pooling(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """将所有 <pad> 位置的嵌入严格清零后按真实有效长度求均值，clamp 防极端全零除零崩溃"""
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.shape).float()
        return torch.sum(token_embeddings * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.pe(self.embedding(input_ids))
        x = self.encoder(x, attention_mask)
        return self.classifier(self.masked_mean_pooling(x, attention_mask))
```

- **超参调优规律与三维错误审计**：在仅 364 条训练序列的小样本从头监督训练中，异步连续减半超参搜索（ASHA）选出 **“砍宽度（$D=64$，参数压至 27.4 万）、保深度（8 层）”** 架构，独立测试集取得 `Accuracy = 76.1%, ROC-AUC = 0.805`。部署前应执行**三维错误审计**：① 拦截最大类别概率 `< 0.60` 的低置信边界抗体交人工复核；② 审查混淆矩阵 FP/FN 对称性；③ 按序列长度分桶检验外推稳健性。

---

## 12.8 ESM 家族规模涌现与预训练迁移学习飞跃

### 12.8.1 ESM-1b 到 ESM-2（8M–15B）的规模涌现规律

| 模型规格 | 预训练权重标识 | 层数 | 隐藏维 $d$ | 注意力头 | 参数规模 | 典型算力需求与工程定位 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **ESM-2 (8M)** | `facebook/esm2_t6_8M_UR50D` | 6 | 320 | 20 | ~8M | 纯 CPU 秒级快速管线联调 |
| **ESM-2 (35M / 150M)** | `esm2_t12_35M` / `t30_150M` | 12 / 30 | 480 / 640 | 20 | 35M / 150M | 轻量单卡高通量突变扫描 |
| **ESM-2 (650M)** | `facebook/esm2_t33_650M_UR50D` | 33 | 1,280 | 20 | **650M** | **下游特征提取、LoRA 微调与零样本突变打分黄金性价比主力** |
| **ESM-2 (3B)** | `facebook/esm2_t36_3B_UR50D` | 36 | 2,560 | 40 | **3B** | **SimpleFold-3B 选用的36个Transformer块及输入嵌入共37级隐藏表示** |
| **ESM-2 (15B)** | `facebook/esm2_t48_15B_UR50D` | 48 | 5,120 | 40 | **15B** | 旗舰级零样本结构涌现极限模型 |

ESM-2 基于 UniRef 聚类序列语料开展自监督预训练；其多层多头注意力矩阵蕴含可用于预测残基空间接触的共进化信号，但不等同于所有注意力头均直接输出精确接触图。ESMFold 在冻结的预训练序列表示之上训练专门的折叠模块（该结构头使用已知三维结构与蒸馏结构作监督）。实际推理加速幅度取决于外部 MSA 检索管线开销、目标序列长度、GPU 显存带宽与批处理配置，文献报告的特定测试集提速倍数不宜无条件泛化至任意生产环境。

### 12.8.2 冻结特征提取 vs. 微调实战：测试准确率从 76.1% 跃升至 ~89%

```python
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

class PretrainedESM2Classifier(nn.Module):
    """基于冻结预训练 ESM-2 骨干的迁移学习分类器（小样本高泛化标杆方案）"""
    def __init__(
        self, model_name: str = "facebook/esm2_t33_650M_UR50D", num_classes: int = 2,
        freeze_backbone: bool = True, need_attentions: bool = False
    ):
        super().__init__()
        # 工程防坑：若需提取并可视化注意力热力图，必须显式传 attn_implementation="eager"
        # （默认的加速算子 "sdpa" 在 output_attentions=True 时会返回空注意力张量！）
        # eager 便于兼容 ESM 与注意力提取；加速后端须核查所安装 transformers 版本。
        self.esm = AutoModel.from_pretrained(model_name, attn_implementation="eager")
        self.freeze_backbone = freeze_backbone
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if freeze_backbone:
            for p in self.esm.parameters():
                p.requires_grad = False

        hidden = self.esm.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.esm.eval()
        return self

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbone:
            self.esm.eval()
        feats = self.esm(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(feats.shape).float()
        pooled = torch.sum(feats * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.head(pooled)
```

- **预训练迁移性能与对标边界**：在该 364 条训练序列基准设置下，冻结 ESM-2 骨干提取特征可将独立测试集分类准确率提升至约 **89%**、ROC-AUC 提升至约 **0.95**；其外推可信度严格受供体/克隆型分组隔离强度、分类头正则调参及目标抗原分布制约，不能机械外推为“在 99% 场景下均优于从头训练”。同时注意前节 `AntibodySequenceClassifier` 默认从随机权重起步，若需定量评估自建小型 PLM 的预训练增益，必须显式加载预训练编码器 `state_dict` 并在完全一致的词表与模型维度下受控对标。

### 12.8.3 工业选型决策指南：何时直接复用通用 PLM vs. 何时继续预训练或从零训练专属 PLM？

既然开源社区已提供在数亿条 UniRef 天然蛋白序列上耗费数百张 A100/H100 GPU 训练完成的 ESM-2 权重，生物医药研发团队在实际立项时究竟应如何抉择？下表给出按**序列分布偏移程度、私有标注/无标注语料规模与算力预算**划分的四级工程决策矩阵：

| 适配层级 | 训练参数比例与算力门槛 | 最佳适用生物医药场景 | 核心收益与过拟合/灾难性遗忘防坑准则 |
| :--- | :--- | :--- | :--- |
| **1. 冻结骨干 + 轻量任务头（Frozen Backbone + Probe/MLP）** | 仅训顶层 $0.1\%\sim 1\%$ 参数；单张消费级 GPU 分钟级完成 | **中小样本常规天然蛋白/抗体表型预测**（标注集 $10^2 \sim 10^4$ 条，如热稳定性 $T_m$、溶解度、亚细胞定位、小规模克隆筛选） | 彻底杜绝百万/十亿参数骨干在小数据集上死记硬背（须重写 `train()` 强制锁定 `esm.eval()` 关闭骨干 Dropout，并用 `attention_mask` 精确剔除 `<pad>` 位置求均值池化，对比 `<cls>` 单点池化择优） |
| **2. 参数高效微调（PEFT / LoRA）** | 在注意力 $\mathbf{W}^Q, \mathbf{W}^K, \mathbf{W}^V$ 旁注入低秩旁路 $\Delta\mathbf{W} = \frac{\alpha}{r}\mathbf{B}\mathbf{A}$（$r \in \{4, 8, 16\}$，仅训 $0.2\%\sim 1.5\%$ 参数）；单卡至 4 卡小时级 | 中大规模专属任务监督集（$10^4 \sim 10^6$ 条，如大规模深度突变扫描 DMS 荧光分选、全蛋白质组翻译后修饰位点预测） | 在不破坏预训练进化先验的前提下重塑高层任务特异性表征；全量微调（Full Fine-Tuning）若学习率过大（$> 5\times 10^{-5}$）极易引发**灾难性遗忘（Catastrophic Forgetting）**，通常需配合解耦权重衰减 `AdamW` 与分层学习率衰减 |
| **3. 领域自适应继续预训练（Domain-Adaptive Pretraining, DAPT）** | 以通用 ESM-2 初始化，在百万至十亿级领域无标注序列上继续 MLM 自监督训练；多卡数天 | **序列统计规律偏离普通球状进化蛋白的专一亚类**——典型代表是**抗体/TCR 免疫组库**（CDR3 区由 V(D)J 体细胞重组与超突变产生，并非物种间达尔文共进化！如基于 OAS 十亿抗体序列训练的 `AbLang` / `AntiBERTy`）或高变病毒包膜糖蛋白家族 | 补齐通用 UniRef50 聚类去重时被折叠丢弃的超变区细粒度分布规律；混合 $10\%\sim 20\%$ 通用 UniRef 语料共同回放（Replay）可防止丧失通用折叠框架几何表征 |
| **4. 从零预训练专属模型（Pretraining from Scratch）** | $100\%$ 参数随机初始化；需百万至亿级序列 + 多机多卡数周算力与完整预训练监控栈 | **词表语义或底层化学语法与天然 20 种 L-氨基酸根本不兼容的新模态**：① 含大量**非天然氨基酸（ncAAs）**、D-型镜像多肽、大环内酰胺交联或 SMILES-原子级混合编码的环肽/拟肽（Peptidomimetics）；② 极端嗜热/嗜盐古菌宏基因组专属密码体系；③ 构建超轻量（$<5\text{M}$ 参数）高吞吐边缘端专用筛选器 | 唯有同时满足 **“通用 PLM 存在严重词表/分布断层 + 拥有百万级以上高质量无标注语料 + 具备充足算力与下游严格消融基准”** 三大前提时才值得立项；否则在几万条序列上从零训大模型几乎必然劣于冻结 ESM-2 基线 |

---

## 12.9 零样本突变效应预测、深度突变扫描与抗体工程闭环

### 12.9.1 掩码边缘对数似然比（Masked Marginals LLR）与伪困惑度（PPPL）

无需任何靶标专属湿实验活性标签（Zero-Shot Inference），利用预训练 `EsmForMaskedLM` 将第 $i$ 位单独替换为 `<mask>` 得到上下文序列 $\mathbf{x}_{\setminus i}$，定义野生型残基 $w$ 突变为 $m$ 的**掩码边缘对数似然比（LLR）**：

$$\operatorname{LLR}(w_i \to m_i) = \log \frac{P(x_i = m \mid \mathbf{x}_{\setminus i})}{P(x_i = w \mid \mathbf{x}_{\setminus i})} = \log P(x_i = m \mid \mathbf{x}_{\setminus i}) - \log P(x_i = w \mid \mathbf{x}_{\setminus i})$$

- **数值进化兼容性参考**：经验上，**$\text{LLR} \ll -2$** 常提示违背同源家族保守约束（如破坏疏水核或二硫键，表面谷氨酸突变为疏水色氨酸 `E1W` 得 `-3.06`）；**$\text{LLR} \in [-0.5, +0.5]$** 多见于理化近中性替换（如正电同族替换 `K46R` 得 `-0.08`）；**$\text{LLR} > 0$** 表示突变残基在该上下文中的进化条件概率高于野生型，可作为稳定化或亲和力成熟改造的优先提名信号（注意具体筛选截断值须结合目标蛋白家族深度突变扫描 DMS 或小规模定点突变实测标定，而非普适固定常数）。
- **三大零样本打分策略协同与能力边界**：① **Wild-Type Marginals**（不遮盖跑 1 次前向，存在野生型输入自泄露偏置，不推荐定稿使用）；② **Masked Marginals**（逐位遮盖跑 $N$ 次前向即可给出完整 $20 \times N$ 单点突变矩阵，**单点进化兼容性排序首选**）；③ **全序列伪困惑度 $\operatorname{PPPL}(\mathbf{x}) = \exp\!\left(-\frac{1}{N}\sum_{i=1}^N \log P(x_i \mid \mathbf{x}_{\setminus i})\right)$**（数值越低代表多突变组合在序列分布上越协调，可用于初步筛除明显的双位点共进化违和组合，但不能替代三维结构侧链碰撞检查与非加性热力学上位性实验测定）。

![图 12.12：ESM-2 零样本预测的抗体重链可变区全位点单点突变景观热力图（20 × N LLR 矩阵）](images/book_pdf/p0621_img1_oid18546.png)

> **【图解与抗体成药性工程四步协同漏斗】**  
> 图中深棕色整列低分禁区清晰对应链内二硫键半胱氨酸 `C22`（均值 LLR `-8.00`）、疏水核心锚点色氨酸 `W36`（`-6.72`）与紧凑转角甘氨酸 `G15`（`-5.40`）。在治疗性抗体稳定化改造中，推荐将 PLM 序列似然与三维结构/理化规则结合为四步漏斗：**① 依据抗原复合物结构或序列注释冻结保护 CDR 结合环与关键游标区（Vernier Zone）残基** $\rightarrow$ **② 结合溶剂可及表面积（SASA）与化学降解基序规则（如暴露甲硫氨酸氧化、`NG/NS` 脱酰胺、`DG` 异构化）定位风险位点，并辅以局部困惑度审查非共识区** $\rightarrow$ **③ 在框架区提名 $\text{LLR} > 0$ 且不引入结构位阻的共识替换候选** $\rightarrow$ **④ 用全局 `PPPL` 与全原子侧链堆积能量联合初筛多突变组合，最终交由湿实验测定抗原亲和力 $K_D$、差示扫描荧光热变性温度 $T_m$、加速氧化/聚集速率与表达滴度**（切记 PLM 条件词元概率仅刻画天然进化序列相容性，不能直接确证热力学 $\Delta\Delta G$、化学氧化动力学或人体免疫原性）。

```python
import numpy as np
import torch
import torch.nn.functional as F
from transformers import EsmForMaskedLM

def scan_masked_marginal_llr_landscape(
    sequence: str, model: EsmForMaskedLM, tokenizer, device: torch.device
) -> tuple[np.ndarray, list[str]]:
    """执行 N 次逐位遮盖前向传播，构建零泄漏的完整 (20, N) 单点突变对数似然比 (LLR) 矩阵"""
    sequence = sequence.strip().upper()
    if not sequence or set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("逐位扫描要求非空标准氨基酸序列")
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    aa_tok_ids = [tokenizer.convert_tokens_to_ids(a) for a in aas]
    n_pos = len(sequence)
    llr_matrix = np.zeros((20, n_pos), dtype=np.float32)
    model.eval()

    for pos in range(n_pos):
        masked_seq = sequence[:pos] + tokenizer.mask_token + sequence[pos + 1 :]
        toks = {k: v.to(device) for k, v in tokenizer(masked_seq, return_tensors="pt").items()}
        with torch.no_grad():
            logits = model(**toks).logits
        mask_idx = (toks["input_ids"] == tokenizer.mask_token_id).nonzero(as_tuple=True)[1][0]
        log_probs = F.log_softmax(logits[0, mask_idx], dim=0)

        wt_lp = float(log_probs[tokenizer.convert_tokens_to_ids(sequence[pos])].item())
        for r_idx, tid in enumerate(aa_tok_ids):
            llr_matrix[r_idx, pos] = float(log_probs[tid].item()) - wt_lp

    return llr_matrix, aas

def evaluate_sequence_pseudo_perplexity(
    sequence: str, model: EsmForMaskedLM, tokenizer, device: torch.device
) -> tuple[float, np.ndarray]:
    """计算完整变体序列的伪困惑度 PPPL（衡量模型兼容性）与逐位对数概率谱"""
    sequence = sequence.strip().upper()
    if not sequence or set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("逐位扫描要求非空标准氨基酸序列")
    model.eval()
    pos_log_probs = np.empty(len(sequence), dtype=np.float32)
    for pos in range(len(sequence)):
        masked_seq = sequence[:pos] + tokenizer.mask_token + sequence[pos + 1 :]
        toks = {k: v.to(device) for k, v in tokenizer(masked_seq, return_tensors="pt").items()}
        with torch.no_grad():
            logits = model(**toks).logits
        mask_idx = (toks["input_ids"] == tokenizer.mask_token_id).nonzero(as_tuple=True)[1][0]
        log_probs = F.log_softmax(logits[0, mask_idx], dim=0)
        pos_log_probs[pos] = float(log_probs[tokenizer.convert_tokens_to_ids(sequence[pos])].item())

    return float(np.exp(-pos_log_probs.mean())), pos_log_probs
```

---

# 第三部分：SimpleFold 架构深度解构 —— 苦涩的教训、流匹配与跨尺度 DiT

**SimpleFold**（Wang et al., 2025）将冻结的预训练 ESM-2 序列特征与通用**扩散 Transformer（DiT）+ 直线条件流匹配（Flow Matching）** 相结合，证明无需复杂的手工三维等变几何算子即可训练出高质量的全原子蛋白质折叠与系综生成模型：

![图 12.13：SimpleFold 的两大解耦支柱——左侧冻结蛋白质语言模型（PLM）进化语义提取与右侧流匹配结构生成主干](images/book_pdf/p0977_img1_oid31130.png)

![图 12.14：SimpleFold 细-粗-细（Atom Encoder → Grouping → Residue Trunk + ESM-2 → Ungrouping + Skip → Atom Decoder）三明治全栈架构图](images/book_pdf/p0844_img1_oid26962.png)

---

## 12.10 结构生物学中的“苦涩的教训”：AlphaFold2 复盘与 SimpleFold 的四大重构

### 12.10.1 AlphaFold2 五大模块机制与药物发现中的六大能力盲区

![图 12.15：AlphaFold2 端到端五阶段架构拆解（MSA/模板检索 -> Evoformer 三角注意力 -> IPA 不变点注意力 -> 循环精炼 -> 双置信度头）](images/book_pdf/p0846_img1_oid27044.png)

> **【AlphaFold2 核心归纳偏置与药研六大使用盲区】**  
> AlphaFold2 依靠外部序列库搜索 **MSA** 提取共进化配对信号，在 **Evoformer** 中维护 $N\times N$ 残基对表征并运行昂贵的 **$O(N^3)$ 三角注意力（Triangle Attention）** 交换残基对关系信息，但不硬性保证三角不等式，再由硬编码刚体对称性的 **不变点注意力（IPA）** 回归单套静态坐标。在药物发现实战中必须警惕其六大局限：  
> 1. **内在无序区（IDRs）** 的低置信长环属非物理占位轨迹，严禁直接拿来分子对接；  
> 2. **缺乏动态构象系综与 Apo $\to$ Holo 诱导契合变构能力**；  
> 3. **原版不含小分子配体、辅因子与配位金属离子**，口袋侧链常向内坍缩遮蔽真实成药体积；  
> 4. **跨链多聚体与跨膜蛋白**界面需严格核查跨链 `PAE`；  
> 5. **对单点失稳致病突变近乎“失明”**（受家族 MSA 平均信号主导，严禁用 AF2 预测前后 RMSD 充当突变 $\Delta\Delta G$ 打分器）；  
> 6. **外部大库 MSA 搜索耗时长、对浅 MSA 或孤儿蛋白的表现可能下降，但并非必然失效**。

### 12.10.2 践行 Sutton“苦涩的教训（The Bitter Lesson）”：SimpleFold 四大架构减法

Richard Sutton 指出：随算力与数据规模平滑扩展的通用架构终将超越繁复的领域定制规则。SimpleFold 在 870 万实验与蒸馏结构上对 AlphaFold2 实施了四项彻底重构：

| 架构设计维度 | AlphaFold2（重度领域定制几何派） | SimpleFold（通用可扩展流匹配派） | 核心工程与科学权衡 |
| :--- | :--- | :--- | :--- |
| **1. 进化特征源** | 外部大库比对构建显式 **MSA + 模板** | 冻结 **ESM-2-3B 37级（含输入嵌入）** 单序列嵌入 | 免除外部序列库检索，推理快数十倍；但在极低同源新颖折叠上弱于显式深层 MSA |
| **2. 成对距离相容性** | $N \times N$ **Pair 矩阵 + $O(N^3)$ 三角注意力** | **完全废除 Pair 矩阵与三角更新**，纯一维序列标准自注意力 | 显存与计算复杂度骤降，直接享受大模型高效注意力算子红利 |
| **3. 三维刚体对称性** | 定制 **$\text{SE}(3)$ 等变 IPA 刚体帧算子** | **非等变标准 Transformer + 训练期随机 $\text{SO}(3)$ 旋转与平移数据增强** | 随机增强鼓励近似对称性，并不保证精确等变；原子/残基分组与参考化学模板仍是领域先验 |
| **4. 预测目标范式** | 确定性单点坐标回归（FAPE 损失） | **连续时间直线流匹配（Flow Matching）生成速度场** | 支持生成多个结构样本；是否代表真实构象分布和 Apo/Holo 转换须另行验证 |

---

## 12.11 流匹配（Flow Matching）：从高斯噪声云到天然原子结构的直线传输

![图 12.16：蛋白质折叠场景下的流匹配原理——在虚拟时间轴 t ∈ [0, 1] 上学习将高斯随机噪声云推前传输至天然三维结构的常微分方程速度场](images/book_pdf/p0851_img1_oid27193.png)

设蛋白质含 $N_a$ 个重原子，在源分布纯高斯噪声 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$（$t=0$）与目标真实三维原子坐标 $\mathbf{x}_1 \sim p_{\text{data}}$（$t=1$）之间定义**欧氏空间最短测地线——直线条件插值路径（Linear Interpolant）**：

$$\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\,\mathbf{x}_1 = \sigma(t)\mathbf{x}_0 + \alpha(t)\mathbf{x}_1 \qquad \big(\alpha(t) = t,\; \sigma(t) = 1 - t\big)$$

对虚拟时间 $t \in [0, 1]$ 求一阶导数，条件目标速度场 $\mathbf{u}_t$ 化简为与时间无关的常数位移差：

$$\mathbf{u}_t(\mathbf{x}_t \mid \mathbf{x}_0, \mathbf{x}_1) = \frac{\mathrm{d}\mathbf{x}_t}{\mathrm{d}t} = \mathbf{x}_1 - \mathbf{x}_0$$

神经网络 $\mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{c})$ 最小化**条件流匹配（Conditional Flow Matching, CFM）均方误差损失**：

$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t,\, \mathbf{x}_0 \sim \mathcal{N}(\mathbf{0},\mathbf{I}),\, (\mathbf{x}_1, \mathbf{c}) \sim \mathcal{D}} \left[ \frac{1}{3 N_a} \Big\| \mathbf{v}_\theta\!\big((1 - t)\mathbf{x}_0 + t\mathbf{x}_1,\ t,\ \mathbf{c}\big) - (\mathbf{x}_1 - \mathbf{x}_0) \Big\|_2^2 \right]$$

> **条件直线路径 vs. 边际速度场的几何辨析**：对于固定的耦合样本对 $(\mathbf{x}_0, \mathbf{x}_1)$，条件插值轨迹 $\mathbf{x}_t$ 是严格直线且条件速度 $\mathbf{x}_1 - \mathbf{x}_0$ 恒定；但神经网络 $\mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{c})$ 仅观测中间态 $\mathbf{x}_t$ 而不知晓具体起点 $\mathbf{x}_0$，其最小均方误差最优解收敛至条件期望（**边际速度场 Marginal Velocity Field**）$\mathbf{v}_t^*(\mathbf{x}, \mathbf{c}) = \mathbb{E}[\mathbf{x}_1 - \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}, \mathbf{c}]$。由于不同噪声-构象直线在中间时刻会发生交叉重叠，边际 ODE 积分轨迹一般仍呈平滑曲线（需多步数值积分，除非进一步引入最优传输配对或蒸馏矫正流 Rectified Reflow），是否减少积分曲率和所需步数需与具体扩散路径及模型作定量比较。

- **时间轴解释**：噪声与数据的插值比例随 t 改变，但“先链轮廓、后拓扑、最后侧链”的阶段分工需轨迹证据；流匹配公式本身不保证这些生物物理阶段。

---

## 12.12 现代扩散 Transformer（DiT）四大核心积木数学与代码全解

### 12.12.1 时间步自适应层归一化与零初始化（AdaLN-Zero）
将标量时间步 $t \in [0, 1]$ 经频率编码与 MLP 映射为条件向量 $\mathbf{c} \in \mathbb{R}^{B \times D}$，在每个 DiT 块内动态预测自注意力与前馈网各自的 **6 组逐通道缩放、平移与残差门控向量** $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2)$：
$$\operatorname{AdaLN}(\mathbf{x}, \mathbf{c}) = \big(1 + \gamma(\mathbf{c})\big) \odot \frac{\mathbf{x} - \mu(\mathbf{x})}{\sigma(\mathbf{x})} + \beta(\mathbf{c})$$
并将预测这 6 组参数的最后一层线性层权重与偏置**全部强制零初始化（Zero-Init）**——使整整 36 层网络在第 0 步严格退化为恒等直通映射 $\mathbf{x}_{\text{out}} = \mathbf{x}_{\text{in}}$，确保数十亿参数深层折叠主干平稳启动。

### 12.12.2 SwiGLU 门控前馈网络：从 GLU 到非单调 SiLU 的完整演化与 $\frac{8}{3}d$ 等参数缩放律

传统 Transformer 前馈层 $\operatorname{FFN}(\mathbf{x}) = \max(0, \mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2$ 采用加性固定阈值截断，不仅存在负半轴梯度清零的 Dying ReLU 风险，且缺乏通道间动态乘性特征选择机制。现代分子与蛋白质大模型（ESM-2 进阶变体、LLaMA、AlphaFold3 条件过渡层及 SimpleFold DiT）普遍升级为 **SwiGLU（Shazeer, 2020）**，其数学演进由三步构成：
1. **门控线性单元（Gated Linear Unit, GLU，Dauphin et al. 2017）**：将输入 $\mathbf{x} \in \mathbb{R}^d$ 平行投影为两个隐藏向量——承载几何特征的**数据分支** $\mathbf{u} = \mathbf{x}\mathbf{W}_d$ 与控制信息通断的**门控分支** $\mathbf{g} = \mathbf{x}\mathbf{W}_g$，经逐元素哈达玛积调制输出 $\operatorname{GLU}(\mathbf{x}) = (\mathbf{x}\mathbf{W}_d) \odot \sigma(\mathbf{x}\mathbf{W}_g)$。求导可见乘性门控允许两个分支在反向传播中互为动态权重：$\nabla_{\mathbf{x}}(\mathbf{u}\odot\sigma(\mathbf{g}))$ 同时保留两条梯度通路；
2. **Swish / SiLU 平滑非单调自门控激活**：将 GLU 中的硬饱和 Sigmoid 门替换为无上界、有下界、处处无穷阶光滑且**非单调（Non-monotonic）** 的 **SiLU（Sigmoid Linear Unit，即 $\beta=1$ 的 Swish）**：
   $$\operatorname{SiLU}(g) = g \cdot \sigma(g) = \frac{g}{1 + e^{-g}}, \qquad \operatorname{SiLU}'(g) = \sigma(g) + g\,\sigma(g)\big(1 - \sigma(g)\big) = \sigma(g)\Big(1 + g\big(1 - \sigma(g)\big)\Big)$$
   在负半轴 $g \approx -1.28$ 处函数具有平滑负波谷（$\min_g \operatorname{SiLU}(g) \approx -0.278$），一阶导数在 $g \in (-5, 0)$ 区间内保持非零负斜率（极小导数约 $-0.0998$ 位于 $g \approx -2.40$），既彻底消除了 ReLU 死神经元顽疾，又在连续三维坐标回归中提供了远优于分段折线的二阶曲率平滑性；
3. **SwiGLU 完整方程与 $\frac{2}{3}\times 4d = \frac{8}{3}d$ 等参数预算缩放法则**：
   $$\operatorname{SwiGLU}(\mathbf{x}) = \Big(\operatorname{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_d)\Big)\mathbf{W}_2 \qquad (\mathbf{W}_g, \mathbf{W}_d \in \mathbb{R}^{d \times d_{\text{ff}}},\; \mathbf{W}_2 \in \mathbb{R}^{d_{\text{ff}} \times d})$$
   工程实现上将 $[\mathbf{W}_d, \mathbf{W}_g]$ 合并为单次矩阵乘法 `nn.Linear(d, 2 * d_ff, bias=False)` 后沿尾维 `chunk(2)` 以跑满 GPU Tensor Core。**参数量守恒核算**：标准两矩阵 FFN（中间维 $4d$）的参数量为 $2 \times d \times 4d = 8d^2$；而 SwiGLU 包含**三个**投影矩阵（$\mathbf{W}_d, \mathbf{W}_g, \mathbf{W}_2$），总参数量为 $3 \times d \times d_{\text{ff}}$——因此在大规模基准对标时，若要维持与传统 $4d$ FFN **严格相等的 $8d^2$ 参数预算与 FLOPs**，常将中间隐藏维缩放至 $d_{\text{ff}} = \frac{2}{3}\times 4d = \frac{8}{3}d$（并向上取整至 128 或 256 的硬件对齐倍数；下方教学模块为保持代码简洁直观，允许由 `mlp_ratio` 直接指定 `hidden_dim`）。

### 12.12.3 旋转位置编码（RoPE）相对位移正交证明与四维轴向空间编码（4D Axial RoPE）
1. **RoPE 内积相对性证明**：将特征对 $(x^{(1)}, x^{(2)})$ 在位置 $m$ 处逆时针旋转角度 $m\theta_d$（正交矩阵 $\mathbf{R}_{m,\theta_d}$）。因正交阵满足 $\mathbf{R}_{m,\theta_d}^\top \mathbf{R}_{n,\theta_d} = \mathbf{R}_{n-m,\theta_d}$，位置 $m$ 的查询与位置 $n$ 的键内积严格简化为：
   $$\langle \mathbf{R}_m \mathbf{q}_m,\; \mathbf{R}_n \mathbf{k}_n \rangle = \mathbf{q}_m^\top \mathbf{R}_m^\top \mathbf{R}_n \mathbf{k}_n = \mathbf{q}_m^\top \mathbf{R}_{n - m} \mathbf{k}_n$$
   显式旋转因子仅依赖相对位移；q/k 的内容仍可能编码绝对位置，不能因此断言整个网络平移不变！
2. **4D Axial RoPE**：将每个注意力头的特征维度均分为 **4 个正交子空间**，分别用连续/离散 RoPE 独立编码**参考构象三维坐标 $[x_{\text{ref}}, y_{\text{ref}}, z_{\text{ref}}]$** 与**一维主链残基序号 $[\text{res\_idx}]$**，在同一注意力头内融合三维局部几何先验与主链拓扑跨度。

### 12.12.4 QK-Normalization 抑制深层注意力对数爆炸（严守“先归一化、后旋转”顺序！）
在数十层 DiT 中，查询与键向量范数易随层数急剧膨胀导致注意力熵崩溃。为此引入 **QK-Normalization** 对每个头的 $\mathbf{q}$ 与 $\mathbf{k}$ 独立施加 `LayerNorm(head_dim)`（或 `RMSNorm`）。**关键代数顺序契约：必须在施加 RoPE 正交旋转之前先执行 `q_norm / k_norm`，然后再施加 `apply_rotary`！** 因为一般 `LayerNorm`（含减均值与逐通道仿射缩放 $\boldsymbol{\gamma}$）与二维分块旋转矩阵 $\mathbf{R}_m$ **不可交换**——若误将 `LayerNorm` 放在 RoPE 之后，全局平移 $(m, n) \mapsto (m+\Delta, n+\Delta)$ 会改变归一化分母与仿射分量，直接破坏 $\langle \mathbf{R}_m \tilde{\mathbf{q}}_m, \mathbf{R}_n \tilde{\mathbf{k}}_n \rangle = \tilde{\mathbf{q}}_m^\top \mathbf{R}_{n-m} \tilde{\mathbf{k}}_n$ 的相对位置平移不变性；反之，先归一化得到有界向量 $\tilde{\mathbf{q}}_m, \tilde{\mathbf{k}}_n$ 再左乘正交阵 $\mathbf{R}_m, \mathbf{R}_n$，由于正交变换严格保范数（$\|\mathbf{R}_m \tilde{\mathbf{q}}_m\|_2 = \|\tilde{\mathbf{q}}_m\|_2$），既完美锁定注意力对数几率上界，同时保持旋转因子的相对位移恒等式；可学习仿射参数仍能放大范数，不存在跨训练的固定数值上界！

---

## 12.13 跨尺度三明治主干与完整自包含 PyTorch 实现

### 12.13.1 SimpleFold 全量 13 维输入张量契约、ESM2-3B 37 层可学习加权融合与三维傅里叶特征

为使不设边表示矩阵与三角更新的通用 DiT 主干直接从零噪声复原亚埃级全原子蛋白结构，SimpleFold 在输入侧设计了粒度分明的**残基级（$N_r$ 个氨基酸）+ 原子级（$N_a$ 个重原子）+ 全局标量**三层共 **13 项标准输入特征张量契约**：

| 粒度层级 | 特征键名（Feature Key） | 张量形状 | 物理化学与深度几何编码作用 |
| :---: | :--- | :---: | :--- |
| **残基级** | `residue_index` / `token_index` | `[N_r]` | 残基沿主链序列编号与词元索引，驱动残基主干 1D RoPE 与 4D Axial RoPE 第四轴 |
| **残基级** | `restype` | `[N_r, 21]` | 20 种标准氨基酸加未知残基 `UNK` 的独热化学身份向量 |
| **残基级** | `esm_embed` | **`[N_r, 37, 2560]`** | 冻结 **ESM2-3B** 输入词嵌入层加全部 36 个 Transformer 层的完整隐藏表征栈（见下方加权融合公式） |
| **原子级** | `noised_pos` | `[N_a, 3]` | 当前流匹配时间步 $t \in [0, 1]$ 的三维插值带噪原子坐标 $\mathbf{x}_t = t\mathbf{x}_1 + (1-t)\mathbf{x}_0$（单位 $\text{\AA}$） |
| **原子级** | `ref_pos` & `ref_mask` | `[N_a, 3]`, `[N_a]` | 由化学组分词典（CCD）生成的各独立氨基酸理想局部共价几何参考构象及有效原子掩码（提供键长、键角与 L-手性局部先验，残基间无全局折叠信息防泄漏） |
| **原子级** | `ref_element` & `ref_charge` | `[N_a, 128]`, `[N_a, 1]` | 周期表 128 元素独热编码与参考形式电荷（区分质子化精氨酸/赖氨酸正电与天冬氨酸/谷氨酸负电） |
| **原子级** | `ref_atom_name_chars` | `[N_a, 4, 64]` | 4 字符 PDB 原子名（如 `CA  `, `CB  `, `CG1 `, `NZ  `）经模 64 独热编码，让网络从希腊字母序自动解析侧链共价拓扑深度 |
| **原子级** | `ref_space_uid` | `[N_a]` | 原子所属残基局部参考坐标系唯一标识 ID，用于 Grouping/Ungrouping 散射聚合路由与局部窗口掩码 |
| **全局级** | `time` & `length` | `[1]`, `[1]` | 流匹配连续时间标量 $t \in [0, 1]$（经正余弦频率嵌入驱动全网 AdaLN-Zero）与有效序列总长度 |

- **为什么提取 ESM2-3B 全部 37 层表示做可学习 Softmax 加权融合，而非仅取最后一层？**  
  深度探针研究表明，PLM 浅层侧重局部二级结构与理化极性，中深层（如第 20–33 层）蕴含最强的远端共进化三维残基接触信号，而最末第 36 层部分容量转向还原掩码词元分类头。因此 SimpleFold 为 37 个层级配备可学习标量权重向量 $\mathbf{w} \in \mathbb{R}^{37}$，经 Softmax 归一化后融合再做层归一化与线性投影：
  $$\bar{\mathbf{e}}_i = \operatorname{LayerNorm}\!\left(\sum_{l=0}^{36} \frac{\exp(w_l)}{\sum_{k=0}^{36}\exp(w_k)} \mathbf{E}_{i, l}\right)\mathbf{W}_{\text{esm}} \qquad (\mathbf{E}_{i,l} \in \mathbb{R}^{2560})$$
- **三维傅里叶位置特征与端到端五阶段推理流水线**：为克服神经网络拟合高频空间坐标细节的谱偏置（Spectral Bias），可将三维坐标经多频带正余弦展开与原坐标拼接（注意频率上下界与埃/纳米单位缩放须严格与训练配置一致，盲目套用 $2^{31}\,\text{\AA}^{-1}$ 级超高频会导致严重相位混叠与梯度崩溃；下方自包含教学骨架直接对连续坐标做线性投影）。在工程部署时，完整预测按**五阶段流水线**推进：**Stage 1 配置解析（指定模型规格 `100M`–`3B`、采样步数与随机种子） $\to$ Stage 2 加载冻结 ESM2-3B 与折叠网络检查点 $\to$ Stage 3 序列分词、CCD 参考构象组装与 ESM 37 层特征预提取 $\to$ Stage 4 从质心归零标准高斯噪声 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发执行 Logit-Normal/非均匀时间步 ODE/SDE 速度场积分 $\to$ Stage 5 输出全原子 mmCIF/PDB 坐标与 50 分箱期望置信度 `pLDDT` 并执行 Kabsch/lDDT 几何质控**。

### 12.13.2 原子 $\leftrightarrow$ 残基 Grouping / Ungrouping 与 U 型跳跃连接

![图 12.17：原子到残基聚合（Grouping）——按残基归属索引对可变重原子数（如 Gly=4, Trp=14）执行均值池化降采样](images/book_pdf/p0868_img1_oid27610.png)

![图 12.18：残基到原子解聚（Ungrouping）——将残基级全局折叠特征广播回全体下属原子并融合编码器跳跃连接](images/book_pdf/p0870_img1_oid27664.png)

下面给出受 SimpleFold 启发、完整串联 **`LinearFlowPath`、`SwiGLUFeedForward`、`RotaryEmbedding1D`、`AxialRotaryEmbedding4D`（实际接入原子编解码器四维参考坐标+残基轴）、前置 `QK-Norm` `DiTBlock`、`SimpleFoldAtomEncoder`、`SimpleFoldResidueTrunk`、`SimpleFoldAtomDecoder` 与三明治主干 `SimpleFoldNetwork`** 的 100% 自包含教学参考骨架（注：为支持单机秒级前向/反向机制验证，该骨架省略了官方 3B 完整版中的局部滑窗原子注意力掩码、37级（含输入嵌入） ESM-2 层间加权融合、CCD 理想化学模板库及 870 万结构分布式训练配置；后文表 1–2 的盲测精度来自官方完整权重评测）：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LinearFlowPath:
    """直线条件流匹配路径 x_t = t * x_1 + (1 - t) * x_0 与得分函数换算器"""
    @staticmethod
    def interpolate(t: torch.Tensor, noise: torch.Tensor, clean_data: torch.Tensor) -> torch.Tensor:
        while t.ndim < clean_data.ndim:
            t = t.unsqueeze(-1)
        return t * clean_data + (1.0 - t) * noise

    @staticmethod
    def target_velocity(noise: torch.Tensor, clean_data: torch.Tensor) -> torch.Tensor:
        return clean_data - noise

    @staticmethod
    def velocity_to_score(velocity: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        """由直线高斯边际路径 p_t(x_t | x_1) = N(t*x_1, (1-t)^2 I) 导出得分 s(x_t, t) = (t*v - x_t) / (1 - t)"""
        while t.ndim < x_t.ndim:
            t = t.unsqueeze(-1)
        denom = torch.clamp(1.0 - t, min=eps)
        return (t * velocity - x_t) / denom

class SwiGLUFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        data_branch, gate_branch = self.w1(x).chunk(2, dim=-1)
        return self.w2(self.dropout(F.silu(gate_branch) * data_branch))

class RotaryEmbedding1D(nn.Module):
    """连续实数坐标与离散序列索引通用的一维旋转位置编码 (Half-Rotated 连续内存布局)"""
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim == 1:
            positions = positions.unsqueeze(0)
        freqs = torch.einsum("bl,d->bld", positions.float(), self.inv_freq)  # (B, L, dim // 2)
        return torch.cos(freqs), torch.sin(freqs)

    @staticmethod
    def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)  # (B, 1, L, head_dim // 2)，与 chunk(2) 半维度精确对齐
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

class AxialRotaryEmbedding4D(nn.Module):
    """四维轴向 RoPE：将 head_dim 四等分，正交编码参考构象 [x_ref, y_ref, z_ref] 与主链 [residue_idx]"""
    def __init__(self, head_dim: int, num_axes: int = 4, base: float = 10000.0):
        super().__init__()
        assert head_dim % (2 * num_axes) == 0, "head_dim 必须能被 2 * num_axes (8) 整除"
        self.num_axes = num_axes
        axis_dim = head_dim // num_axes
        self.axis_ropes = nn.ModuleList([RotaryEmbedding1D(axis_dim, base) for _ in range(num_axes)])

    def forward(self, axis_positions: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if len(axis_positions) != self.num_axes:
            raise ValueError("轴坐标数与 num_axes 不符")
        cos_parts, sin_parts = [], []
        for pos, rope in zip(axis_positions, self.axis_ropes):
            c, s = rope(pos)
            cos_parts.append(c)
            sin_parts.append(s)
        return torch.cat(cos_parts, dim=-1), torch.cat(sin_parts, dim=-1)

def ada_modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class DiTAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True):
        super().__init__()
        self.num_heads = num_heads
        if num_heads < 1 or dim % num_heads:
            raise ValueError("hidden dim 须可被 heads 整除")
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        if qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim)
            self.k_norm = nn.LayerNorm(self.head_dim)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None, rope_cos_sin=None) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        # 严格执行“先 QK-Norm 稳定模长、后 RoPE 正交旋转”，同时保持有界点积与精确相对位移不变性
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            q = RotaryEmbedding1D.apply_rotary(q, cos, sin)
            k = RotaryEmbedding1D.apply_rotary(k, cos, sin)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_bias is not None:
            logits = logits + attn_bias
        weights = F.softmax(logits, dim=-1)
        return self.proj(torch.matmul(weights, v).transpose(1, 2).reshape(B, L, D))

class DiTBlock(nn.Module):
    """集成 AdaLN-Zero 零初始化调制、QK-Norm、RoPE 与 SwiGLU 的通用扩散 Transformer 块"""
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.attn = DiTAttention(hidden_size, num_heads, qk_norm=True)
        self.mlp = SwiGLUFeedForward(hidden_size, int(hidden_size * mlp_ratio), dropout=dropout)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0.0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0.0)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, attn_bias=None, rope_cos_sin=None) -> torch.Tensor:
        sh_a, sc_a, gt_a, sh_m, sc_m, gt_m = self.adaLN_modulation(cond).chunk(6, dim=-1)
        x = x + gt_a.unsqueeze(1) * self.attn(ada_modulate(self.norm1(x), sh_a, sc_a), attn_bias, rope_cos_sin)
        x = x + gt_m.unsqueeze(1) * self.mlp(ada_modulate(self.norm2(x), sh_m, sc_m))
        return x

class TimestepEmbedder(nn.Module):
    """将连续时间步标量 t in [0, 1] 编码为 DiT 条件向量 c in R^{B x D}"""
    def __init__(self, hidden_dim: int, freq_dim: int = 128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(1e4) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * 1000.0 * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)

class SimpleFoldAtomEncoder(nn.Module):
    """细粒度原子编码器：融合加噪坐标、参考构象与原子类型，并通过 4D Axial RoPE 编码 [x_ref, y_ref, z_ref, res_idx]"""
    def __init__(self, atom_feat_dim: int, hidden_dim: int, num_heads: int = 4, num_blocks: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(6 + atom_feat_dim, hidden_dim)
        self.t_embed = TimestepEmbedder(hidden_dim)
        self.rope_4d = AxialRotaryEmbedding4D(hidden_dim // num_heads, num_axes=4)
        self.blocks = nn.ModuleList([DiTBlock(hidden_dim, num_heads) for _ in range(num_blocks)])

    def forward(
        self, noised_pos: torch.Tensor, ref_pos: torch.Tensor, atom_features: torch.Tensor,
        residue_indices: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        h = self.in_proj(torch.cat([noised_pos, ref_pos, atom_features], dim=-1))
        cond = self.t_embed(timestep)
        rope_cs = self.rope_4d([ref_pos[..., 0], ref_pos[..., 1], ref_pos[..., 2], residue_indices.float()])
        for blk in self.blocks:
            h = blk(h, cond, rope_cos_sin=rope_cs)
        return h

class SimpleFoldResidueTrunk(nn.Module):
    """粗粒度残基全局主干网：拼接冻结 ESM-2 序列特征，通过深层全局注意力推理三级折叠拓扑"""
    def __init__(self, residue_dim: int, esm_dim: int, hidden_dim: int, num_heads: int = 8, num_blocks: int = 8):
        super().__init__()
        self.fuse_proj = nn.Linear(residue_dim + esm_dim, hidden_dim)
        self.t_embed = TimestepEmbedder(hidden_dim)
        self.rope = RotaryEmbedding1D(hidden_dim // num_heads)
        self.blocks = nn.ModuleList([DiTBlock(hidden_dim, num_heads) for _ in range(num_blocks)])

    def forward(self, residue_tokens: torch.Tensor, esm_embeddings: torch.Tensor, residue_positions: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        h = self.fuse_proj(torch.cat([residue_tokens, esm_embeddings], dim=-1))
        cond = self.t_embed(timestep)
        rope_cs = self.rope(residue_positions)
        for blk in self.blocks:
            h = blk(h, cond, rope_cos_sin=rope_cs)
        return h

class SimpleFoldAtomDecoder(nn.Module):
    """细粒度原子解码器：通过 U 型跳跃连接融合全局残基特征与局部单原子几何，结合 4D Axial RoPE 预测三维速度场 v_θ"""
    def __init__(self, hidden_dim: int, num_heads: int = 4, num_blocks: int = 2, out_dim: int = 3):
        super().__init__()
        self.skip_fuse = nn.Linear(hidden_dim * 2, hidden_dim)
        self.t_embed = TimestepEmbedder(hidden_dim)
        self.rope_4d = AxialRotaryEmbedding4D(hidden_dim // num_heads, num_axes=4)
        self.blocks = nn.ModuleList([DiTBlock(hidden_dim, num_heads) for _ in range(num_blocks)])
        self.vel_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, out_dim))

    def forward(
        self, ungrouped_tokens: torch.Tensor, encoder_tokens: torch.Tensor, ref_pos: torch.Tensor,
        residue_indices: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        h = self.skip_fuse(torch.cat([ungrouped_tokens, encoder_tokens], dim=-1))
        cond = self.t_embed(timestep)
        rope_cs = self.rope_4d([ref_pos[..., 0], ref_pos[..., 1], ref_pos[..., 2], residue_indices.float()])
        for blk in self.blocks:
            h = blk(h, cond, rope_cos_sin=rope_cs)
        return self.vel_head(h)

class SimpleFoldNetwork(nn.Module):
    """受 SimpleFold 启发的三明治跨尺度教学骨架（Atom Encoder -> Grouping -> Residue Trunk -> Ungrouping -> Atom Decoder）"""
    def __init__(
        self, atom_vocab: int = 32, atom_dim: int = 256, trunk_dim: int = 512, esm_dim: int = 1280,
        enc_blocks: int = 2, trunk_blocks: int = 8, dec_blocks: int = 2
    ):
        super().__init__()
        self.atom_type_emb = nn.Embedding(atom_vocab, 64)
        self.atom_encoder = SimpleFoldAtomEncoder(64, atom_dim, num_heads=4, num_blocks=enc_blocks)
        self.enc_to_trunk = nn.Linear(atom_dim, trunk_dim)
        self.residue_trunk = SimpleFoldResidueTrunk(trunk_dim, esm_dim, trunk_dim, num_heads=8, num_blocks=trunk_blocks)
        self.trunk_to_dec = nn.Linear(trunk_dim, atom_dim)
        self.atom_decoder = SimpleFoldAtomDecoder(atom_dim, num_heads=4, num_blocks=dec_blocks, out_dim=3)

    @staticmethod
    def group_atoms_to_residues(atom_tokens: torch.Tensor, residue_indices: torch.Tensor, num_residues: int) -> torch.Tensor:
        """向量化 scatter_add 原子->残基均值池化，自适应 Gly(4重原子) 至 Trp(14重原子) 的可变粒度"""
        B, N_a, D = atom_tokens.shape
        res_sum = torch.zeros(B, num_residues, D, device=atom_tokens.device, dtype=atom_tokens.dtype)
        res_cnt = torch.zeros(B, num_residues, 1, device=atom_tokens.device, dtype=atom_tokens.dtype)
        idx_d = residue_indices.unsqueeze(-1).expand(-1, -1, D)
        res_sum.scatter_add_(1, idx_d, atom_tokens)
        res_cnt.scatter_add_(1, residue_indices.unsqueeze(-1), torch.ones(B, N_a, 1, device=atom_tokens.device, dtype=atom_tokens.dtype))
        return res_sum / torch.clamp(res_cnt, min=1.0)

    @staticmethod
    def ungroup_residues_to_atoms(residue_tokens: torch.Tensor, residue_indices: torch.Tensor) -> torch.Tensor:
        D = residue_tokens.shape[-1]
        return torch.gather(residue_tokens, dim=1, index=residue_indices.unsqueeze(-1).expand(-1, -1, D))

    def forward(
        self, noised_pos: torch.Tensor, atom_types: torch.Tensor, residue_indices: torch.Tensor,
        esm_embeddings: torch.Tensor, timestep: torch.Tensor, ref_pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        B, N_a, _ = noised_pos.shape
        N_r = esm_embeddings.shape[1]
        if ref_pos is None:
            ref_pos = torch.zeros(B, N_a, 3, device=noised_pos.device, dtype=noised_pos.dtype)
        atom_feats = self.atom_type_emb(atom_types)
        enc_out = self.atom_encoder(noised_pos, ref_pos, atom_feats, residue_indices, timestep)

        res_in = self.group_atoms_to_residues(self.enc_to_trunk(enc_out), residue_indices, N_r)
        res_pos = torch.arange(N_r, device=noised_pos.device).unsqueeze(0).expand(B, -1)
        trunk_out = self.residue_trunk(res_in, esm_embeddings, res_pos, timestep)

        ungrouped = self.ungroup_residues_to_atoms(self.trunk_to_dec(trunk_out), residue_indices)
        return self.atom_decoder(ungrouped, enc_out, ref_pos, residue_indices, timestep)
```

---

## 12.14 复合几何损失、Logit-Normal 时间步重采样、Euler-Maruyama 采样与置信度模块

### 12.14.1 单步 Euler 外推可微 Smooth LDDT 辅助损失与斜坡权重调度 $\alpha(t)$

> 下方实现是距离损失教学代理：坐标以 Å 计，sigmoid 的隐含平滑宽度为 1 Å，并包含同残基原子对；它不逐项复刻官方 lDDT 的原子选择、排除规则或 SimpleFold 的完整训练损失。该距离目标对反射也不变，不能独立约束手性。
1. **单步线性外推预测结构**：由当前时刻预测速度一步恢复终点预测坐标 $\hat{\mathbf{x}}_1 = \mathbf{x}_t + (1 - t)\mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{c})$；
2. **Sigmoid 可微化局部距离差测试（Smooth LDDT）**：对真值 $15\,\text{\AA}$ 邻域内的原子对距离误差 $|\delta_{ij} - \hat{\delta}_{ij}|$，用光滑 $\sigma(\tau_k - |\delta_{ij} - \hat{\delta}_{ij}|)$ 替代 $[0.5, 1.0, 2.0, 4.0]\,\text{\AA}$ 硬阶跃函数——因成对欧氏距离天然满足严格的 $\text{SE}(3)$ 旋转平移不变性，无需 SVD 反向传播即可强力校准共价键长与疏水堆积；
3. **两阶段权重调度**：总损失 $\mathcal{L} = \mathcal{L}_{\text{FM}} + \alpha(t)\mathcal{L}_{\text{LDDT}}$。预训练期（裁剪长 256）取 $\alpha(t) \equiv 1.0$；高质量微调期（扩展至 512）启用斜坡权重 $\alpha(t) = 1.0 + 8.0\,\operatorname{ReLU}(t - 0.5) \in [1.0, 5.0]$，在 $t > 0.5$ 结构成型区集中火力打磨亚埃级侧链精度。

### 12.14.2 偏向 $t \to 1$ 的 Logit-Normal 混合时间步重采样

$$p(t) = 0.98 \cdot \operatorname{LogitNormal}(m = 0.8,\ s = 1.7) + 0.02 \cdot \operatorname{Uniform}(0, 1)$$

![图 12.19：偏向 t→1 精细结构打磨区的 Logit-Normal 混合时间步分布（蓝）与标准均匀分布（灰虚线）对比](images/book_pdf/p0886_img1_oid28148.png)

> **【图解与核心机制剖析】**  
> 98% 是 Logit-Normal 混合分量的选择概率，不是 $t\ge0.7$ 的样本比例；该分量本身仍覆盖整个 $(0,1)$。2% 均匀分量增加端点附近的采样机会，但不能保证有限样本已充分覆盖。改变时间分布等价于改变损失的时间加权；若目标仍是均匀时间期望，需相应重要性权重。

### 12.14.3 Euler-Maruyama 随机微分方程（SDE）系综采样器与独立 50 分箱 pLDDT 头

推理时引入可控温度参数 $\tau \ge 0$ 将确定性流 ODE 推广为 **Euler-Maruyama 随机微分方程**，且每步强制质心归零消除平移漂移：

$$\mathbf{x}_{t + \Delta t} = \mathbf{x}_t + \left(\mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{c}) + \tau w_t\,\mathbf{s}_\theta(\mathbf{x}_t, t, \mathbf{c})\right)\Delta t + \sqrt{2\,\Delta t\,w_t\,\tau}\;\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

- **$\tau$ 的含义**：本式加入得分漂移以保持同一边际；在理想连续时间和精确模型下，改变 $\tau$ 改变路径随机性而非终点分布的热力学温度。有限步实现可改变精度/多样性，须实测，不能按固定区间保证 Apo/Holo 系综。
- **独立冻结训练的 `pLDDT` 置信度模块**：待主折叠模型冻结后，在残基主干输出上外挂 4 层标准 Transformer，将真实局部 LDDT 离散化为 **50 个等宽分箱（每箱宽 2 分）** 用多分类交叉熵训练，推理时取分箱期望输出逐残基 `pLDDT`：

![图 12.20：冻结主折叠网络后在线生成结构监督训练 4 层独立 pLDDT 置信度预测头](images/book_pdf/p0894_img1_oid28283.png)

```python
import math
import torch
import torch.nn.functional as F

def sample_biased_timesteps(batch_size: int, device: torch.device, logit_prob: float = 0.98) -> torch.Tensor:
    if batch_size < 1 or not 0 <= logit_prob <= 1:
        raise ValueError("batch_size 须为正，混合概率须在 [0,1]")
    use_ln = torch.rand(batch_size, device=device) < logit_prob
    t = torch.empty(batch_size, device=device)
    n_ln = int(use_ln.sum().item())
    if n_ln > 0:
        t[use_ln] = torch.sigmoid(torch.randn(n_ln, device=device) * 1.7 + 0.8)
    if batch_size - n_ln > 0:
        t[~use_ln] = torch.rand(batch_size - n_ln, device=device)
    return torch.clamp(t, 1e-4, 1.0 - 1e-4)

def compute_simplefold_composite_loss(
    pred_vel: torch.Tensor, target_vel: torch.Tensor, pred_x1: torch.Tensor, true_x1: torch.Tensor,
    atom_mask: torch.Tensor, t: torch.Tensor, finetune_phase: bool = False, cutoff: float = 15.0
) -> torch.Tensor:
    if not torch.all((atom_mask == 0) | (atom_mask == 1)) or not torch.all(atom_mask.sum(dim=1) > 0):
        raise ValueError("atom_mask 须为二值且每个样本至少有一个原子")
    vel_sq = ((pred_vel - target_vel) * atom_mask.unsqueeze(-1)) ** 2
    loss_fm = vel_sq.sum() / (atom_mask.sum() * 3.0 + 1e-8)

    N_a = true_x1.shape[1]
    d_true = torch.cdist(true_x1, true_x1, p=2)
    d_pred = torch.cdist(pred_x1, pred_x1, p=2)
    d_err  = torch.abs(d_true - d_pred)

    pair_mask = (atom_mask.unsqueeze(2) * atom_mask.unsqueeze(1)).float()
    eye_mask  = (~torch.eye(N_a, dtype=torch.bool, device=true_x1.device)).unsqueeze(0).float()
    pair_mask = pair_mask * eye_mask * (d_true < cutoff).float()

    ths = torch.tensor([0.5, 1.0, 2.0, 4.0], device=true_x1.device).view(4, 1, 1, 1)
    smooth_scores = torch.sigmoid(ths - d_err.unsqueeze(0)).mean(dim=0)
    lddt_per_sample = (pair_mask * smooth_scores).sum(dim=(1, 2)) / (pair_mask.sum(dim=(1, 2)) + 1e-8)
    # 关键逐样本时间加权：每个样本必须按各自的时间步 t_b 计算斜坡权重 alpha(t_b)，再对批次求平均，防止 t->0 噪声样本被高 t 样本平均权重放大！
    alpha_vec = (1.0 + 8.0 * F.relu(t.reshape(-1) - 0.5)) if finetune_phase else torch.ones_like(lddt_per_sample)
    has_pairs = pair_mask.sum(dim=(1, 2)) > 0
    loss_lddt_weighted = (alpha_vec[has_pairs] * (1.0 - lddt_per_sample[has_pairs])).mean() if has_pairs.any() else pred_x1.sum() * 0.0
    return loss_fm + loss_lddt_weighted

@torch.no_grad()
def euler_maruyama_fold_sampler(
    model: SimpleFoldNetwork, esm_embeddings: torch.Tensor, atom_types: torch.Tensor,
    residue_indices: torch.Tensor, num_steps: int = 500, tau: float = 0.05, w_cutoff: float = 0.95
) -> torch.Tensor:
    """缓存单次 ESM-2 序列特征，执行带质心归零与末端关噪保护的 Euler-Maruyama 全原子流匹配采样"""
    if num_steps < 1 or not math.isfinite(tau) or tau < 0 or not 0 <= w_cutoff <= 1:
        raise ValueError("采样步数须为正，tau 须有限非负，关噪阈值须在 [0,1]")
    mode_flags = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        device = esm_embeddings.device
        B, N_a = atom_types.shape
        if B < 1 or N_a < 1:
            raise ValueError("采样批次与原子数须非空")
        x_t = torch.randn(B, N_a, 3, device=device, dtype=esm_embeddings.dtype)
        x_t = x_t - x_t.mean(dim=1, keepdim=True)
        steps = torch.linspace(0.0, 1.0, num_steps + 1, device=device)

        for i in range(num_steps):
            t_cur, t_nxt = steps[i], steps[i + 1]
            dt = float((t_nxt - t_cur).item())
            t_vec = t_cur.expand(B)

            vel = model(x_t, atom_types, residue_indices, esm_embeddings, t_vec)
            score = LinearFlowPath.velocity_to_score(vel, x_t, t_vec)
            w_t = float((1.0 - t_cur).item())
            # g(t)^2 = 2 tau w(t)；同边际 SDE 漂移必须加 0.5*g(t)^2*score。
            noise_var = 2.0 * tau * w_t if float(t_cur.item()) < w_cutoff else 0.0
            drift = vel + 0.5 * noise_var * score
            x_t = x_t + drift * dt

            if noise_var > 0.0:
                x_t = x_t + math.sqrt(dt * noise_var) * torch.randn_like(x_t)
            x_t = x_t - x_t.mean(dim=1, keepdim=True)

        return x_t
    finally:
        for module, flag in mode_flags:
            module.training = flag

```

---

# 第四部分：多维几何验真、PLM vs. MSA 范式大比拼与全原子共折叠前沿

> **SDE、坐标与结构评价边界**：设连续流速度为 $v_t$、边际得分为 $s_t=\nabla\log p_t$。当噪声只依赖时间、$g_t^2=2\tau w_t$ 时，$dX_t=(v_t+\tfrac12g_t^2s_t)dt+g_t dW_t$ 的 Fokker–Planck 方程中扩散项与得分漂移抵消，才与原流具有相同边际。关闭噪声的时间区间须同时关闭得分修正，$\tau=0$ 才退化为纯 ODE。此结论要求正确速度/得分、相同初始分布及连续时间极限；离散误差和模型误差仍存在。质心投影对应在中心化坐标子空间中解释该过程。

> $\tau$ 在此控制采样随机性，不是实验热力学温度；多次生成的结构不自动具有 Apo/Holo 平衡布居。网络示例未提供变长原子/残基 padding 的完整掩码路径，应采用等长批次或在所有注意力和池化处补齐掩码。Kabsch 后计算的 TM 形式分数是固定叠合下的值，正式 TM-score 还需针对其自身目标优化比对；距离损失本身不能区分镜像手性。PPPL 是序列模型兼容性指标，不能单独确认多突变上位性或药理功能。

## 12.15 靶点 `7ftv_A` 端到端折叠与四维结构生物信息学验真

![图 12.21：流匹配采样超参数（积分步数 num_steps 与随机扩散温度 tau）对轨迹收敛与构象多样性的调控](images/book_pdf/p0968_img1_oid30903.png)

对真实蛋白质靶点 `7ftv_A`（`num_steps = 500, tau = 0.05`）生成的全原子结构执行**内部自报置信度 + 外部刚体叠合 + 免叠合距离/接触矩阵**四重交叉核验：

![图 12.22：靶点 7ftv_A 预测结构——左图为按 pLDDT 置信度着色的主链飘带图，右图为无碰撞紧密嵌合的全原子侧链堆积渲染](images/book_pdf/p0970_img1_oid30977.png)

![图 12.23：预测置信度 pLDDT（蓝线）与对照晶体真值计算的逐残基 Cα 空间偏差（橙线，Å）呈现教科书级镜像负相关](images/book_pdf/p0971_img1_oid31004.png)

![图 12.24：预测结构（红）与实验晶体结构（蓝）经 Kabsch 最优刚体叠合后的三维重合度（TM-score = 0.949, RMSD = 2.015 Å）](images/book_pdf/p0972_img1_oid31027.png)

![图 12.25：免叠合内部几何审计——上排为真值、预测及差值距离矩阵，下排为 8 Å 接触图及假阳性（蓝）/假阴性（红）接触误差分布](images/book_pdf/p0973_img1_oid31042.png)

> **【四联验真图谱核心解读】**  
> 1. **局部置信度与空间偏差的个例对应关系（图 12.23）**：在靶点 `7ftv_A` 的第 150–350 位疏水螺旋束核心区，`pLDDT > 90` 恰好对应较低的叠合 $\text{C}_\alpha$ 位置偏差（`< 1.0 Å`），而在第 ~50 位与第 ~200 位表面柔性环处，`pLDDT` 下降亦与局部偏差峰值一致。需注意 `pLDDT` 在定义上预测的是免叠合局部距离差指标 `lDDT-Cα`（$[0, 100]$）而非刚体叠合后的逐残基埃误差，且单蛋白上的秩负相关不代表全局概率校准——严格校准评估须在多家族盲测集上分层对比预测 `pLDDT` 分箱均值与真实 `lDDT` 实测均值；  
> 2. **全局叠合与免叠合双重印证（图 12.24–12.25）**：全局 `TM-score = 0.949` 确证拓扑折叠高度一致，而免叠合距离差矩阵直接将残余误差定位在表面单个柔性连接环与主核心之间的相对摆动上。

---

## 12.16 巅峰范式横评：PLM 单序列 vs. MSA 共进化 & 生成式 vs. 回归式

### 12.16.1 表 1：CAMEO22 常规滚动盲测横评（格式：`均值 / 中位数`；`‡` 为显式 MSA 派，`†` 为单序列 PLM 派）
| 模型名称 | 技术流派（特征源 + 优化范式） | TM-score $\uparrow$ | GDT-TS $\uparrow$ | LDDT $\uparrow$ | LDDT-$\text{C}_\alpha$ $\uparrow$ | RMSD ($\text{\AA}$) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RoseTTAFold2** ‡ | MSA 共进化 + 确定性回归 | **0.864 / 0.947** | **0.845 / 0.904** | 0.727 / 0.767 | **0.893 / 0.926** | **3.571 / 1.707** |
| **AlphaFold2** ‡ | MSA 共进化 + 确定性回归 | 0.863 / 0.942 | 0.844 / 0.903 | **0.816 / 0.856** | 0.893 / 0.923 | 3.578 / 1.857 |
| **ESMFold** † | PLM 单序列 + 确定性回归 | 0.853 / 0.933 | 0.826 / 0.875 | 0.792 / 0.834 | 0.871 / 0.906 | 3.973 / 2.019 |
| **SimpleFold-3B** † | **PLM 单序列 + 流匹配生成** | **0.837 / 0.916** | **0.802 / 0.867** | **0.773 / 0.802** | **0.852 / 0.884** | **4.225 / 2.175** |
| **ESMFlow** † | PLM 单序列 + 流匹配生成 | 0.818 / 0.893 | 0.774 / 0.832 | 0.696 / 0.745 | 0.827 / 0.867 | 4.528 / 2.693 |
| **OmegaFold** † | PLM 单序列 + 确定性回归 | 0.805 / 0.899 | 0.767 / 0.844 | 0.746 / 0.815 | 0.829 / 0.892 | 5.294 / 2.622 |
| **ESM3** † | 多模态 PLM + 生成式建模 | 0.746 / 0.840 | 0.694 / 0.758 | — | — | — |

### 12.16.2 表 2：CASP14 高难新颖折叠极限盲测横评（富含低同源孤儿与自由建模靶点）
| 模型名称 | 技术流派（特征源 + 优化范式） | TM-score $\uparrow$ | GDT-TS $\uparrow$ | LDDT $\uparrow$ | LDDT-$\text{C}_\alpha$ $\uparrow$ | RMSD ($\text{\AA}$) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AlphaFold2** ‡ | MSA 共进化 + 确定性回归 | **0.845 / 0.907** | **0.783 / 0.855** | **0.778 / 0.817** | **0.856 / 0.897** | **5.027 / 3.015** |
| **RoseTTAFold2** ‡ | MSA 共进化 + 确定性回归 | 0.802 / 0.881 | 0.740 / 0.824 | 0.638 / 0.669 | 0.824 / 0.869 | 6.714 / 3.292 |
| **SimpleFold-3B** † | **PLM 单序列 + 流匹配生成** | **0.720 / 0.792** | **0.639 / 0.703** | **0.666 / 0.709** | **0.747 / 0.829** | **7.732 / 3.923** |
| **ESMFold** † | PLM 单序列 + 确定性回归 | 0.701 / 0.792 | 0.622 / 0.711 | 0.637 / 0.705 | 0.725 / 0.802 | 8.679 / 4.016 |
| **OmegaFold** † | PLM 单序列 + 确定性回归 | 0.693 / 0.773 | 0.625 / 0.723 | 0.627 / 0.726 | 0.715 / 0.824 | 9.845 / 4.042 |
| **ESMFlow** † | PLM 单序列 + 流匹配生成 | 0.627 / 0.679 | 0.539 / 0.575 | 0.525 / 0.539 | 0.669 / 0.730 | 10.503 / 6.974 |
| **ESM3** † | 多模态 PLM + 生成式建模 | 0.534 / 0.567 | 0.459 / 0.488 | — | — | — |

### 12.16.3 两大基准评测设置下的关键观察与机制假说
> **横向对比前置口径说明**：上表汇总自 SimpleFold 原论文在统一靶点子集上的回顾性评测；注意各模型的预训练结构库截止日期（如 CASP14 举办于 2020 年，后发布模型在 CASP14 靶点集上的回顾评估虽做时间/序列去重，但仍不同于当年赛场实时盲测）、参数规模、蒸馏数据集、每靶点采样数量及选优规则并不完全等同，因此跨行差异反映的是整体系统表现在该评测协议下的综合对比，而非单一架构组件的严格受控因果效应。

1. **训练目标函数分野——确定性点估计回归（Regression）vs. 概率分布流生成（Generative Flow / Diffusion）**：
   - **回归范式（如 AlphaFold2 / RoseTTAFold2 / ESMFold）**：以帧对齐点误差（FAPE）或距离回归损失训练网络对每条序列直接预测单一确定性结构坐标，在刚体结构域高度确定的靶点上收敛极稳、均值/中位数精度优异；但面对天然具备多构象双稳态（如激酶 `DFG-in/out`、转运体向内/向外开口）或无序柔性环时，条件期望点估计倾向于在多个可能模态之间折中甚至锁定训练库高频晶体态；
   - **生成范式（如 SimpleFold-3B / AlphaFold3 / ESMFlow）**：通过条件流匹配或去噪扩散显式建模条件结构分布 $p_\theta(\mathbf{X} \mid \mathbf{s})$，每次从不同高斯噪声初值积分可采样生成局部键长键角清晰、互不平均模糊的多样化全原子候选构象（在 CASP14 回顾集上 SimpleFold-3B 均值 `TM-score = 0.720` 反超单序列回归标杆 ESMFold 的 `0.701`，而在 CAMEO22 常规靶点集上 ESMFold 以 `0.853` 略优于 SimpleFold-3B 的 `0.837`）。同时须谨记科学边界：流匹配采样出的多构象集合代表**模型习得的先验几何假设分布，并不自动等同于严格服从真实物理玻尔兹曼热力学权重 $\exp(-G(\mathbf{X})/k_B T)$ 的平衡构象系综**！
2. **低同源新颖折叠上的“单序列 vs. 显式 MSA 差距”**：在同源覆盖较充分的常规药靶集（CAMEO22）上，单序列 PLM 折叠器已逼近 MSA 模型且省去了高昂的序列库检索耗时；但在富含低同源孤儿与自由建模靶点的 CASP14 上，显式跨库检索远缘同源物的 **MSA 共进化信号（AlphaFold2 均值 `TM-score = 0.845`）相较纯单序列方法仍保持着逾 `0.12` TM-score 的显著领先优势**。

---

## 12.17 全原子生物分子共折叠与从头设计前沿全景

现代结构生物学正同步经历三大跨越：**确定性回归 $\to$ 扩散/流匹配生成**、**裸蛋白单链 $\to$ 蛋白+配体+核酸+离子全原子共折叠（All-Atom Co-folding）**、**纯结构预测 $\to$ 结合亲和力预测与靶向从头设计**：

| 里程碑模型 | 核心架构突破 | 解决的核心药物研发痛点 | 工程边界与使用规范 |
| :--- | :--- | :--- | :--- |
| **AlphaFold3** (2024) | 轻量化 **Pairformer** + **废除氨基酸刚体帧 IPA、改用统一操作原始三维原子点云的 Diffusion Module** | 单一网络联合共折叠**蛋白质 + DNA/RNA + 小分子配体 + 金属离子 + 共价修饰**，生成候选 Holo 复合物构象，不直接模拟诱导契合动力学 | 商业许可受限；对陌生化学骨架可能产生手性翻转或原子碰撞幻觉，必须结合 `ipTM / PAE` 与物理立体校验 |
| **Boltz-1 / Chai-1** (2024) | 商业友好开源权重与代码的全原子扩散共折叠架构 | 将全原子蛋白-配体共折叠能力全面开源民主化，运行时间依复合物大小、硬件与采样设置而变，支持药企私有数据微调 | 对全新别构位点或罕见配体仍需多采样共识与实验验证 |
| **Boltz-2** (2025) | 共折叠与两个不同监督来源的亲和力相关输出 | `affinity_probability_binary` 用于区分结合候选/诱饵；`affinity_pred_value=v` 是 $\log_{10}(\mathrm{IC}_{50}[\mu\mathrm M])$，越低越强，$\mathrm{pIC}_{50}=6-v$ | 不是实测 $\Delta G$。效价头主要用于比较活性分子；门控阈值须用独立数据确定并报告召回损失，不可一律0.5，也不能只校正跨靶点截距就假定所有偏差消失 |
| **RFdiffusion** (2023) | 将三维刚体帧扩散去噪反转为**靶点表位条件化从头骨架生成器** | 指定致病靶点表面任意结合表位，从噪声提出可能互补的结合蛋白骨架，亲和力仍需验证（串联 ProteinMPNN 逆折叠） | 输出设计必须通过正向折叠自洽过滤（scRMSD $< 2.0\,\text{\AA}$）后交付湿实验验证 |

---

## 本章核心知识全景复盘与工程 Checklist

- [ ] **免疫组库与同源蛋白严禁随机划分**：BCR/TCR 抗体及多突变家族必须按序列一致性聚类或按克隆型/供体分组切分，根除近重复同源泄漏。
- [ ] **小样本蛋白质性质预测首选冻结 ESM-2 + 掩码均值池化**：均值池化必须将 `<pad>` 位置特征严格乘零并除以真实非填充长度；如需提取 Hugging Face 注意力图务必指定 `attn_implementation="eager"`。
- [ ] **把 LLR / PPPL 用作序列兼容性证据**：保护功能残基、评估结构及实验指标；多位点 PPPL 不保证识别负向上位性。扫描与PPPL推理函数会进入 eval，若复用训练模型需恢复其训练模式。
- [ ] **区分候选结构、构象分布与实验效应**：AF2 单突变 RMSD 不能当作稳定性差；流匹配多个样本不自动给出真实布居。检查局部和界面置信度、缺失/柔性区域及几何质量，再用适合任务的实验或物理模型验证。

## 阅读自测

**何种序列邻近关系与三维空间邻近关系会分离？**

不同链段可在序列上很远却合成局部三维结构。只按相邻残基统计，可能错过维系折叠的长程联系。

**同一目标的多个结构预测怎样与参考链公平对齐？**

先用链与序列建立残基对应，记录缺失区段，再按同一参照叠合。报告匹配覆盖率、指标定义与参考链长度。

**自注意力如何在一次交互中连接远隔的序列位置？**

每个位置的查询可与所有允许位置的键打分，并聚合其值。位置编码补回次序信息，掩码决定哪些位置可见。

**掩蔽位置与参与 MLM 损失的位置怎样确定？**

先选可监督的位置，再按约定掩蔽、替换或保留。即使少数位置保留原字符，是否计算损失仍由最初的监督掩码决定。

**怎样避免同克隆或同供体序列高估分类能力？**

按供体、克隆型或序列近邻分组划分，并注明测试任务是已见家族内插值还是未见家族外推。

**80 个重合点属于 100 个参考残基时，分数应如何报？**

若 80 对都重合，按交集归一化为 1；其余位置不贡献、按全长 100 归一化则为 0.8。同时报告匹配区域的 RMSD。

**滚动盲测与回顾性比较怎样受结构公开时间影响？**

盲测在真实结构公布前提交预测。用后来发布的模型在旧集合上回顾比较时，还要核对预训练数据与截止日期。

**为什么自注意力点积需要按键向量维数开方缩放？**

在独立、零均值且尺度相近的近似下，点积方差随键维数增长。除以其平方根可稳定进入 softmax 的分数尺度。

**条件流匹配所学速度场与单条条件路径有何关系？**

给定一对端点的插值可以是直线。模型在同一时空位置学习可能条件速度的平均，实际积分轨迹仍可弯曲。

**结构监督中的局部距离保真度怎样与全局坐标误差互补？**

局部成对距离可以在不全局叠合的情况下比较邻域。整体构象、结构域相对取向和局部邻域要分别检查。

**比较有无 MSA 的方法时，哪些样本和资源要一致？**

对齐靶点子集、MSA 和模板的可得性、训练截止日期及采样次数。准确度与检索、推理开销分别报告。
