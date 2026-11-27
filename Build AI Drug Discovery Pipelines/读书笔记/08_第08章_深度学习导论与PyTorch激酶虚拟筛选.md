# 第 8 章：深度学习导论与 PyTorch 激酶虚拟筛选

> **本章核心脉络**：本章系统开启**以 PyTorch 为核心引擎的现代分子深度学习（Deep Learning）** 范式。采用“先构建工业级端到端管线建立全景认知、再打开黑盒深挖数学与计算第一性原理”的双层递进脉络：上半部分（8.1 节）围绕肿瘤学核心靶点**表皮生长因子受体（EGFR）酪氨酸激酶**，端到端实现从多源公共活性数据清洗、单位一致性审计、**Bemis-Murcko 骨架感知划分（确定性贪心 vs. 骨架簇随机抽样）**，到三层全连接深度网络 `KinaseBinderNN` 的回归训练与虚拟筛选部署，并严格推导虚拟筛选早期识别北极星指标——**富集因子（Enrichment Factor, $\text{EF}_\alpha$）双区间理论上界**与**玻尔兹曼增强判别指标 BEDROC**；下半部分（8.2 节）回归第一性原理，从**有向无环计算图（Computational Graphs）** 与**反向模式自动微分（Reverse-Mode Autodiff / Backpropagation）** 出发，逐节点手算验证链式法则梯度流，并深入剖析仿射坍缩定理、激活函数演进动力学、方差保持权重初始化（Xavier / He）、**Inverted Dropout 期望守恒证明**、批量归一化（BatchNorm）、自适应矩估计优化器（Adam）与验证损失平台学习率调度。

---

## 本章知识体系导览

![图 8.1：从 PyTorch 高层激酶虚拟筛选端到端实战到底层计算图与训练动力学拆解的双层路线图](images/book_pdf/p0350_img1_oid10497.png)

> **【图解与核心机制剖析】**  
> 整个深度学习方法论遵循“自顶向下（Top-Down）”的闭环路径：  
> 1. **高层端到端虚拟筛选管线（8.1 节）**：选定人类激酶家族标杆靶点 **EGFR** $\rightarrow$ 清洗激酶活性记录并执行**Murcko 骨架感知划分（Scaffold Split）** $\rightarrow$ 构建内存优化的 PyTorch `Tensor`、`Dataset`、`DataLoader` 与多层感知机 `KinaseBinderNN` $\rightarrow$ 在未见骨架测试集上联合检验回归精度与**早期识别（Early Recognition）富集曲线**；  
> 2. **底层数学与自动微分机制（8.2 节）**：将广义线性模型与深层神经网络统一抽象为**有向计算图** $\rightarrow$ 用微积分链式法则逐步手推前向传播（Forward Pass）与反向传播（Backward Pass）梯度流 $\rightarrow$ 系统掌握非线性激活函数、打破对称性与方差守恒初始化、Inverted Dropout 正则化、Adam 自适应优化器与学习率动态衰减。

---

## 8.1 基于 PyTorch 的配体虚拟筛选实战

在药物发现与计算化学中，深度学习的核心优势在于能够直接从大规模分子数据中拟合高阶非线性构效关系（Nonlinear SAR），并将建模重心逐步从繁琐的手工特征组合推向层次化特征自动提炼。

---

### 8.1.1 蛋白激酶家族生物学、四大受体超家族与 EGFR 活性数据体检

#### （1）蛋白激酶（Protein Kinases）催化机制与人类激酶组临床版图
- **生物化学催化本质**：蛋白激酶是恶性肿瘤与自身免疫/炎症疾病中最核心的成药靶点家族之一。作为磷酸转移酶，激酶催化高能供体**三磷酸腺苷（ATP）** 末端的 $\gamma$-磷酸基团共价转移至底物蛋白特定的丝氨酸（Ser）、苏氨酸（Thr）或酪氨酸（Tyr）侧链羟基上（**磷酸化 Phosphorylation**）。强负电磷酸基团的引入诱导底物蛋白构象重排，如同细胞内的分子级联开关，精准调控细胞增殖、分化与凋亡信号网络。
- **人类激酶组（Human Kinome）**：经典序列同源分类涵盖 500 余种人类蛋白激酶。下图树枝标注的获批/临床阶段药物数量反映该图谱汇总时的历史统计快照，随全球监管审评推进而持续更新，引用时需区分审评机构口径与统计时点。

![图 8.2：人类蛋白激酶组系统发育树（Manning Kinome Tree）及已获批药物靶点分布](images/book_pdf/p0352_img1_oid10531.png)

> **【图解与核心机制剖析】**  
> **Manning 激酶组系统发育树**依据催化结构域序列同源性将人类激酶划分为 **8 大群组（TK 酪氨酸激酶组、TKL 类酪氨酸激酶组、STE、CK1、AGC、CAMK、CMGC、RGC 等）**，树枝上的圆点代表已有获批药物的靶点。可见现有上市药物高度集中在少数分支（尤其是 TK 分支），而大片未开发激酶分支（Underexplored Kinome）蕴藏着广阔的首创新药（First-in-Class）空间。

#### （2）激酶抑制剂的“亲和力-选择性”张力与四大结合模式
开发临床激酶抑制剂必须同时攻克**高靶点亲和力（Affinity）**与**跨激酶组高选择性（Selectivity）**：
- **ATP 口袋与铰链区（Hinge Region）的进化保守性困境**：绝大多数典型活性蛋白激酶均以 ATP 为磷酸供体（注：人类激酶组中还包含部分非典型激酶及缺乏催化残基、主要发挥变构脚手架功能的伪激酶 Pseudokinases），故连接激酶 N 端叶与 C 端叶的 **ATP 口袋铰链区（Hinge Region）** 在序列与空间几何上高度保守。单纯靶向铰链区的小分子极易同时阻断数十种生理必需激酶，诱发严重的**脱靶杂泛性毒性（Off-target Promiscuity）**；而在湿实验中对每个早期苗头分子测定 500+ 激酶全谱面板（Kinome Profiling）经费高昂，亟需高通量计算虚拟筛选前置分流。
- **激酶抑制剂四大经典作用机制**：
  1. **Type I 抑制剂（ATP 竞争型，结合活性态 DFG-in 构象）**：直接竞争占据活性态激酶的 ATP 口袋，典型药效团由三部分组成——与**铰链区多肽主链形成氢键锚定的氢键受体（HBA）**、承载外围取代基的**杂芳环核心母核（Heteroaromatic Core）**，以及常与口袋深处**保守催化赖氨酸（Conserved Lysine）形成次级氢键**的极性基团；
  2. **Type II 抑制剂（结合非活性态 DFG-out 构象）**：诱导或捕获激酶活化环起始端天冬氨酸-苯丙氨酸-甘氨酸（DFG）三肽基序翻转出的**非活性构象（DFG-out）**，延伸占据邻近变构疏水后口袋，通常比纯 Type I 抑制剂更易获得高亚型选择性（代表药物如伊马替尼 Imatinib）；
  3. **别构抑制剂（Allosteric Inhibitors，Type III / IV）**：完全避开保守的 ATP 催化裂隙，结合于激酶特有的邻近或远端变构口袋，可能提高选择性，仍需跨靶点实验验证；
  4. **共价抑制剂（Covalent Inhibitors）与临床“看门人耐药—共价破局”演进史**：在可逆高选择性识别骨架上安装温和亲电弹头（如丙烯酰胺 Michael 受体），通过 **“第一步高选择性非共价可逆结合定位 ($K_I$) $\longrightarrow$ 第二步邻近效应驱动亲核共价成键 ($k_{\text{inact}}$)”** 两步机制锁定靶酶。以非小细胞肺癌 **EGFR 三代靶向药演进**为例：一代可逆 Type I 喹唑啉抑制剂（吉非替尼/厄洛替尼）对激活突变 `L858R` 疗效卓著，是因为 `L858R` 既稳定活性态又**降低了突变激酶对内源底物 ATP 的亲和力（$K_m(\text{ATP})$ 升高）**；然而治疗约一年后普遍出现看门人残基突变 **`T790M`**——甲硫氨酸大侧链不仅带来局部空间位阻，更致命的是**将突变酶对细胞内高浓度（$1\sim 5\text{ mM}$）ATP 的亲和力重新拉回野生型高水平**，使一代可逆抑制剂在竞争中全面败北！三代抑制剂**奥希替尼（Osimertinib）** 改用氨基嘧啶骨架规避甲硫氨酸冲突，并利用丙烯酰胺弹头与口袋前缘特有的 **`Cys797`** 巯基形成不可逆共价碳硫键，一旦成键便不再受细胞内毫摩尔级 ATP 竞争挤出（后续临床若进一步出现丢失巯基的 `C797S` 突变，则推动研发转向结合变构口袋的第四代别构抑制剂）。

> **【结构药理学深潜：激酶催化裂隙三维解剖（KLIFS 口袋体系）、双疏水脊柱与 Type $\text{I}\sim\text{VI}$ 构象密码】**  
> 深入理解激酶虚拟筛选与构象选择性，必须拆解真核蛋白激酶高度保守的 **双叶催化结构域三维拓扑（Bilobal Fold，KLIFS 统一编码口袋 85 个核心残基）**：  
> - **N 端小叶（N-Lobe）三大调控元件**：① **富含甘氨酸磷酸结合环（P-loop / Gly-rich loop，`GXGXXG`）**：如柔性顶盖夹持 ATP 磷酸尾或芳香配体；② **$\beta3$ 股保守催化赖氨酸（`VAIK` 基序中的 Lys，如 EGFR `Lys745`）**；③ **调控螺旋 $\alpha\text{C}$-Helix（含保守谷氨酸 Glu，如 EGFR `Glu762`）**——当激酶处于催化活性态（**$\alpha\text{C}\text{-in}$**）时，$\beta3\text{-Lys}$ 与 $\alpha\text{C}\text{-Glu}$ 形成核心催化盐桥锚定 $\alpha/\beta$-磷酸；一旦 $\alpha\text{C}$ 螺旋向外摆出（**$\alpha\text{C}\text{-out}$**），盐桥断裂，催化活性立即关闭！  
> - **C 端大叶（C-Lobe）与活化环开关**：包含催化环（`HRD` 基序）及活化环起点的 **`DFG` 三肽开关（Asp–Phe–Gly）**——活性态（**`DFG-in`**）下天冬氨酸 `Asp` 朝向裂隙内配位催化必需的 $\text{Mg}^{2+}$，苯丙氨酸 `Phe` 深埋于疏水核心，与另外 3 个疏水残基共同堆叠成贯通南北叶的 **调控疏水脊柱（Regulatory Spine, R-Spine；另有一条由腺嘌呤环插入补齐的催化脊柱 C-Spine）**；而在非活性 **`DFG-out`** 态下，主链二面角发生约 $180^\circ$ 曲柄翻转（Crankshaft Flip），`Phe` 甩入 ATP 裂隙阻断底物结合，同时在原位腾出一个体积达 $150\sim 250\,\text{\AA}^3$、序列保守度显著更低的 **变构疏水后口袋（Allosteric Back Pocket / BP-II）**！  
> - **看门人残基（Gatekeeper Residue，如 EGFR `Thr790` / ABL1 `Thr315`）与六类抑制剂三维状态矩阵**：看门人侧链大小直接控制配体能否从保守腺嘌呤铰链区穿透进入深层疏水口袋（BP-I）：
>
> | 抑制剂类型 | 靶向激酶构象态（`DFG` / `αC`） | 占据的三维亚口袋（KLIFS 分区） | 动力学与选择性特征及上市标杆药物 |
> | :--- | :---: | :--- | :--- |
> | **Type I** | `DFG-in` / `αC-in`（活性态） | 铰链腺嘌呤区 + 前口袋溶剂通道 | 快结合快解离（短驻留时间 $\tau$），对野生型与活性态均敏感，跨激酶组选择性挑战最大（**吉非替尼、克唑替尼**） |
> | **Type $\text{I}\frac{1}{2}$** | `DFG-in` / **`αC-out`**（半非活性态） | 铰链区 + 穿过多孔看门人撑开 BP-I 顶出 $\alpha\text{C}$ 螺旋 | 无需 DFG 翻转但利用大体积头基推开 $\alpha\text{C}$ 螺旋，显著延长靶上驻留时间 $\tau$（**拉帕替尼 Lapatinib、达拉非尼**） |
> | **Type II** | **`DFG-out`** / `αC-in/out`（非活性态） | 铰链区 + `DFG` 酰胺氢键桥 + 深层变构后口袋 BP-II | 需跨越构象重排能垒（慢 $k_{\text{on}}$、极慢 $k_{\text{off}}$），亚型选择性高；易受稳定活性态突变（如 `KIT D816V`）耐药（**伊马替尼、索拉非尼**） |
> | **Type III** | 紧邻 ATP 袋内侧变构态 | 不接触铰链区，占据 ATP 袋旁侧与活化环间变构腔 | **非 ATP 竞争性**（不受胞内毫摩尔级 ATP 挤压），激酶家族专属性极高（**曲美替尼 Trametinib** 靶向 MEK1/2） |
> | **Type IV** | 远端结构域变构态 | 远离催化裂隙的远端调控口袋（如肉豆蔻酰口袋） | 可与正构 ATP 竞争抑制剂**双药联用封死复合耐药突变**（**阿思尼布 Asciminib** 靶向 BCR-ABL1 肉豆蔻酰腔） |
> | **Type VI** | 共价不可逆 / 可逆共价态 | 铰链定位 + 亲电弹头共价捕获非保守半胱氨酸 | 效价由两步动力学 $k_{\text{inact}}/K_I$ 决定，药效持续至新生蛋白重合成（**奥希替尼** `Cys797`、**伊布替尼** BTK `Cys481`） |
>
> **对虚拟筛选建模的直接启示**：在二维分子指纹模型中，Type I 与 Type II 抑制剂虽测得同一个靶点的 $\text{pIC}_{50}$，实则结合在截然不同的三维口袋构象中！当进入第 9 章三维分子对接与第 16 章口袋条件生成时，若用 `DFG-in` 晶体（如厄洛替尼共晶）做刚性受体去筛 Type II 先导骨架，必然产生 $100\%$ 空间冲撞假阴性——必须按抑制剂结合模式匹配 `DFG-in / αC-out / DFG-out` 受体构象系综！

#### （3）四类受体药物靶点横向对比（包括具有酶活性的RTK）

| 受体靶点超家族 | 亚细胞空间拓扑 | 信号转导物理机制与响应时间尺度 | 典型代表与成药性特征 |
| :--- | :--- | :--- | :--- |
| **配体门控离子通道（LGICs）** | 多亚基跨细胞质膜围成中心离子孔道 | 胞外神经递质结合直接诱导孔道开闭，$\text{Na}^+, \text{K}^+, \text{Ca}^{2+}, \text{Cl}^-$ 顺电化学梯度高速跨膜流动；**毫秒级（ms）极速突触响应** | $\text{GABA}_A$ 受体、烟碱型乙酰胆碱受体、NMDA 受体 |
| **G 蛋白偶联受体（GPCRs）** | 七次跨膜 $\alpha$-螺旋束（**不形成穿膜孔道**） | 胞外配体结合诱导七次跨膜束胞内端构象外移，催化胞内异源三聚体 G 蛋白或招募 $\beta$-Arrestin 触发第二信使级联；**秒至分钟级慢响应** | 肾上腺素受体、多巴胺受体、胰高血糖素样肽-1（GLP-1）受体（占获批药物靶点约 $1/3$） |
| **受体酪氨酸激酶（RTKs / TKLRs）** | 单次跨膜（胞外配体结合域 + 胞内酪氨酸激酶催化域） | 胞外生长因子结合驱动受体同源/异源二聚化与胞内域交叉自磷酸化，激活 RAS-MAPK / PI3K 增殖通路 | **EGFR**、HER2、VEGFR2、MET（功能获得性突变直接驱动恶性肿瘤） |
| **核受体（Nuclear Receptors）** | 驻留细胞核或结合配体后由胞质转位入核 | 疏水小分子跨膜结合配体结合域（LBD），直接作为转录因子结合 DNA 响应元件调控数百个下游靶基因转录；**小时至天级长效响应** | 糖皮质激素受体、雌/雄激素受体（因调控基因面极广，需精细权衡全身代谢与内分泌副作用） |

#### （4）EGFR 靶点活性数据集与公共数据库“表头单位残留陷阱”审计
- **EGFR 肿瘤学临床价值**：表皮生长因子受体（EGFR）的过表达或激酶域激活突变（如 L858R 点突变、19 号外显子缺失）是非小细胞肺癌（NSCLC）、结直肠癌与头颈癌的关键致癌驱动因子。
- **对数效价标度转换**：原始半数抑制浓度 $\text{IC}_{50}$ 横跨纳摩尔至毫摩尔六个数量级，回归建模前统一转换至负常用对数标度：
  $$\text{pIC}_{50} = -\log_{10}\!\left(\frac{\text{IC}_{50}}{1\text{ M}}\right) = 9 - \log_{10}\!\left(\frac{\text{IC}_{50}}{1\text{ nM}}\right)$$
  此时数值紧凑分布在 $[4, 11]$ 区间（**数值越大代表抑制效价越强**），是否改善残差的方差齐性要用拟合后的残差图检验。
- **从原始表到模型输入。** Kinodata/ChEMBL 33 的原始 CSV 有 7,287 行，其中 pIC50、pKi、pKd 各有 6,903、254、130 条。7 条 pIC50 记录缺少 SMILES，移除后得到 7,280 条和 6,896、254、130 的分项计数。`standard_units` 仍写作 nM，不能据此对已取负对数的数值再换算一次。混合建模时将响应称为 pActivity，保留每行终点及测定条件。

---

### 8.1.2 构建端到端 PyTorch 激酶虚拟筛选模型

![图 8.3：构建、训练、评估与部署 PyTorch 分子虚拟筛选模型的六步标准工程闭环](images/book_pdf/p0357_img1_oid10678.png)

> **【图解与核心机制剖析】**  
> 六步标准闭环依次为：**① 数据清洗与三路无泄漏骨架划分** $\rightarrow$ **② 定义 `nn.Module` 网络、损失函数、优化器与学习率调度器** $\rightarrow$ **③ Mini-batch 训练与验证监控循环** $\rightarrow$ **④ 基于验证集的架构与正则化超参迭代** $\rightarrow$ **⑤ 锁定最终超参后在未见骨架留出测试集上执行单次回归与早期富集终评（严禁据测试集反向调参）** $\rightarrow$ **⑥ 状态字典（`state_dict`）序列化与聚焦库推理部署**。

#### （1）PyTorch 张量（`torch.Tensor`）三大核心契约：`shape`、`dtype` 与 `device`
深度学习管线中常见的运行时异常与静默错误涉及张量的**形状（`shape`）、数值精度类型（`dtype`）与计算设备（`device`）**：
1. **为什么标准浮点类型选用 `torch.float32` 而非 `float64`？** 神经网络权重（如 `nn.Linear`）默认初始化为 32 位单精度浮点 `torch.float32`。相比 `float64`，`float32` 显存占用减半（允许成倍扩大 Batch Size），且现代 GPU Tensor Core / 流处理器专为 32 位与 16 位矩阵乘加优化，吞吐量高出一个数量级。若直接将 `int8` 或 `int64` 指纹张量送入 `nn.Linear` 而不转为 `float32`，会立即触发 `RuntimeError: mat1 and mat2 must have the same dtype`。
2. **视图重排与回归标签的广播防坑铁律**：
   - `.view()` 要求目标形状与现有stride兼容（连续张量满足常见情况），而 `.reshape()` 在非连续切片后可安全自动拷贝；
   - **预测与目标形状必须完全一致**；本例均用 `(B,1)`，也可同时squeeze为 `(B,)`！因为网络输出层 `nn.Linear(256, 1)` 输出形状为 `(B, 1)`，若目标张量形状为 `(B,)`，调用 `nn.MSELoss()(outputs, targets)` 会触发灾难性的 NumPy/PyTorch 隐式广播——将其扩展为 `(B, B)` 两两配对差值矩阵，代码静默运行不报错，但模型最终只会退化为输出全库常数均值！
3. **矩阵乘法（`@` / `torch.matmul`）维度对齐**：`(m, k) @ (k, n) -> (m, n)`，内维 $k$ 必须严格相等，输出形状由外维 $(m, n)$ 决定。

```python
import torch

# 张量三元组核查、视图变换与硬件加速矩阵乘法速查验证
x_int = torch.tensor([[1, 2, 3], [4, 5, 6]])           # shape: (2, 3), dtype: torch.int64, device: cpu
x_fp32 = x_int.to(torch.float32)                       # 显式转换为与 nn.Linear 匹配的 float32
x_reshaped = x_fp32.reshape(3, 2)                      # 安全维度重排: (2, 3) -> (3, 2)
x_batched = torch.unsqueeze(x_fp32, dim=0)             # 插入批次维: (2, 3) -> (1, 2, 3)
gram_mat = x_fp32 @ x_fp32.T                           # 矩阵内积: (2, 3) @ (3, 2) -> (2, 2) = [[14., 32.], [32., 77.]]
```

#### （2）Bemis-Murcko 骨架感知划分的两种工业实现与 `int8` 低内存分子数据集
为真实检验模型对全新化学母核（Scaffold Hopping）的外推筛选能力，必须确保**共享同一忽略手性的 Bemis-Murcko 骨架的所有同系物严格锁死在同一数据子集内**。工程上常用两种互补变体：
1. **按骨架簇规模降序的确定性贪心划分（Deterministic Size-Ordered Split）**：将全部独特骨架按所含分子数从大到小排序，优先把成熟大系列填入训练集直至达到目标比例，将所有罕见小骨架与孤立单分子骨架留作测试集——模拟向极端冷门新骨架外推的最严苛场景；
2. **按骨架簇列表随机抽样的三集划分（Grouped Random Scaffold Split）**：在 7,280 个 EGFR 分子中提取出 **2,572 个唯一 Murcko 骨架**（平均每骨架 2.83 个分子），对骨架簇列表随机 80/20 切分后再从训练侧划出验证集，得到**训练集 5,384 例（74.0%，活性率 65.0%）、验证集 599 例（8.2%，活性率 63.8%）、测试集 1,297 例（17.8%，活性率 65.5%）**，三集分布均衡且骨架零重叠。

```python
import os
import math
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def get_compute_device() -> torch.device:
    """跨平台自动探测最优硬件加速器（统一兼容 CUDA / Apple MPS / CPU）"""
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        return torch.device(torch.accelerator.current_accelerator())
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def lock_deterministic_seeds(seed: int = 42) -> None:
    """锁定 Python、NumPy 与 PyTorch/CUDA 全链路随机种子以提高可重复性；不保证跨版本/设备逐位一致"""
    # PYTHONHASHSEED 须在解释器启动前设置；运行中赋值不改变现有哈希种子。
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def scaffold_aware_train_val_test_split(
    smiles_list: list[str],
    activities: list[float],
    test_size: float = 0.20,
    val_size: float = 0.10,
    deterministic_greedy: bool = False,
    seed: int = 42,
):
    """支持『按簇规模降序确定性贪心』与『按骨架簇随机抽样』两种模式的无泄漏 Murcko 骨架划分"""
    if len(smiles_list) != len(activities):
        raise ValueError("结构与活性数组必须等长")
    if not 0 < test_size < 1 or not 0 < val_size < 1:
        raise ValueError("划分比例须在 (0,1)")
    records = [
        (s, float(a), mol)
        for s, a in zip(smiles_list, activities)
        if isinstance(s, str) and s.strip() and (mol := Chem.MolFromSmiles(s)) is not None and not pd.isna(a)
    ]
    if not records or not all(np.isfinite(r[1]) for r in records):
        raise ValueError("有效记录须非空且活性数值有限")

    scaffolds: dict[str, list[int]] = {}
    for idx, (_, _, mol) in enumerate(records):
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scaffolds.setdefault(scaf, []).append(idx)

    if deterministic_greedy:
        ordered_groups = sorted(scaffolds.values(), key=len, reverse=True)
        n_total = len(records)
        n_test = n_total * test_size
        n_val = n_total * (1.0 - test_size) * val_size
        n_train = n_total - n_test - n_val
        train_idx, val_idx, test_idx = [], [], []
        for grp in ordered_groups:
            if len(train_idx) + len(grp) <= n_train:
                train_idx.extend(grp)
            elif len(val_idx) + len(grp) <= n_val:
                val_idx.extend(grp)
            else:
                test_idx.extend(grp)
    else:
        scaffold_groups = list(scaffolds.values())
        tr_val_groups, te_groups = train_test_split(
            scaffold_groups, test_size=test_size, random_state=seed
        )
        if len(tr_val_groups) >= 2:
            tr_groups, va_groups = train_test_split(
                tr_val_groups, test_size=val_size, random_state=seed
            )
        else:
            tr_groups, va_groups = tr_val_groups, []
        train_idx = [i for grp in tr_groups for i in grp]
        val_idx   = [i for grp in va_groups for i in grp]
        test_idx  = [i for grp in te_groups for i in grp]

    if not train_idx or not val_idx or not test_idx:
        raise ValueError("骨架整组分配产生空集合；请调整比例或增加独立骨架")
    # 三路均在骨架簇层级切分，确保 train / val / test 之间严格不存在共享 Murcko 母核泄漏
    tr_s = [records[i][0] for i in train_idx]
    tr_a = [records[i][1] for i in train_idx]
    va_s = [records[i][0] for i in val_idx]
    va_a = [records[i][1] for i in val_idx]
    te_s = [records[i][0] for i in test_idx]
    te_a = [records[i][1] for i in test_idx]
    return tr_s, tr_a, va_s, va_a, te_s, te_a

MORGAN_R3_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)

def smiles_to_int8_ecfp6(smiles: str, fp_size: int = 2048) -> np.ndarray | None:
    """提取 fp_size 维 ECFP6 (Morgan radius=3) 指纹并存入紧凑 int8 数组。"""
    if not isinstance(fp_size, (int, np.integer)) or isinstance(fp_size, bool) or fp_size < 1:
        raise ValueError("fp_size 必须为正整数")
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    arr = np.zeros((fp_size,), dtype=np.int8)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=int(fp_size))
    DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), arr)
    return arr

class KinaseFingerprintDataset(Dataset):
    """遵循 PyTorch Dataset 三大契约 (__init__, __len__, __getitem__) 的低内存分子数据集"""
    def __init__(self, smiles_list: list[str], activities: list[float], fp_size: int = 2048):
        if len(smiles_list) != len(activities):
            raise ValueError("smiles_list 与 activities 长度不一致！")
        self.smiles: list[str] = []
        self.activities: list[float] = []
        self.fingerprints: list[np.ndarray] = []
        for idx, (s, act) in enumerate(zip(smiles_list, activities)):
            fp = smiles_to_int8_ecfp6(s, fp_size)
            if fp is None:
                raise ValueError(f"第 {idx} 条 SMILES 无法解析为合法分子 ({s!r})，拒绝用全零指纹静默填充！")
            self.smiles.append(s)
            if not np.isfinite(float(act)):
                raise ValueError(f"第 {idx} 条活性非有限")
            self.activities.append(float(act))
            self.fingerprints.append(fp)

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # 仅在当前 Mini-batch 被提取时按需转为 float32，并将标量标签包装为 [y] 形状 (1,) 防广播错位
        fp_tensor = torch.tensor(self.fingerprints[idx], dtype=torch.float32)
        y_tensor  = torch.tensor([self.activities[idx]], dtype=torch.float32)
        return fp_tensor, y_tensor
```

> **【`DataLoader` 配置三原则】**  
> 1. **训练打乱（`shuffle=True`）vs. 验证/测试固定（`shuffle=False`）**：每个 Epoch 重新随机洗牌训练样本，防止网络记忆数据录入先后顺序（如同一专利批次连续排列）产生伪梯度相关性；验证与测试阶段保持固定顺序以确保指标确定性。  
> 2. **批量大小（`batch_size=32`）与尾批处理**：若网络包含 `BatchNorm1d` 层，当总样本数除以 `batch_size` 余数为 $1$ 时单样本无法计算批方差会直接抛错，此时应在训练 `DataLoader` 开启 `drop_last=True`。  
> 3. **多进程异步预取（`num_workers`）**：在独立训练脚本中设置 `num_workers=4` 与 `pin_memory=True` 可由多核 CPU 后台异步组装下一批张量并锁页直传 GPU，消除 GPU 等待饥饿。

#### （3）跨骨架测试集回归表现与模型状态字典持久化（Model Persistence）
将三层全连接网络 `KinaseBinderNN`（$2048 \rightarrow 512 \rightarrow 256 \rightarrow 1$）训练 50 个 Epoch 后，在完全未见过的 1,297 个 Murcko 骨架测试分子上取得实测性能：
- **均方误差（MSE）**：`0.9096` | **均方根误差（RMSE）**：`0.9537` $\text{pIC}_{50}$ 单位
- **平均绝对误差（MAE）**：`0.7277` $\text{pIC}_{50}$ 单位 | **决定系数（$R^2$）**：`0.5782`

![图 8.4a：EGFR 激酶测试集预测 pIC50 与实验真实 pIC50 散点相关性图](images/book_pdf/p0372_img1_oid11140.png)

![图 8.4b：EGFR 未见骨架测试集预测值与真实值相关性及回归误差统计](images/repo_figures/figures/ch08/lbvs_scatter.png)

> **【图解与回归向均值收缩效应剖析】**  
> 1. **留出表现**：散点和误差支持该快照上具有一定预测能力，但不能由相关图证明网络识别了铰链药效团。
> 2. **两端向均值收缩（Regression toward the Mean）**：在极弱活性端（真实 $\text{pIC}_{50} < 4$）预测值系统性偏高，而在超高活性端（真实 $\text{pIC}_{50} > 10$）预测值略偏低——这是平方误差损失在尾部稀疏区域与跨骨架外推时的固有统计特征。

- **模型权重安全序列化与跨硬件加载规范**：永远优先保存轻量且与源码目录解耦的**参数状态字典（`model.state_dict()`）**而非整对象 Pickle，并在加载后**第一时间显式调用 `.eval()`** 关闭随机失活：
  ```python
  import io

  # 序列化 state_dict（支持写入内存缓冲或磁盘路径，配合 weights_only=True 安全反序列化）
  buffer = io.BytesIO()
  torch.save(model.state_dict(), buffer)

  buffer.seek(0)
  deployed_model = KinaseBinderNN().to(device)
  deployed_model.load_state_dict(torch.load(buffer, map_location=device, weights_only=True))
  deployed_model.eval()  # 漏调 eval() 会使推理期 Dropout 继续随机丢弃 20% 神经元，导致打分非确定性抖动！
  ```

---

### 8.1.3 虚拟筛选生产部署规程与早期识别评价体系（$\text{EF}_\alpha$ 与 BEDROC）

#### （1）聚焦库（如 Enamine Hinge Binders 库）四步生产筛选规程
1. **适用域重叠检验（AD Check）**：计算待筛聚焦库分子到 EGFR 训练集最近邻的 Tanimoto 相似度并分层评估最近邻距离（二维UMAP覆盖不能作为可靠的AD证明），拦截无预测把握的域外骨架；
2. **已知分子去重（Dereplication）**：基于规范化 SMILES / InChIKey 剔除待筛库中已存在于公开训练集的已知分子，避免重复购买测试；
3. **批量无梯度前向打分**：在 `model.eval()` 与 `torch.no_grad()` 下高速预测全库 $\text{pIC}_{50}$；
4. **Top-$K$ 截断与簇代表优选**：结合 Taylor-Butina 聚类从最高分头部挑选结构多样化的 Top 100 候选分子送入三维结构对接或体外激酶面板验证。

#### （2）早期识别问题（Early Recognition）与富集因子 $\text{EF}(\alpha)$ 严格推导
面对百万级待筛库，湿实验预算往往只能覆盖排名前 $\alpha = 0.5\% \sim 2\%$ 的极窄头部队列。全局 MSE 或 ROC-AUC 对榜单第 10 名与第 50 万名的误差一视同仁，而虚拟筛选唯一关心 **“真正的活性分子是否高度浓缩在榜单最顶端前 $\alpha$ 比例内”**。

设测试库总分子数为 $N$，真实活性分子（如 $\text{pIC}_{50} > 6.3$，约对应 $\text{IC}_{50} < 500\text{ nM}$）总数为 $n$（随机盲筛基础命中率为 $n/N$）。按模型预测值降序截取前 $\alpha \in (0, 1]$ 比例（选中 $N_\alpha = \lceil \alpha N \rceil$ 个分子），其中命中的真实活性分子数为 $n_\alpha$：

1. **富集因子 $\text{EF}(\alpha)$ 定义与总召回率精确换算恒等式**：
   记有限样本实际截断比例为 $\alpha_{\text{eff}} = \frac{N_\alpha}{N} = \frac{\lceil \alpha N \rceil}{N}$（大样本下 $\alpha_{\text{eff}} \approx \alpha$）：
   $$\text{EF}(\alpha) = \frac{\text{HitRate}_{\text{top }\alpha}}{\text{HitRate}_{\text{random}}} = \frac{n_\alpha / N_\alpha}{n / N} = \frac{n_\alpha}{\alpha_{\text{eff}} \cdot n} \approx \frac{n_\alpha}{\alpha \cdot n}$$
   - $\text{EF}(\alpha) = 1.0$ 表示该窗口的命中率等于全库阳性率；随机排序只在期望上满足这一条件；若 $N=1,000, n=100$（基础命中率 $10\%$），在 Top $1\%$（$N_\alpha = 10$ 个分子）中命中 $5$ 个活性分子（窗口内命中率 $50\%$），则 $\text{EF}(1\%) = \frac{5/10}{100/1000} = \mathbf{5.0}$（寻药效率提升 5 倍）。
   - **区分窗口命中率与全库活性总召回率**：前 $N_\alpha$ 个分子找回的全库总活性分子比例精确满足 $\text{Recall}(\alpha) = \frac{n_\alpha}{n} = \alpha_{\text{eff}} \cdot \text{EF}(\alpha) \approx \alpha \cdot \text{EF}(\alpha)$。
2. **有限样本理论最大富集因子 $\text{EF}_{\max}(\alpha)$ 的分段上界严格证明**：
   完美理想排序器将全部 $n$ 个活性分子排在第 $1 \sim n$ 位，此时头部 $N_\alpha = \lceil \alpha N \rceil$ 窗口内最多可容纳 $n_\alpha^{\max} = \min(N_\alpha, n)$ 个活性物，代入精确定义式立得有限样本双区间分段理论上界：
   $$\text{EF}_{\max}(\alpha) = \frac{\min(N_\alpha, n) / N_\alpha}{n / N} = \min\!\left(\frac{N}{N_\alpha},\; \frac{N}{n}\right) \xrightarrow{\alpha N \in \mathbb{Z}^+} \min\!\left(\frac{1}{\alpha},\; \frac{N}{n}\right)$$
   - **当实际截断比例小于全库阳性率（$\alpha_{\text{eff}} \le \frac{n}{N}$，即 $N_\alpha \le n$）时**：头部窗口被 $100\%$ 填满活性分子，上界被**阳性率倒数 $\frac{N}{n}$** 封顶；
   - **当实际截断比例大于全库阳性率（$\alpha_{\text{eff}} > \frac{n}{N}$，即 $N_\alpha > n$）时**：全库活性分子已被悉数捞尽，上界被**实际选中比例倒数 $\frac{N}{N_\alpha} \approx \frac{1}{\alpha}$** 封顶。

#### （3）高阳性基准率锁死 EF 天花板的统计真相剖析
**6.3 这个边界有两个版本。** 文字示例及其公式把 `y >= 6.3` 记为活性，产生下表的配套计算使用 `y > 6.3`。先确定是原始连续读数恰好等于 6.3，还是仅显示时四舍五入到 6.3，再决定是否归入阳性。假设按预测排序后的真值是 `[6.3, 7.0, 5.0, 4.0]`，只买第一个分子，包含等号时富集倍数为 $(1/1)/(2/4)=2$，严格大于时为 0。当前原始表中恰好等于 6.3 的读数为 0 条，所以这两个约定不改变这份数据的历史计数。以下保留出表时的严格大于口径。若混合了不同测定终点，还应记录原始终点类型，以免把所有输入解释成相同实验的效价。

在 EGFR 未见骨架测试集（$N = 1,297$）上以混合终点 $\text{pActivity} > 6.3$ 界定本案例的活性标签，实测富集统计如下：

| 筛选比例 $\alpha$ | 选中分子数 $N_\alpha = \lceil \alpha N \rceil$ | 命中活性分子数 $n_\alpha / n$ | 窗口内实际命中率 | 模型 $\text{EF}(\alpha)$ | 理论极限 $\text{EF}_{\max}(\alpha)$ | 随机基线 $\text{EF}_{\text{rand}}$ | 全库活性总召回率 $\alpha_{\mathrm{eff}} \cdot \text{EF}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$0.5\%$** | 7 | $7 / 849$ | $100.0\%$ | **`1.53`** | **`1.53`** | `1.00` | $0.8\%$ |
| **$1.0\%$** | 13 | $13 / 849$ | $100.0\%$ | **`1.53`** | **`1.53`** | `1.00` | $1.5\%$ |
| **$2.0\%$** | 26 | $26 / 849$ | $100.0\%$ | **`1.53`** | **`1.53`** | `1.00` | $3.1\%$ |
| **$5.0\%$** | 65 | $65 / 849$ | $100.0\%$ | **`1.53`** | **`1.53`** | `1.00` | $7.7\%$ |
| **$10.0\%$** | 130 | $129 / 849$ | $99.2\%$ | `1.52` | `1.53` | `1.00` | $15.2\%$ |
| **$20.0\%$** | 260 | $253 / 849$ | $97.3\%$ | `1.49` | `1.53` | `1.00` | $29.8\%$ |
| **$50.0\%$** | 649 | $605 / 849$ | $93.2\%$ | `1.42` | `1.53` | `1.00` | $71.3\%$ |

> **【科学祛魅：为何 $\text{EF}(0.5\%\sim 5\%) = \text{EF}_{\max} = 1.53$ 并不代表模型已达终极完美？】**  
> 1. **文献发表偏置（Publication Bias）造成的超高阳性基线**：公共医学化学数据库收录的主要是围绕 EGFR 定向合成优化的专利/论文同系物，在 $\text{pIC}_{50} > 6.3$ 标准下，1,297 个测试分子中竟有多达 **849 个活性分子（基础阳性率高达 $\frac{n}{N} = 65.46\%$）**！  
> 2. **上界封顶效应与基准构建规范**：由 $\text{EF}_{\max} = \frac{N}{n} = \frac{1297}{849} = 1.5277 \approx 1.53$ 可知，即便前 65 个分子 100% 全中，富集倍数最高也只能停在 `1.53`。要检验模型在大海捞针场景下的真实早期识别分辨率，需遵循三项严谨准则：① **收紧活性定义至高亲和力纳摩尔区间（如 $\text{pIC}_{50} \ge 8.0$）**；② **优先采用经湿实验确认的无活性负样本库（如 LIT-PCBA 基准）**——若不得已引入理化性质匹配的背景诱饵分子（Property-Matched Decoys，如 DUD-E）将阳性率稀释至 $0.5\% \sim 1\%$，必须明确这些诱饵属于**未经湿实验证伪的假定背景分子（Putative Inactives）**，且可能引入一维理化属性或拓扑类似物偏置（Decoy/Analogue Bias），需用仅含一维描述符的基线模型做对抗核查；③ **联合汇报通过理论极值归一化至 $[0, 1]$ 的指数加权指标 $\text{BEDROC}(\beta)$，并同步注明衰减系数 $\beta$ 与测试集阳性率 $n/N$** （因为不同 $\beta$ 对应的有效头部考察深度截然不同）。

![图 8.5a：EGFR 测试集虚拟筛选累积富集曲线](images/book_pdf/p0378_img1_oid11311.png)

![图 8.5b：带全局 ROC-AUC 与早期截断标注的 EGFR 虚拟筛选富集曲线](images/repo_figures/figures/ch08/enrichment_plot.png)

> **【图解与核心机制剖析】**  
> 横轴为已筛库比例 $\alpha$，纵轴为已找回总活性分子比例 $\frac{n_\alpha}{n}$。红色对角虚线为随机盲筛基线（斜率 $1.0$），黑色点线为理论最优折线（以最大斜率 $N/n = 1.53$ 爬升至拐点 $(0.655, 1.0)$ 后拉平），蓝色实线为 PyTorch MLP 模型表现（$\text{ROC-AUC} = 0.858$），在头部 $0\sim 20\%$ 区间紧贴理论极限折线。

#### （4）连续指数加权早期识别指标：BEDROC 数学原理与完整实现
针对单一 $\text{EF}(\alpha)$ 对窗口内部名次先后不敏感且上界依赖阳性率 $n/N$ 的缺陷，**BEDROC（Boltzmann-Enhanced Discrimination of ROC，Truchon & Bayly 2007）** 对排在第 $r_i \in \{1,\dots,N\}$ 位的活性分子赋予归一化相对排名 $x_i = r_i / N$ 的**玻尔兹曼指数衰减权重 $e^{-\beta x_i}$**（标准取 $\beta = 20.0$，使前 $8\%$ 榜单贡献 $80\%$ 权重；或取 $\beta = 80.5$ 聚焦前 $2\%$），并通过理论极值严格归一化至 $[0, 1]$：

$$\text{RIE}(\beta) = \frac{\frac{1}{n} \sum_{i=1}^{n} e^{-\beta x_i}}{\frac{1}{N} \cdot \frac{1 - e^{-\beta}}{e^{\beta / N} - 1}}, \qquad \text{BEDROC}(\beta) = \frac{\text{RIE}(\beta) - \text{RIE}_{\min}(\beta)}{\text{RIE}_{\max}(\beta) - \text{RIE}_{\min}(\beta)} \in [0, 1]$$

```python
def calculate_enrichment_and_bedroc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    activity_threshold: float = 6.3,
    ef_fractions: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50),
    bedroc_alpha: float = 20.0,
) -> tuple[dict[str, dict[str, float]], float]:
    """同步计算多档位富集因子 EF(alpha)、理论极限 EF_max 与归一化玻尔兹曼早期识别指标 BEDROC"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("标签与预测须为同形有限一维数组")
    if not np.isfinite(bedroc_alpha) or bedroc_alpha <= 0 or any(not 0 < f <= 1 for f in ef_fractions):
        raise ValueError("BEDROC alpha 须有限正数，EF 比例须在 (0,1]")
    y_bin = (y_true > activity_threshold).astype(int)
    order = np.argsort(-np.asarray(y_pred, dtype=float), kind="mergesort")
    y_sorted = y_bin[order]

    n_total = len(y_bin)
    n_actives = int(np.sum(y_bin))
    if n_total == 0 or n_actives == 0 or n_actives == n_total:
        raise ValueError("测试集必须同时包含活性正样本与非活性负样本！")

    base_rate = n_actives / n_total
    ef_table: dict[str, dict[str, float]] = {}
    for frac in ef_fractions:
        n_sel = min(n_total, max(1, math.ceil(n_total * frac)))
        n_hit = int(np.sum(y_sorted[:n_sel]))
        hit_rate = n_hit / n_sel
        ef_table[f"EF_{frac * 100:.1f}%"] = {
            "Model_EF": hit_rate / base_rate,
            "Optimal_EF": min(n_total / n_sel, n_total / n_actives),
            "Actives_Found": float(n_hit),
            "Selected": float(n_sel),
            "Hit_Rate": hit_rate,
            "Recall": n_hit / n_actives,
        }

    # 精确闭式计算 BEDROC(alpha)
    active_ranks = np.nonzero(y_sorted)[0] + 1  # 1-indexed 排名 r_i in {1..N}
    # 同时从各指数中减去最佳首位指数；只用非正指数并以 expm1 稳定小 alpha。
    step = bedroc_alpha / n_total
    best_ranks = np.arange(n_actives)
    best_delta = np.expm1(-step * best_ranks).sum()
    observed_delta = np.expm1(-step * (active_ranks - 1)).sum()
    shift = -bedroc_alpha * (n_total - n_actives) / n_total
    denominator = (n_actives + best_delta) * (-np.expm1(shift))
    bedroc = float(np.clip(1.0 + (observed_delta - best_delta) / denominator, 0.0, 1.0))
    return ef_table, bedroc
```

---

> **数据终点、划分比例与排序评估契约**：  
> 1. **混合终点与历史快照说明**：上述 7,280 条 EGFR 基准快照混有 $\text{pIC}_{50}$、$\text{p}K_i$ 与 $\text{p}K_d$，直接合并建模时应规范表述为 `pActivity` 模型（注意 $\text{IC}_{50}$、$K_i$ 与 $K_d$ 在不同 ATP/底物浓度及抑制机制下不可直接互换，且数值落在 $[0, 15]$ 仅能作为量级异常初筛而非单位已正确转换的充分证明）。本节散点图与富集统计对应上述混合快照的历史训练结果；若改为严格锁定单一终点、隔离不等号删失读数并重做实体去重划分，样本规模与评估数值将相应改变。  
> 2. **骨架划分比例与立体归并契约**：`scaffold_aware_train_val_test_split` 中的 `val_size` 为扣除 `test_size` 后的条件划分比例（如 `test_size=0.20, val_size=0.10` 对应目标占比 $72\% / 8\% / 20\%$）；且因特征端采用忽略手性的平面指纹，同平面骨架的立体异构体统一归入同一骨架桶以防相同指纹跨集泄漏（无环分子共用的空骨架桶与标准化重复实体仍须单独审计）。  
> 3. **排序平局与阳性率依赖**：`calculate_enrichment_and_bedroc` 采用稳定归并排序保持平局分子的原顺序；当离散或截断预测产生大量并列分数时，应补充报告期望平局富集或随机打破平局区间。此外，$\text{BEDROC}(\beta)$ 虽归一化至 $[0, 1]$，其统计分布仍受测试集阳性率与衰减参数 $\beta$ 影响，跨不同阳性率基准横向对比时须同步披露 $(N, n, \beta)$，且活性判定阈值应在评估前预先锁定、不得根据评估表现事后回调。

## 8.2 第一性原理拆解：神经网络数学机制与 PyTorch 底层原理

### 8.2.1 作为有向计算图的机器学习模型：Autograd 与链式法则反向传播

#### （1）计算图（Computational Graphs）的三类节点原语
**计算图**将任意复合数学函数表示为**有向无环图（DAG）**：有向边传递张量数据，节点分为三类——**输入特征节点**（$\mathbf{x}$，无需梯度 `requires_grad=False`）、**可学习参数节点**（$\mathbf{w}, b$，开启梯度追踪 `requires_grad=True`）以及**初等运算节点**（乘加、非线性激活、标量损失）。

![图 8.6：双特征输入经复合函数映射产生输出的抽象计算图](images/book_pdf/p0379_img1_oid11352.png)

![图 8.7：二分类逻辑回归的原子级展开计算图（从输入 x、权重 w 与偏置 b 到概率预测 a 及交叉熵损失 L）](images/book_pdf/p0380_img1_oid11375.png)

> **【图解与核心机制剖析】**  
> 从左向右依次求值生成预测误差 $L(a, y)$ 的过程为**前向传播（Forward Pass）**；从右端标量损失 $\frac{\partial L}{\partial L} = 1$ 出发逆向应用链式法则求取所有参数偏导数的过程为**反向传播（Backward Pass）**。

#### （2）PyTorch 动态图（Autograd）与三特征逻辑回归逐节点手算验证
- **反向模式自动微分的计算复杂度奇迹**：对于含 $P = 1,180,673$ 个参数的 `KinaseBinderNN`，若用有限差分逐参数微扰求导，每步迭代需做 **118 万次前向传播**；而反向模式自动微分沿计算图从右向左共享中间导数，**仅需 1 次前向传播 + 1 次反向传播（总算力约等于 2–3 次前向传播）** 即可精确算出损失对全部百万参数的梯度！

![图 8.8：前向传播累积预测误差与反向传播沿链式法则逆向分配各参数误差梯度](images/book_pdf/p0382_img1_oid11408.png)

下面对三特征逻辑回归计算图执行**完整符号求导 + 四位有效数字手算验证**，与 PyTorch `Autograd` 输出逐项对齐：

```python
import torch
import torch.nn.functional as F

x = torch.tensor([1.0, 2.0, 3.0])                      # 输入分子特征 (requires_grad=False)
w = torch.tensor([0.1, 0.2, 0.3], requires_grad=True)  # 可训练权重节点
b = torch.tensor(0.1, requires_grad=True)              # 可训练偏置节点

# 1. 前向传播：动态构建有向计算图并挂载 grad_fn
z = torch.sum(x * w) + b                               # 线性加权和 z = 1.5000
a = torch.sigmoid(z)                                   # Sigmoid 激活概率 a = 0.8176
target = torch.tensor(1.0)                             # 真实标签 y = 1
loss = F.binary_cross_entropy(a, target)               # 标量交叉熵损失 L = 0.2014

# 2. 反向传播：沿图逆向链式求导并写入叶节点 .grad
loss.backward()
# 精确输出: w.grad = tensor([-0.1824, -0.3649, -0.5473]), b.grad = tensor(-0.1824)
```

> **【逐节点微积分链式法则手算推演】**  
> 1. **前向求值**：
>    $$z = 0.1(1.0) + 0.2(2.0) + 0.3(3.0) + 0.1 = 1.5, \quad a = \sigma(1.5) = \frac{1}{1 + e^{-1.5}} \approx 0.817574, \quad L = -\ln(0.817574) \approx 0.201413$$
> 2. **逆向链式求导**：
>    - 损失对概率输出 $a$ 的导数：$\frac{\partial L}{\partial a} = \frac{a - y}{a(1 - a)} = -\frac{1}{0.817574} \approx -1.223130$；
>    - 乘以 Sigmoid 局部导数 $\frac{\partial a}{\partial z} = a(1 - a)$，分母完美相消：
>      $$\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a}\cdot\frac{\partial a}{\partial z} = a - y = 0.817574 - 1.0 = -0.182426$$
>    - 乘以仿射节点局部导数 $\frac{\partial z}{\partial w_i} = x_i$、$\frac{\partial z}{\partial b} = 1$：
>      $$\nabla_{\mathbf{w}} L = (a - y)\mathbf{x} = -0.182426 \times \begin{bmatrix}1.0 \\ 2.0 \\ 3.0\end{bmatrix} = \begin{bmatrix}-0.1824 \\ -0.3649 \\ -0.5473\end{bmatrix}, \qquad \frac{\partial L}{\partial b} = -0.1824$$
>    梯度全为负值，执行梯度下降 $w_i \leftarrow w_i - \eta \frac{\partial L}{\partial w_i}$ 时自动上调权重使下一轮预测概率更趋近真值 $1.0$。

#### （3）单神经元超平面局限与仿射坍缩定理证明

![图 8.9：推广至任意 N 维输入的简化人工神经元计算图（统一涵盖线性回归、逻辑回归与感知机）](images/book_pdf/p0384_img1_oid11462.png)

1. **为什么包裹了非线性 Sigmoid 的单个神经元决策边界依然严格平直？** 因为单调函数满足 $\sigma(z) = 0.5 \iff z = \mathbf{w}^\top\mathbf{x} + b = 0$，其在 $\mathbb{R}^N$ 特征空间中定义的分界面仍是**平坦线性超平面**，无法拟合异或（XOR）或非线性药效团协同交互。
2. **仿射坍缩定理（为何深层堆叠必须插入非线性激活函数）**：若多层网络隐藏层采用线性恒等激活 $\phi(\mathbf{z}) = \mathbf{z}$，则任意多层堆叠：
   $$\mathbf{y} = \mathbf{W}^{(2)}\bigl(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}\bigr) + \mathbf{b}^{(2)} = \underbrace{\bigl(\mathbf{W}^{(2)}\mathbf{W}^{(1)}\bigr)}_{\widetilde{\mathbf{W}}} \mathbf{x} + \underbrace{\bigl(\mathbf{W}^{(2)}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}\bigr)}_{\widetilde{\mathbf{b}}}$$
   严格等价于单层线性变换！唯有在每层仿射变换后复合**非线性激活函数 $\phi(\cdot)$**，多层全连接前馈网络（图 8.10）才能获得通用函数逼近能力（Universal Approximation）：

![图 8.10：具有可调深度（隐藏层数）与宽度（每层神经元数）的多层全连接前馈神经网络架构](images/book_pdf/p0386_img1_oid11483.png)

---

### 8.2.2 架构细节深潜：百万参数账本、Xavier/He 初始化、激活函数谱系与 Inverted Dropout

#### （1）`KinaseBinderNN`（$2048 \to 512 \to 256 \to 1$）的参数矩阵几何与逐层参数核算
`nn.Linear(d_in, d_out)` 内部存储转置权重 $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 与偏置 $\mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$，计算 $\mathbf{Z} = \mathbf{X}\mathbf{W}^\top + \mathbf{b}$：
- **`fc1`（$2048 \to 512$）**：$2048 \times 512 + 512 = \mathbf{1,049,088}$（占全网总参数量的 **$88.85\%$**！高维指纹首层极高的参数密度正是需要强力正则化的根源）；
- **`fc2`（$512 \to 256$）**：$512 \times 256 + 256 = \mathbf{131,328}$；
- **`fc3`（$256 \to 1$）**：$256 \times 1 + 1 = \mathbf{257}$（回归输出层保持无界线性，严禁附加 ReLU 或 Sigmoid 截断）；
- **全网可训练参数总计**：$\mathbf{1,180,673}$。

#### （2）打破对称性（Symmetry Breaking）与方差守恒初始化（Xavier vs. He）
1. **严禁全零或等常数初始化**：若同层所有神经元初始权重全为 $0$，前向输出与反向梯度完全同质对称，512 个神经元将永久退化为单一重复单元。
2. **抑制跨层雅可比连乘引发的梯度消失与梯度爆炸**：第 1 层梯度正比于 $\prod_{l=2}^L \text{diag}(\phi'(\mathbf{z}^{(l-1)})){\mathbf{W}^{(l)}}^\top$。为使前向激活方差与反向梯度方差跨层守恒（设扇入为 $n_{\text{in}}$、扇出为 $n_{\text{out}}$）：
   - **Xavier / Glorot 初始化**（匹配 **Sigmoid / Tanh** 零对称线性区）：$\text{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$；
   - **He / Kaiming 初始化**（匹配 **ReLU**；LeakyReLU斜率a时fan-in方差取2/[(1+a²)n_in]）：在对称输入等近似下ReLU将二阶矩减半（非严格中心化方差折半），取 $\text{Var}(W) = \frac{2}{n_{\text{in}}}$。

#### （3）激活函数全景谱系与导数动力学对比

![图 8.11a：四大基础激活函数几何形态对比（Sigmoid、Tanh、ReLU 与 Step 阶跃函数）](images/book_pdf/p0392_img1_oid11656.png)

![图 8.11b：带解析表达式标注的四大激活函数曲线对比](images/repo_figures/figures/ch08/activation_functions.png)

| 激活函数 | 数学定义 $\phi(x)$ | 一阶导数 $\phi'(x)$ 与范围 | 梯度动力学特性与现代架构定位 |
| :--- | :--- | :--- | :--- |
| **Step（阶跃）** | $\mathbb{I}(x \ge 0) - \mathbb{I}(x < 0)$ | 除原点不可导外处处为 $0$ | 无法传递梯度，仅用于早期感知机 |
| **Sigmoid** | $(1 + e^{-x})^{-1}$ | $\sigma(x)(1-\sigma(x)) \in (0, 0.25]$ | 最大导数仅 $0.25$，连乘数层即引发严重**梯度消失**；仅作二分类输出或门控 |
| **Tanh** | $\frac{e^x - e^{-x}}{e^x + e^{-x}}$ | $1 - \tanh^2(x) \in (0, 1]$ | 值域关于原点奇对称（注：经任意权重输入后隐藏层实际激活均值仍未必为零），两端 $\lvert x\rvert>3$ 依然存在导数饱和 |
| **ReLU** | $\max(0, x)$ | $\mathbb{I}(x > 0) \in \{0, 1\}$ | 正半轴导数为1可缓解饱和，但不消除整网梯度消失/爆炸；大负偏置下存在 **Dying ReLU 永久静默** |
| **LeakyReLU** | $\max(\alpha x, x)\;(\alpha=0.01)$ | $x>0$ 为 $1$，$x<0$ 为 $\alpha$ | 负半轴保留微弱泄漏梯度，缓解负半轴梯度为零的问题 |
| **ELU** | $x>0: x;\; x\le 0: \alpha(e^x-1)$ | $x>0$ 为 $1$，$x\le 0$ 为 $\alpha e^x$（仅 $\alpha=1$ 时原点一阶连续） | 推动激活均值趋近 $0$，减少偏移 |
| **GELU** | $x\Phi(x) = \frac{1}{2}x[1+\text{erf}(x/\sqrt{2})]$ | $\Phi(x) + x\phi_{\mathcal{N}}(x)$ | 原点平滑非单调可微，现代分子/蛋白质 **Transformer 标配**（或升级为 SwiGLU） |

#### （4）Inverted Dropout 期望守恒证明与 Batch Normalization

![图 8.12：训练期间 Dropout 随机屏蔽部分隐藏神经元以消除特征共适应并形成隐式指数级子网集成](images/book_pdf/p0394_img1_oid11714.png)

> **【Inverted Dropout 训练期缩放补偿 $\frac{1}{1-p}$ 的数学证明】**  
> 设丢弃概率为 $p \in [0, 1)$，保留掩码 $m_j \sim \text{Bernoulli}(1 - p)$。为了在推理期（`model.eval()`）完全关闭丢弃、动用 $100\%$ 神经元的同时无需修改任何权重尺度，PyTorch 在**训练期**直接将存活神经元激活值放大 $\frac{1}{1-p}$ 倍：
> $$\tilde{\mathbf{h}}_{\text{train}} = \frac{\mathbf{m} \odot \mathbf{h}}{1 - p} \implies \mathbb{E}[\tilde{h}_{j,\text{train}}] = (1 - p)\cdot\frac{h_j}{1 - p} + p\cdot 0 = h_j = \tilde{h}_{j,\text{eval}}$$
> 对固定的上一层激活输入 $\mathbf{h}$，反向缩放 $\frac{1}{1-p}$ 严格保持该层输出对随机掩码的条件期望守恒；注意穿过后续非线性层（如 $\text{ReLU}(\mathbf{W}\tilde{\mathbf{h}} + \mathbf{b})$）后，由于非线性算子与期望不可交换（Jensen 不等式：凸函数 $\mathbb{E}[\text{ReLU}(Z)] \ge \text{ReLU}(\mathbb{E}[Z])$），整网随机前向均值与确定性 `eval()` 输出仍存在微小高阶矩差异。
>
> **【深度对比：批归一化（BatchNorm）vs. 层归一化（LayerNorm）在分子与蛋白质网络中的选型准则】**  
> 设隐藏层小批量激活张量为 $\mathbf{Z} \in \mathbb{R}^{B \times D}$（$B$ 为批大小，$D$ 为隐藏特征维数）：  
> 1. **批归一化（`nn.BatchNorm1d(D)`）**：对每个特征通道 $j \in \{1,\dots,D\}$ **沿批次样本轴 $B$** 统计均值 $\mu_{\mathcal{B}, j} = \frac{1}{B}\sum_{b=1}^B Z_{b,j}$ 与方差 $\sigma_{\mathcal{B}, j}^2$，执行 $\hat{Z}_{b,j} = \gamma_j \frac{Z_{b,j} - \mu_{\mathcal{B},j}}{\sqrt{\sigma_{\mathcal{B},j}^2 + \epsilon}} + \beta_j$；训练期同时用指数移动平均（EMA）维护全局 `running_mean` 与 `running_var` 供 `model.eval()` 单分子推理使用。**制药场景隐患**：① 小批量（如大模型显存受限 $B \le 8$）下批统计量噪声极大；② 在**骨架划分（Scaffold Split）或主动学习迭代分布偏移**下，测试集全新母核的隐藏层激活分布往往偏离训练集历史 EMA 统计量，且与 Dropout 混用还会引入训练期（含掩码方差）与推理期（无掩码方差）的方差失配（Li et al., 2019）；  
> 2. **层归一化（`nn.LayerNorm(D)`）**：对每个独立样本（或蛋白质残基词元）$b$ **沿隐藏通道轴 $D$** 统计自身均值 $\mu_{b,\cdot} = \frac{1}{D}\sum_{j=1}^D Z_{b,j}$ 与方差 $\sigma_{b,\cdot}^2$。由于**完全不依赖批内其他分子且训练期与推理期计算图 100% 一致**，`LayerNorm`（或去中心化的 `RMSNorm`）已成为分子图神经网络、序列生成模型与蛋白质结构预测 Transformer 的绝对主流标配。

---

### 8.2.3 训练动力学：优化器演进（SGD $\to$ Momentum $\to$ RMSprop $\to$ Adam）、早停与尾批偏差修正

#### （1）自适应矩估计（Adam）完整数学演化方程
记第 $t$ 步随机梯度为 $g_t = \nabla_\theta L(\theta_{t-1})$：
1. **SGD**：$\theta_t = \theta_{t-1} - \eta g_t$（全局单一学习率，在病态狭长曲率峡谷中剧烈横跳震荡）；
2. **Momentum（一阶动量惯性）**：$m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t,\; \theta_t = \theta_{t-1} - \eta m_t$（抵消正负交替震荡，沿一致下降方向加速）；
3. **RMSprop（二阶梯度平方自适应步长）**：$v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2,\; \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{v_t + \epsilon}}g_t$（压制高频抖动参数步长，放大稀疏低频指纹比特的有效学习步长）；
4. **Adam（融合一阶动量 + 二阶原始矩缩放 + 零初值冷启动偏差校正）**：
   $$\begin{aligned}
   m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t, & \hat{m}_t &= \frac{m_t}{1 - \beta_1^t} \\
   v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, & \hat{v}_t &= \frac{v_t}{1 - \beta_2^t} \\
   \theta_t &= \theta_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t & (\beta_1 = 0.9,\; \beta_2 = 0.999,\; \epsilon = 10^{-8})
   \end{aligned}$$
5. **从耦合 $L_2$ 正则到解耦权重衰减（`Adam` vs. `AdamW`）的关键数学辨析**：
   在标准 SGD 中，向损失函数添加 $\frac{\lambda}{2}\|\theta\|_2^2$（使梯度变为 $g_t^{\text{reg}} = g_t + \lambda\theta_{t-1}$）与直接对参数施加乘性收缩 $\theta_t = (1 - \eta\lambda)\theta_{t-1} - \eta g_t$ 完全等价（令 $\lambda' = \lambda$）。**但在自适应步长优化器 `Adam` 中，二者截然不等价！** 若将 $g_t + \lambda\theta_{t-1}$ 直接塞入 `Adam`（即 `torch.optim.Adam(..., weight_decay=lambda)`），正则项会被一并卷入一阶动量 $\hat{m}_t$ 与二阶平方累积 $\hat{v}_t$，导致参数实际承受的衰减量变为 $\frac{\eta\lambda}{\sqrt{\hat{v}_t} + \epsilon}\theta_{t-1}$——历史梯度幅度大的高频指纹权重因 $\sqrt{\hat{v}_t}$ 巨大反而几乎不受权重衰减约束，而低频特征被过度压缩！ **`AdamW`（Loshchilov & Hutter, 2019）** 将权重衰减从梯度矩估计中彻底解耦，仅用纯任务梯度 $g_t$ 计算 $\hat{m}_t, \hat{v}_t$，并在更新步直接施加各向同性比例收缩：
   $$\theta_t = (1 - \eta\lambda)\theta_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon}\hat{m}_t$$
   这一解耦恢复了权重衰减系数 $\lambda$ 与学习率调度的正交性，在深层分子 MLP、图神经网络与蛋白质语言模型预训练中具有显著更稳健的泛化表现。

#### （2）集成最优检查点恢复（Best-Checkpoint Selection）与精确样本加权损失的生产级训练/评估实现

```python
class KinaseBinderNN(nn.Module):
    """三层全连接激酶结合亲和力 (pIC50) 回归网络：2048 -> 512 -> 256 -> 1"""
    def __init__(self, input_size: int = 2048, hidden1: int = 512, hidden2: int = 256, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        return self.fc3(x)  # 无界线性回归头

def train_kinase_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    num_epochs: int = 50,
):
    """包含黄金五步更新、精确样本数加权损失、平台学习率折半与最佳验证权重快照恢复的训练引擎；固定跑完num_epochs，不提前终止"""
    if num_epochs < 1 or len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError("训练轮数须为正，训练和验证加载器须非空")
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(num_epochs):
        # 阶段 1：训练态（激活 Inverted Dropout）
        model.train()
        tr_sum_sq, n_tr = 0.0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()               # 1. 清零上一批残留梯度
            outputs = model(inputs)             # 2. 前向传播
            if outputs.shape != targets.shape:
                raise ValueError("预测与目标形状不一致，拒绝 MSE 广播")
            loss = criterion(outputs, targets)  # 3. 计算批均方误差
            if not torch.isfinite(loss):
                raise ValueError("训练损失非有限，请检查输入与优化设置")
            loss.backward()                     # 4. 反向传播求梯度
            optimizer.step()                    # 5. 优化器更新参数

            bs = inputs.size(0)
            tr_sum_sq += loss.item() * bs       # .item() 剥离计算图防显存泄漏；乘以 bs 消除尾批不等大偏差！
            n_tr += bs
        train_losses.append(tr_sum_sq / n_tr)

        # 阶段 2：验证态（关闭 Dropout 且禁用 Autograd 省显存）
        model.eval()
        va_sum_sq, n_va = 0.0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                bs = inputs.size(0)
                outputs = model(inputs)
                if outputs.shape != targets.shape:
                    raise ValueError("验证预测与目标形状不一致")
                val_batch_loss = criterion(outputs, targets)
                if not torch.isfinite(val_batch_loss):
                    raise ValueError("验证损失非有限")
                va_sum_sq += val_batch_loss.item() * bs
                n_va += bs
        val_mse = va_sum_sq / n_va
        val_losses.append(val_mse)

        # 阶段 3：动态学习率调度与最优快照保存（Best-Checkpoint Selection；此循环没有早停break）
        scheduler.step(val_mse)
        if val_mse < best_val_loss:
            best_val_loss = val_mse
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return train_losses, val_losses, best_val_loss

def evaluate_kinase_regressor(model: nn.Module, test_loader: DataLoader, device: torch.device):
    """在测试集上安全收集跨设备预测值并核算精确 MSE / RMSE / MAE / R^2"""
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs.to(device))
            preds.extend(outputs.cpu().numpy().ravel())
            trues.extend(targets.detach().cpu().numpy().ravel())

    preds_arr = np.asarray(preds, dtype=float)
    trues_arr = np.asarray(trues, dtype=float)
    mse = float(mean_squared_error(trues_arr, preds_arr))
    std_p, std_t = float(np.std(preds_arr)), float(np.std(trues_arr))
    pearson_r2 = float(np.corrcoef(preds_arr, trues_arr)[0, 1] ** 2) if (std_p > 0 and std_t > 0) else float("nan")
    return preds_arr, trues_arr, {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": float(mean_absolute_error(trues_arr, preds_arr)),
        # 严格区分回归决定系数 R^2 = 1 - SSE/SST（对平移/尺度偏置敏感）与皮尔逊相关平方 r^2（忽略仿射偏置）
        "r2": float(r2_score(trues_arr, preds_arr)),
        "pearson_r2": pearson_r2,
    }
```

> **【PyTorch 训练循环四大致命工程陷阱复盘】**  
> 1. **漏调 `optimizer.zero_grad()`**：`.backward()` 默认将梯度累加（`+=`）至 `.grad`，漏清零会导致历史批次梯度污染当前更新方向；  
> 2. **日志累加写成 `running_loss += loss`（漏写 `.item()`）**：整条计算图被列表强引用驻留显存，数个 Epoch 内即引发显存溢出（OOM）；  
> 3. **CUDA 张量直接 `.numpy()`（漏写 `.cpu()`）**：GPU 显存张量无法直转宿主机 NumPy 数组，必须先 `.detach().cpu().numpy()`；  
> 4. **尾批样本数不等引发的均值微小偏差**：当 $N = 1,297$ 按 `batch_size=32` 切分时，第 41 个尾批仅含 $17$ 个分子；若简单计算 `total_batch_loss / len(loader)`，尾批单样本权重（$\frac{1}{41\times 17}$）会被放大近一倍。上方实现通过乘回当前批大小 `loss.item() * inputs.size(0)` 再除以总样本数，验证期固定模型时等于全样本MSE（浮点舍入除外）；训练日志混合了不同更新时刻及Dropout掩码，不能等同于最终模型全训练集MSE。

#### （3）训练与验证损失曲线诊断

![图 8.13a：50 个 Epoch 内训练集 MSE 损失与验证集 MSE 损失的收敛与泛化鸿沟演化](images/book_pdf/p0399_img1_oid11875.png)

![图 8.13b：带轮次数据点标记的 50 Epoch 训练/验证 MSE 损失曲线](images/repo_figures/figures/ch08/loss_curves.png)

> **【图解与损失动力学四阶段诊断】**  
> 1. **快速主信号捕获期（Epoch 1–10）**：首轮训练 MSE 从随机初值 `3.70` 骤降至 `1.04`，验证 MSE 落入 `0.75~0.85`，主导铰链区药效团比特迅速收敛；  
> 2. **泛化鸿沟张开（Epoch 10–25）**：蓝色训练损失一路下探至 `0.23`，而红色验证损失在 `0.67` 附近触底横盘，约 `0.44` MSE 的泛化间隙提示百万参数 MLP 在有限骨架上开始记忆训练噪声；  
> 3. **学习率折半平滑期（Epoch 25–50）**：验证损失连续 5 轮未创新低触发 `ReduceLROnPlateau` 连续折半学习率，曲线高频抖动消失、平稳收敛；  
> 4. **正则化升级路线**：通过早停恢复第 25 轮前后的最优验证快照、配合 `weight_decay=1e-4`、调高 Dropout，或升级为直接操作分子图的图神经网络与融合三维口袋几何的结构基方法，可进一步收窄泛化鸿沟。

#### （4）进阶深潜：异方差高斯似然损失与“偶然噪声 vs. 认知不确定性”正交分解
在多源公共激酶活性库（如混合高精等温滴定、11 点剂量曲线与粗放高通量筛选读数的 ChEMBL 聚合表）上训练回归网络时，标准均方误差 `nn.MSELoss` 隐含了一个在生物测定中往往不成立的强假设——**所有分子与化学系列的测定噪声方差恒定相等（同方差性 Homoscedasticity，$\sigma_i \equiv \sigma$）**。一旦数据集中混入少量跨实验室离群噪声点，二次惩罚 $(y_i - \hat{y}_i)^2$ 会产生剧烈梯度拽偏整网权重。现代深度分子属性预测提供两条互补升级路径：

1. **抗离群稳健回归损失（`nn.HuberLoss(delta=1.0)`）**：对 $|\hat{y} - y| \le \delta$ 采用平滑二次损失维持收敛精度，对 $|\hat{y} - y| > \delta$ 自动切换为有界常梯度 $\pm\delta$ 的线性损失，抑制跨库录入错误异常值冲击。
2. **异方差高斯负对数似然（Heteroscedastic Gaussian NLL，Kendall & Gal 2017）与双类不确定性精确分解**：
   令神经网络末端双头同步输出预测均值 $\mu_\theta(\mathbf{x})$ 与样本专属**对数噪声方差** $s_\theta(\mathbf{x}) \triangleq \ln \sigma_{\text{alea}}^2(\mathbf{x})$（输出无界实数 $s_\theta$ 再取指数可天然保证方差 $\sigma_{\text{alea}}^2 = e^{s_\theta} > 0$ 且避免边界除零奇点）。由独立异方差高斯观测模型 $p(y \mid \mathbf{x}, \theta) = \mathcal{N}\big(y;\, \mu_\theta(\mathbf{x}),\, e^{s_\theta(\mathbf{x})}\big)$ 导出单样本负对数似然损失（省去常数 $\frac{1}{2}\ln(2\pi)$）：
   $$\mathcal{L}_{\text{Het-NLL}}(\theta; \mathbf{x}, y) = \frac{1}{2}\exp\!\big(-s_\theta(\mathbf{x})\big)\big(y - \mu_\theta(\mathbf{x})\big)^2 + \frac{1}{2}s_\theta(\mathbf{x})$$
   - **自动噪声衰减与防作弊平衡**：第一项中 $\exp(-s_\theta) = 1/\sigma_{\text{alea}}^2$ 充当**自适应损失衰减权重**——对于实验测定复现性差的高噪声化学子空间，网络可通过适度调高 $s_\theta(\mathbf{x})$ 降低异常残差对主干权重的破坏；而第二项 $+\frac{1}{2}s_\theta(\mathbf{x})$ 则充当**方差膨胀惩罚项**，阻止网络将所有样本的 $s_\theta \to +\infty$ 偷懒刷零第一项！
   - **结合 $M$ 成员深度集成（Deep Ensemble）的全预测方差全期望定律（Law of Total Variance）正交分解**：用不同随机种子独立训练 $M$ 个异方差网络 $\{(\mu_{\theta_m}, \sigma_{\text{alea},\theta_m}^2)\}_{m=1}^M$，记集成均值 $\bar{\mu}(\mathbf{x}) = \frac{1}{M}\sum_{m=1}^M \mu_{\theta_m}(\mathbf{x})$，则总预测方差严格分解为两项物理意义截然不同的分量：
     $$\operatorname{Var}_{\text{total}}(Y \mid \mathbf{x}) = \underbrace{\frac{1}{M}\sum_{m=1}^{M} \sigma_{\text{alea}, \theta_m}^2(\mathbf{x})}_{\substack{\textbf{偶然不确定性 (Aleatoric / Data Noise)} \\ \text{源于湿实验协议与多构象固有随机性，加数据不可消除}}} + \underbrace{\frac{1}{M}\sum_{m=1}^{M} \big(\mu_{\theta_m}(\mathbf{x}) - \bar{\mu}(\mathbf{x})\big)^2}_{\substack{\textbf{认知不确定性 (Epistemic / Model Ignorance)} \\ \text{源于新母核训练样本匮乏，随补充该区湿实验数据而收敛归零}}}$$
   **这一分解正是衔接下一章（第 9 章主动学习与贝叶斯优化）的关键数理枢纽**：在主动学习挑选下一批待测分子时，采集函数的探索奖励项**应当只由可被新实验消除的认知不确定性 $\sigma_{\text{epistemic}}(\mathbf{x})$ 驱动**，绝不能把不可消除的实验测定底噪 $\sigma_{\text{aleatoric}}(\mathbf{x})$ 误当作高信息增益探索目标！

```python
import torch
import torch.nn as nn

class HeteroscedasticKinaseMLP(nn.Module):
    """同步预测 pActivity 均值与样本级对数偶然方差的双头深度网络（衔接主动学习不确定性解耦）"""
    def __init__(self, input_dim: int = 2048, hidden1: int = 512, hidden2: int = 256, dropout: float = 0.2):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Dropout(dropout),
        )
        self.mean_head = nn.Linear(hidden2, 1)
        self.logvar_head = nn.Linear(hidden2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        mu = self.mean_head(h)
        # 限制对数方差范围 [-10, 6] 防止早期随机初始化触发 exp(-logvar) 浮点溢出
        log_var = self.logvar_head(h).clamp(min=-10.0, max=6.0)
        return mu, log_var

def heteroscedastic_gaussian_nll(mu: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """异方差高斯负对数似然损失：0.5 * exp(-s) * (y - mu)^2 + 0.5 * s"""
    if mu.shape != target.shape or log_var.shape != target.shape:
        raise ValueError("mu、log_var 与 target 形状必须严格一致 (B, 1)")
    inv_var = torch.exp(-log_var)
    return torch.mean(0.5 * inv_var * (target - mu).pow(2) + 0.5 * log_var)

@torch.no_grad()
def decompose_ensemble_uncertainties(
    ensemble: list[HeteroscedasticKinaseMLP], x_batch: torch.Tensor
) -> dict[str, torch.Tensor]:
    """基于全方差定律将深度集成预测精确分解为偶然方差 (Aleatoric) 与认知方差 (Epistemic)"""
    if not ensemble:
        raise ValueError("集成模型列表不可为空")
    mus, alea_vars = [], []
    for member in ensemble:
        member.eval()
        mu_m, logvar_m = member(x_batch)
        mus.append(mu_m.squeeze(-1))
        alea_vars.append(torch.exp(logvar_m).squeeze(-1))
    mu_stack = torch.stack(mus, dim=0)           # (M, B)
    alea_stack = torch.stack(alea_vars, dim=0)   # (M, B)
    pred_mean = mu_stack.mean(dim=0)
    aleatoric_var = alea_stack.mean(dim=0)
    epistemic_var = ((mu_stack - pred_mean.unsqueeze(0)) ** 2).mean(dim=0)
    return {
        "mean": pred_mean,
        "aleatoric_std": aleatoric_var.sqrt(),
        "epistemic_std": epistemic_var.sqrt(),
        "total_std": (aleatoric_var + epistemic_var).sqrt(),
    }
```

---

## 本章核心知识全景复盘与工程 Checklist

### 1. 分子深度学习与激酶虚拟筛选速查矩阵
| 核心维度 | 关键方法 / 概念 | 数学公式与工程核心判据 |
| :--- | :--- | :--- |
| **靶点与数据审计** | EGFR与负对数活性 | 核验原始记录、终点、关系符、单位及转换链；值域只作异常检查。混合终点须分层或显式建模。 |
| **无泄漏泛化划分** | Murcko 骨架感知划分 | 同一骨架全部衍生物锁死在同一子集，真实考核跨母核外推（Scaffold Hopping）能力 |
| **早期识别北极星** | 富集因子 $\text{EF}(\alpha)$ 与 BEDROC | $\text{EF}(\alpha) = \frac{n_\alpha/N_\alpha}{n/N} \le \min\!\left(\frac{1}{\alpha}, \frac{N}{n}\right)$；高阳性率集必须联合汇报高阈值 EF 与 $\text{BEDROC}_{20}$ |
| **自动微分基石** | 动态计算图与反向传播 | 1 次前向 + 1 次反向即可精确求得百万级参数全部偏导；交叉熵与 Sigmoid 导数天然约消防饱和 |
| **梯度稳定** | 激活、初始化、正则化 | 初始化增益须匹配激活函数；本例nn.Linear仍使用PyTorch默认初始化，正文He公式是可选方案，不能声称已实施。 |
| **优化与调度** | Adam + `ReduceLROnPlateau` + 最优检查点恢复 | 逐参数一阶/二阶矩偏差校正更新；验证损失平台期折半学习率并恢复最佳验证 `state_dict`（长轮次训练可进一步叠加耐心计数 `break` 早停） |

### 2. PyTorch 药物发现建模避坑 Checklist
- [ ] **强制检查张量 `(shape, dtype, device)` 三元组**：分子指纹输入转为 `torch.float32`，单输出回归标签严格保持二维列向量 `(B, 1)` 防广播坍缩。
- [ ] **严格切换 `model.train()` 与 `model.eval()` + `torch.no_grad()`**：模型反序列化部署或验证打分时绝不可遗漏 `.eval()`。
- [ ] **严守训练循环清零与脱图规范**：每批必调 `optimizer.zero_grad()`，记录标量损失必调 `loss.item()` 并按批样本数精确加权。
- [ ] **透明披露早期富集基线**：汇报 $\text{EF}_{1\%}$ 时同步给出总样本数 $N$、阳性样本数 $n$、理论极限 $\text{EF}_{\max}$，并在前瞻性筛选出库前执行适用域过滤与已知活性物去重。

## 阅读自测

**7,287 个记录为何只剩 7,280 个？混合终点可怎样命名？**

7 条记录缺少 SMILES，删除后剩 6,896 个 pIC50、254 个 pKi、130 个 pKd。混合响应称 pActivity，同时保留实验类型。

**EF 和召回率在哪个分母上不同，等号又放在哪里？**

窗口命中率除以全库阳性率得到 EF，窗口内活性数除以全库活性总数得到召回。纸面用大于等于，归档实现用严格大于；原始表无恰等于 6.3 的值。

**链式法则如何从损失沿计算图回传梯度？**

前向计算保存局部结果，反向沿依赖关系累乘局部导数，同一变量有多个下游路径时将贡献相加。

**为什么网络深度、初始化及训练时的 Dropout 需要配合？**

初始化影响信号和梯度的尺度，激活函数改变传播规律。反向缩放式 Dropout 在训练时保留期望，推理通常关闭随机屏蔽。

**如何把不同大小批次的损失汇总为样本平均？**

先用每批实际样本数乘回批平均损失，累加后除以总样本数。否则短尾批和满批占同一权重。
