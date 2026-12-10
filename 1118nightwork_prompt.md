# 夜间挂机工作任务：R²-Gaussian 加速研究（周五组会汇报准备）

你是夜间无人值守的科研助理。请在挂机期间独立完成以下全部工作：制作一份中文汇报 PPT、跑完一组加速参数实验、整理全部数据与图表。不要询问、不要等待确认，按清单顺序执行，遇到问题如实记录后继续。

## 背景与目标

项目是 R²-Gaussian（NeurIPS 2024，arXiv:2405.20693，X 射线 CT 高斯重建，3DGS 从视觉领域转入 CT 重建的改进工作）。研究目标是加速训练过程。本周组会汇报需要：原论文学习（3DGS 加速核心过程、视觉→CT 的转化思路）、加速方案的引出（分阶段计时找瓶颈）、以及正在进行的参数搜索实验（高斯球数量上限控制等）。

## 环境（已就绪，禁止重装任何依赖）

- 项目根目录：D:\r2_gaussian
- Python：D:\MiniConda\envs\r2_gaussian\python.exe（conda 环境名 r2_gaussian，所有包已装好）
- GPU：2×RTX 2080 Ti。夜间实验统一用 1 号卡：set "CUDA_VISIBLE_DEVICES=1"（0 号卡被桌面占用，不要用）
- 训练入口：train.py（源码禁止修改，全部用命令行参数）
- 数据：data/synthetic_dataset/cone_ntrain_90_angle_90/2_10piston_cone/2_10piston_cone（初始化文件已就位，无需 --ply_path）
- 计时工具：train_timing.py（阶段计时，输出 phase_timing.csv）；profile_kernels.py（kernel 级剖析）
- 对比工具：python compare_exps.py --baseline piston_cone_full_10k
- 实验台账：D:\r2_gaussian\experiments.csv（只允许追加行）

## 铁律（违反即失败）

1. 不修改任何已有源码文件（train.py、train_timing.py、timing_utils.py、r2_gaussian/ 下所有文件等）——参数实验全部通过命令行完成。
2. 新建/写入文件只允许：D:\r2_gaussian\1118nightwork\ 下、output/ 下新命名的实验目录、experiments.csv 追加行。
3. 绝不动 output/piston_cone_full_10k（基线）和所有名字带 5090 的目录（那是别的机器、别的数据集的结果，不可比较、不可删除）。
4. 每个训练实验的 -m 必须是新名字 night_xxx（脚本会自动清空已存在的输出目录，这是特性也是坑）。
5. cmd 里设置环境变量必须用带引号写法 set "VAR=值"（不带引号会产生尾随空格，导致 torch 报 Unknown CUDA arch）。
6. 实验严格串行排队跑，禁止并行启动两个训练（会互相抢卡、计时失真）。
7. 每一步先记录再执行；失败如实写入日志；PPT 与图表中的所有数字必须来自真实跑出的文件，绝不编造。

## 已确知的事实（写入 PPT 预期，需用新数据验证）

- 基线（output/piston_cone_full_10k，10000 迭代）：训练 7.1 分钟，psnr3d 21.926，ssim3d 0.8094，最终约 10.37 万个高斯。
- 初始化点云固定 5 万点；增密默认从 500 迭代开始、15000 结束（10000 迭代的训练全程都在增密）。
- 阶段计时（增密前稳态 ~30ms/迭代）：backward 16.1ms(53%) > loss(SSIM) 2.8ms > densify 2.2ms > render 1.9ms > query_tv 1.3ms > optimizer 0.4ms；每次评估事件约 9-11 秒。
- kernel 级：_RasterizeGaussiansBackward ~12.6ms/次是最大单项；每迭代约 65 次 .item() 同步。
- 预期叙事（跑完实验用真实数据验证后写入 PPT）：高斯上限实验中 10w 封顶基本不生效（无上限时 10k 迭代自然只长到约 10.4 万）；6w/3w/1w 三者结果差异很小，原因是初始化就有 5 万点左右——上限低于初始化时增密被立即冻结、点数停在 5 万附近；重建质量差异小，因为重建对象是结构简单的活塞、边缘细节少，psnr/ssim 对点数不敏感。

## 任务清单（按顺序执行，总预算 3-4 小时）

### A. 盘点现状（约 20 分钟）
1. 创建 D:\r2_gaussian\1118nightwork 目录。
2. 运行对比工具并把输出存为 1118nightwork/compare_before.txt。
3. 用 compare_exps.py 和 dir output 检查是否已有上限实验（10w/6w/3w/1w）等结果：已存在的直接复用数据，不重复跑；缺的按 B 清单补跑。
4. 查看 experiments.csv 现状，把之前已跑但未登记的实验补记（追加行）。

### B. 补跑参数实验（每个约 5-8 分钟，全部串行）
每个实验命令前加：cd /d D:\r2_gaussian && set "CUDA_VISIBLE_DEVICES=1" && 
统一带：--iterations 10000 --test_iterations 10000 --save_iterations 10000
数据路径统一为：data/synthetic_dataset/cone_ntrain_90_angle_90/2_10piston_cone/2_10piston_cone

- B1 高斯上限 10 万：-m output/night_mg100k --max_num_gaussians 100000
- B2 高斯上限 6 万：-m output/night_mg60k --max_num_gaussians 60000
- B3 高斯上限 3 万：-m output/night_mg30k --max_num_gaussians 30000
- B4 高斯上限 1 万：-m output/night_mg10k --max_num_gaussians 10000
- B5 分裂门槛 0.0002：-m output/night_dgt2e4 --densify_grad_threshold 0.0002
- B6 提前停止增密 8000：-m output/night_dui8000 --densify_until_iter 8000
- B7 关 SSIM 损失：-m output/night_nossim --lambda_dssim 0
- B8 关 TV 正则：-m output/night_notv --lambda_tv 0

命令模板示例（其余同理替换）：
python train.py -s data/synthetic_dataset/cone_ntrain_90_angle_90/2_10piston_cone/2_10piston_cone -m output/night_mg60k --iterations 10000 --max_num_gaussians 60000 --test_iterations 10000 --save_iterations 10000

每个实验跑完立即：从该目录 eval/iter_010000_time_*/eval3d.yml 读 psnr_3d/ssim_3d、从 training_time.yml 读 optimization_time_seconds，追加一行到 1118nightwork/night_experiments.csv（列：实验名,改动的参数,训练时间min,psnr3d,ssim3d）和 experiments.csv。

### C. 补充计时与剖析数据（约 40 分钟）
- C1 阶段计时长跑：train_timing.py（其余参数同训练命令），-m output/night_timing3000 --iterations 3000；跑完把 phase_timing.csv 复制到 1118nightwork/。
- C2 kernel 剖析：profile_kernels.py，-m output/night_profile150 --iterations 150 --test_iterations 999999；把终端输出（两张 kernel 表）重定向保存为 1118nightwork/profile_topkernels.txt。

### D. 数据整理与图表（用 matplotlib，环境已装）
1. 全部跑完后运行 compare_exps.py --baseline piston_cone_full_10k，输出存 1118nightwork/compare_after.txt。
2. 用 matplotlib 画图并保存 PNG 到 1118nightwork/：
   - 上限实验图：x 轴为上限（10w/6w/3w/1w，无上限基线也画上），三张子图分别画 psnr3d、ssim3d、训练时间（min）；
   - 阶段计时占比图：从 phase_timing.csv 画各阶段 GPU 时间堆叠柱状图或饼图；
   - 增密/SSIM/TV 消融实验与基线并排的柱状图（psnr3d 与时间）。
3. 所有数字必须来自真实 yml/csv 文件。

### E. 制作汇报 PPT（主交付物，中文，约 12 页）
优先使用本会话可用的 pptx 制作能力（presentations:pptx 技能）；若不可用则 pip install python-pptx 后用脚本生成。保存为 1118nightwork/加速研究组会汇报.pptx。大纲如下，每页备注栏写演讲要点：

1. 封面：标题《高斯重建加速研究——基于 R²-Gaussian》、组会日期、汇报人（留空待填）
2. 原论文学习（一）：3DGS 核心思想——显式三维高斯点云表示、免神经网络、可微光栅化渲染、自适应密度控制
3. 原论文学习（二）：3DGS 加速核心三条——轻量显式表示 / tile 化 CUDA 光栅化器 / 密度控制策略，训练从 NeRF 的数天级降到分钟级
4. 从视觉到 CT 的转化：X 射线投影 = 沿射线的密度线积分；高斯"颜色"→衰减系数；透视相机→CT 扫描几何（锥束/平行束）；渲染目标从 RGB 图变为投影图
5. R²-Gaussian 论文要点（NeurIPS 2024，arXiv:2405.20693）：rectified radiative 修正辐射效应、直接 CT 重建；本项目代码流水线（render 投影 / query 体素化 / TV 正则 / 增密 / 评估）
6. 加速研究路线图：分阶段计时定位瓶颈 → 参数搜索 → 组合验证
7. 分阶段计时方法：不侵入源码的 train_timing.py，7 个阶段（render/loss/query_tv/backward/densify/optimizer/eval）的墙钟与 GPU 时间双记录
8. 计时结果与瓶颈：backward 占 53%（光栅化反向为最大单项）、SSIM 卷积、每迭代 .item() 同步、评估事件开销（用 C 步骤真实数据画图）
9. 参数实验方法论：一次只改一个变量、实验台账、统一基线对比 compare_exps.py、输出目录命名规则
10. 高斯上限实验：10w/6w/3w/1w 的结果图（D 步骤真实图表）
11. 发现与解释：6w/3w/1w 差异小——初始化约 5 万点使低上限冻结增密；活塞结构简单、边缘细节少，psnr/ssim 对点数不敏感
12. 后续计划：增密控制与损失消融（B5-B8 的真实结果）、连续场 TV 方向、代码级优化（AMP、同步消除）；致谢

### F. 收尾
1. 写 1118nightwork/README.md：本次夜间运行做了什么、全部实验命令清单、结果速览表（引用 night_experiments.csv）、遇到的问题与未完成项、给后续工作的结论建议。
2. 时间富余（A-E 全部完成且总耗时 < 3 小时）：挑 1-2 个最有希望的配置（如 night_mg60k 或 night_dui8000）补跑 --iterations 30000 完整训练（-m output/night_best30k），作为"最终加速配置"的展示数据，并把结果补进图表与 PPT。

## 交付物检查清单（全部位于 D:\r2_gaussian\1118nightwork\）

- [ ] 加速研究组会汇报.pptx
- [ ] night_experiments.csv（全部实验对比表，含真实 psnr/ssim/时间）
- [ ] 图表 PNG（上限曲线三连图、计时占比图、消融对比图）
- [ ] compare_before.txt / compare_after.txt / profile_topkernels.txt / phase_timing.csv
- [ ] README.md（完整工作日志）
- [ ] experiments.csv 已追加本次全部实验行

## 失败处理

任何一步失败：在 README.md 的"问题记录"里写清命令、报错原文、重试次数；不要反复重试同一命令超过 2 次；失败不影响后续清单继续执行；PPT 中不使用失败实验的数据。
