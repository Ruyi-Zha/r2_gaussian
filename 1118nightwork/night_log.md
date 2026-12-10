# 夜间挂机工作日志（2026-11-18 夜）

## A. 盘点现状（开始时间约 22:00 前后）

### 已有实验清点（dir output + compare_exps.py）
- 基线：output/piston_cone_full_10k（10000 迭代，默认参数，cfg: max_num_gaussians=500000）
- 已存在参数实验（cfg_args.yml 已核实）：
  - piston_cone_mg10k   : cap=10000，终点点数 49190，psnr3d 21.803，ssim3d 0.7954，248.17s=4.14min
  - piston_cone_mg60k   : **cfg 实际是 cap=30000（目录名与实际配置不符，前人命名错误）**，终点 49187，21.806/0.7961，243.88s=4.06min
  - piston_cone_dgt2e4  : densify_grad_threshold=0.0002，终点 51932，21.806/0.8020，281.27s=4.69min
  - piston_cone_dui8000 : densify_until_iter=8000，终点 103023，22.143/0.8033，466.38s=7.77min
  - piston_cone_mg150k  : cap=150000，终点 103664，21.973/0.8084，432.35s=7.21min（台账已登记）
- 缺失需补跑：cap=100000（B1）、cap=60000（B2）、lambda_dssim=0（B7）、lambda_tv=0（B8）
- 3 万上限数据直接复用 piston_cone_mg60k（以 cfg 为准标注为 30k 数据点），不重跑

### 关键事实核实
- 初始化点云 init_2_10piston_cone.npy 形状 (50000, 4)：**恰 50000 点**
- 增密窗口默认 densify_from_iter=500, densify_until_iter=15000（cfg 核实）
- 默认 densify_grad_threshold=5e-5, lambda_dssim=0.25, lambda_tv=0.05（cfg 核实）
- 高斯上限判定逻辑（r2_gaussian/gaussian/gaussian_model.py:1186-1206）：每轮 densify_and_prune 先检查
  `grads.shape[0] < max_num_gaussians`，不满足则整轮跳过 clone+split；低密度剪枝照常执行
  （所以"冻结"的实验终点略少于 5 万：49187/49190，是被剪枝掉了约 810 点）
- dui8000 反直觉点：densify_until_iter=8000 只省掉 8000~10000 之间约 20 次增密调用（<0.1s），
  终点点数 103023 与基线几乎一致（绝大部分增密在 8000 前已发生），7.77min 比基线 7.08min 慢，
  应为运行时噪声/环境因素，如实记录，后续如有时间用 night_dui8000 复跑验证

### 本夜执行计划（先记录再执行）
1. 补登台账：piston_cone_mg10k / piston_cone_mg60k(标注真实 cfg=30k) / piston_cone_dgt2e4 / piston_cone_dui8000
2. B 串行队列（每跑完立即登记结果）：
   - B1: night_mg100k, --max_num_gaussians 100000
   - B2: night_mg60k, --max_num_gaussians 60000
   - B7: night_nossim, --lambda_dssim 0
   - B8: night_notv, --lambda_tv 0
   （B3=复用 piston_cone_mg60k、B5=复用 piston_cone_dgt2e4、B6=复用 piston_cone_dui8000）
3. C1: night_timing3000, train_timing.py, --iterations 3000 → phase_timing.csv
4. C2: night_profile150, profile_kernels.py, --iterations 150 → profile_topkernels.txt
5. D: 图表三张；E: PPT；F: README + 时间富余补跑 night_best30k

## 增值实验计划（D 之前插入，串行）
- night_fast3k: cap=30000 + iterations=3000 —— 极速配置演示（预计约1.7min，psnr约20）
- night_dui8000v: 与 piston_cone_dui8000 完全同参复跑 —— 验证 7.77min>基线 是否为环境噪声
- night_best30k: cap=60000 + iterations=30000 完整训练 —— 最终加速配置展示数据

## B/C 阶段结果汇总（均已登记 night_experiments.csv + experiments.csv）
- night_mg100k: 7.24min, 22.163/0.7990, 100226点, 0.98x —— 10w上限轻微生效（自然增长10.3万略超）
- night_mg60k: 5.25min, 22.009/0.8100, 66820点, 1.35x —— 增密到6w封顶后冻结；质量无损甚至略优
- night_nossim: 4.92min, 21.738/0.8105, 77003点, 1.44x —— 无SSIM梯度使增密变少，点数降、时间降，psnr仅-0.187
- night_notv: 6.51min, 20.177/0.7560, 103788点, 1.09x —— TV不可关，psnr暴跌1.748
- night_fast3k: 1.27min, 19.833/0.7282, 49379点, 5.58x —— 极速配置（cap30k+3k迭代）
- night_dui8000v: 7.33min, 22.131/0.8052, 102796点, 0.97x —— 复跑验证：质量复现(+0.205 vs +0.217)，时间差为噪声；结论=dui8000无收益
- C1 phase_timing(3000迭代)：窗口500(5万点) backward 13.99ms(50.9%)，GPU合计27.5ms/迭代；窗口2950 backward 29.52ms(63.3%)随点数增长；窗口3000含eval事件174.6ms摊入
- C2 kernel剖析(150迭代)：.item()同步链 _local_scalar_dense 31.5%（7348次≈49次/迭代，avg 1.07ms）；_RasterizeGaussiansBackward 6.6%（11.29ms/次）；cudnn_convolution 5.8%（10220次≈68次/迭代，SSIM）；前向光栅化 _RasterizeGaussians 4.35%（2.45ms/次）；Voxelize+Backward 合计约1.7%
## 运行噪声量化
- 同为全增密10k迭代的复跑：基线425s / mg150k 432s / mg100k 434s / dui8000v 440s / dui8000 466s —— 波动±5%

## 收尾记录（约 01:10 完成）
- night_best30k 登记：15.50min, 22.854/0.8273, 66717点；质量轨迹 22.020(10k)/22.656(20k)/22.854(30k)
- 4 张图表生成（上限四联图/计时双面板/消融/Pareto）
- PPT《加速研究组会汇报.pptx》13 页生成，全部数字由脚本从 yml/csv/txt 实时读取
- QA：程序化检查（越界/重叠/备注齐全）通过；LibreOffice(soffice.com) 渲染 13 页逐目检，修复 5 处缺陷后复检通过
- 环境改动记录（均为任务授权内）：pip 安装 python-pptx/pywin32/pymupdf；winget 安装 LibreOffice 26.8.3.1；未改动 r2_gaussian 任何源码与既有依赖
