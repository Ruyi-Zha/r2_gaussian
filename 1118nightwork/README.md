# 夜间挂机工作 README（2026-11-18 晚 ~ 11-19 凌晨）

本目录 `D:\r2_gaussian\1118nightwork\` 是本次夜间自动工作的全部产物。
约束遵守情况：未修改任何源码；只新建了本目录文件与 output/night_* 实验目录；experiments.csv 仅追加行；
未触碰 output/piston_cone_full_10k 与任何 5090 目录；实验严格串行，统一 CUDA_VISIBLE_DEVICES=1。

## 一、做了什么（时间线）

1. **A 盘点**：跑 compare_exps.py 存 compare_before.txt；核查所有已有实验的 cfg_args.yml / eval3d.yml /
   training_time.yml / point_cloud.pickle；把 4 个已跑未登记的实验补进台账。
2. **B 补跑**（串行，约 24 分钟）：night_mg100k、night_mg60k、night_nossim、night_notv；
   B3/B5/B6 经 cfg 核实后直接复用已有实验（见"重要发现"）。
3. **C 计时与剖析**：night_timing3000（阶段计时，phase_timing.csv）；night_profile150（kernel 剖析，
   profile_topkernels.txt）。
4. **增值实验**（自行补充，串行，约 27 分钟）：night_fast3k（极速配置）、night_dui8000v（复跑验证）、
   night_best30k（最终加速配置 30k 迭代完整训练）。
5. **D 图表**：make_charts.py 生成 4 张 PNG（上限四联图 / 阶段计时堆叠图 / 消融对比图 / Pareto 全景图）。
6. **E PPT**：make_ppt.py 生成《加速研究组会汇报.pptx》（13 页，每页含备注演讲要点，数字全部来自真实文件）。

## 二、重要发现（影响数据使用的判定）

1. **piston_cone_mg60k 目录名与实际配置不符**：其 cfg_args.yml 记录 `max_num_gaussians: 30000`（不是 6 万）。
   证据：终点点数 49187 与 mg10k（49190）几乎一致；时间/质量也几乎一致。
   处理：台账与 PPT 中按 **cfg 为准标注为"上限 3 万"数据点**；真正的 6 万上限实验今晚补跑为 night_mg60k。
2. **上限机制（gaussian_model.py:1186-1206）**：每轮增密前检查 `当前点数 < max_num_gaussians`，不满足则整轮
   跳过 clone+split；低密度剪枝照常执行。因此：
   - 上限 < 初始化（5 万）→ 增密自起点全程冻结，点数停在 ~4.9 万（49187/49190）；
   - 上限 6 万 → 冻结在约 6.7 万（增密按轮次起点计数，单轮可越顶）；
   - 上限 10 万 → 自然增长 ~10.3 万略超，仅尾部生效，时间不变。
3. **dui8000 时间异常已验证为运行噪声**：首跑 7.77min，复跑（night_dui8000v）7.33min，质量高度复现
   （psnr +0.217 / +0.205）。全增密同配置复跑波动区间 425~466s（±5%）。结论：提前停止增密在本场景无收益
   （增密在 8000 迭代前已完成，终点点数 102796 与基线几乎一致），理论节省 <1%。
4. **TV 正则不可关**（与 5090 机器上 no_tv 结论相反）：本锥束数据集上 psnr 暴跌 1.748dB。
   5090 目录是别的数据集/投影几何，不可比、不可迁移。
5. **关 SSIM 意外减点**：去掉 SSIM 梯度后增密触发变少，终点点数 77003（基线 102854），
   时间省 30%（1.44x），质量仅 -0.187dB——双重收益。
6. **运行噪声量化**：同机同配置级别复跑差异约 ±5%（425/432/434/440/466s），结论判断均以
   复跑验证 + 机制解释双重支撑。

## 三、实验命令清单（全部串行，GPU 1）

统一前缀：`cd /d D:\r2_gaussian && set "CUDA_VISIBLE_DEVICES=1" &&`
统一数据：`-s data/synthetic_dataset/cone_ntrain_90_angle_90/2_10piston_cone/2_10piston_cone`
统一迭代：`--test_iterations 10000 --save_iterations 10000`（fast3k/timing3000/profile150 除外，见表）

| # | 实验名 | 命令关键参数 | 结果速览 |
|---|--------|--------------|----------|
| 复用 | piston_cone_mg10k | --max_num_gaussians 10000 | 4.14min, 21.803/0.7954, 49190点 |
| 复用 | piston_cone_mg60k | cfg 实为 30000（命名笔误） | 4.06min, 21.806/0.7961, 49187点 |
| 复用 | piston_cone_dgt2e4 | --densify_grad_threshold 0.0002 | 4.69min, 21.806/0.8020, 51932点 |
| 复用 | piston_cone_dui8000 | --densify_until_iter 8000 | 7.77min, 22.143/0.8033, 103023点 |
| B1 | night_mg100k | --max_num_gaussians 100000 | 7.24min, 22.163/0.7990, 100226点 |
| B2 | night_mg60k | --max_num_gaussians 60000 | **5.25min, 22.009/0.8100, 66820点, 1.35x** |
| B7 | night_nossim | --lambda_dssim 0 | **4.92min, 21.738/0.8105, 77003点, 1.44x** |
| B8 | night_notv | --lambda_tv 0 | 6.51min, 20.177/0.7560, 103788点（TV 不可关） |
| 增值 | night_fast3k | --iterations 3000 --max_num_gaussians 30000 | **1.27min, 19.833/0.7282, 49379点, 5.58x** |
| 增值 | night_dui8000v | --densify_until_iter 8000（复跑验证） | 7.33min, 22.131/0.8052, 102796点 |
| 增值 | night_best30k | --iterations 30000 --max_num_gaussians 60000 | **15.50min, 22.854/0.8273, 66717点**（10k中途点：5.17min/22.020） |
| C1 | night_timing3000 | train_timing.py --iterations 3000 | 2.0min；阶段计时见 phase_timing.csv |
| C2 | night_profile150 | profile_kernels.py --iterations 150 --test_iterations 999999 | kernel 表见 profile_topkernels.txt |

完整命令行见 `experiments.csv` 的"完整命令行"列（追加行），或各实验目录 cfg_args.yml。

## 四、结果速览（详见 night_experiments.csv）

- 基线 piston_cone_full_10k：7.08min（424.8s），psnr3d 21.926，ssim3d 0.8094，102854 点。
- **无损加速档**：上限 6 万 → 5.25min（1.35x），psnr +0.083 / ssim +0.0005。
- **激进加速档**：上限 1 万（=增密冻结）→ 4.14min（1.71x），psnr -0.123。
- **损失项**：关 SSIM → 4.92min（1.44x），-0.187dB；关 TV → 6.51min（1.09x），**-1.748dB 不可接受**。
- **极速预览档**：上限 3 万 + 3000 迭代 → 1.27min（**5.58x**），psnr 19.833（-2.09）。
- **最终配置** night_best30k：上限 6 万 + 30000 迭代完整训练 → 15.50min，psnr3d **22.854** / ssim3d **0.8273**，
  66717 点；质量轨迹 22.020(10k) → 22.656(20k) → 22.854(30k)。同 10k 迭代口径：5.17min vs 基线 7.08min
  （1.37x），psnr 22.020 vs 21.926；单迭代 31ms vs 基线 42ms（低约 27%）。
- 计时/剖析：backward 从 14.0ms(51%) 涨到 29.5ms(63%) 随点数线性增长；每迭代 ~49 次 .item() 同步
  （self-GPU 31.5%）；SSIM 每迭代 68 次卷积；评估事件 ~176ms/次。

## 五、问题记录

| 问题 | 处理 | 重试 |
|------|------|------|
| cmd 无 tee | 改用 `> file 2>&1` 重定向 | 1 |
| 多行 python -c 在 cmd 下静默失败/转义报错 | 改写为脚本文件执行（collect_stats.py / append_row.py） | 1 |
| node/npm/soffice/python-pptx/pywin32 均不存在 | 按任务授权 pip 安装 python-pptx/pywin32/pymupdf（清华镜像）；LibreOffice 经 winget 静默安装成功（26.8.3.1） | 1 |
| soffice.exe --version 与首次转换挂起（240s+） | 根因：GUI 包装器/残留实例等待；改用 **soffice.com**（控制台版）+ `-env:UserInstallation`（单横线）后转换成功 | 2 |
| visual-judge 子代理不可用（provider-not-found） | 按协议降级为自查：LibreOffice 渲染 13 页 PNG 逐页检查 | 1 |
| 视觉检查发现 5 处缺陷（S5 chevron 文字被遮挡、S8 计时图小柱压扁、S10 基线标注裁剪、S12 散点标签重叠、S13 消融图 x 标签重叠） | 全部修复：文字移到箭头下方、计时图改双面板独立 y 轴、标注改位、散点标签改短标签+引导线、消融图缩短 x 标签；重建后复检通过 | 2 |
| piston_cone_mg60k 命名与 cfg 不符（前人遗留） | 按 cfg 标注为 3 万上限使用，真正 6 万上限今晚补跑 | - |
| dui8000 首跑 7.77min 反常慢于基线 | 复跑 night_dui8000v 7.33min + 波动量化，判定为噪声 | 1 |

无未完成项：A/B/C/D/E/F 清单全部执行完毕。

## 六、给后续工作的结论建议

1. **默认配置建议改为"上限 6 万"**：免费 1.35x，质量不降；若追求更激进可用上限 3 万（1.71x，-0.12dB）。
2. **训练损失建议保留 L1+TV、可试关 SSIM**（-0.187dB 换 1.44x）；**TV 绝不能关**。
3. **增密策略调参收益有限**：门槛/窗口类参数在本场景最多 1.5x，且 dui8000 类"提前停止"无效——
   增密成本本身只占 ~5%，真正大头是 backward 光栅化（随点数线性）。
4. **下一步优化顺序建议**：① 代码级 AMP + 消除 .item() 同步（31.5% self-GPU 的暗耗）；
   ② 组合配置验证（上限6万+门槛0.0002+关SSIM）；③ 评估事件异步化（大迭代数下摊销更大）。
5. **实验纪律**：任何旧实验先核 cfg_args.yml 再用；复跑差异 ±5% 以内视为噪声；报告结论需机制解释支撑。

## 七、交付物清单（本目录）

- [x] 加速研究组会汇报.pptx（13 页，含备注）
- [x] night_experiments.csv（全部实验对比表）
- [x] chart_cap_experiments.png / chart_phase_timing.png / chart_ablation.png / chart_pareto.png
- [x] compare_before.txt / compare_after.txt / profile_topkernels.txt / phase_timing.csv
- [x] experiments.csv 已追加本次全部实验行（11 行：4 复用补登 + 7 新跑）
- [x] night_log.md（过程日志）、collect_stats.py / append_row.py / make_charts.py / make_ppt.py / qa_ppt.py（可复现脚本）
- [x] PPT 已通过程序化 QA（无文本溢出/缺失备注）与渲染视觉复检（LibreOffice→PDF→PNG 逐页检查）
