# super-gpc 交接文档：PartyMimic 配方移植（已完成）+ 改为 29 自由度 G1（Stage 1 已完成）

日期：2026-11-27（第 1 部分），2026-11-28（第 2 部分）。仓库：D:\super-gpc，远程 `partygpc` = lyove-zju/PartyGPC。第 1 部分已提交（1b032f0）。
先读：`AGENTS.md`（不写单元测试、决策必须写进 `docs/spec.md`、ruff 2 空格缩进）和 `docs/spec.md` 的 "Stage 1 tracker" 一节。

## 1. 已完成：Stage 1 跟踪器换成 PartyMimic 配方

### 1.1 背景

super-gpc 原来的 Stage 1 已经是 BlinkMimic 水平（"CQ 配方"：Muon、EMA 0.995、actor LR ×4 + 衰减触发、失败/探针聚焦、仅想象中的接触奖励、reward_scale 0.02、cosine LR 4e-4）。所以"换成 PartyMimic"实际是把 PartyMimic 相对 BlinkMimic 的增量移植过来，作为 `Stage1Cfg` 的新默认值。

### 1.2 已移植（新默认值）

| 项 | 值 | 代码位置 |
|---|---|---|
| Muon 权重衰减 + 策略首末层用 Muon | wd 0.1，`actor_muon_io=True` | `rl/optim.py`（MuonAdam 加 `weight_decay`/`io`） |
| 世界模型 | 3×1024，33 维速度增量 + 33 维姿态修正，零初始化输出，ERROR_FLOOR | `rl/networks.py`、`rl/state_increments.py` |
| 左右镜像增广 | 0.5 | 新文件 `tasks/tracking/mdp/mirror.py`，用于 `_world_update` |
| 损失守卫 | WM ×5，critic ×5，跳过时参数和优化器状态不变 | `stage1.py` 的 `_guard`，状态存进 resumable state |
| actor | batch 2048，action noise 0，非有限梯度门控 step | `stage1_cfg.py`、`optim.py`（`step(ok=)`、`gated_adam_step`） |
| 自模仿 SIL | weight 1，cap 5（除以 H） | `stage1.py` 的 `recorded_returns`、`_sil_loss` |
| value clip | 10（原始尺度） | `stage1.py` 的 `_clip_value` |
| 训练奖励 | std_scale 0.35，手腕核权重 0.5（std ×0.5） | `mdp/rewards.py`（WRISTS = (11, 14)）、`real_env.py` 的 `reward_shaping` |
| 多样性均衡重置 | k-means 24 簇的 uniform reset share | `motion_library.py` 的 `bin_features`/`cluster_balanced_bins`，`commands.py` 的 `uniform_probs` |
| WM batches | 5 | `stage1_cfg.py` |
| 价值梯度一致性 `--v_gcons` | weight 0.5，每个 minibatch 4096 个状态，只在第 1 个 critic epoch | `stage1.py` 的 `_value_grad_targets`、`_value_grad_loss`、`_gc_coords`、`_gc_scale`；配置 `value_grad_weight`/`value_grad_states`/`value_grad_epochs` |

新日志：`guard/*`、`sil/*`、`critic/value_clip_fraction`、`critic/value_grad_error`、`critic/value_grad_cosine`、`critic/value_grad_target_sq`。

`--v_gcons` 的移植说明：

- 想象步拆成两个编译单元（`_imagine_act`：动作 + 模型步；`_imagine_outcome`：奖励 + 观测），这样 `s_next` 上保留的梯度才包含奖励那一路。
- 四元数梯度按 `0.5·vec(q*⊗g)` 映射到机体系旋转切空间，对应 PartyMimic 用旋转矩阵时的 `vee(RᵀG)`。
- 目标梯度乘 B×H，抵消我们 actor loss 里的 batch 均值和 1/H。
- 没移植 `--gc_den_floor`（PartyMimic 默认关闭）。

### 1.3 未移植及原因

- `--pi_ref_skip`：解码器需要 q_ref，而 Stage 2 / CoLA 在没有参考的情况下解码 FSQ 码，所以不能用。这是 PartyMimic 里贡献较大的一项（去掉后误差 +5.6 mm），预期收益会因此打折。
- PartyMimic 的 obs/goal 布局和 running normalizer：会破坏导出接口。
- `--act_lag`、手腕负载，以及其他默认关闭的选项（包括 `--gc_den_floor`）。

### 1.4 兼容旧配置

- `stage1_cfg.py` 中的 `CQ_RECIPE`/`CQ_SIZES` 保存旧值。
- `Stage1Cfg.from_stored`：没有 `world_pose_correction` 字段的 config.json 按 CQ 加载（resume 和 `evaluate_stage1.py` 都走这里）；有该字段但没有 `value_grad_weight` 的按 `value_grad_weight=0` 加载，即保持 `--v_gcons` 关闭。
- `gpc-train-stage1 --cq-recipe`：用旧配方起新 run，作为 A/B 对照组。

### 1.5 验证情况

已验证（CPU 沙箱，64 env，12 条自己合成的 27 关节片段，未开 compile / CUDA graphs / bf16）：

- 用 CQ 参数时，新代码前 3 个 iteration 的日志指标与旧代码一致（4 位有效数字）。
- PartyMimic 默认参数跑通 30 iteration、eval 和 resume。
- 守卫/门控跳过时权重和优化器状态不变。
- 重算的 recorded reward 与仿真器一致（差 0）。
- 镜像在 FK 上对称。
- `ruff check` / `ruff format` 通过。

以上验证都在加入 `--v_gcons` 之前完成。`--v_gcons` 的验证（2026-11-27，WSL Ubuntu-22.04，RTX 5060 Laptop 8 GB，torch 2.14.1+cu130，代码基于 22b9a9d 加未提交改动，环境按 `uv.lock` 安装 `--extra cu130`）：

- 数据：15 条合成的原地动作片段（下蹲、摆臂、转腰、侧摆、慢转身，50 Hz，共 6133 帧，其中 3 条 val），由临时脚本 `make_clips.py`（seed 0）生成，没有提交。
- 有限差分探针（临时脚本，没有提交；64 env，actor batch 16，eager，先 6 个 iteration 热身）：同一 seed、同一权重下，把 S_k 平移 ±ε v 后重跑想象，Δ(Σ ret) 与 γ^k c_k target·v 对比。在 c_k > 0.5 的状态上，取最合适的 ε 时相对误差为 0.04%–0.4%（k = 1、4、12、24）。c_k = 0.06 的状态训练时会被屏蔽，float32 噪声也让它无法比较。
- torch.compile 下的目标梯度与 eager 下相比，相对差 8.7e-7。
- critic 代理损失的参数梯度与精确二阶反传对比：余弦 1.000000，范数比 1.0000。
- 四元数切空间映射与有限旋转的结果一致（-1.262519e-06 vs -1.262519e-06）。
- GPU 短程训练（compile + CUDA graphs + bf16，512 env，actor/model batch 512，seed 1，150 iteration）：开启和关闭 `--v_gcons` 两组都跑通了 eval、checkpoint 发布（step-150）和训练状态保留检查（`eval/training_state_preserved=1`）。开启组续训到 170（`[resume] iteration 150`），发布了 step-170。开启时 `critic/value_grad_cosine` 从 0.46（第 10 个 iteration）升到约 0.70（第 40–100 个），第 150 个回落到 0.54，同时 `value_grad_target_sq` 涨了约 20 倍。三个 guard 全程没有跳过任何一步。每个 iteration 0.44 s，关闭时 0.36 s。
- 这次 GPU 运行暴露了一个之前没发现的问题，已修复：`rewards.py` 里手腕核与接触奖励用 tuple 做索引，`physical_failure` 用主机常量，在 CUDA graph 捕获时会报错（之前的 CPU 验证没有开 graph，所以没发现）。
- 150 个 iteration 内两组没有可分辨的差别：第 150 个 iteration 时 eval_val normalized return 为 0.279（开）对 0.144（关），real reward 为 0.021 对 0.026，各项指标互有高低。两组的 episode 都不到 1 s，success rate 都是 0。所以这次实验不能说明 `--v_gcons` 对跟踪效果有没有帮助。
- 运行目录在 WSL 的 `~/gpc-runs/gcons_on`、`~/gpc-runs/gcons_off`，没有提交。

未验证：GPU 路径、真实（私有 HF）动作数据、Miniverse 导出/发布，以及最重要的一点：**跟踪效果是否真的变好，目前没有任何证据**。

### 1.6 待办：GPU A/B

同一数据、同一 seed，跑两组：默认（PartyMimic 配方）vs `--cq-recipe`。比较 `eval_train*/err_body_pos_m`、success_rate、`fsq/*` 码本使用率、`guard/*_skips`、`sil/*`、`critic/value_grad_cosine`（应随训练上升）。
想单独看 `--v_gcons` 的作用，可以加第三组：默认配方 + `value_grad_weight=0`。
如果新配方更差，依次试：`reward_std_scale` 0.35 → 0.6（FSQ 下可能太尖）；actor LR 衰减触发仍用未锐化的诊断回报，比 PartyMimic 触发更早；调 `sil_weight`。
Stage 1 换了之后，Stage 2 必须用新 teacher 重训。

## 2. 29 自由度 G1：第一步（Stage 1）已完成，后续未开始

计划见 `docs/PLAN_29dof_stage1.md`。所有决策都写进了 `docs/spec.md`（"Robot port status"、"Motion data"、"Robot and actuation"、观测与维度、跟踪刚体）。

### 2.1 已完成

- **机器人常量**：新建 `asset_zoo/robots/unitree_g1_29/g1_29_constants.py`。
  - 模型用 mjlab 自带的 G1 XML（随 mjlab 固定），校验 SHA-256 `febdcbef…`。
  - 关节为 29 个，SDK 顺序；执行器按 BeyondMimic 规则，手腕 pitch/yaw 是 4010 电机，effort 5 N·m，action scale 0.0745。
  - 默认姿态为屈膝姿态，手腕为 0。
  - 跟踪刚体 14 个，骨盆在第 0 位、躯干在第 1 位。
  - 16 个文件原来导入 `G1` 的地方都改成导入它。Dollhouse 常量模块还在，但已经没有文件引用。
- **任务注册**：`config/dollhouse_g1/` 改名为 `config/unitree_g1_29/`，任务 ID 为 `Gpc-Tracking-Flat-Unitree-G1-29dof`，环境配置函数为 `g1_tracking_env_cfg`。
- **维度推导**：所有维度都从 `kinematics.NJ`（= `G1.NUM_ACTIONS`）推导，新增切片常量 `K.JOINT_POS`、`K.JOINT_VEL`、`K.JOINTS`。实测维度：
  - obs 93，state 71，局部状态 68，context 121
  - encoder 帧 73（共 730），history 930，critic 955
  - 世界模型增量 35 + 35，状态误差 70
- **rewards.py**：`FEET` 和 `WRISTS` 改为按名字查出（结果是 (4, 7) 和 (10, 13)），`ANCHOR` 仍为 1。
- **数据转换**：`gpc-prepare-motions` 改写为 LAFAN1 转换器，读 sim2real/any4hdmi 格式的 npz（WSL 的 `~/sim2real/data/lafan`）。
  - Dollhouse 的 ProtoMotions 下载转换已删除。`motion_library.resample_shard` 改为按片段处理的 `resample_clip`。
  - 划分：subject5 的 7 条作为 val（0.45 h），其余 33 条训练（2.0 h）。
- **Miniverse 切换器**：LAFAN 片段都在 100 s 以上，而切换器只收 4–12 s 的片段。所以长片段取前 12 s 作为窗口，命名为 `name@0:600`（`motion_library.window`）。
- **导出**：`export.write_embodiment` 改为自己生成 `<actuator>`，因为 mjlab XML 没有这个块。每个关节一个 `<joint>_actuator`，之后照常运行逐字段一致性检查。
- **控制器模板**：`miniverse_policy.py` 和 `miniverse_prior_policy.py` 改用导出时写入的 `STATE_DIM` 和 `ACTION_DIM`，不再写死 67 和 27。

### 2.2 验证（2026-11-28，WSL RTX 5060 8 GB，torch 2.14.1+cu130）

- 数据：40 条片段，441,140 帧（50 Hz）。最低脚踝滚转原点高度中位数 0.045 m（接触阈值是 0.045 m），没有非有限值。k-means 簇概率之和为 1。
- 维度探针：16 个派生维度都与预期一致。正运动学与 MuJoCo 对比最大误差 1.05e-8 m。
- 镜像：状态、context 和关节各镜像两次误差都是 0；镜像后正运动学左右对称，误差 9.8e-6 m；翻转的是 roll 和 yaw 关节，pitch 不翻转。
- 冒烟训练 `~/gpc-runs/g29_smoke`：默认配方，512 env，seed 1，开 compile、CUDA graph 和 bf16。
  - 150 个 iteration，每个约 0.45 s。
  - 世界模型 loss 从 33 降到 4.6；held-out 8 步刚体误差从 52 mm 降到 22–29 mm。
  - eval_val normalized return 从 0.066 升到 0.112；episode 长度从 0.67 s 升到 0.94 s。
  - 每次 eval 都有 `training_state_preserved=1`。
  - step-150 导出：parity 最大差 1.3e-7，FSQ 码完全一致；闭环最大动作差 1.8e-7。checkpoint 已发布。
  - 续训：从 `[resume] iteration 150` 接着跑到 170，世界模型 loss 从 4.56 接着变化到 4.33 和 4.61，没有重置；step-170 也已发布。
- 150 个 iteration 太短，策略还不会站立（closed-loop success 0，standing fall_fraction 1.0）；下面的 A/B 补上了。

### 2.2.1 A/B：PartyMimic 配方 vs `--cq-recipe`（2026-11-28，提交 0f1a9b0）

- 设置：同一份数据和 seed 1，512 env，actor/model batch 512，eval 每 500 个 iteration 一次（16 条片段，一半 val），各跑 5000 个 iteration，两组先后跑。脚本是 WSL 里的 `~/gpc-scratch/ab.sh`，运行目录为 `~/gpc-runs/ab_pm` 和 `~/gpc-runs/ab_cq`。
- 结果（PM / CQ）：

| 指标 | 第 2500 个 iteration | 第 5000 个 iteration |
|---|---|---|
| 验证集 normalized return | 0.660 / 0.563 | 0.671 / 0.599 |
| 验证集 normalized return（EMA 策略） | 0.681 / 0.634 | 0.686 / 0.666 |
| 验证集刚体位置误差 | 40.9 / 72.9 mm | 41.8 / 65.5 mm |
| 训练集刚体位置误差（EMA） | 30.8 / 51.3 mm | 29.8 / 53.5 mm |
| 验证集 success（7 条） | 100% / 86% | 86% / 86%（EMA 均为 100%） |
| 世界模型 held-out 8 步误差 | 9.3 / 6.9 mm | 10.2 / 7.5 mm |
| 导出闭环 success；站立测试摔倒比例 | 100% / 86%；0 / 0 | 100% / 100%；0 / 0 |
| 每个 iteration 耗时 | 0.43 / 0.66 s | 0.41 / 0.75 s |

- 第 2500 到 5000 个 iteration 之间 6 次 eval 的验证集 return 平均：PM 0.661，CQ 0.596；EMA 策略 PM 0.681，CQ 0.645。
- 结论：在这个规模上，PartyMimic 配方的跟踪误差约为 CQ 的 60%，return 更高，速度快约 40%。CQ 的世界模型更大（3×2048），预测误差更低，但跟踪效果不如 PM。
- 局限：只跑了一个 seed，env 只有正式训练（4096）的八分之一，验证集只有 7 条片段，success 指标分不出高下。

### 2.2.2 浏览器里的 checkpoint 演示和录像

- 用 `miniverse serve` 打开 `ab_pm` 发布的 step-5000，在浏览器里运行，操作了动作切换器。
- miniverse-sdk 0.9.2 的可执行文件没有打包录像用的 `miniverse_rrd` WASM 模块（请求返回 404），所以既不能录像，也不能播放录像；0.9.3 修好了这个问题，项目已改为固定 0.9.3。
- 录像 `~/gpc-runs/ab_pm/recordings/3ff915d0-42e2-4de5-91d1-2ffab2c7aeea.rrd`：10.7 MB，2231 帧，44.6 s，`complete: true`。
  - 录像里的 tracker 哈希 `876fb54a…` 等于 `checkpoints/step-5000/tracker.onnx`，底座哈希 `36ef4c93…` 等于该运行的 `base.mini`。
  - 中途切了 3 个参考：dance2_subject5 → fallAndGetUp1_subject5（13.2 s）→ fight1_subject5（32.7 s）。
  - dance2 全程站立，关节误差约 0.1 rad；fallAndGetUp1 跟着参考倒下，但没有站起来，片段结束时水平偏差 5–6 m；fight1 一直站着，但水平位置漂了 1.5–2.5 m。
- 另一段 2.56 s 的短录像（`dbb4e462-….rrd`）也在同一目录，只用了一个参考。

### 2.2.3 Stage 2 冒烟训练（2026-11-28，提交 e1ed405，代码未改动）

- 设置：teacher 为 `ab_pm` 的 `policy_0005000.pt`（`--teacher-status stage1`）；512 env，minibatch 512，每个 iteration 采 64 步；seed 1；先跑 400 个 iteration，再从 `resume.pt` 续训到 440。脚本是 WSL 里的 `~/gpc-scratch/s2_smoke.sh`，运行目录为 `~/gpc-runs/s2_smoke`。
- 训练：
  - 先验 loss 3.21 → 2.36，token 准确率 25% → 40%（第 100 → 400 个 iteration）。
  - 生成时与 teacher 的码一致率：训练片段 14% → 22%，验证片段 14% → 16%。
  - 每次 eval 都有 `teacher_unchanged=1` 和 `training_state_preserved=1`。
  - 每个 iteration 约 4.5 s，显存约 4.8 GB。
- 导出（step-400）：
  - 32 个样本上 token 和 FSQ 码完全一致，位置目标最大差 8.9e-7。
  - 闭环 3500 步，token 不一致 0 步；每步 ONNX 推理约 22 ms。
  - bundle 有起始姿态（7 个）和采样种子（8 个）两个控制项。
- 质量评估：`gpc-evaluate-stage2-quality`，8 个起点 × 4 个采样，20 s，seed 0。spec 规模是 32 × 8，这次是缩小版。

| 条件 | 指标 | step-200 | step-400 |
|---|---|---|---|
| 不推 | 存活率 | 100% | 100% |
| 不推 | 姿态多样性 APD（前 10 s） | 0.018 m | 0.041 m |
| 2.4 m/s 推 | 存活率 | 72% | 72% |
| 2.4 m/s 推 | 倒地卡死比例 | 16% | 22% |
| 9.8 m/s 推 | 存活率 | 0% | 0% |
| 9.8 m/s 推 | 倒地后未卡死比例 | 47% | 72% |

- 浏览器检查：在 0.9.3 的训练页面里打开 step-440，操作了起始姿态 0–4 和采样种子 0–4，录像为 `~/gpc-runs/s2_smoke/recordings/8e85df44-39e3-4952-8ee0-e94570792f9d.rrd`。
  - 录像 32.1 s，`complete: true`；先验哈希 `574b0298…` 等于 step-440 的 `prior.onnx`，底座哈希等于该运行的 `base.mini`。
  - 9 段（起始姿态/采样种子组合）中，机器人一直站着，骨盆高 0.78–0.80 m；相对骨盆的身体平均速度 0.03–0.12 m/s；根部位移大多不到 3 cm，只有一段达到 0.83 m。用户的观察是"基本上都不动"，和这些数据一致。
- 结论：Stage 2 的训练、eval、导出、发布、续训和浏览器演示都在 29 自由度上跑通了，但先验只学会了站立。可能的原因有三个，目前都没有验证：
  1. 训练只有 440 个 iteration（约 1400 万次状态转移）。
  2. teacher 太弱：只训练了 5000 个 iteration、512 个 env，不会倒地起身。
  3. top-p 0.9 的截断在训练早期偏向最常见的码。
  这次不能作为"先验能生成多样动作"的证据。

### 2.2.4 正式规模 Stage 1 A/B（2026-11-29，实验室 8×RTX 4090 48 GB 机器）

- 环境：驱动 595.84（≥ 580），按手册 2.1 节换源安装，torch `2.14.1+cu130`、warp-lang `1.19.0`，代码 `26ff124`。数据哈希与本机一致。另一台驱动 550 的机器上，torch `+cu126`、warp `+cu12` 的环境和小测试也验证过（手册 2.1 节），但正式训练没有在那台上跑。
- 设置：spec 默认值，4096 env，seed 1，各跑 20000 个 iteration；PM 用 0 号卡，CQ（`--cq-recipe`）用 1 号卡，两组同时跑。运行目录在实验室机器的 `/data/<user>/super-gpc/runs/s1_pm` 和 `s1_cq`。
- 耗时：第一个 iteration 编译约 15 分钟；之后 PM 每个 iteration 约 0.37 s，CQ 约 0.52 s；20000 个 iteration 分别用了约 2.2 小时和 3 小时。显存 PM 约 16 GB，CQ 约 22 GB。
- 结果（PM / CQ；EMA 策略；验证集是 subject5 的 7 条，训练集 33 条）：

| 指标 | 第 2000 个 iteration | 第 5000 个 | 第 10000 个 | 第 20000 个 |
|---|---|---|---|---|
| 验证集刚体误差 | 37.5 / 51.3 mm | 32.2 / 47.1 | 32.4 / 49.2 | 33.5 / 48.2 |
| 训练集刚体误差 | 27.8 / 40.6 mm | 23.4 / 35.7 | 20.2 / 35.6 | 18.9 / 33.7 |
| 验证集 normalized return | 0.759 / 0.715 | 0.758 / 0.740 | 0.771 / 0.700 | 0.767 / 0.713 |
| 世界模型 held-out 8 步误差 | 7.8 / 7.0 mm | 7.0 / 5.2 | 5.8 / 4.2 | 5.4 / 3.7 |

- 第 10000 到 20000 个 iteration 之间 eval 的平均值：验证集误差 PM 32.8 mm、CQ 47.4 mm；训练集误差 PM 19.4 mm、CQ 34.7 mm；验证集 return PM 0.768、CQ 0.719。
- 两组的 success（验证集和训练集，EMA）、导出闭环 success、站立测试（不摔倒）在第 5000 个 iteration 以后都是 100%。三个 guard 全程没有跳过任何一步，每次 eval 都有 `training_state_preserved=1`。
- 结论：
  - 正式规模下同样是 PartyMimic 配方更好，跟踪误差约为 CQ 的 70%（验证集）和 56%（训练集），速度也快约 30%。和 512 env 的结论一致。
  - CQ 的世界模型预测误差更低，但跟踪效果更差。
- 过拟合：PM 的训练集误差一直从 46 mm 降到 19 mm，验证集从第 4000 个 iteration 起就停在约 32 mm。LAFAN1 只有 40 条片段，后面的训练主要提升的是对训练片段的跟踪。
- Stage 2 teacher：选 `s1_pm/checkpoints/policy_0018000.pt`。按 40 条片段加权，它的 EMA 误差最低（21.1 mm，验证集 32.3 mm）。从第 16000 到 20000 个 iteration，各 checkpoint 之间相差不到 1 mm。
- 局限：只跑了一个 seed；验证集只有 7 条片段，所以 success 指标分不出高下；这次没有在浏览器里录正式运行的 checkpoint。

### 2.2.5 正式规模 Stage 2（2026-11-29，实验室 RTX 4090 48 GB，驱动 550）

- 环境：在 4090-48-1 的 7 号卡上跑，用手册 2.1 节的 torch `2.14.1+cu126`、warp `1.19.0+cu12`，代码 `26ff124`。teacher 是 2.2.4 节的 `policy_0018000.pt`，从 4090-48-4 用 `scp -3` 拷过来，两边的 sha256 一致。
- 设置：spec 默认值（1024 env，minibatch 1024，每个 iteration 采 64 步，top-p 0.9，T 1.0），seed 1，5000 个 iteration。运行目录 `runs/s2_main`。
- 耗时：每个 iteration 约 2.4 s，显存不到 10 GB。每 1000 个 iteration 一次的 checkpoint 导出在 CPU 上做，因为别人的任务占着 CPU，每次要 20–40 分钟。完整质量评估每次约 140 s。
- 结果（32 个直立起点 × 8 个采样，20 s，free 表示不推）：

| 指标 | 0（未训练） | 1000 | 2000 | 3000 | 4000 | 5000 |
|---|---|---|---|---|---|---|
| free 姿态多样性 `apd_pose` | 0.049 m | 0.129 | 0.059 | 0.040 | 0.122 | 0.130 |
| free 根部多样性 `apd_root` | 0.50 m | 1.13 | 0.15 | 0.14 | 0.79 | 0.67 |
| free 关节加速度平均 | 10.4 m/s² | 3.8 | 1.3 | 1.3 | 2.7 | 3.9 |
| free 存活 / 倒地卡死 | 100% / 0% | 81% / 15% | 98% / 2% | 97% / 1% | 96% / 3% | 91% / 8% |
| 2.4 m/s 推后存活 | 99% | 78% | 81% | 82% | 86% | 81% |
| 9.8 m/s 推后恢复 | 68% | 63% | 64% | 62% | 63% | 61% |
| held-out 交叉熵 训练片段 / 验证片段 | 7.98 / 7.99 | 1.14 / 5.79 | 0.86 / 5.94 | 0.80 / 5.96 | 0.74 / 6.13 | 0.72 / 6.19 |

- 每次 eval 都有 `teacher_unchanged=1` 和 `training_state_preserved=1`。step-1000 到 step-4000 都已导出并发布。
- 解读：
  - 未训练的先验（码近似随机）不会摔，但只是原地抖动（加速度 10 m/s²），所以存活率不能单独拿来评价先验。
  - 训练后的先验能生成连贯的动作：多样性是未训练时的 2.5–2.7 倍，加速度约为 1/3。但多样性随训练大幅波动，第 2000–3000 个 iteration 落进低谷，机器人基本站着不动。
  - 生成码的熵比例在 0.34–0.91 之间来回变化（teacher 的码约为 0.98），用到的第一个 token 取值从 422 到 1871 不等（teacher 用到约 2400 个）。
  - 验证片段的交叉熵一直在升，说明先验只学到了 33 条训练片段（2 h）的动作。
- 采样诊断（本机 5060，16 个起点 × 8 个采样；默认设置那一组的数值与实验室结果一致，step-1000 是 0.131 对 0.129 m，step-3000 是 0.043 对 0.040 m）：
  - step-3000 去掉 top-p 截断（top-p 1.0 / T 1.0）后，姿态多样性从 0.043 升到 0.092 m，根部多样性从 0.15 升到 0.35 m，但倒地卡死从 2% 升到 11%。
  - 提高温度（T 1.3–1.5）也能把多样性拉到约 0.10 m，但关节加速度是 7.8 m/s²，接近未训练的抖动水平，不算有效的多样性。
  - 结论：top-p 截断造成了低谷期大部分的塌缩，但先验本身的分布也受限于数据量。spec 的采样设置没有改。
- 推荐 checkpoint：step-4000。它的多样性接近最高，摔倒最少。
- 浏览器检查：在 0.9.3 的训练页面里打开 step-4000，操作了起始姿态 0–5 和采样种子 0–3，录像为 `runs/s2_main/recordings/e42c1ab6-831b-4530-990d-90ad740af759.rrd`。
  - 录像 56.6 s，`complete: true`；先验哈希 `88596bcc…` 等于服务器上 step-4000 的 `prior.onnx`，底座哈希 `4b8b7d4d…` 等于该运行的 `base.mini`。
  - 9 段中，有几段在走（例如一段 15 s 走了 1.6 m，身体相对速度 0.17 m/s），有几段基本站着（0.02–0.03 m/s）。骨盆一直在 0.75–0.79 m，没有摔倒。
- 下一步：换成 LAFAN + AMASS + 100STYLE + ground-motions（约 57 h，见 2.3 节），重新训练 teacher 和先验。

### 2.3 后续

1. A/B 已在 512 env（2.2.1）和 4096 env（2.2.4）上完成，保留 PartyMimic 配方为默认值。还没做的：用多个 seed 复核，以及检查倒地起身类片段的跟踪效果。
2. Stage 2（AR prior）：正式规模已经跑完（2.2.5），先验能生成动作，但受 2 小时数据所限、多样性波动。下一步换成 any4hdmi 的 AMASS、100STYLE、ground-motions 加 LAFAN（约 57 h），重新训练 teacher 和先验；MotionDecode 留作评估集。
3. 摇杆 CoLA（steering）：去掉注视，命令改为 4 维。代码里还有 `NECK = slice(25, 27)`、`HEAD_PAN`、`head_tilt_link`，目前无法运行。
4. get-down：`HEAD = 2`、头部高度特征，还有 `AMP_BODIES` 和手腕接触刚体里的 `head_tilt_link`、`wrist_hand_link`，目前无法运行。
5. `pyproject.toml` 里的 `dollhouse-robots` 依赖和 Dollhouse 常量模块：确定不再需要后删除，删除后要重新生成 `uv.lock`。

## 3. 环境与坑

- WSL 环境：`~/.venvs/super-gpc`（按 `uv.lock` 安装 `--extra cu130`）；冒烟训练脚本是 `~/gpc-scratch/smoke.sh NAME ITERS [--set ...]`，数据在 `~/gpc-data/lafan-g1-29`，运行目录在 `~/gpc-runs`。5060 上第一次编译约 10 分钟，之后每个 iteration 约 0.45 s（512 env）。
- CPU smoke 环境变量：`MUJOCO_GL=disable MJLAB_WARP_QUIET=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<repo>/src`。沙箱里 rerun-sdk、pyarrow、imageio-ffmpeg 装不上（磁盘），需要 stub `imageio_ffmpeg`。64 env、horizon 8 时约 10 s/iteration。
- 数据是私有的，本地测试要用合成片段或 LAFAN1 转换结果。
- 仓库工作区是 CRLF：看 diff 用 `git diff --ignore-cr-at-eol`；在挂载目录里用 `git --no-optional-locks`，避免残留 index.lock。
- 不要修改 D:\P-BFM 和 D:\PartyMimic 的源码。
- 显卡：32 GB 足够；24 GB 卡把 `probe_share` 设为 0。共享服务器上不要和别人的任务叠在同一张卡上。
