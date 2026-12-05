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

## 2. 29 自由度 G1：Stage 1、Stage 2、摇杆、get-down 已完成

计划见 `docs/PLAN_29dof_stage1.md`。所有决策都写进了 `docs/spec.md`（"Robot port status"、"Motion data"、"Robot and actuation"、观测与维度、跟踪刚体）。

### 2.1 已完成

- **机器人常量**：新建 `asset_zoo/robots/unitree_g1_29/g1_29_constants.py`。
  - 模型用 mjlab 自带的 G1 XML（随 mjlab 固定），校验 SHA-256 `febdcbef…`。
  - 关节为 29 个，SDK 顺序；执行器按 BeyondMimic 规则，手腕 pitch/yaw 是 4010 电机，effort 5 N·m，action scale 0.0745。
  - 默认姿态为屈膝姿态，手腕为 0。
  - 跟踪刚体 14 个，骨盆在第 0 位、躯干在第 1 位。
  - 16 个文件原来导入 `G1` 的地方都改成导入它。Dollhouse 常量模块当时保留未引用，后来已删除（见 2.3 第 5 条）。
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

### 2.2.6 合并数据（57 h）上的正式规模 Stage 1 A/B 和 Stage 2（2026-11-30 至 12-01，实验室 4090-48-4，驱动 550）

- 数据：spec "Motion data" 一节的合并数据，训练集 13,549 条，验证集 492 条。代码 `fc69c3a`，torch `2.14.1+cu126`、warp `1.19.0+cu12`。
- **Stage 1**：spec 默认值，4096 env，seed 1，各跑 20000 个 iteration。PM 在 3 号卡，CQ 在 5 号卡，同时跑。运行目录 `runs/s1u_pm`、`runs/s1u_cq`。

| EMA 刚体误差（验证 / 训练） | 2000 | 6000 | 10000 | 14000 | 20000 |
|---|---|---|---|---|---|
| PM | 39.3 / 38.1 mm | 35.3 / 34.5 | 35.3 / 33.7 | 34.0 / 32.9 | **33.9 / 32.0** |
| CQ | 60.5 / 57.3 mm | 56.0 / 51.2 | 53.4 / 48.7 | 51.4 / 47.9 | 51.1 / ≈49 |

  - 每个 iteration：PM 0.36 s，CQ 0.51 s。验证集 EMA normalized return 在第 20000 个 iteration 时，PM 0.765，CQ 约 0.72。两组的 success 都是 1.00，每次 eval 都有 `training_state_preserved=1`。
  - 结论：PM 的误差比 CQ 低约三分之一，和只用 LAFAN 时一致。验证集和训练集只差约 2 mm；只用 LAFAN 时差 9–12 mm，说明换数据后不再过拟合。两组在第 14000 个 iteration 之后都基本不再下降。
  - teacher：`s1u_pm/checkpoints/policy_0020000.pt`（sha256 `04ea832c…`）。第 17000–20000 个 iteration 之间，验证集误差只在 33.6–33.9 mm 之间波动，按手册的规则取最新的一个。
- **Stage 2**（`runs/s2u_main`）：spec 默认值，1024 env，seed 1，5000 个 iteration，在等卡脚本分到的卡上跑。每个 iteration 约 2.6 s；算上 eval、质量评估和导出，平均约 3.7 s。

| 指标（32 个直立起点 × 8 个采样，20 s） | 0 | 1000 | 2000 | 3000 | **4000** | 5000 |
|---|---|---|---|---|---|---|
| free 姿态多样性 `apd_pose` | 0.048 m | 0.133 | 0.119 | 0.116 | **0.099** | 0.111 |
| free 根部多样性 `apd_root` | 0.24 m | 0.51 | 0.80 | 0.74 | **0.71** | 0.63 |
| free 关节加速度平均 | 9.9 m/s² | 2.5 | 2.5 | 2.3 | **2.2** | 2.3 |
| free 倒地卡死 | 0% | 15% | 4.7% | 6.2% | **4.9%** | 7.6% |
| 2.4 m/s 推后存活 | 100% | 75% | 89% | 92% | **92%** | 86% |
| 9.8 m/s 推后恢复 | 84% | 41% | 54% | 61% | **83%** | 71% |
| held-out 交叉熵 训练片段 / 验证片段 | 7.95 / 7.94 | 2.61 / 3.28 | 2.45 / 3.24 | 2.34 / 3.22 | **2.30 / 3.23** | 2.26 / 3.17 |

  - 和只用 LAFAN 的 2.2.5 节相比：验证片段交叉熵一直在降（LAFAN 时一直在升）；多样性不再大起大落（LAFAN 时在 0.04–0.13 m 之间波动）；生成码的熵比例稳定在 0.82–0.96（LAFAN 时是 0.34–0.91）；9.8 m/s 推后恢复从 63% 升到 83%。每次 eval 都有 `teacher_unchanged=1` 和 `training_state_preserved=1`。
  - 推荐 checkpoint：step-4000（`policy_0004000.pt`，sha256 `38285ded…`）。它抗推最好，关节最平稳，摔倒接近最少。
  - 浏览器录像 `runs/s2u_main/recordings/861c3d30-a5c8-4cdd-bb07-5b333ce4aa4d.rrd`：83.4 s，`complete: true`，先验哈希 `22c0ae53…` 等于 step-4000 的 `prior.onnx`。共 15 段（起始姿态/种子），5 段在走（20 s 内骨盆移动 0.3–1.2 m），10 段基本站着。骨盆高度一直在 0.72–0.80 m，没有摔倒。
- **站立比例统计**（本机 5060，step-4000，32 × 8 个采样，20 s，不推，种子 0 和 1；按 2 s 窗口分类：骨盆速度低于 0.1 m/s 且肢体相对骨盆的速度低于 0.05 m/s 算静止）。临时脚本 `~/gpc-scratch/s2u_stand/stand.py`，没有提交，结果在同目录的 `stand.json`。

| | 静止 | 原地动 | 走动 | 20 s 内移动超过 0.5 m | 倒地卡死 |
|---|---|---|---|---|---|
| top-p 0.9（spec） | 34% | 16% | 48% | 57% | 4.3% |
| top-p 1.0 | 14% | 23% | 59% | 67% | 5.9% |
| 参考数据 训练 / 验证 | 11% / 5% | 16% / 13% | 73% / 82% | — | — |

  - 默认采样下静止的时间是参考数据的 3 倍，而且越往后越多：静止比例从开头 2 s 的 12% 升到最后的 36–40%。去掉 top-p 截断后接近参考数据。spec 的采样设置没有改；CoLA 按 spec 从完整分布采样，不受这个影响。
- **CQ teacher 的 Stage 2 对照**（`runs/s2u_cq`）：teacher 是 `s1u_cq/checkpoints/policy_0020000.pt`（sha256 `4e21ff15…`，验证集 EMA 误差 51.1 mm），其余设置与 `s2u_main` 相同。2026-12-02 16:44–22:20 在 4090-48-4 的 3 号卡上跑完。

| 指标（同上） | PM step-4000 | CQ step-4000 | PM 1000–5000 平均 | CQ 1000–5000 平均 |
|---|---|---|---|---|
| free 姿态多样性 | 0.099 m | 0.125 | 0.116 | 0.122 |
| free 根部多样性 | 0.71 m | 0.74 | 0.68 | 0.80 |
| free 关节加速度 | 2.16 m/s² | 2.39 | 2.35 | 2.48 |
| free 倒地卡死 | 4.9% | 4.5% | 7.8% | 5.4% |
| 2.4 m/s 推后存活 | 92% | 91% | 87% | 88% |
| 9.8 m/s 推后恢复 | 83% | 62% | 62% | 59% |
| 验证片段交叉熵 / 准确率 | 3.23 / 0.24 | 3.70 / 0.17 | 约 3.2 | 约 3.7 |

  - 站立比例（CQ step-4000，sha256 `42aa1eef…`，统计方法同上，结果在 `stand_cq.json`）：top-p 0.9 时静止 27%、走动 51%、20 s 内移动超过 0.5 m 的占 59%、倒地卡死 4.3%；top-p 1.0 时依次为 9%、63%、65%、5.5%。PM 对应是 34% / 48% / 57% / 4.3% 和 14% / 59% / 67% / 5.9%。
  - 结论：两种 teacher 训出来的先验总体相当。PM 的码更容易预测（交叉熵低约 0.5），它的 step-4000 抗强推最好。CQ 的先验稍微更爱动（静止少 5–7 个百分点），摔倒略少。9.8 m/s 推后的恢复率在不同 checkpoint 之间相差 ±20 个百分点，5 个 checkpoint 平均后两组只差 3 个点。只有一个 seed，这些差别大多在噪声范围内。Stage 1 跟踪误差差了 17 mm，并没有明显转化成 Stage 2 的优势。继续用 PM 先验。

### 2.2.7 摇杆 CoLA 移植到 29 自由度（2026-12-02，本机 RTX 5060 8 GB，驱动 592.01）

- 计划见 `docs/PLAN_29dof_joystick.md`，决策写进了 spec 的 "Standing at stops" 一节。
  - G1-29 没有颈部关节和头部刚体，所以去掉了空闲注视，指令改回 G1 gpc 原版的 4 维（速度加朝向）。
  - 保留了停下时站稳：停止概率 0.3，停 3–10 s；静止奖励和脚部滑动惩罚，手臂姿态惩罚。
  - critic 的特权特征从 7 维变为 6 维。
  - 导出图里不再有解析颈部目标，控制器去掉了 look 摇杆和 auto look。
- 设置：先验是 2.2.6 节的 `s2u_main/policy_0004000.pt`。512 env，eval 128 env × 400 步，其余是 spec 默认值（rollout 16 步，minibatch 2048，seed 1729）。先跑 300 个 iteration，再从 `resume.pt` 续训到 1000。脚本是 WSL 里的 `~/gpc-scratch/joy.sh`，运行目录 `~/gpc-runs/joy_smoke`。每个 iteration 约 1.3 s，显存不到 8 GB。
- eval（同一组种子；第 0 个 iteration 是冻结的先验）：

| 指标 | 先验 | 100 | 300 | 500 | 700 | **1000** |
|---|---|---|---|---|---|---|
| 任务奖励 | 1.22 | 1.37 | 1.61 | 1.73 | 1.94 | **2.22** |
| success（G1 gpc 阈值） | 8.6% | 10.9% | 30.5% | 34.4% | 43.8% | **46.9%** |
| 速度误差 | 0.61 m/s | 0.57 | 0.56 | 0.55 | 0.51 | **0.44** |
| 朝向误差 | 1.13 rad | 1.00 | 0.50 | 0.35 | 0.29 | **0.35** |
| 停下时骨盆速度 | 0.20 m/s | 0.13 | 0.12 | 0.10 | 0.09 | **0.11** |
| 存活 | 98% | 99% | 100% | 100% | 100% | **100%** |
| 与先验的 KL（4 个 token 合计） | 0 | 0.07 | 0.47 | 0.93 | 0.97 | 1.20 |

  - 训练时先学会的是转向和停下站稳，大约到第 500 个 iteration 才开始学走。到第 500 个 iteration 为止，只在移动时计分的方向奖励反而从 0.23 降到 0.08。
  - 每次 eval 都有 `training_state_preserved=1`，`preservation.jsonl` 共 11 条。eval 时训练中的 episode 正在进行。
  - 续训：日志里有 `[resume] iteration 300`，第 400 个 iteration 的结果接着前面的趋势。
- 导出（每 100 个 iteration 一次，共 10 次）：
  - parity：32 个样本上关节目标最大差 1.2–1.7e-6。step-1000 有 1 个样本采样到的 token 不同，是浮点舍入恰好落在采样边界上，按设计跳过比较。
  - 闭环（在 MuJoCo 里用 bundle 自己的 `policy.py`，跑 700 步）：都没有摔倒；token 不一致 0–3 步；动作最大差不超过 5.2e-6。
  - 闭环脚本里各段后半程的身体系平均速度：

| checkpoint | 站 6 s | 前进 0.8 m/s | 右移 0.6 m/s | 转向 1.5 rad |
|---|---|---|---|---|
| 300 / 500 | 0.00 | 0.00 | 0.00 | 0.00–0.02 |
| 900 | 0.00 | 0.67 | 0.01 | 0.05 |
| 1000 | 0.00 | 0.72（侧向 −0.13） | 0.08 | 0.04 |

- 浏览器录像：在本机 0.9.3 的训练页面（`miniverse serve ~/gpc-runs`，8766 端口）打开 step-1000，用摇杆操作。录像为 `~/gpc-runs/joy_smoke/recordings/918ece8f-1100-4432-8b68-60489cad13af.rrd`：29.9 s，`complete: true`；策略哈希 `abe113ff…` 等于 step-1000 的 `policy.onnx`，底座哈希 `6e20abd5…` 等于该运行的 `base.mini`。
  - 前进（指令约 1.1 m/s）：实际 0.5–1.2 m/s，平均约 0.75 m/s，朝向误差 0.3 rad 以内。
  - 松开摇杆后约 1 s 停下，之后速度在 ±0.05 m/s 以内，一直站着。
  - 后退（指令约 −1.4 m/s）：实际平均约 −0.4 m/s。
  - 侧移（±1.5 m/s）：基本没有跟上，侧向速度平均 0.1–0.3 m/s，有一段方向反了。
  - 21.7–25.4 s 指令为 0，但速度达到 2.9 m/s，骨盆降到 0.64 m 后又恢复，没有摔倒。这段像是外部推动，来源待确认。
- 结论：摇杆移植后，训练、eval、续训、导出、发布和浏览器操作都在 29 自由度上跑通了，策略学会了转向、停下站稳和往前走。侧移和后退还没学会；这次只跑了 G1 gpc 预算（5 亿步）的 1.6%，正式规模要放到实验室跑（4096 env）。
- 局限：只跑了一个 seed 和 512 env；没有和"完全按 G1 gpc 原版设置停下"做对照；get-down 还没有移植。

### 2.2.8 摇杆正式规模（2026-12-02，实验室 4090-48-4，驱动 550）

- 环境：代码 `5a41c6b`，torch `2.14.1+cu126`、warp `1.19.0+cu12`。用 `docs/LAB_TRAINING.md` 6.1 节的命令，由等卡脚本分到 5 号卡，17:13–22:45 跑完。运行目录 `runs/joy_main`。
- 设置：spec 默认值，4096 env，rollout 16 步，minibatch 2048，seed 1729，7630 个 iteration（约 5 亿步，即 G1 gpc 的预算上限）。先验是 `s2u_main/policy_0004000.pt`。每个 iteration 约 2.2 s，显存约 10 GB。
- eval（128 env × 400 步，同一组种子；第 0 个 iteration 是冻结的先验）：

| 指标 | 先验 | 500 | 1000 | 2000 | 4000 | 7500 | 7629 |
|---|---|---|---|---|---|---|---|
| success（G1 gpc 阈值） | 8.6% | 61% | 69% | 74% | 70% | 68% | 66% |
| 速度误差 | 0.60 m/s | 0.33 | 0.29 | 0.27 | 0.27 | 0.27 | 0.27 |
| 朝向误差 | 1.15 rad | 0.26 | 0.24 | 0.23 | 0.21 | 0.22 | 0.22 |
| 停下时骨盆速度 | 0.17 m/s | 0.08 | 0.08 | 0.07 | 0.08 | 0.08 | 0.07 |
| 存活 | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

  - 大约第 1000–2000 个 iteration 就收敛了。第 5000–7629 个 iteration 之间，success 平均约 70%，速度误差 0.27 m/s。
  - 77 次 eval 都有 `training_state_preserved=1`。非足部接触不超过 0.02，执行器饱和为 0，与先验的 KL 稳定在 1.0–1.1。
- 导出：每 100 个 iteration 一次，共 77 次，parity 最大差不超过 2.1e-6。闭环检查都没有摔倒，token 不一致 0–1 步，动作最大差不超过 3.8e-6。闭环里两段指令的实际速度：

| checkpoint | 500 | 1000 | 2000 | 4000 | 6000 | 7500 | 7600 |
|---|---|---|---|---|---|---|---|
| 前进 0.8 m/s | 1.04 | 0.62 | 0.70 | 0.90 | 0.80 | **0.83** | 0.55 |
| 右移 0.6 m/s | 0.17 | 0.48 | 0.46 | 0.56 | 0.52 | **0.59** | 0.54 |

- 推荐 checkpoint：step-7500。闭环里前进和侧移都最接近指令，eval 指标和其他 checkpoint 一样高。
- 浏览器录像：在实验室训练页面（8765 端口转发）打开 step-7500，用摇杆和 Facing 滑条操作。
  - 两段录像：`runs/joy_main/recordings/312e76a3-46bf-4769-997f-9467141b2ce5.rrd`（41.0 s）和 `ddd8f7f9-3556-4ffa-984c-4e787c0caec5.rrd`（26.7 s），都是 `complete: true`。策略哈希 `6468fd3e…` 等于 step-7500 的 `policy.onnx`，底座哈希 `17f19edc…` 等于该运行的 `base.mini`。
  - 按指令分段，下面是每段后 2/3 时长的平均速度（指令 → 实际，身体系）：

| 指令 | 实际 |
|---|---|
| 前进 1.46 m/s | 1.43 m/s |
| 后退 1.45 / 1.41 m/s | 0.95 / 0.76 m/s |
| 左移 1.49 / 1.40 m/s | 1.01 / 1.00 m/s |
| 右移 1.48 / 1.37 / 1.48 m/s | 1.06 / 1.09 / 1.15 m/s |
| 停下（7 段，0.8–11.6 s） | 0.00–0.03 m/s，有两段是刚松开摇杆的减速过程（0.1–0.26 m/s） |

  - 骨盆最低 0.68 m（快速侧移时），没有摔倒。停下时朝向误差 0.1–0.2 rad；第二段录像最后 10 s 平均 0.52 rad，应该是拖了 Facing 滑条在转身，但没能逐帧确认收敛过程。
- 结论：正式规模下，摇杆策略能前进、后退、左右侧移、转向和停下站稳。前进几乎完全跟上指令；后退和 1.5 m/s 的侧移只能达到指令的 55–75%。本机 1000 个 iteration 时还不会的侧移，正式规模下学会了。
- 局限：只跑了一个 seed；没有和"不用先验、直接 PPO"或"G1 gpc 原版停下设置"做对照；也没有测抗推。

### 2.2.9 get-down 移植到 29 自由度（2026-12-03，本机 RTX 5060 8 GB）

- 计划见 `docs/PLAN_29dof_get_down.md`，改动写进了 spec 的 Get-down 一节：
  - 去掉头部特征（critic 特征 9 → 8，AMP 关键刚体去掉头），头部碰撞体在 `torso_link` 上，头着地算进躯干冲击。
  - 手腕接触刚体改为 `*_wrist_pitch_link` 和 `*_wrist_yaw_link`（有碰撞体的两节）。AMP 帧 86 维，转移 172 维。
  - AMP 参考：bones-floor 不在我们的数据里，改用合并数据中 10 个"站立 → 躺到背上"的窗口（扫出 22 段，取下降最慢的 13 段，看缩略图后去掉 3 段躺下后抬腿或蜷着的）。`pelvis_low` 改为参考躺背时骨盆高度中位数 0.06 m。
  - 冲击阈值 327 N 正好等于 G1-29 体重，`pelvis_stand` 0.78 m 与摇杆策略站立实测 0.785 m 一致，都没改。
- 起点库：`gpc-collect-joystick-starts`，摇杆 `joy_main` step-7500（sha256 `3781474a…`），1024 env，1500 步，59,387 个状态，15,313 次推力，0 次摔倒，用时 2 分钟。
- 冒烟训练 `~/gpc-runs/gd_smoke`：先验 `s2u_main` step-4000，512 env，seed 1729，400 个 iteration，再从 `resume.pt` 续训到 420（`[resume] iteration 400`，正常）。6 次 eval 都有 `training_state_preserved=1`；step-100 导出 parity 最大差 1.8e-6，闭环 token 不一致 0 步。

| eval | 冻结先验 | 近似阻尼（直接倒） | it 200 | it 300 | it 400 |
|---|---|---|---|---|---|
| 最后躺在背上 | 0% | 33% | 95% | 96% | 0% |
| 最后骨盆高度 | 0.76 m | 0.12 | 0.089 | 0.082 | 0.77 |
| 峰值下降速度 | 0.38 m/s | 2.23 | 0.92 | 0.80 | 0.35 |
| 躯干冲击峰值 | 0 | 1.83 kN | 0.22 | 0.11 | 0 |

- 问题：第 300 个 iteration 学会了平稳躺下，之后在第 310–365 个 iteration 慢慢退回站立。三个诊断（各 400 个 iteration，同样设置）：

| 训练时躺背比例 | it 300 | it 340 | it 400 | it 400 eval |
|---|---|---|---|---|
| 默认 | 57% | 5% | 0% | 0% |
| A：冲击权重不爬升 | 61% | 55% | 56% | 99% |
| B：参考去掉开头 1 s 站立 | 62% | 42% | 2% | 2% |
| C：默认，seed 1730 | 52% | 15% | 3% | 1% |

- 结论：退化由冲击惩罚权重的爬升引起（权重到最终值的 55–70% 时发生），和 seed、参考开头的站立无关。A 虽然一直能躺下，但按最终权重打分时躯干冲击很重。
- 未定：spec 的爬升长度（500 个 iteration）是按 4096 env 定的；512 env 时每个 iteration 的数据少 8 倍，爬升相当于快了 8 倍。正式规模下会不会退化，要在实验室按 spec 设置验证（结果见 2.2.10）。

### 2.2.10 正式规模 get-down（2026-12-03，实验室 RTX 4090 48 GB，驱动 595.84）

- 环境：4090-48-4 的 2 号卡，代码 `9b25298`，用 `docs/LAB_TRAINING.md` 6.2 节的命令。运行目录 `runs/gd_main`，18:32–20:29 跑完，每个 iteration 约 3.3 s。
- 起点库 `data/starts/joy7500.pt`：摇杆 `joy_main` step-7500（sha256 `3781474a…`），4096 env，1500 步，237,543 个状态，61,543 次推力，0 次摔倒。
- 设置：spec 默认值，4096 env，rollout 16 步，minibatch 2048，seed 1729，2000 个 iteration；冲击权重在第 0–500 个 iteration 爬升。先验 `s2u_main` step-4000。
- eval（144 个回合：9 种推力 × 16 个起点，每 100 个 iteration 一次）：

| iteration | 100 | 300 | 500 | 800 | 1000 | 1100 | 1400 | 1500 | 1700 | 1800 | 1900 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 最后躺在背上 | 97% | 100% | 70% | 66% | 100% | 60% | 80% | 99.5% | 85% | 100% | 99.6% | 34% |
| 最后骨盆高度 (m) | 0.085 | 0.064 | 0.197 | 0.185 | 0.072 | 0.253 | 0.140 | 0.079 | 0.142 | 0.073 | 0.080 | 0.445 |
| 峰值下降速度 (m/s) | 0.80 | 0.73 | 0.67 | 0.66 | 0.70 | 0.64 | 0.69 | 0.73 | 0.68 | 0.73 | 0.69 | 0.51 |
| 躯干冲击峰值 (kN) | 0.17 | 0.16 | 0.08 | 0.08 | 0.16 | 0.09 | 0.12 | 0.16 | 0.11 | 0.14 | 0.12 | 0.04 |

  - 20 次 eval 存活都是 100%，`training_state_preserved=1`，执行器饱和不超过 0.2%，与先验的 KL 在 1.1–1.6。
  - 没有像本机 512 env 那样在爬升期间一次性退回站立：爬升结束后（第 500 个 iteration 以后）仍有 6 次 eval 躺背比例 ≥ 99%。但躺背比例来回波动，第 500、800、1100、1400、1700、2000 个 iteration 掉到 34–85%，最后一个 checkpoint（2000）大部分回合站着不动。原因没有诊断。
- 导出：20 次，parity 最大差 5.8e-6，闭环 token 不一致 0–1 步，动作最大差 7.2e-6。闭环检查里最后的躯干高度（m）和地面冲击峰值：

| checkpoint | 原地站立后躺下 | 前推 1 m/s 后 | 后推 1 m/s 后 |
|---|---|---|---|
| step-1800 | 0.071 | 0.077 | 0.073 |
| step-1900 | 0.077 | 0.127 | 0.088 |
| step-2000 | 0.832（没躺下） | 0.829（没躺下） | 0.796（没躺下） |
| 近似阻尼 | — | 0.126 | 0.094 |

  - get-down 的地面冲击峰值 0.9–1.3 kN，近似阻尼（直接倒）是 3.3 kN 和 5.2 kN。
- 推荐 checkpoint：step-1900（eval 99.6% 躺背，闭环三种情况都躺下）。
- 浏览器录像：在实验室训练页面打开 step-1900，切换起始状态、推力和控制器。
  - 录像 `runs/gd_main/recordings/0ba07247-3077-4643-9555-d7dfb927dc33.rrd`：20.0 MB，4769 帧，95.4 s，帧号连续，文件末尾有完成标记（和之前 `complete: true` 的录像一样）。策略哈希 `f5b596b0…` 等于 step-1900 的 `policy.onnx`，底座哈希 `99fa9ad9…` 等于该运行的 `base.mini`。
  - 共 16 个回合。下表用录像里的躯干位姿判定：躯干低于 0.2 m 且胸口轴 z > 0.8 算躺在背上。

| 控制器 | 回合 | 躺到背上 | 用时 | 峰值下降速度 | 最后骨盆高度 |
|---|---|---|---|---|---|
| get-down | 11 个完整回合（5 种起始状态；无推力、前推、后推、左推） | 11/11 | 2.8–3.4 s | 0.53–0.67 m/s | 0.071–0.082 m |
| 近似阻尼 | 2 个（都是后退行走 + 前推 1 m/s） | 2/2 | 0.8 s | 1.43 m/s | 0.085–0.090 m |

  - 另外 3 个 get-down 回合在躺下前就切走了（0.9 s、1.9 s、2.3 s），当时躯干在 0.19–0.68 m，还在下降，不算失败也不算成功。
  - 动作过程一致：先弯腰下蹲（胸口轴 z 最低到 -0.8 左右，躯干前倾），躯干降到约 0.2 m 时向后滚，翻成背朝下躺稳。
- 结论：正式规模下 get-down 能从站立、行走和刚被推的状态平稳躺到背上，下降速度约为直接倒的一半，地面冲击约为直接倒的 1/3–1/4。但训练后期躺背比例不稳定，要挑 checkpoint，最后一个 checkpoint 不能直接用。
- 局限：只跑了一个 seed；波动的原因没有诊断；录像只覆盖了 9 种推力里的 6 种（没有左推 1 m/s 和右推）。

### 2.2.11 多技能打包（Stage A，2026-12-05，本机 WSL，只用 CPU）

- 目标：spec "Multi-skill RLFT" 一节的 Stage A。不重新训练，把摇杆 adapter、get-down adapter 和不带条件的先验放进同一个 ONNX 图和同一个 Miniverse bundle，运行时用 `skill` one-hot 切换，不换权重。Stage B（一个共享 adapter）还没开始。
- 代码：`src/super_gpc/tasks/skills/`（`export.py` 和控制器模板 `miniverse_skills_policy.py`），入口 `gpc-pack-skills`（`scripts/pack_skills.py`）。基于 `8b32a48`，和本节在同一个提交里。
- 输入（从实验室拷到本机 `runs/skills_pack_inputs/`）：
  - 摇杆 `joy_main` 的 `policy_0007629.pt`（sha256 `28397dda…`）
  - get-down `gd_main` 的 `policy_0001500.pt`（`8240ae77…`）
  - 起点库 `joy7500.pt`（`229f8f79…`），只用来取一致性检查的样本
  - get-down 用 step-1500，不是 2.2.10 推荐的 step-1900：打包要读 native `policy_*.pt`，手上只有 step-1500 和 step-2000 两个。step-1500 的 eval 躺背比例是 99.5%（2.2.10 的表）。
- 命令（WSL 的 venv 是在加入口之前装的，没有 `gpc-pack-skills` 这个命令，所以用模块方式跑；重新 `uv sync` 之后两种写法等价）：

```bash
python -m super_gpc.scripts.pack_skills   --joystick runs/skills_pack_inputs/policy_0007629.pt   --get-down runs/skills_pack_inputs/policy_0001500.pt   --starts runs/skills_pack_inputs/joy7500.pt   --run-dir ~/gpc-runs/skills_pack2
```

- 入口改过一次：最早是 `--out <bundle 源目录>`，记录写在 `gpc-skills.json`（`runs/skills_pack/bundle/` 里留着那一版的产物）。现在是 `--run-dir`：bundle 在 `<run-dir>/bundle/`，记录在 `<run-dir>/pack.json`。闭环检查通过后，run 目录成为一个 Miniverse run，带一个已发布的 checkpoint（step 取摇杆的 7629，标签 `joystick-7629+get-down-1500`），`miniverse serve` 可以直接打开，录像存进 `<run-dir>/recordings/`。同一个 run 目录只能打包一次。
- 一致性（记录在 `<run-dir>/pack.json`；ONNX sha256 `fcc07d32…`，`policy.py` `2a273049…`。四次打包的这两个哈希相同，下面两张表的数字在 `skills_pack2` 的 `pack.json` 里也一样）：

| 检查 | 样本 | token 不一致 | 最大差 |
|---|---|---|---|
| 合并图 vs 单任务摇杆图（native） | 11 | 0 | 动作 0 |
| 合并图 vs 单任务 get-down 图（native） | 11 | 0 | 动作 0 |
| 合并图 native vs ONNX Runtime | 32（三个技能轮流） | 0 | 动作 4.5e-6，关节目标 1.8e-6 |

- 闭环检查：用 bundle 自己的 `policy.py` 和 ONNX，在 native MuJoCo 里连续跑一个技能序列，中途切技能时不重置观测历史和任务历史。每一步都用合并的 native 图从同样的输入重算一遍 token。

| 阶段 | 时长 | 结果 |
|---|---|---|
| 摇杆，原地站立 | 2 s | 后半段速度 0.003 m/s，骨盆 0.790 m |
| 摇杆，前进 0.8 m/s | 3 s | 后半段平均 0.765 m/s，骨盆最低 0.734 m |
| get-down | 4 s | 结束时躯干 0.065 m、骨盆 0.069 m（躺下的判定线是躯干 0.2 m） |
| 只用先验站起来 | 最多 60 s | 切换后 2.9 s 判定站起来（骨盆高于 0.6 m 且直立，连续 1 s，也就是约 1.9 s 时已经站起），结束时骨盆 0.790 m |

  - 共 594 步：`fell=false`，`lay_down=true`，`stood_up=true`。token 不一致 1 步，在先验阶段；其余步的动作最大差 6.2e-6。
  - 通过条件：摇杆阶段不摔倒，并且 get-down 阶段结束时躯干低于判定线。只用先验站起来只报告，不作为通过条件。
  - 先验阶段的结果只是一次采样（控制器的随机数种子固定为 0），不代表成功率。这次比探针的中位数（19 s）快得多；和探针不同的地方是这里只躺了 4 s 就切换（探针躺 8 s），而且是 native MuJoCo 单个环境。成功率见下面的探针。
- 检查本身改过两次：
  - 第一次用 get-down step-2000 打包，闭环里 get-down 阶段结束时骨盆还在 0.785 m（没躺下，和 2.2.10 一致），但当时的检查没有判这一条，还把之后一直站着算成了"站起来"。现在的规则是：`fell` 只在摇杆阶段判；`lay_down` 要求 get-down 阶段结束时躯干低于判定线；"站起来"只在从躺着开始的阶段计，站稳 1 s 就结束。
  - "直立"原来取错了四元数分量（用了 y、z，等于把偏航也算进去），同一条轨迹被报成第 28.9 s 才站起来；对照渲染图发现机器人几秒内就已经站着。改成骨盆 z 轴的世界 z 分量（x、y）后是 2.9 s。
  - 门禁复核：改完后用 step-2000 再打包一次，get-down 阶段结束时躯干 0.829 m，命令报 `closed loop failed: fell=False lay_down=False`，退出码 1。
- 速度：合并图每步跑三次先验（每个技能一次）。本机 CPU（Ryzen 9 8940HX）上 ONNX Runtime 单步 71–80 ms（四次打包分别是 71、73、72 和 80 ms），而 50 Hz 控制的一步是 20 ms，所以在这台机器的 CPU 上达不到实时。浏览器里更慢，见下面的浏览器检查。
- 站起来的探针（2026-12-04，本机 5060，768 个 MJLab env，脚本和结果在 WSL 的 `~/gpc-scratch/getup_probe2.py`、`getup60.json`，没有提交）：先用 get-down step-1500 躺 8 s（759 个 env 躺稳，骨盆 0.079 m），然后分三组各跑 60 s。

| 组 | env 数 | 60 s 内站起来 | 用时中位数 / p90 | 结束时还躺着 | 地面冲击峰值中位数 / p95 |
|---|---|---|---|---|---|
| 继续用 get-down adapter（对照） | 255 | 0% | — | 100% | 0.46 / 0.58 kN |
| 先验，全分布采样 | 253 | 55% | 19 s / 41 s | 26% | 1.02 / 1.96 kN |
| 先验，top-p 0.9 | 251 | 15% | 15 s / 44 s | 80% | 0.43 / 1.28 kN |

  - 全分布采样那组有 13 个 env 站起来以后又倒了，结束时站着的是 50%。
  - 结论：先验里有起身动作，但成功率和用时都不够当一个技能用。五个技能的目标需要单独训练一个起身 adapter。
- 浏览器检查（2026-12-05 夜间，本机 WSL 里 `miniverse serve ~/gpc-runs --port 8765`，页面开在 Claude 桌面应用的预览面板里，run `skills_pack2`）：
  - 起因：第一个 run（`skills_pack`）的 bundle 里，`skill` 命令带 `restart: "episode"`，在浏览器里一切技能回合就重开，没法从站立接着躺下。native 闭环检查不经过 Miniverse 的命令处理，查不出这个问题。去掉这一项后重新打包成 `skills_pack2`；两个 bundle 的 `bundle.json` 只差这一行，ONNX 和 `policy.py` 的哈希不变。
  - 做法：用查看器的 `setCommand` 接口按脚本下发命令，没有用鼠标操作界面上的控件。每隔约 0.17 s 仿真时间采一次控制器指标，共 618 个采样，从仿真 15.2 s 开始；在那之前机器人以摇杆技能、零命令站着。

| 阶段 | 仿真时间 | 结果 |
|---|---|---|
| 摇杆，原地站立 | 15.2–21.4 s | 速度 0.000 m/s，骨盆 0.789 m |
| 摇杆，前进 0.8 m/s | 21.5–32.8 s | 平均 0.66 m/s（后半段 0.62），骨盆最低 0.735 m |
| 摇杆，前进 0.8 m/s，同时改朝向 | 33.0–43.5 s | 平均 0.63 m/s（后半段 0.66）；朝向误差从 0.98 rad 降到 0.12 rad |
| get-down（停下 0.7 s 后切换） | 44.5–64.1 s | 切换后 1.8 s 躯干低于 0.2 m；结束时躯干 0.081 m、骨盆 0.079 m |
| 只用先验站起来 | 64.3–108.1 s | 切换后 27.7 s 骨盆高于 0.2 m，33.4 s 高于 0.6 m，之后 10.4 s 没有再低于 0.6 m；结束时骨盆 0.72 m |
| 切回摇杆，前进 0.6 m/s | 108.2–111.0 s | 最后 1.8 s 平均 0.63 m/s，骨盆最低 0.73 m，没有摔 |
| 摇杆，停下 | 111.2–117.1 s | 后半段速度 0.001 m/s，骨盆 0.785 m |

  - 连续性：三次切换前后 `policy_index` 一直递增（763 → 5856，每仿真秒 50 步），仿真时间没有回退，位置没有跳变。
  - 起身：这里只按骨盆高度判，没有判直立，和打包命令里的判定不同。33.4 s 是一次采样；native 闭环那次是 2.9 s，探针的中位数是 19 s。
  - 前进速度：命令 0.8 m/s 时实际 0.62–0.66 m/s，低于 native 闭环的 0.765 m/s。原因没查。
  - 速度：浏览器实时率 0.16–0.17，相当于一步控制约 120 ms。推理后端是 WebGPU 还是 WASM 没有确认。
  - 录像：`~/gpc-runs/skills_pack2/recordings/a5ccd7eb-e476-46ce-9e25-566f2ca59332.rrd`，39.9 MB，sha256 `d980f034…`，5855 帧，和回合的 5856 步对得上。从服务端重新下载的哈希和磁盘上的一致，`rerun rrd stats` 能把文件读完（13,819 个 chunk、43 个 entity path）。没有在 Miniverse 页面里回放过。
- 产物：本机 WSL 的 `~/gpc-runs/skills_pack2/`（`bundle/source.mini` 190 MB，sha256 `acae6179…`；`pack.json`；上面的录像）。`runs/skills_pack/bundle/` 是旧入口打的那一版（`source.mini` 和 `gpc-skills.json`，`skill` 命令还带 `restart`）。渲染见 `runs/skills_pack/render/`（`skills_sequence.mp4`、`contact_sheet.png`，按闭环检查记录的 qpos 离线渲染）。
- 局限：native 闭环只跑了一个序列、一个种子；浏览器里也只跑了一条序列，命令是脚本下发的，界面控件没有手动操作过；没有测带推力的切换，也没有测行走中直接切到 get-down 以外的组合；`skills_pack2` 和录像只在本机 WSL 里。

### 2.3 后续

1. A/B 已在 512 env（2.2.1）和 4096 env（2.2.4）上完成，保留 PartyMimic 配方为默认值。还没做的：用多个 seed 复核，以及检查倒地起身类片段的跟踪效果。
2. Stage 2（AR prior）：已经换成 57 h 的合并数据重训（2.2.6），不再过拟合，多样性也稳定了。CQ teacher 的对照也跑完了，两种 teacher 的先验总体相当。还没做的：默认采样偏向站立（34% 对数据里的 11%），要不要改 top-p 还没决定；MotionDecode 留作评估集。
3. 摇杆 CoLA：已经移植（2.2.7），正式规模也跑完了（2.2.8），推荐 step-7500。还没做的：后退和快速侧移只能跟上 55–75%；没有和"不用先验的 PPO"对照；没有测抗推。
4. get-down：已经移植（2.2.9），正式规模也跑完了（2.2.10），推荐 step-1900。还没做的：后期躺背比例波动（最后一个 checkpoint 只有 34%），原因没查；只跑了一个 seed。
5. `pyproject.toml` 里的 `dollhouse-robots` 依赖和 Dollhouse 常量模块：已删除，`uv.lock` 已同步去掉该依赖。
6. 多技能：Stage A（打包）已完成，bundle 也在浏览器里跑过一条完整序列并录了像（2.2.11）。还没做的：Stage B（一个共享 adapter，spec "Multi-skill RLFT"）；训练起身 adapter；合并图单步 71–80 ms，浏览器实时率约 0.16，达不到实时；浏览器里前进速度偏低的原因。

## 3. 环境与坑

- WSL 环境：`~/.venvs/super-gpc`（按 `uv.lock` 安装 `--extra cu130`）；冒烟训练脚本是 `~/gpc-scratch/smoke.sh NAME ITERS [--set ...]`，数据在 `~/gpc-data/lafan-g1-29`，运行目录在 `~/gpc-runs`。5060 上第一次编译约 10 分钟，之后每个 iteration 约 0.45 s（512 env）。
- CPU smoke 环境变量：`MUJOCO_GL=disable MJLAB_WARP_QUIET=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<repo>/src`。沙箱里 rerun-sdk、pyarrow、imageio-ffmpeg 装不上（磁盘），需要 stub `imageio_ffmpeg`。64 env、horizon 8 时约 10 s/iteration。
- 数据是私有的，本地测试要用合成片段或 LAFAN1 转换结果。
- 仓库工作区是 CRLF：看 diff 用 `git diff --ignore-cr-at-eol`；在挂载目录里用 `git --no-optional-locks`，避免残留 index.lock。
- 不要修改 D:\P-BFM 和 D:\PartyMimic 的源码。
- 显卡：32 GB 足够；24 GB 卡把 `probe_share` 设为 0。共享服务器上不要和别人的任务叠在同一张卡上。
