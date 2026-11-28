# super-gpc 交接文档：PartyMimic 配方移植（已完成）+ 改为 29 自由度 G1（未开始）

日期：2026-11-27。仓库：D:\super-gpc（DollhouseRobotics/super-gpc @ 22b9a9d），改动全部未提交。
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

## 2. 下一步：改成适配 29 自由度 G1（未开始）

### 2.1 已定方案

用实验室 PartyMimic 的 G1 常量：`D:\PartyMimic\src/partymimic/g1/g1_constants.py`（只读引用，不改 PartyMimic 源码）。

- `G1_JOINT_NAMES`（SDK 顺序，29 个），`JOINT_MOTORS`（wrist_pitch/yaw 是 4010 电机，5 N·m，armature 0.00425），BeyondMimic 增益（10 Hz，ζ = 2），`action_scale = 0.25·effort/Kp`。
- `DEFAULT_JOINT_POS`；`TRACKED_BODIES` 14 个（含 `wrist_yaw_link`）。
- `load_lafan1_csv`：四元数 xyzw，30 fps。
- 模型文件用 mjlab 的 G1 XML（`g1mj` 路线），其脚部几何名匹配 `^(left|right)_foot[1-7]_collision$`，可以直接用 FOOT_GEOMS。需核对 mjlab XML 的执行器参数与 PartyMimic 的 `_actuators()` 一致。

### 2.2 要改的文件

1. `dollhouse_g1_constants.py`（建议新建 G1-29 常量模块，不要原地删 Dollhouse 版）：ROBOT_ID、`verify_asset` 的 SHA、关节名（原 27 个含头部）、`_NECK`、TRACKED_BODIES（原 15 个含 head_tilt_link、wrist_hand_link）。anchor 保持 `torso_link`。
2. `pyproject.toml` 里 `dollhouse-robots` 依赖：改为可选或替换。
3. 维度全部改为从常量推导，不要手写新数字。预期：obs 87→93，state 67→71，context 113→121，encoder 帧 69→73，WM 33+33→35+35（需核对）。
4. 硬编码热点（括号内为命中数）：`steering/mdp.py`(44)、`miniverse_cola_policy.py`(29)、`cola_env.py`(21)、`cola_export.py`(19)、`cola_cfg.py`(12)、`observations.py`(11)、`export.py`(9)、`state_increments.py`(8) 等。查找命令：
   `grep -rnE "\b(27|87|67|113|69)\b|head_|gaze|NUM_ACTIONS" src --include=*.py`
5. `mirror.py` 按关节名工作，可直接用，但 context 的切片要跟着新布局改。`rewards.py` 的 `WRISTS = (11, 14)` 是 body 索引，要按新 TRACKED_BODIES 重算。
6. 删除头部/注视相关特征：摇杆命令 7 维 → 4 维（steering 任务）。
7. 新写转换脚本：LAFAN1 CSV → 仓库的 prepared 格式（`qpos.npy`/`qvel.npy`/`clips.json`/`manifest.json`）。注意 LAFAN1 是 CC BY-NC-ND 许可。
8. Miniverse 绑定了 Dollhouse 资产，风险最大；备选是只导出 ONNX。

### 2.3 建议顺序

每一步都更新 `docs/spec.md` 和 README，并跑 ruff。

1. 常量模块 + LAFAN1 转换器 + Stage 1。用 40 条 LAFAN1 片段在 CPU 上 smoke（跑几个 iteration + eval + resume）。
2. Stage 2（AR prior）。
3. 摇杆 CoLA（steering，命令 4 维）。
4. 起身 CoLA（get-down）。
5. 导出（先 ONNX，Miniverse 视情况而定）。

## 3. 环境与坑

- CPU smoke 环境变量：`MUJOCO_GL=disable MJLAB_WARP_QUIET=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<repo>/src`。沙箱里 rerun-sdk、pyarrow、imageio-ffmpeg 装不上（磁盘），需要 stub `imageio_ffmpeg`。64 env、horizon 8 时约 10 s/iteration。
- 数据是私有的，本地测试要用合成片段或 LAFAN1 转换结果。
- 仓库工作区是 CRLF：看 diff 用 `git diff --ignore-cr-at-eol`；在挂载目录里用 `git --no-optional-locks`，避免残留 index.lock。
- 不要修改 D:\P-BFM 和 D:\PartyMimic 的源码。
- 显卡：32 GB 足够；24 GB 卡把 `probe_share` 设为 0。共享服务器上不要和别人的任务叠在同一张卡上。
