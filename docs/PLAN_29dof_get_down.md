# 改动计划：适配实验室的 29 自由度 G1（第四步：get-down）

日期：2026-12-03。基于 `d68839f`。**状态：已实施，本机验证见 `docs/HANDOFF_29dof.md` 2.2.9 节，正式规模见 2.2.10 节。**

## 0. 已核实的事实

| 项 | 结论 | 证据 |
|---|---|---|
| 头部刚体 | G1-29 没有 `head_tilt_link`；头部碰撞体 `head_collision` 固定在 `torso_link` 上 | MJLab G1 XML 的 31 个刚体 |
| 手腕刚体 | Dollhouse 用 `*_wrist_roll_link` 和 `*_wrist_hand_link`。G1-29 的手腕有 roll/pitch/yaw 三节：roll 节没有碰撞体，pitch 节有 `*_wrist_collision`，yaw 节有 `*_hand_collision` | 同上 |
| 整体冲击阈值 327 N | 正好等于 G1-29 的体重：33.34 kg × 9.81 = 327.1 N | 同上 |
| 站立骨盆高度 0.78 m | 摇杆策略站着时骨盆 0.783–0.786 m，冻结先验在摇杆环境里平均 0.748 m（它会动） | `joy_main` 的 `eval/idle/pelvis_height_m` |
| AMP 参考 | spec 指定的 bones-floor `spread_out_R_001` 片段不在我们的数据里。用临时脚本扫了 57 h 合并数据，找"站立 → 8 s 内躺到背上（躯干低于 0.2 m 且胸口朝上）→ 至少躺 1.5 s"的片段：共 22 段，21 段来自 LAFAN 的 `fallAndGetUp1/2`、`walk3_subject4`，1 段来自 AMASS HDM05。下降最大速度 0.51–1.07 m/s，躺下时骨盆 0.04–0.10 m | 临时脚本 `~/gpc-scratch/scan_lie.py`，结果在 `scan_lie.json` |
| 写死 27 自由度的地方 | `13:40`、`13:67`、`40:67`、`(1, 67)`、`reshape(27)`、"87-scalar"、AMP 帧 85 维 | `tasks/get_down/` 下 5 个文件 |
| 起点库 | `collect_joystick_starts` 用摇杆的 `SteeringEnv`，上一步已经改成 4 维指令，导入检查通过 | 2.2.7 节 |

## 1. 需要你确认的决策

1. **去掉头部特征**：critic 特权特征里的头部高度删掉（9 → 8 维），AMP 关键刚体里的头部也删掉。
   - 理由：头固定在躯干上，它的高度和相对位置可以由躯干高度和朝向完全算出来，删掉不丢信息。头部碰撞体在 `torso_link` 上，头着地会算进躯干冲击（阈值 150 N），这对保护头部更严格。
   - 备选：在躯干上取一个固定偏移点当"头"。需要给正运动学加偏移点，改动更大，信息上没有区别。
2. **手腕接触刚体改为 `*_wrist_pitch_link` 和 `*_wrist_yaw_link`**：这两节分别带手腕和手掌的碰撞体，阈值仍是 100 N。AMP 的手部关键点改用 `*_wrist_yaw_link`。
3. **AMP 参考换成合并数据里的 13 个窗口**：从 22 段里挑下降时间 ≥ 1.4 s、下降最大速度 ≤ 0.85 m/s 的。spec 原来排除了 1.36 m/s 的快速下降，这里比它更严。

   | 片段 | 下降时间 | 最大下降速度 |
   |---|---|---|
   | `lafan/fallAndGetUp2_subject3`（3 段） | 5.9 / 3.1 / 2.9 s | 0.51 / 0.72 / 0.82 m/s |
   | `lafan/fallAndGetUp2_subject2`（4 段） | 3.6 / 2.9 / 1.9 / 2.0 s | 0.57 / 0.60 / 0.72 / 0.85 |
   | `lafan/fallAndGetUp1_subject1`（2 段） | 1.7 / 1.6 s | 0.71 / 0.81 |
   | `lafan/fallAndGetUp1_subject4`（2 段） | 1.8 / 1.5 s | 0.71 / 0.76 |
   | `lafan/walk3_subject4`（1 段） | 2.0 s | 0.79 |
   | `amass/HDM05/dg/HDM_dg_04-01_02_…`（1 段） | 2.0 s | 0.78 |

   - 每个窗口从开始下降前 1 s 截到这段躺背结束，写成 `name@start:stop`。`reference_transitions` 照旧去掉躺背结束前的 1.5 s。
   - 风险：这些片段是按数值挑的，我没有逐个看过。LAFAN 的 `fallAndGetUp` 是表演"摔倒再起来"，可能比 bones-floor 的"蹲、坐、滚到背上"更急，或者中间有侧翻。实施时我会把每个窗口渲染成缩略图让你过目，不合适的剔掉。
   - 许可：LAFAN1 是 CC BY-NC-ND。只用来训练判别器，不放进公开的 bundle。
4. **躺下骨盆高度 `pelvis_low` 从 0.10 改成参考窗口里躺背时的骨盆高度中位数**（预计约 0.06 m）。站立高度 0.78 m、躺下判定（躯干低于 0.2 m，|胸口轴的 z| > 0.8）和所有冲击阈值、权重都不变。
5. **起点库用 `joy_main` 的 `policy_0007500.pt`**（2.2.8 节推荐的 checkpoint）。本机验证时把它拷过来，按 spec 收集（4096 env 本机放不下，先用 1024 env）。

## 2. 改动步骤

- `tasks/get_down/mdp.py`：
  - `BODIES` 去掉头；`estimated_features` 改为 5 维（躯干和骨盆高度，加骨盆速度）；
  - `WRIST_CONTACT_BODIES` 和 `AMP_BODIES` 按 1.2 修改；
  - `amp_frame` 里的 `13:67` 改用 `kinematics.JOINTS`，`AMP_FRAME_DIM` 变为 1 + 6 + 3 + 3 + 58 + 15 = 86；
  - 文档字符串里的 85 / 54 / 18 / 67 改为推导值。
- `rl/get_down_cfg.py`：`REFERENCE_CLIPS` 换成 1.3 的窗口；`pelvis_low` 按 1.4 修改。
- `rl/get_down_env.py`：`13:40` 改用 `JOINT_POS`；"87-scalar" 改掉；特权特征 9 → 8 维。
- `get_down_env_cfg.py`：`dollhouse_g1_get_down_env_cfg` 改名为 `g1_get_down_env_cfg`。
- `rl/get_down_export.py` 和 `rl/miniverse_get_down_policy.py`：`13:40`、`40:67`、`(1, 67)`、`reshape(27)` 改为由常量推导。
- `scripts/train_get_down.py`：说明里的 bones-floor 改为合并数据。
- `docs/spec.md` 的 get-down 一节：task input 和 critic、AMP 参考和帧维度、`pelvis_low`、手腕刚体；Robot port status 改为全部移植完成。

## 3. 验证（不写单元测试）

在本机 5060 上做：
1. 参考窗口：逐个渲染缩略图请你过目；核对每个窗口都满足"开头站立、结尾躺背"，并统计躺背时的骨盆和躯干高度。
2. 起点库：用 `joy_main` step-7500 收集，统计 standing / moving / disturbed 三类的数量和摔倒次数。
3. 短程训练：512 env，跑几百个 iteration。第 0 个 iteration 评估冻结先验和阻尼模式作为对照。要看到：
   - 躺下率和躺背率上升；
   - 峰值冲击力下降；
   - 最后 1 s 的骨盆和躯干高度接近参考；
   - 判别器在学（AMP 奖励有变化）；
   - KL 受控。
4. eval 前后训练状态不变（`preservation.jsonl`）；从 `resume.pt` 续训。
5. 导出：parity 检查，加上 MuJoCo 闭环检查。
6. 浏览器：打开发布的 checkpoint，操作起点切换器、推力切换器和控制器切换器（get down / 阻尼），录一段 RRD。
7. `ruff check`、`ruff format --check`。

正式规模（4096 env）放在实验室跑，要等你同意并且有空卡。

## 4. 不在这一步做

- 不用先验的 PPO 基线。
- 摇杆的抗推测试。
