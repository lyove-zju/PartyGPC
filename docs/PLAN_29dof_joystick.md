# 改动计划：适配实验室的 29 自由度 G1（第三步：摇杆 CoLA）

日期：2026-12-02。基于 `fc69c3a`。**状态：已按本计划实施。本机验证见 `docs/HANDOFF_29dof.md` 2.2.7 节，实验室正式规模见 2.2.8 节。**

## 0. 已核实的事实

| 项 | 结论 | 证据 |
|---|---|---|
| G1-29 有没有头 | 没有颈部关节，也没有头部刚体；头部碰撞体 `head_collision` 固定在 `torso_link` 上 | 读了 MJLab G1 XML 的全部 31 个刚体 |
| 现有摇杆代码的状态 | 已经改成导入 G1-29 常量，但下面这些地方还按 Dollhouse 写死，目前跑不起来：颈部切片 `NECK = slice(25, 27)`、解析颈部目标 `neck_targets`、`mask_neck`、头部刚体 `head_tilt_link`、`HEAD_PAN`、`13:40`、`(1, 27)`、`(1, 67)`、"87-scalar" | `tasks/steering/` 下 7 个文件和 `scripts/render_joystick.py` |
| 训练器本身 | `rl/cola.py`（DoRA/FiLM 适配器）和 `tasks/steering/rl/cola.py`（PPO）只依赖 `OBS_DIM`、`ACTION_DIM` 和 `command_dim`，不用改。`rl/cola.py` 里 `COMMAND_DIM = 4` 本来就是 G1 gpc 原版的 4 维指令 | 读代码 |
| 先验的采样 | CoLA 按 spec 从完整的温度 1 分布采样，不用 top-p。所以 Stage 2 在 top-p 0.9 下偏向站立的问题，不会直接带到这里 | spec "Joystick RLFT / Policy" |
| get-down | 依赖摇杆的起点库（`collect_joystick_starts`）和同一个 CoLA 训练器，自己还有 `head_tilt_link`、`wrist_hand_link`。这一步不改 | 读代码 |

## 1. 需要你确认的决策

1. **去掉"空闲注视"（idle gaze），指令改回 G1 gpc 原版的 4 维**：速度（x 前、y 左）加朝向（cos、sin），都在机器人 yaw 坐标系下。
   - 原因：注视功能是给 Dollhouse 的两个颈部关节设计的，颈部按注视方向解析求解，不经过解码器。G1-29 没有脖子，要转头只能转腰。腰由冻结的解码器控制，它同时负责平衡，强行覆盖腰部目标会破坏站立和行走。
   - 一起删掉：注视指令与采样、转向速率、`neck_targets`、`mask_neck`、注视奖励、critic 的注视计时特征（特权特征从 7 维变 6 维），以及控制器里的 look 摇杆和 auto look。
   - 备选：用躯干朝向做注视，即解析覆盖 3 个腰关节。风险大，不推荐。
2. **保留"停下时站稳"这部分**。它原本是空闲注视决策的一部分，但不依赖头部，对摇杆也有用：
   - 停止概率 0.3（G1 gpc 是 0.1），零速指令持续 3–10 s；
   - 停下且朝向误差小于 0.35 rad 时，给静止奖励和脚部滑动惩罚；
   - 手臂姿态惩罚 −0.05。
   - 备选：完全回到 G1 gpc 原版（停止概率 0.1，不加这三项）。
3. **先验：`s2u_main` 的 `policy_0004000.pt`**（teacher 是 `s1u_pm` 的 `policy_0020000.pt`），即上一步推荐的 checkpoint。
4. **其余设置不变**：reset、速度范围 0.2–1.5 m/s、奖励的权重和形式、终止条件、KL 0.1、PPO 和快速配方，都按 spec 现有的 G1 gpc 值。spec 的摇杆一节要改的只有：87 改成 93、去掉 Idle gaze 一节并改写为"停下时站稳"、critic 特权特征改为 6 维。

## 2. 改动步骤

### 2.1 任务（`tasks/steering/`）
- `mdp.py`：删除 `NECK`、`neck_targets`、`mask_neck`。`SteeringCommands` 去掉注视状态，`local()` 返回 4 维。`steering_reward` 去掉 gaze 项，`head_forward` 参数也去掉。
- `rl/cola_cfg.py`：`command_dim = 4`，删掉 gaze 和 neck 字段。
- `rl/cola_env.py`：
  - `GAZE_BODIES` 改为只有两个脚踝刚体（脚部滑动用）；
  - 去掉颈部覆盖和 `mask_neck`；
  - `q = s_next[:, 13:40]` 改用 `kinematics.JOINT_POS`；
  - 特权特征改为 6 维；
  - idle 指标去掉 gaze 和 head 相关的，保留骨盆速度、脚踝速度、yaw 角速度、手臂偏移和骨盆高度；
  - `fingerprint_tensors` 去掉注视字段。
- `steering_env_cfg.py`：`dollhouse_g1_steering_env_cfg` 改名为 `g1_steering_env_cfg`，文档字符串改掉 Dollhouse。

### 2.2 导出和控制器
- `rl/cola_export.py`：
  - 图里不再处理颈部，直接输出解码器的 29 个目标；
  - `interface()` 的 command 改为 4 维；
  - `parity_samples` 的状态维度和关节切片从常量推导（71、`JOINT_POS`）；
  - `closed_loop_check` 的 `torch.zeros(1, 27)` 改为 `ACTION_DIM`，去掉 look 指标；
  - bundle 去掉 look 摇杆和 auto look 控件，只保留移动摇杆和朝向。
- `rl/miniverse_cola_policy.py`：去掉 `HEAD_PAN` 和 `GAZE`，`reshape(27)` 和 `(1, 67)` 改为由常量推导，指令改为 4 维。
- `rl/cola_run.py`：去掉 `gaze_constants`、gaze 和 head 相关的打印项。
- `scripts/render_joystick.py`：相机跟随 `torso_link`，不再跟 `head_tilt_link`。

### 2.3 文档
- `docs/spec.md` 摇杆一节按 1.4 修改，Robot port status 改为"摇杆已移植"。
- 交接文档新增一节，记录本次验证。

## 3. 验证（不写单元测试，全部用实际运行）

在本机 5060 上做，不需要实验室的卡：

1. **短程训练**：512 env（每次 rollout 16 步，PPO 每个 epoch 4 个 minibatch），seed 1729，先跑 300–500 个 iteration。第 0 个 iteration 用同样的种子评估冻结的先验，作为对照。要看到：
   - 指令跟踪变好：`task/speed_error_mps`、`task/velocity_error_mps`、`task/facing_error_rad` 下降，成功率上升；
   - 不摔：`task/fallen`、`task/terminated` 不比先验高；
   - 停下时站稳：`idle/pelvis_speed_mps`、`idle/ankle_speed_mps` 下降；
   - KL 受控：`kl` 不发散，`guard` 类跳过为 0。
2. **eval 不破坏训练状态**：训练 episode 进行到一半时做一次 eval，对比 `fingerprint_tensors` 前后是否一致（`preservation.jsonl`）。
3. **续训**：中断后从 `resume.pt` 接着跑，iteration、优化器和 RNG 状态连续。
4. **导出**：ONNX 与原生推理对比（parity），加上 MuJoCo 闭环脚本检查（站 6 s、前进 0.8 m/s、侧移、转向），记录各段的平均速度。
5. **浏览器**：打开发布的 checkpoint，用摇杆控制走、停、转向，录一段 RRD 存进 `recordings/`。
6. `uvx ruff check src`、`uvx ruff format --check src`。

正式规模（4096 env，G1 gpc 的预算上限是 5 亿步，约 7600 个 iteration）放在实验室跑，要等你同意并且有空卡再开始。

## 4. 不在这一步做

- get-down 的移植（头部高度特征、手腕接触刚体）。
- 摇杆的起点库 `collect_joystick_starts`：get-down 会用到，留到下一步一起检查。
