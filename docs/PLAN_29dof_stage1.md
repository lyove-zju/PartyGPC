# 改动计划：适配实验室的 29 自由度 G1（第一步：Stage 1）

日期：2026-11-28。基于 `761c0ab`。**状态：第一步已按本计划实施，结果见 `docs/HANDOFF_29dof.md` 第 2 节，决策已写入 `docs/spec.md`。** 与计划不同的地方有两处：（1）原来的 Dollhouse `prepare_motions.py` 没有保留，直接改写成了 LAFAN 转换器，因为它导入的 `G1` 已经指向 G1-29，保留也跑不了；（2）新增了切换器窗口 `name@start:stop`，原因是 LAFAN 片段都比切换器 4–12 s 的上限长。

## 0. 已核实的事实

| 项 | 结论 | 证据 |
|---|---|---|
| 动作数据 | `~/sim2real/data/lafan/`（WSL）：40 条 LAFAN1 G1 重定向片段，`motions/*.npz` 只含 `qpos` (T, 36)，30 Hz，共 264,705 帧、2.45 h，每条 102–273 s。前 7 维是根位置和 wxyz 四元数，后 29 维是 SDK 顺序的关节角 | 读了 `manifest.json` 和全部 npz；四元数模长为 1 |
| 数据对应的模型 | `g1-mode_13_15.xml`（HF `elijahgalahad/g1_xmls`，WSL 的 HF 缓存里有） | `manifest.json` 的 `mjcf` 字段 |
| 用 mjlab 自带的 G1 XML 是否可行 | 可行。关节名和顺序与数据完全相同，关节范围和轴向差 0；1600 个抽样帧上，14 个跟踪刚体的位置平均差 0.71 mm，最大 5.0 mm（手腕）；没有关节值超出范围；14 个脚部碰撞球都在 | 临时脚本 `compare_xml.py` |
| mjlab XML 是否满足 `Kinematics` 的假设 | 满足：唯一的自由关节叫 `floating_base_joint`，且是第 0 个关节；29 个铰链都在刚体原点上，qpos0 为 0，每个刚体一个铰链 | 临时脚本 `check_g1_xml.py` |
| mjlab XML 与 PartyMimic 的执行器参数 | 四种电机的 armature 完全相同；增益同为 10 Hz、ζ = 2；action scale 同为 0.25·effort/Kp | 对比了两边的常量文件 |
| mjlab XML 与 Dollhouse XML 的差别 | 没有 `<actuator>` 块；被动阻尼和摩擦损失为 0（Dollhouse 是 0.05 / 0.2）；网格目录是 `assets` | 同上 |
| 写死 27 自由度的地方 | 约 60 处，分布在 30 来个文件；清单见第 3 节 | 只读盘点 |

## 1. 需要你确认的决策

1. **机器人选择方式：新建一个独立的 G1-29 包，替换 `G1` 的导入，不做运行时切换。** 新建 `asset_zoo/robots/unitree_g1_29/g1_29_constants.py`，16 个文件里的 `dollhouse_g1_constants as G1` 改成导入它。Dollhouse 模块原样保留，但不再被引用。理由：AGENTS.md 要求不建通用框架；运行时切换意味着每个维度常量都要变成函数，改动面会翻倍。代价：这个仓库以后只能训 G1-29，要回到 Dollhouse 得改回导入。
   - 备选：保留两套，用环境变量或配置选择机器人。更灵活，但工作量大约是两倍。
2. **模型文件：用 mjlab 自带的 G1 XML**（mjlab 已固定在 `dcdf6ce`，不需要新增依赖），记录它的 SHA-256。不用 `g1-mode_13_15.xml`：它来自 HF 缓存，没有固定的依赖路径。两者的跟踪刚体误差在 5 mm 以内。
3. **执行器参数：BeyondMimic / PartyMimic 的取法**：每个关节组单独的 Kp、Kd、effort、armature。手腕 pitch/yaw 是 4010 电机，effort 5 N·m。腰的 pitch/roll 和脚踝按 2×5020 计算。被动阻尼和摩擦损失沿用 mjlab XML 的 0。PartyMimic 和 mjlab 也都是 0，Dollhouse 的 0.05 / 0.2 来自它自己的 MJCF。
4. **跟踪刚体：PartyMimic 的 14 个，但按现有约定排序**：骨盆在第 0 位，躯干在第 1 位。这样 `ANCHOR = 1` 和 `reward_anchor = 0` 都不用改，`FEET` 变为 (4, 7)，`WRISTS` 变为 (10, 13)，都改成用名字查出来。
5. **默认姿态：BeyondMimic 的屈膝姿态**，与 Dollhouse 和 PartyMimic 相同；新加的手腕关节为 0。
6. **数据处理：新写 `gpc-prepare-lafan` 转换器**，读 sim2real 格式的 npz 目录，把 30 Hz 重采样到 50 Hz，复用现有的 `resample_shard` 逻辑（位置线性插值，四元数 slerp，速度用中心差分）。输出与现在相同的 prepared 格式，`manifest.json` 记录源文件的 SHA-256。
   - 训练和验证的划分：现在默认全部用于训练。LAFAN1 只有 40 条，建议按受试者留出 subject5 的片段作为 val，用于 eval。需要你确认。
   - 许可：LAFAN1 是 CC BY-NC-ND。数据只放在本地 `data/`，不提交，也不放进公开的 Miniverse bundle。
7. **这一步不处理头部和注视**。steering 的注视通道和 get-down 的头部高度特征，留到第 3、4 步重新设计。在那之前，steering 和 get-down 的代码会因为找不到头部关节而无法运行。
8. **依赖：`dollhouse-robots` 暂时保留在 `pyproject.toml` 里**，等 Dollhouse 模块确定不用后再删。删除需要重新生成 `uv.lock`。

## 2. 改动步骤（第一步只覆盖 Stage 1）

### 2.1 机器人常量
- 新建 `asset_zoo/robots/unitree_g1_29/`，包含：
  - `ROBOT_ID`、`MJCF_SHA256`、`mjcf_path()`、`verify_asset()`、`get_spec()`。
  - `ACTION_JOINT_NAMES`（29 个，SDK 顺序）、`NUM_ACTIONS`、`ACTUATION`、`ACTION_SCALE`、`DEFAULT_JOINT_POS`。
  - `TRACKED_BODIES`、`PELVIS_BODY`、`ANCHOR_BODY = "torso_link"`、`FOOT_GEOMS`、`FULL_COLLISION`、`INIT_STATE`、`get_robot_cfg()`。
- 名称与 Dollhouse 模块保持一致，其他文件只需要改导入。
- 新建 `tasks/tracking/config/unitree_g1_29/`：环境配置加任务注册，任务 ID 为 `Gpc-Tracking-Flat-Unitree-G1-29dof`。`real_env.py` 改为使用它。

### 2.2 维度全部从常量推导
- `kinematics.py`：
  - `NJ = G1.NUM_ACTIONS`，`STATE_DIM = 13 + 2·NJ`。
  - 新增切片常量 `Q`（13:13+NJ）和 `QD`（13+NJ:13+2·NJ），替换所有写死的 `13:40`、`40:67`、`13:67`、`10:67`。
- `observations.py`：
  - `OBS_DIM = 3·NJ + 6`（93）
  - `PREV_ACTION`
  - `ENCODER_FRAME_DIM = 15 + 2·NJ`（73）
  - `LOCAL_STATE_DIM = 10 + 2·NJ`（68）
- `state_increments.py`：
  - `INCREMENT_DIM` 和 `POSE_CORRECTION_DIM` 都是 6 + NJ（35）
  - `STATE_ERROR_DIM = 12 + 2·NJ`（70）
  - `ERROR_FLOOR` 中的 `*27` 改为 `*NJ`
- `replay.py`：state 和 next_state 用 `K.STATE_DIM`。
- `motion_library.py`：
  - 切片改为 `6:6+NJ` 和 `7:7+NJ`，包括 `bin_features`。
  - prepared 格式变为 qpos (T, 36)、qvel (T, 35)。
- `commands.py`、`stage1.py`、`real_env.py`、`standing.py`：替换切片字面量。
- `rewards.py`：
  - `FEET` 和 `WRISTS` 用 `TRACKED_BODIES.index(...)` 求出，必须保持 Python int，CUDA graph 捕获需要这样。
  - 更新注释。
- 导出相关：
  - `export.py`：INPUTS/OUTPUTS 的宽度、`zeros(1, 27/67)` 和各处切片。
  - `stage2_export.py`：INPUTS/OUTPUTS 的宽度。
  - `miniverse_policy.py`、`miniverse_prior_policy.py`：把 `NJ` 和 `STATE_DIM` 作为常量写进控制器模板，不再写字面量。
- 自动跟着变、不用改的（第 0 节）：
  - `events.CONTEXT_DIM`（121）
  - `HISTORY_DIM`（930）
  - `ENCODER_DIM`（730）
  - `CRITIC_DIM`（955）
  - `mirror.py` 的镜像表：新的手腕关节按名字处理，wrist_yaw 翻转，wrist_pitch 不翻转。

### 2.3 Miniverse 导出
- `export.write_embodiment` 现在要求源 MJCF 带 `<actuator>` 块，并在上面改写参数。mjlab XML 没有这个块，所以改成：用 mjlab `Entity` 编译出带执行器的模型，再保存成 `embodiment/robot.xml`，然后运行现有的逐字段一致性检查。
- 执行器命名约定 `f"{joint}_actuator"` 要么跟着改，要么在生成时沿用这个名字。
- 风险：Miniverse 控制器读取的是 `floating_base_joint`，mjlab XML 的自由关节正好也叫这个名字。导出这块是第一步里最可能卡住的地方。如果卡住，先只导出 ONNX，Miniverse 发布放到第 5 步。

### 2.4 数据转换器
- 新建 `scripts/prepare_lafan.py`，注册入口点 `gpc-prepare-lafan`。
- 输入是 npz 目录，输出到 `data/lafan-g1-29`。
- 校验：
  - 每个 npz 的关节数是 29，四元数模长为 1。
  - 正运动学的脚底高度分布合理：中位数约 8 mm。

### 2.5 文档
- `docs/spec.md` 要更新的节：
  - "Motion data"：新数据源和转换步骤。
  - "Robot and actuation"：执行器表新增手腕 pitch/yaw 一行，删除头部一行；被动阻尼改为 0。
  - "Observation and action contract"：93 / 71 / 121 / 73。
  - 世界模型：35 + 35。
  - 跟踪刚体。
- `README.md` 的机器人描述。
- 交接文档：标出这一步完成到哪。

## 3. 第一步不改的地方（会暂时无法运行）

- `tasks/steering/`：注视、`NECK = slice(25, 27)`、7 维命令、`HEAD_PAN`。
- `tasks/get_down/`：`HEAD = 2`、头部高度特征、`AMP_BODIES` 里的 `head_tilt_link`、手腕接触刚体名 `wrist_hand_link`。
- `scripts/render_joystick.py`：会读取 `head_tilt_link`。
- 原来的 `scripts/prepare_motions.py`（Dollhouse 数据）：已改写为 LAFAN 转换器，见文首说明。

## 4. 验证（按 AGENTS.md，在 WSL 的 5060 上做）

1. 转换器：输出 40 条片段，统计帧数、时长、脚底高度；用正运动学检查跟踪刚体和数据模型的偏差在 5 mm 以内。
2. 维度：用临时探针打印所有派生维度，确认是 93 / 71 / 68 / 121 / 73 / 730 / 930 / 955 / 35 / 70。探针不提交。
3. 镜像：镜像两次等于原状态；镜像后的正运动学左右对称。
4. 冒烟训练：默认配方，512 env，seed 1，150 个 iteration，开 compile、CUDA graph 和 bf16。要看到：
   - eval 跑通，`training_state_preserved=1`；
   - checkpoint 和导出成功（导出不通时退回只导出 ONNX）；
   - resume 能接着跑；
   - 世界模型误差、FSQ 使用率、guard 计数都正常。
5. A/B：同一 seed，默认配方对 `--cq-recipe`。时长先定为一小时左右的预算（几千个 iteration），开始前先估算每个 iteration 的耗时，再告诉你具体长度。重点比较 eval 的 `err_body_pos_m` 和 success rate。
6. `uvx ruff check src` 和 `uvx ruff format --check src`。

## 5. 后续步骤（不在第一步内）

2. Stage 2 先验：用新的 teacher 重新训练。
3. 摇杆 CoLA：去掉注视，命令改为 4 维。
4. get-down：重新设计头部高度特征和手腕接触刚体。
5. Miniverse 发布，如果第一步只做到了导出 ONNX。

## 6. 工作量估计

- 第 2.1–2.2 节：机械性修改为主，约 30 个文件。
- 第 2.3 节：导出，不确定性最大。
- 第 2.4 节：一个新脚本。
- 验证：第 4 步训练本身约 20 分钟（含编译），A/B 另需约 1–2 小时 GPU 时间。
