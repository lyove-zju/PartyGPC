# 在实验室显卡上做正式训练（29 自由度 G1，Stage 1 → Stage 2）

日期：2026-11-28。代码：PartyGPC `main`（`deedaed` 及以后）。本地 5060 上的冒烟验证见 `docs/HANDOFF_29dof.md` 第 2 节。

本地 8 GB 显卡只够 512 env。spec 规定 Stage 1 用 4096 env、Stage 2 用 1024 env；按每步存的字段粗算，4096 env 光 replay 就约 6 GB。正式训练放在实验室的 RTX 5090D（32 GB）和 RTX 4090（48 GB）上。

带 `<尖括号>` 的是需要按实验室机器填写的值。

## 0. 分工

| 显卡 | 任务 | 说明 |
|---|---|---|
| 4090 48 GB | Stage 1，默认配方（PartyMimic） | 正式 teacher；跑完再在这张卡上训 Stage 2 |
| 5090D 32 GB | Stage 1，`--cq-recipe`（可选） | 在正式规模上复核 A/B；不跑也不影响后续 |

- 两组用同一份数据和同一个 seed，按 iteration 对比。两张卡型号不同，只有每个 iteration 的耗时不能直接比。
- 不要和别人的任务共用一张卡。开始前先用 `nvidia-smi` 确认卡是空闲的，再用 `CUDA_VISIBLE_DEVICES` 指定显卡。

## 1. 机器检查

```bash
nvidia-smi                      # 驱动版本需 >= 580（torch 2.14 cu130），目标卡空闲
df -h ~                         # 建议至少 100 GB 空闲
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
```

磁盘估算：
- Stage 1：每个 checkpoint 约 200 MB（`policy_*.pt` 72 MB，加上导出的 ONNX 和 `.mini`），每 1000 个 iteration 一个。4096 env 的 `resume.pt` 约 7–8 GB，原地覆盖。
- Stage 2：冒烟时 5 个 checkpoint 一共约 4.5 GB。

## 2. 代码和依赖

```bash
git clone https://github.com/lyove-zju/PartyGPC.git ~/super-gpc   # 私有仓库需要 GitHub 凭据
cd ~/super-gpc
git log --oneline -1                                              # 应为 deedaed 或更新
uv sync --frozen --extra cu130
uv run python -c "import torch, mjlab; print(torch.__version__, torch.cuda.get_device_name(0))"
uv run miniverse version                                          # miniverse 0.9.3
```

依赖要从 GitHub（mjlab、dollhouse-robots）、PyPI 和 download.pytorch.org 下载。如果实验室访问不了这些地址，需要先配代理。

## 3. 数据

转换前的 LAFAN1 G1 数据在本机 WSL 的 `~/sim2real/data/lafan`（35 MB）。LAFAN1 的许可是 CC BY-NC-ND 4.0，只能在实验室内部使用。

```bash
# 在本机 WSL 里执行
scp -r ~/sim2real/data/lafan <user>@<lab-host>:~/gpc-data/lafan-src

# 在实验室机器上执行
cd ~/super-gpc
uv run gpc-prepare-motions --source ~/gpc-data/lafan-src --output ~/gpc-data/lafan-g1-29
grep -E '"(qposSha256|qvelSha256|clipsSha256)"' ~/gpc-data/lafan-g1-29/manifest.json
```

三个哈希应与本机转换结果一致：

```
qposSha256  5a9e85241044a9ca880b67619a514018b23994fd78b8af1c2e6621327aa991fb
qvelSha256  03863d2efdd057976fbe4e970fa73846fd002adef62a830ee9d27b676f995f2f
clipsSha256 fc793c14e621c4e0911dca0e3306ee7019e040b5e987279a9d27bd5ec2d1d268
```

不一致时先不要训练，把输出发回来比对。

## 4. 浏览器查看（训练开始前启动）

```bash
# 实验室机器，在 tmux 会话 mv 里
tmux new -s mv
cd ~/super-gpc && uv run miniverse serve ~/gpc-runs --port 8765

# 本机：把端口转发到 localhost，然后用浏览器打开 http://localhost:8765
ssh -N -L 8765:127.0.0.1:8765 <user>@<lab-host>
```

`miniverse serve` 没有任何访问控制，只能通过 ssh 转发访问，不要把这个端口直接暴露到网络上。必须用 0.9.3 才能录像，0.9.2 缺少录像模块。

## 5. Stage 1

每组在自己的 tmux 会话里运行。日志写在运行目录旁边。

```bash
# 4090：默认配方（PartyMimic）
tmux new -s s1pm
cd ~/super-gpc
CUDA_VISIBLE_DEVICES=<4090 的编号> uv run gpc-train-stage1 \
  --motions ~/gpc-data/lafan-g1-29 --run-dir ~/gpc-runs/s1_pm --iterations 20000 \
  --set seed=1 2>&1 | tee -a ~/gpc-runs/s1_pm.log

# 5090D：CQ 对照组（可选）
tmux new -s s1cq
cd ~/super-gpc
CUDA_VISIBLE_DEVICES=<5090D 的编号> uv run gpc-train-stage1 --cq-recipe \
  --motions ~/gpc-data/lafan-g1-29 --run-dir ~/gpc-runs/s1_cq --iterations 20000 \
  --set seed=1 2>&1 | tee -a ~/gpc-runs/s1_cq.log
```

- 其余参数都用默认值：4096 env，每 500 个 iteration eval 一次，每 1000 个 iteration 存一个 checkpoint 并发布，后台用 2 个导出进程。
- 第一个 iteration 要编译并捕获 CUDA graph，在 5060 上花了约 10 分钟。
- 先跑 20000 个 iteration。spec 写的是 320,000 个 iteration；先用 20000 看 eval 曲线，再决定要不要加长。
- 加长或中断后继续：用同一条命令，只改大 `--iterations`，会从 `resume.pt` 接着跑。
- 提前结束：`touch ~/gpc-runs/s1_pm/STOP`，程序会做完 eval、checkpoint 和 resume 后退出。
- 只有 24 GB 显存的卡要加 `probe_share=0`。32 GB 和 48 GB 不用加。

开始后前 20 分钟内请把下面的输出发给我，我据此估算总耗时，并确认显存和运行没问题：

```bash
grep -E "^\[train\]" ~/gpc-runs/s1_pm.log | tail -3      # time/iteration_s
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
```

要看的指标：
- 在浏览器里看：`eval_val/err_body_pos_m`、`eval_val/normalized_return`、`eval_val_ema/*`、`model_heldout/body_pos_err_m_8step`、`fsq/unique_code_fraction`、`guard/*_skips`、`export/closed_loop_success_rate`、`standing_*/fall_fraction`。
- 小规模的参考值：第 5000 个 iteration 时，验证集刚体误差 PM 为 42 mm、CQ 为 65 mm。

## 6. Stage 2（Stage 1 跑完以后）

teacher 选 `s1_pm` 里验证集刚体误差最低的那个 `policy_*.pt`。如果差别不大，就用最新的。

```bash
tmux new -s s2
cd ~/super-gpc
CUDA_VISIBLE_DEVICES=<4090 的编号> uv run gpc-train-stage2 \
  --motions ~/gpc-data/lafan-g1-29 \
  --teacher ~/gpc-runs/s1_pm/checkpoints/policy_<N>.pt --teacher-status stage1 \
  --run-dir ~/gpc-runs/s2_main --iterations 5000 \
  --set seed=1 2>&1 | tee -a ~/gpc-runs/s2_main.log
```

- 默认值：1024 env，每 200 个 iteration eval 一次，每 1000 个 iteration 存一个 checkpoint，每 1000 个 iteration 做一次完整质量评估（32 × 8，有推力）。
- 在 5060 上用 512 env 时，每个 iteration 约 4.5 s；1024 env 会更慢一些，开始后同样请把 `time/iteration_s` 发给我。
- 要看的指标：
  - `quality/free/upright/10s/apd_pose_m`：多样性。冒烟时只有 0.04 m，基本不动。
  - `quality/free/upright/full/fall_stuck_rate`
  - `quality/push_9.8mps/upright/full/recovered_rate`
  - `gen_val/*`
  - `heldout_val/token_cross_entropy`、`heldout_val/token_accuracy`

## 7. 跑完以后

- 在浏览器里打开最终的 checkpoint：Stage 1 操作切换器，Stage 2 操作起始姿态和采样种子。录一段像，存进运行目录的 `recordings/`。
- 把下面这些发回来（或者告诉我运行目录的位置）：
  - 运行目录里的 `metrics.jsonl`、`config.json`、`miniverse.json`、`exports/iter_*.json`
  - 录像文件名
  - 显卡型号和 `nvidia-smi` 的驱动版本
  - 实际运行的命令

  我会把结果写进交接文档。checkpoint 和录像文件不要提交到 Git。
