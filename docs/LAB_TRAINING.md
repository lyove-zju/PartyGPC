# 在实验室显卡上做正式训练（29 自由度 G1，Stage 1 → Stage 2）

日期：2026-11-28，2026-11-30 改为合并数据，2026-12-02 加上摇杆。代码：PartyGPC `main`（`e60d4d8` 及以后；摇杆需要 `30d8784` 及以后）。本地 5060 上的冒烟验证见 `docs/HANDOFF_29dof.md` 第 2 节。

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

代码、数据和运行目录都放在 `/data/<user>/super-gpc` 下（`code`、`data`、`runs`），不占家目录。`/data` 不可写时用 `sudo mkdir -p /data/<user> && sudo chown <user>: /data/<user>`。

```bash
mkdir -p /data/<user>/super-gpc && cd /data/<user>/super-gpc
git clone https://github.com/lyove-zju/PartyGPC.git code && cd code   # 私有仓库需要 GitHub 凭据
git log --oneline -1                                              # 应为 e60d4d8 或更新
uv sync --frozen --extra cu130
uv run python -c "import torch, mjlab; print(torch.__version__, torch.cuda.get_device_name(0))"
uv run miniverse version                                          # miniverse 0.9.3
```

依赖要从 GitHub（mjlab、dollhouse-robots）、PyPI 和 download.pytorch.org 下载。如果实验室访问不了这些地址，需要先配代理。

### 2.1 下载慢，或者驱动低于 580（2026-11-29 在一台 8×RTX 4090 48 GB、驱动 550.127 / CUDA 12.4 的机器上验证过）

`uv sync --frozen` 只会从锁文件里记录的原地址下载，不能直接换源。改用下面的办法：从锁文件导出带精确版本号的依赖清单，再从国内镜像安装。版本与锁文件一致，但不再核对锁文件里的哈希。

```bash
uv venv .venv --python 3.13
uv export --frozen --extra cu130 --no-emit-project --no-hashes > /tmp/sgpc-req.txt
uv pip install --python .venv/bin/python -r /tmp/sgpc-req.txt \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu130 \
  --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python -e . --no-deps
source .venv/bin/activate && export UV_NO_SYNC=1   # 之后直接用 gpc-* 命令；不要用 uv sync 或 uv run，它们会按锁文件回到 pypi.org 重新同步
```

驱动低于 580 时，torch `+cu130` 报 "NVIDIA driver ... too old"，PyPI 上的 warp-lang（用 CUDA 13 编译）报 "Insufficient CUDA driver version"。主版本号不变，只把这两个包换成 CUDA 12 编译的版本：

```bash
uv pip uninstall torch triton cuda-toolkit cuda-bindings cuda-pathfinder \
  nvidia-cublas nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime nvidia-cudnn-cu13 \
  nvidia-cufft nvidia-cufile nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-cusparselt-cu13 \
  nvidia-nccl-cu13 nvidia-nvjitlink nvidia-nvshmem-cu13 nvidia-nvtx
uv pip install "torch==2.14.1+cu126" \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu126 \
  --index-strategy unsafe-best-match
# warp 的 CUDA 12 版本只发布在 GitHub Releases 上，要求 R525 以上驱动。实验室连不上 GitHub 的发布文件服务器时，
# 先在能访问的机器上下载，再用 scp 拷过去：
#   https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl
#   大小 165,076,358 字节，sha256 f95d9581ed12663df272e45a50101b171e143fde1ef7b2433a8bfc9fba096598
uv pip install --python .venv/bin/python --no-deps --reinstall-package warp-lang \
  warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl
```

装完后检查 torch、`torch.compile`、CUDA graph 和 warp：

```bash
CUDA_VISIBLE_DEVICES=<卡号> python - <<'EOF'
import torch, warp as wp
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
x = torch.randn(1024, 1024, device="cuda")
print("torch.compile ok", float(torch.compile(lambda a: torch.relu(a @ a).sum())(x)))
g, s, y = torch.cuda.CUDAGraph(), torch.cuda.Stream(), torch.zeros(1, device="cuda")
with torch.cuda.stream(s):
  y.add_(1)
torch.cuda.synchronize()
with torch.cuda.graph(g):
  y.add_(1)
g.replay(); torch.cuda.synchronize(); print("cuda graph ok", float(y))
wp.init()
@wp.kernel
def k(a: wp.array(dtype=float)):
  a[wp.tid()] = 2.0 * float(wp.tid())
a = wp.zeros(8, dtype=float, device="cuda:0"); wp.launch(k, dim=8, inputs=[a], device="cuda:0")
print("warp ok", a.numpy()[-1])
EOF
```

在上面那台机器上验证过：
- torch `2.14.1+cu126` 和 warp `1.19.0+cu12`（CUDA 12.9）都能用，四项检查全部通过。
- Stage 1 小测试（512 env，60 个 iteration）：第一个 iteration 编译用了 883 s，之后每个 iteration 约 0.21 s；每次 eval 都有 `training_state_preserved=1`；step-60 已导出并发布。
- 转换后的 LAFAN 数据，三个哈希与本机一致。

训练运行时会把实际用到的 torch 版本（`+cu126`）记进运行目录的 `miniverse.json`。从 `a10b16d` 之后的提交起，warp-lang 的版本也会一起记录；在这之前启动的运行没有记录它，需要另外注明。

## 3. 数据

训练数据是 4 份 any4hdmi G1 重定向数据的合并（共 57 h，说明见 spec 的 Motion data 一节）：

| 名称 | Hugging Face 数据集 | 片段 | 时长 | 大小 |
|---|---|---|---|---|
| lafan | `elijahgalahad/any4hdmi-g1-lafan` | 40 | 2.5 h | 35 MB |
| amass | `elijahgalahad/any4hdmi-g1-amass` | 10,385 | 35.7 h | 576 MB |
| 100style | `elijahgalahad/any4hdmi-g1-100style` | 3,573 | 18.6 h | 312 MB |
| ground | `elijahgalahad/any4hdmi-g1-ground-motions` | 43 | 0.5 h | 11 MB |

许可：LAFAN1 是 CC BY-NC-ND 4.0，100STYLE 是 CC BY 4.0，AMASS 需要在 amass.is.tue.mpg.de 注册并同意它的非商业研究许可。数据只能在实验室内部使用，不要放进公开的 bundle。

**获取方式 A：在实验室机器上从镜像直接下载**（这个镜像我没能从本机验证，下载失败就用方式 B）

```bash
cd /data/<user>/super-gpc/code && source .venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
for k in lafan amass 100style ground-motions; do
  python -c "
import sys
from huggingface_hub import snapshot_download
snapshot_download(f'elijahgalahad/any4hdmi-g1-{sys.argv[1]}', repo_type='dataset',
                  local_dir=f'../data/src/{sys.argv[1]}', allow_patterns=['manifest.json', 'motions/**'], max_workers=8)
" $k
done
for k in lafan amass 100style ground-motions; do echo "$k $(find ../data/src/$k -name '*.npz' | wc -l)"; done   # 40 / 10385 / 3573 / 43
```

**获取方式 B：从本机拷过去**（本机 WSL 的 `~/gpc-data/src` 里已经有 amass、100style、ground-motions，LAFAN 在 `~/sim2real/data/lafan`）

```powershell
# 本机 PowerShell
ssh <lab-host> "mkdir -p /data/<user>/super-gpc/data/src"
scp -r \\wsl.localhost\Ubuntu-22.04\home\<wsl-user>\gpc-data\src\amass <lab-host>:/data/<user>/super-gpc/data/src/
scp -r \\wsl.localhost\Ubuntu-22.04\home\<wsl-user>\gpc-data\src\100style <lab-host>:/data/<user>/super-gpc/data/src/
scp -r \\wsl.localhost\Ubuntu-22.04\home\<wsl-user>\gpc-data\src\ground-motions <lab-host>:/data/<user>/super-gpc/data/src/
scp -r \\wsl.localhost\Ubuntu-22.04\home\<wsl-user>\sim2real\data\lafan <lab-host>:/data/<user>/super-gpc/data/src/lafan
```

一万多个小文件，用 scp 会比较慢。也可以先在本机 WSL 里用 `tar -C ~/gpc-data/src -czf union-src.tgz amass 100style ground-motions` 打成一个包，拷过去再解压。

**转换并核对**（约 1 分钟，峰值内存约 5.5 GB，输出约 2.9 GB）

```bash
cd /data/<user>/super-gpc/code && source .venv/bin/activate && export UV_NO_SYNC=1
gpc-prepare-motions --source lafan=../data/src/lafan amass=../data/src/amass \
  100style=../data/src/100style ground=../data/src/ground-motions --output ../data/union-g1-29 > /dev/null
grep -E '"(key|sourceFilesSha256|qposSha256|qvelSha256|clipsSha256)"' ../data/union-g1-29/manifest.json
```

应与本机（2026-11-29）的转换结果一致：

```
lafan     sourceFilesSha256 99f6718a3ebe17d3f4a46dbe075bc06a36e05a64505f1734ade97d744d382126
amass     sourceFilesSha256 69b77372b9d7d2e115d64dd7e2d08bdeb7486a8d1e0a22bfbe7b0e99c4156468
100style  sourceFilesSha256 9c435f2bcef746c27f0b2c402e6f7611e5795b94900329f176bcb7cbd757ffaa
ground    sourceFilesSha256 34629b87099b26c314513ae65226bd296e6a1ec6b3d625e57a645855cce95dc1
qposSha256  bdc9bfdf129a31b10d47958bdb216e8684c4de78d499b75eb0a2d86007957fae
qvelSha256  5b446bf6023568a57d4fbafeea6bff4c9ebc7c99c84f0d917e644624cc6d1cee
clipsSha256 07c1b895ac3ab5ae3b9cf5499147830e70ab95e9799d8b1c7d33ae3df8dfa3a1
```

某个来源的 `sourceFilesSha256` 不一致，说明下载到的文件和本机不同；`qposSha256` 等不一致，说明转换结果不同。不一致时先不要训练，把输出发回来比对。

划分：LAFAN1 subject 5 加上其他来源 5% 的分组（按哈希）作为验证集，共 492 条片段（2.4 h），训练集 13,549 条（54.8 h）。

## 4. 浏览器查看（训练开始前启动）

```bash
# 实验室机器，在 tmux 会话 mv 里
tmux new -s mv
cd /data/<user>/super-gpc/code && source .venv/bin/activate && miniverse serve ../runs --port 8765

# 本机：把端口转发到 localhost，然后用浏览器打开 http://localhost:8765
ssh -N -L 8765:127.0.0.1:8765 <user>@<lab-host>
```

`miniverse serve` 没有任何访问控制，只能通过 ssh 转发访问，不要把这个端口直接暴露到网络上。必须用 0.9.3 才能录像，0.9.2 缺少录像模块。

## 5. Stage 1

每组在自己的 tmux 会话里运行。日志写在运行目录旁边。

```bash
# 4090：默认配方（PartyMimic）
tmux new -s s1pm
cd /data/<user>/super-gpc/code && source .venv/bin/activate && export UV_NO_SYNC=1
CUDA_VISIBLE_DEVICES=<4090 的编号> gpc-train-stage1 \
  --motions ../data/union-g1-29 --run-dir ../runs/s1u_pm --iterations 20000 \
  --set seed=1 2>&1 | tee -a ../runs/s1u_pm.log

# 5090D：CQ 对照组（可选）
tmux new -s s1cq
cd /data/<user>/super-gpc/code && source .venv/bin/activate && export UV_NO_SYNC=1
CUDA_VISIBLE_DEVICES=<5090D 的编号> gpc-train-stage1 --cq-recipe \
  --motions ../data/union-g1-29 --run-dir ../runs/s1u_cq --iterations 20000 \
  --set seed=1 2>&1 | tee -a ../runs/s1u_cq.log
```

- 其余参数都用默认值：4096 env，每 500 个 iteration eval 一次，每 1000 个 iteration 存一个 checkpoint 并发布，后台用 2 个导出进程。
- 第一个 iteration 要编译并捕获 CUDA graph，在 5060 上花了约 10 分钟。
- 先跑 20000 个 iteration。spec 写的是 320,000 个 iteration；先用 20000 看 eval 曲线，再决定要不要加长。
- 加长或中断后继续：用同一条命令，只改大 `--iterations`，会从 `resume.pt` 接着跑。
- 提前结束：`touch ../runs/s1u_pm/STOP`，程序会做完 eval、checkpoint 和 resume 后退出。
- 只有 24 GB 显存的卡要加 `probe_share=0`。32 GB 和 48 GB 不用加。
- 合并数据下：启动时预计算脚接触参考约 20 s；EMA 探针环境最多 4096 个世界（`probe_max_worlds`），每次随机抽这么多 tile 来扫描。
- 合并数据比 LAFAN 多 22 倍，20000 个 iteration 可能还没收敛。看到 `eval_val_ema/err_body_pos_m` 仍在下降时，用同一条命令把 `--iterations` 改大接着跑。
- 上面的命令都在 `/data/<user>/super-gpc/code` 里、`source .venv/bin/activate` 之后执行；只有一张空卡时，先只跑默认配方 `s1u_pm`。

开始后前 20 分钟内请把下面的输出发给我，我据此估算总耗时，并确认显存和运行没问题：

```bash
grep -E "^\[train\]" ../runs/s1u_pm.log | tail -3      # time/iteration_s
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
```

要看的指标：
- 在浏览器里看：`eval_val/err_body_pos_m`、`eval_val/normalized_return`、`eval_val_ema/*`、`model_heldout/body_pos_err_m_8step`、`fsq/unique_code_fraction`、`guard/*_skips`、`export/closed_loop_success_rate`、`standing_*/fall_fraction`。
- 参考值（只用 LAFAN、4096 env 时）：验证集 EMA 刚体误差 PM 约 33 mm、CQ 约 48 mm，训练集 PM 约 19 mm。合并数据的验证集更大、动作更多样，数字不能直接比较。

## 6. Stage 2（Stage 1 跑完以后）

teacher 选 `s1u_pm` 里验证集刚体误差最低的那个 `policy_*.pt`。如果差别不大，就用最新的。

```bash
tmux new -s s2
cd /data/<user>/super-gpc/code && source .venv/bin/activate && export UV_NO_SYNC=1
CUDA_VISIBLE_DEVICES=<4090 的编号> gpc-train-stage2 \
  --motions ../data/union-g1-29 \
  --teacher ../runs/s1u_pm/checkpoints/policy_<N>.pt --teacher-status stage1 \
  --run-dir ../runs/s2u_main --iterations 5000 \
  --set seed=1 2>&1 | tee -a ../runs/s2u_main.log
```

- 默认值：1024 env，每 200 个 iteration eval 一次，每 1000 个 iteration 存一个 checkpoint，每 1000 个 iteration 做一次完整质量评估（32 × 8，有推力）。
- 在 5060 上用 512 env 时，每个 iteration 约 4.5 s；1024 env 会更慢一些，开始后同样请把 `time/iteration_s` 发给我。
- 要看的指标：
  - `quality/free/upright/10s/apd_pose_m`：多样性。只用 LAFAN 时在 0.04–0.13 m 之间波动（交接文档 2.2.5），换成合并数据后希望明显更高、更稳定。
  - `quality/free/upright/full/fall_stuck_rate`
  - `quality/push_9.8mps/upright/full/recovered_rate`
  - `gen_val/*`
  - `heldout_val/token_cross_entropy`、`heldout_val/token_accuracy`

## 6.1 摇杆 CoLA（Stage 2 跑完以后）

先验用 `s2u_main` 推荐的 `policy_0004000.pt`（交接文档 2.2.6 节）。代码需要 `30d8784` 或更新。

```bash
tmux new -s joy
cd /data/<user>/super-gpc/code && source .venv/bin/activate && export UV_NO_SYNC=1
CUDA_VISIBLE_DEVICES=<空闲卡> gpc-train-joystick \
  --prior ../runs/s2u_main/checkpoints/policy_0004000.pt \
  --run-dir ../runs/joy_main --iterations 7630 2>&1 | tee -a ../runs/joy_main.log
```

- 7630 个 iteration × 4096 env × 16 步 ≈ 5 亿步，等于 G1 gpc 的预算上限。其他设置都用 spec 默认值：seed 1729，每 100 个 iteration 做一次 eval，并导出和发布一个 checkpoint；每 500 个 iteration 保留一个 `policy_*.pt`。
- 磁盘：每 100 个 iteration 约 0.6 GB（导出和发布的 ONNX），跑完一共约 50 GB。
- 中断后用同一条命令接着跑，会从 `resume.pt` 继续。提前结束：`touch ../runs/joy_main/STOP`。
- 要看的指标：
  - `eval/success_rate`、`eval/task/velocity_error_mps`、`eval/task/facing_error_rad`、`eval/survival_rate`；
  - 停下时的 `eval/idle/pelvis_speed_mps`；
  - 闭环检查 `export/closed_loop_seg*_forward_mps` 和 `_left_mps`：第 1 段是前进 0.8 m/s，第 2 段是右移 0.6 m/s；
  - `policy/kl_base_sum`，以及 `actor/early_stopped` 是否频繁出现。
- 本机 512 env 跑 1000 个 iteration 时，策略学会了往前走、转向和停下，但侧移和后退还没学会（交接文档 2.2.7 节）。正式规模主要看这两项。

## 6.2 get-down（摇杆跑完以后）

先验用 `s2u_main` 的 `policy_0004000.pt`，起点库用 `joy_main` 的 `policy_0007500.pt` 收集（交接文档 2.2.8 节）。代码需要 get-down 移植的提交或更新。

```bash
tmux new -s gd
cd /data/<user>/super-gpc/code && source .venv/bin/activate && export UV_NO_SYNC=1
mkdir -p ../data/starts
CUDA_VISIBLE_DEVICES=<空闲卡> gpc-collect-joystick-starts \
  --cola ../runs/joy_main/checkpoints/policy_0007500.pt \
  --out ../data/starts/joy7500.pt 2>&1 | tail -1
CUDA_VISIBLE_DEVICES=<同一张卡> gpc-train-get-down \
  --prior ../runs/s2u_main/checkpoints/policy_0004000.pt \
  --motions ../data/union-g1-29 --starts ../data/starts/joy7500.pt \
  --run-dir ../runs/gd_main --iterations 2000 2>&1 | tee -a ../runs/gd_main.log
```

- 起点库按 spec 用 4096 env、1500 步。本机 1024 env 时用了 2 分钟，收集到约 6 万个状态，没有摔倒。
- 2000 个 iteration 等于 spec 的步数上限（2000 × 4096 × 32）。冲击权重在第 0–500 个 iteration 爬升，其余都用 spec 默认值（seed 1729，每 100 个 iteration 做一次 eval，并导出和发布一个 checkpoint）。
- 磁盘：每 100 个 iteration 约 0.6 GB，跑完约 12 GB。
- 要看的指标：
  - `eval/settled_on_back_rate`、`eval/settled_pelvis_height_m`：躺到背上的比例和最后的骨盆高度；
  - `eval/peak_torso_force_kn`、`eval/peak_floor_force_kn`、`eval/peak_pelvis_down_speed_mps`：着地冲击；
  - 训练时的 `task/on_back` 和 `reward_weights/body_impact`。
- 本机 512 env 时，冲击权重爬到最终值的 55–70% 时，策略会退回站立（交接文档 2.2.9 节）。正式规模主要看这一点：`task/on_back` 在第 250–400 个 iteration 有没有掉下来。
- 已跑完（`runs/gd_main`，交接文档 2.2.10 节）：没有一次性退回站立，但后期 eval 的躺背比例在 34–100% 之间波动，最后一个 checkpoint 不能直接用。按 eval 和闭环检查挑 checkpoint（这次是 step-1900）。

## 7. 跑完以后

- 在浏览器里打开最终的 checkpoint：Stage 1 操作切换器，Stage 2 操作起始姿态和采样种子。录一段像，存进运行目录的 `recordings/`。
- 把下面这些发回来（或者告诉我运行目录的位置）：
  - 运行目录里的 `metrics.jsonl`、`config.json`、`miniverse.json`、`exports/iter_*.json`
  - 录像文件名
  - 显卡型号和 `nvidia-smi` 的驱动版本
  - 实际运行的命令

  我会把结果写进交接文档。checkpoint 和录像文件不要提交到 Git。
