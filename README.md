# RaoZero

训练 generals.io 1v1 超人类 bot 的个人项目。本文件记录稳定信息（目标、路线、决策、资料）。当前进度见 `PROGRESS.md`，协作规则见 `AGENTS.md`。

## 目标

- **最终目标**：训练出 generals.io 1v1 天梯 Rk1 的超人类 bot。
- **参照**：Average Joe（strakam 第二版）峰值 121.9 星，同期其他玩家最高 107.9 星；最强两位人类约 106–109 星。作者博客称 AJ 现为天梯第二，已有后来者接近或超过，Rk1 的目标线会移动。
- **里程碑**
  - M1：监督学习（BC）bot 上线，约 60 星，打法像人。
  - M2：BC + 强化学习自博弈，进入前 10 / 100 星以上。
  - M3：Rk1。

## 优先级

1. 达到顶尖强度。
2. 成本可控：兴趣项目、自费；多在工程和设计上下功夫省算力。分阶段花钱，每阶段设"继续/停止"判断点。
3. 尽量像人类：靠人类数据做 BC（开局不锁定、不做特殊处理）；其余风格在后期通过推理期规则、针对性微调处理。

## 约束

- 硬件：笔记本 RTX 5070 Ti Laptop（12GB VRAM，60–115W），16GB 内存，Windows 11 + WSL2。
- 笔记本适合：BC、小地图/小模型 RL 实验、调试、上线推理（参考：AJ 在笔记本 CPU 上约 32ms/回合）。
- 笔记本不适合：完整规模 RL（需租云 GPU）。
- 开发与训练环境统一用 WSL2（发行版 `Ubuntu-26.04`），Claude Code 也在 WSL 里运行（JAX GPU 只支持 Linux/WSL；Triton 不支持原生 Windows）。
- WSL 通过 Windows 的 NVIDIA 驱动使用显卡，不要在 WSL 里另装 Linux 版 NVIDIA 驱动。5070 Ti 是 Blackwell 架构（sm_120），需要 CUDA ≥12.8 的 JAX/PyTorch 版本。
- 固定 `jax[cuda12]==0.9.2`：AverageJoe 用到的 `jax.device_put_replicated` 在 JAX 0.10 被删除。

## 技术路线（已定）

1. **基础设施**：`strakam/AverageJoe`（JAX + Equinox，Transformer 策略-价值网络，PPO 自博弈）+ `strakam/generals-bots` master 分支（JAX GPU 模拟器；`dev` 是 2025-01 的旧 numpy 版）。
2. **BC**：在 AverageJoe 的同一个 Transformer 上做，权重直接作为 RL 起点。可单独作为阶段性成果。先只用 MeltedToast 数据（胜负局都用）、正常地图、带战争迷雾；筛选规则见决策记录。公开数据暂不用。
3. **RL**：从 BC 权重出发做 PPO 自博弈，可选对 BC 策略的 KL 约束（保留人类风格）。与"从零开始"做小规模对照实验，再决定正式训练方案（不能用 S 配置，见 `PROGRESS.md`）。
4. **后期调风格**：推理期动作屏蔽/规则兜底 → 从人类回放中盘局面出发的针对性训练 → 带约束的人类风格微调。

## 决策记录

| 日期 | 决策 | 原因 |
|---|---|---|
| 2026-12-02 | 不以 Zerov3 为主线，仅作参考 | CPU 模拟器（64 核 <1 万步/s），PPO 只训输出头，实测上限约前 25 |
| 2026-12-02 | 以 AverageJoe + generals-bots(JAX) 为基础 | GPU 模拟器 >4000 万步/s，已被证明可到 Rk1 |
| 2026-12-02 | 先 BC 后 RL | 有独家顶尖人类回放；BC 便宜；给出像人的起点。风险：可能困在人类局部最优，需对照实验 |
| 2026-12-02 | BC 必须在 AJ 的 Transformer 上做 | 保证权重能直接接 RL |
| 2026-12-02 | 风格调整放到最后 | 绕路/防守/timing 主要是实力，需主训练获得；风格可后期低成本调整 |
| 2026-12-02 | 暂不申请学校算力 | 目前为个人兴趣项目 |
| 2026-12-02 | 开发改用 WSL 里的 Claude Code，仓库放在 WSL 磁盘 `~/RaoZero` | 能直接使用 WSL 终端和 GPU；WSL 原生磁盘读写快 |
| 2026-12-02 | 仓库只保留文档和数据，删除旧代码、下载脚本和报告 | 旧代码已被新框架取代；官方服务器回放已基本无法下载，下载脚本失去用途 |
| 2026-12-02 | generals-bots 用 master（`954927f`）而非 dev；人类回放用 `9a9c1eb` 重放 | dev 是旧 numpy 版；master 已删除旧优先级规则，`9a9c1eb` 仍有 `legacy_move_priority` |
| 2026-12-02 | 环境用 uv 管理的 Python 3.12，JAX 固定 0.9.2 | 系统 Python 为 3.14；AverageJoe 不兼容 JAX ≥0.10 |
| 2026-12-02 | 先按传统规则，暂不开 general trade，以后加训 | 用户认为少见。它是模拟器开关，不改观测/动作形状；届时需让 AverageJoe 传入开关，并处理 `augment_obs` 的将军位置记忆 |
| 2026-12-02 | MeltedToast 胜负以 `ranking[0]` 为准；投降局去掉败者停手后的尾巴 | 与 win/lose 文件夹全部一致；约 30% 局不以占领结束，推断多为投降 |
| 2026-12-02 | BC 与 RL 用同一网络（`L_7d_gae90`：7×448，15.4M 参数），BC 也用 JAX | 权重经 AverageJoe 的 `init_checkpoint` 直接接 RL，已用小网络验证 |
| 2026-12-02 | BC 中“不动”用固定槽位（格 0），走子损失只算可用方，胜负损失双方都算 | 合并所有槽位时 AJ 的 greedy 会漏掉约 1/3 的不动；只学 MeltedToast 一方会让价值头总猜赢 |
| 2026-12-02 | BC 可单独作为阶段性成果，但保留接强化学习的可能：网络结构、特征、动作编号、权重格式都与 AverageJoe 一致 | BC 便宜、较像人；上限不一定高，能否省强化学习算力未验证 |
| 2026-12-02 | 删除 `replays_old.rar`、`metadata.rar` 和四个 MeltedToast 附属文件（metadata、newdata、ranking、ID 列表）、5 个重复回放 | 用户决定：用不到，且用户另有备份，需要时再移回来 |
| 2026-12-02 | BC 数据：只用 MeltedToast 胜负局；第 12 回合之后（第 24 步起）MeltedToast 动作率 ≥80% 且对手 ≥50%，共 6,436 局；验证集 5%；8 种翻转旋转 | 用户决定。去掉“对手不动、MeltedToast 投降”等局；其余不多做处理 |
| 2026-12-02 | 取消开局锁定 | MeltedToast 开局本来就是正常的 11–13 开（约 90%），让网络自己学 |
| 2026-12-03 | 正式 BC 设置：1,024 局并行 × 每段 4 步，学习率 1e-4（8 遍）→ 3e-5（2 遍）→ 1e-5（2 遍），胜负权重 0.1 → 0.02 | 128 局并行、胜负权重 0.5 时胜负头过拟合；用户授权夜间自行决定。共 12 遍数据，走子验证 74.2%，胜负 78.6% |
| 2026-12-03 | 推理时加两条规则：能吃看得见的王就吃；不撞兵力不够的中立塔（`raobot/play.py`） | 用户同意。网络在陌生局面偶尔不吃王、撞塔；规则不动权重，不影响接强化学习 |
| 2026-12-03 | 推理时“不动”的门槛从 P(不动) > 0.5 提到 > 0.8（`raobot/play.py`） | 用户决定：开局后很少该停。用户最后一局 bot 停了 68 次，开局后 44 次；按新门槛粗估开局后只剩 20 次，开局 24 次等待（P ≥ 0.96）不受影响 |
| 2026-12-03 | 对弈窗口按键：Z 分兵，↑ / ↓ 调速（改在 AverageJoe 的 `evals/eval_human.py`） | 用户习惯 generals.io 的 Z 分兵；原来的 `[` / `]` 调速在用户那里没反应 |
| 2026-12-03 | 对弈窗口界面：去掉左下角状态栏；暂停时盘面中间显示灰框；1 倍速 = 每秒 2 步（同 generals.io）；窗口标题 generals.io | 用户要求。左下角与右上角的速度重复，右上角原来不随按键变化 |
| 2026-12-03 | 对弈窗口加 R 键：放弃当前局、换新地图重开，不计入比分 | 用户要求。原来一局只能吃王或打满 2,048 步（约 17 分钟，算平局）才结束 |
| 2026-12-03 | 对弈窗口暂停键从 P 改为 Esc | 用户要求 |
| 2026-12-04 | 推理再加两条规则：不撞撞不下的 ≤3 兵敌方格子；开局（前 24 步）后不停，除非已无可走（`raobot/play.py`） | 用户同意。线上两局 bot 撞不下的小攻击是 MeltedToast 的约 5 倍；开局后的停顿多在大败之后，是学了人类“主力被吃后排好的走法失效、要反应时间”的习惯。≥4 兵的不拦，可能是有意换兵 |
| 2026-12-04 | 守家、进攻、废步交给 PPO；规则只管精确门槛（吃王、撞不下）；开局和局部战术以后可考虑搜索 | 用户同意。BC 只学“像不像 MT”，看不到后果，关键局面稀少，走偏后进入没见过的局面；PPO 在自己走出的局面里、从输赢学习 |
| 2026-12-04 | PPO 第一次本地实验的验收：在验证集真实地图上对冻结的 `bc_long3` 胜率 ≥60%（128 局起，必要时 256 局，双方都用上线的选法）；护栏：第 50/100 步领地不低于 BC 的 95%，对 Expander/Hunter 不变差；辅助看危险时间、每步占新地、回头路；最后用户试玩 | 用户同意。AverageJoe 自带的对随机 bot 胜率区分不出强弱 |
| 2026-12-04 | PPO 从 `bc_long3` 起步（走法和胜负两部分），优化器重开；纯自博弈，冻结的 BC 只当评测对手 | 用户同意。改动最少；若自博弈进步而对 BC 胜率下降，第二次实验再混入 BC 对手 |
| 2026-12-04 | 保住 BC 基本功：熵奖励约 0.001 或 0；“不动”只留第 0 个槽位；先只训几十轮胜负部分；学习率约 2e-5；**不加对 BC 的 KL 约束**，只记录与 BC 的差距 | 用户同意，并希望 bot 能变出 BC 没有的打法（偷王、绕、守家），KL 会把这些往回拉。AverageJoe 原设置（熵 0.05、学习率 1e-4）是为从零训练设计的，1 轮试跑熵就从 0.41 升到 3.97 |
| 2026-12-04 | 训练遮罩：撞不下的中立塔、撞不下的 ≤3 兵敌方格子、“不动”的第 1–575 个槽位；“能吃王就吃”和“开局后不停”不进训练（下棋时暂时保留，训完再评估） | 用户决定。等对手过来再守、等王兵攒够再出击时需要不动；2 吃 1 再补的打法少见，通常有替代。遮罩要同时用在采样和更新，与下棋的规则共用一个函数 |
| 2026-12-04 | 训练地图用生成地图，参数对齐真实地图：边长 18–22、山密度 0.18–0.24、塔 10–11 个（40–50 兵）、王之间路程 15–28，不用由近到远的课程；新规则并打开同时吃王（`general_trade`）；真实地图只用来评测 | 用户同意。MT 6,137 张地图没有一张王之间少于 9 步（中位 20），AverageJoe 的课程从 2–6 步开始，是给从零训练用的。混入真实地图放到第二次实验 |
| 2026-12-04 | 奖励只用输赢（±1，下满 2,048 步为 0），不加领地/兵力的中间奖励 | 用户同意。要改的是判断而不是基本功，中间奖励会把 bot 往抢地上带；不打折扣时胜负部分预测的就是最终赢面，与 BC 的胜负部分一致。前提（BC 自己打自己大多能分出胜负）在基线测试里验证 |
| 2026-12-04 | 规模：128 局 × 128 步、更新一批 512、数据用一遍；先试跑 10–20 分钟，再一晚约 8 小时；每小时评测并存权重，按对 BC 胜率留最好的一份；熵持续上升、护栏被破、或 4 小时后对 BC 仍 <50% 且无上升就停 | 用户同意。按每局面约 50KB 估算缓存约 1.6GB；原设置 512 × 512 约 26GB 放不下 |
| 2026-12-04 | `online.py` 断线重连：对局中 10 秒收不到消息、连接断开，或 socket.io 自己重连成了新会话（sid 变了），就把这局记为 `disconnected`，关掉旧连接、10 秒后新建连接，重新排队或进房间；连不上就每 10 秒重试 | 天梯第一个下午 16:03 断线后卡了约 2.5 小时：socket.io 会自动重连，但服务器把重连当成新会话，不再发这局的画面，原代码没有超时，就一直空等。实测切断连接 0.5 秒内 socket.io 就重连上了，所以只看“是否连着”不够，要看 sid |
| 2026-12-04 | `online.sh` 改用 PPO 的 `ppo1/best.eqx`，加 `--1v1` 排天梯；`.env` 换成专门的天梯 bot 账号（原账号注释保留） | 用户要求，下午在天梯上测排名；用户说这个 uid 不用保密 |
| 2026-12-04 | PPO 实现：`raobot/ppo.py` 调 AverageJoe 的 `train`，分段跑（每段约 1 小时），段间存完整状态、在验证集地图上评测；`raobot/evaluate.py` 评测（对冻结 BC、Expander、Hunter，双方用上线选法）；`RaoTransformer` 是 AverageJoe 网络的子类，只在打分后加 `raobot.play.blocked` 屏蔽，权重与 `bc.eqx` 互通；模拟器用项目里的 `generals-bots-legacy`（默认就是新规则，也有 `general_trade`）；价值头预热用学习率 1e-4（只有一层，2e-5 时损失几乎不动） | 不改 AverageJoe 的训练循环；同一个屏蔽函数同时用于下棋、采样和更新，测试保证一致 |
| 2026-12-04 | **（用户睡觉时我改的，待用户确认）** 领地护栏不再触发停止，只决定 `best.eqx`：两项领地都 ≥ BC 的 95% 的存档里选对 BC 得分最高的；不限条件的另存 `best_any.eqx`。训练只在明显崩坏时停：对 Expander 第 50 步领地 < BC 的 85%，或第 100 步 < 90%，或熵比 BC 高 1 以上 | 试跑 16 轮后（64 张图对 Expander）第 50 步领地是 BC 的 94%、第 100 步是 112%：PPO 很快改了开局节奏但没丢经济。按原护栏第一小时就会停，整晚白费；所有存档都保留，可以按原标准挑 |
| 2026-12-04 | 第二晚 PPO：从 `ppo1/best.eqx` 起步；加开塔奖励（自己占着的塔每多 1 个 +w、少 1 个 −w，结束不收回，w 从 0.1 按小时降到 0，最后约 1/3 只看输赢）；`blocked` 加死角规则（只有一个可走邻格、已是自己地、不是王的格子不准往里走，先用 MT 核对）；不加防绕圈规则；主评估改为对 `ppo1/best`（约 256 局，按它选 best），对 BC 只作检查（约 64 局），去掉规则 bot；不加近王距（天梯王距没有小于 15 的，训练的 15–28 已一致）；学习率 2e-5、熵 0.001 等其他参数不变；价值网络预热 30 轮，试跑看曲线；价值目标截到 [−1, 1]；停止条件改为熵比起点高 1 以上，或连续两次对 `ppo1/best` < 0.35 | 用户同意。回放分析显示输局主要因为不开塔，中后期经济被拉开。终局收回的奖励在不打折时会被价值网络抵消，几乎不起作用；防绕圈会误伤回防和绕关口进攻 |
| 2026-12-04 | 上线客户端 `raobot/online.py`：复用 generals-bots 的联网层，接上 AverageJoe 的输入和 `raobot.play.choose`；先上主站（用户决定，天梯上已有不少 bot）；uid 放在 git 忽略的 `.env` | 上游没有现成的在线程序；上游客户端把未知事件当成赢并退出，所以自己写了等待开局和对局循环 |
| 2026-12-03 | 根目录加 `play.sh` 启动对弈：固定用正式权重，种子可选，不填就随机并打印 | 用户要求。窗口原来默认种子 42，每次打开的地图顺序都一样 |
| 2026-12-03 | 对弈窗口关掉声音（`raobot/play.py` 设 `SDL_AUDIODRIVER=dummy`） | 窗口本来没有声音；pygame 初始化时去找 ALSA 声卡，WSL 里没有，打出 8 行 `ALSA lib … error` |
| 2026-12-03 | 对弈窗口静音：`raobot/play.py` 关掉 XLA 的 C++ 诊断日志和 pygame 启动招呼；关窗口前先等 bot 的后台线程算完 | 用户要求。这些日志只关于驱动版本和编译优化，不影响结果；退出时约一半概率崩溃（段错误 / Aborted），发生在存日志之后 |

## 数据资产

原始数据都在 `data/raw/`（不进 git）。

> generals.io 服务器出现问题，绝大多数历史回放已经无法下载，这些数据基本是绝版的。

| 数据 | 位置 | 规模 | 格式/备注 |
|---|---|---|---|
| MeltedToast 1v1 回放（GOAT） | `data/raw/meltedtoast/{replays_win,replays_lose}` | 6,569 局（胜 5,931 / 负 638），2020–2024 年，约 326 万步（双方合计，其中 MeltedToast 约 168 万） | generals.io 回放 JSON：`id, mapWidth, mapHeight, usernames, cities, cityArmies, generals, mountains, moves, ranking`；`moves` 为 dict（`index,start,end,is50,turn`）；无 `stars/afks/version`，也无日期；星数和日期在 `newdata_MeltedToast.json`（已删，用户有备份；要按星数或日期筛选时请用户加回）。优先级为旧的交替规则：全量旧规则重放 6,564/6,569 局通过（检查方式见 `raobot/convert.py`） |
| 公开数据集 | `data/raw/hf/train.parquet`（HF `strakammm/generals_io_replays`） | 18,803 局，至少一方 ≥70 星 | Parquet，Apache-2.0，旧优先级规则（作者称可泛化到新规则）。旧规则重放 18,590 局通过。约 13% 的玩家方按名字疑似 bot（`Human.exe` 3,310 方等） |
| 处理后数据 | `data/processed/{meltedtoast,hf}.npz` | 25,154 局 | 由 `python -m raobot.convert` 生成；含每方动作率、玩家名、星数，筛选在 `raobot/bc.py` 加载时做 |

## 目录结构

```
RaoZero/
├── README.md, AGENTS.md, CLAUDE.md, PROGRESS.md
├── raobot/               convert.py（数据转换与校验）、bc.py（监督学习）、play.py（人机对弈）
├── tests/                测试
└── data/                 数据（不进 git）
    └── raw/
        ├── meltedtoast/  MeltedToast 回放（win/lose）
        └── hf/           公开数据集
```

- 2024 年的 sklearn 实验、回放下载脚本和早期报告均已删除（报告已由用户另行备份）。
- `third_party/` 用来放外部仓库（不进 git）。Zerov3 需要参考时可重新克隆：`git clone --recurse-submodules https://github.com/strakam/Zerov3`（子模块锁定旧 API 提交 `3dfd9d6`，不要与新版 generals-bots 混用）。
- `third_party/` 现有：`AverageJoe`（`5041e63`）、`generals-bots`（master `954927f`，已 `pip install -e`）、`generals-bots-legacy`（`9a9c1eb`，用于重放人类数据，由 `raobot/__init__.py` 指定）。两个模拟器互相独立、不含 git 历史；要查历史或换版本，从 GitHub 按提交号重新克隆。AverageJoe 仍保留 git。
- `third_party/AverageJoe` 已直接修改（重新下载原版后需再改）：
  - `main.py` 1 行、`train/ppo.py` 3 行：把 `env.num_cities_range` / `eval_env.num_cities_range` 改为 `num_castles_range`（模拟器已改名；不改时正式的 L 配置会报错，S 配置的城市数量设置会静默失效）。
  - `evals/eval_human.py`（人机对弈窗口）按键改为用户习惯：分兵从 Shift+WASD 改为 **Z**（按一下，选中格子的下一步只走一半兵，选中框变浅蓝；再按一下取消，走出一步或取消选中后自动复原）；调速从 `[` / `]` 改为 **↑ / ↓**（每按一次加倍 / 减半，0.25–8 倍）。
  - 同一文件的界面：1 倍速 = 每秒 2 步（同 generals.io，原来的 1 倍是每秒 1 步），`--speed` 默认 1；当前速度显示在右上角面板（原来固定不变）；删掉左下角的速度 / 走法队列 / 状态文字；暂停时盘面中间显示灰框 `PAUSED`；窗口标题改为 `generals.io`。
  - 同一文件加 **R** 键：放弃当前局、换一张新地图重开，不计入比分，已走的部分照常存日志。窗口开头的按键说明顺序改为 Click、Space、W/A/S/D、Z、E、Q、R、Esc、↑ / ↓、V。
  - 同一文件：暂停 / 继续从 P 改为 **Esc**，暂停灰框的提示改为 `Press Esc to continue`。
  - 同一文件：关窗口时先等 bot 的后台线程算完再退出（原来约一半概率在退出时崩溃，日志已先存好，不丢数据）。
  - 用户计划把修改后的 AverageJoe 存为私有仓库；它没有 LICENSE，公开发布前需问作者。
- 运行约定：仓库放在 WSL 自己的磁盘上（`~/RaoZero`），Claude Code 和所有训练命令都在 WSL 里运行。Python 虚拟环境放在仓库外（如 `~/venvs/raozero`）；训练数据先转换成少量大文件再使用。
- 和 bot 对弈：在 WSL 里运行 `~/RaoZero/play.sh`（或进入 `~/RaoZero` 后 `./play.sh`），用正式权重 `checkpoints/bc_long3/bc.eqx`。后面可以跟一个数字作种子，如 `./play.sh 7`；不填就随机选一个，开头打印 `Seed: …`，想重打同一组地图时把它填回去。同一个种子下第 1、2、3… 局（含按 R 换的图）的地图都一样。对局日志存在 `checkpoints/evals/eval_human_logs/`。
- 上线测试：`~/RaoZero/online.sh [--bc] [房间名|--1v1] [局数]`，默认用 PPO 权重 `checkpoints/ppo1/best.eqx`，加 `--bc`（放在哪个位置都行）就改用 BC 权重 `checkpoints/bc_long3/bc.eqx`，如 `./online.sh --bc --1v1`。填房间名就进主站私人房间 `https://generals.io/games/<房间名>`，填 `--1v1` 就排 1v1 天梯；每局结束自动回房间或重新排队。房间名默认 `raozero`；不填局数就一直打，按 Ctrl+C 停（正在打的那局算输）。只填一个纯数字时当作局数：`./online.sh 5` 是在 raozero 打 5 局，`./online.sh test1 5` 是在 test1 打 5 局，`./online.sh --1v1 5` 是打 5 局天梯。账号 uid 在 `.env`（不进 git）。脚本默认不让 JAX 预占显存，bot 只用约 0.3GB。
- 上线（完整参数）：`python -m raobot.online --lobby <房间名>`（私人房间，打开打印出的链接即可对战或观战）或 `--1v1`（1v1 队列）；每局结束自动回到房间或队列，按 Ctrl+C 停，`--games N` 打满 N 局后停；`--server bot` 换到 bot 服务器，`--username` 先设用户名。uid 从环境变量 `GENERALS_USER_ID` 或根目录 `.env`（git 忽略）读取。每局日志存在 `checkpoints/online_logs/`，结果追加到其中的 `results.jsonl`。

## 关键数字（来自原作者）

- **Average Joe（第二版）**：最终模型 4×H200 NVL × 7 天 = 672 GPU 小时；含全部实验约 3,550 GPU 小时；训练 2600 亿步；模型 15.4M 参数（depth 7、dim 448、8 heads、3×3 patch）；纯自博弈，奖励为稀疏 ±1。
  - 超参：γ=1.0，GAE λ=0.9，clip 0.2，每次 1 epoch，512 环境 × 512 步，minibatch 1024，HL-Gauss 价值头（128 bins），只保留优势绝对值前 25% 的样本，EMA τ=0.999（部署用 EMA 权重），出生点距离课程学习。
- **Zerov3（第一版）**：BC 3h H100 + 总计 36h H100；16,320 局约 900 万步；Elo：BC 1874，zero v3 2052，Human.exe 2018。
- **云 GPU 参考价（2026 年 11 月）**：H100 按需中位价约 $3.9/h，H200 约 $4.6/h；spot 和小平台更便宜。

## 参考资料

- 博客（最重要）：https://kam.mff.cuni.cz/~straka/blog/generals.html
- 第二版论文：https://arxiv.org/abs/2606.23348
- 第一版论文：https://arxiv.org/abs/2507.06825
- 代码：https://github.com/strakam/AverageJoe ，https://github.com/strakam/generals-bots ，https://github.com/strakam/Zerov3
- 数据：https://huggingface.co/datasets/strakammm/generals_io_replays
- 规则型 bot：https://github.com/EklipZgit/generals-bot （Human.exe）
- 社区：generals.io Discord #botting
