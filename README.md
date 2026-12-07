# RaoZero

训练 generals.io 1v1 超人类 bot 的个人项目。本文件记录稳定信息（目标、路线、决策、资料）。本地进度见 `PROGRESS.md`，协作规则见 `AGENTS.md`；这些本地文件不随 Git 提交。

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

1. **基础设施**：`strakam/AverageJoe`（JAX + Equinox，Transformer 策略-价值网络，PPO 自博弈）+ 唯一受控引擎 `third_party/generals-bot`（原 legacy，基于 `9a9c1eb`，同时支持历史回放与当前规则）。AverageJoe 固定提交 `5041e635dcf6c87b8b844cb2e244ad3e0abe40d7`，本地修改保存在 `external/patches/averagejoe.patch`。
2. **BC**：在 AverageJoe 的同一个 Transformer 上做，权重直接作为 RL 起点。可单独作为阶段性成果。先只用 MeltedToast 数据（胜负局都用）、正常地图、带战争迷雾；筛选规则见决策记录。公开数据暂不用。
3. **RL**：从 BC 权重出发做 PPO 自博弈，可选对 BC 策略的 KL 约束（保留人类风格）。与"从零开始"做小规模对照实验，再决定正式训练方案（不能用 S 配置，见 `PROGRESS.md`）。
4. **后期调风格**：推理期动作屏蔽/规则兜底 → 从人类回放中盘局面出发的针对性训练 → 带约束的人类风格微调。

## 决策记录

| 日期 | 决策 | 原因 |
|---|---|---|
| 2026-12-07 | 统一在 WSL 目录 `~/RaoZero` 开发、训练和运行；虚拟环境的 raozero、generals-bot 可编辑安装改指这里；删除从 Windows 复制带来的全部 `:Zone.Identifier` 文件 | 用户决定。原安装指向 Windows 副本，在其他目录启动时会加载那份代码，两份一旦不同步就会出现改了代码却没生效 |
| 2026-12-07 | Git 只保存项目代码、测试、README/docs 与项目配置；整体忽略 third_party、external、数据/模型及本地凭据/协作记录 | 用户要求精简提交范围；修正尚未推送的重构提交，依赖、资料和本地记录仍保留在工作目录 |
| 2026-12-06 | 联网入口、会话、协议和地图解析统一归入 raobot/remote；删除引擎 remote、旧联网示例与 egg-info | 用户要求明确联网归属；online.sh 用法保留，Python 入口改为 raobot.remote.online，不再维护上游兼容转接 |
| 2026-12-06 | 删除 checkpoints 中的重构验证档案与现有 JAX 缓存，只保留 bc、ppo、logs | 用户要求继续精简；默认模型与对局日志已使用分类后的路径，PPO 缓存配置保留以便按需重新生成 |
| 2026-12-06 | checkpoints 按 bc、ppo、logs、archive、cache 分类；训练日志归回各实验，保留 JAX 缓存 | 便于查找模型与记录；同步默认权重和日志路径，不改变模型内容或训练设置 |
| 2026-12-06 | 在 external/patches 保存 generals-remote.patch，以固定上游提交记录联网客户端差异 | 保存原版与当前启动方式、NBK 内容替换及配置方式、detectionKey 等协议变更；补丁配合本仓库 raobot 模块使用，不保存本地凭据 |
| 2026-12-06 | HF 原始 Parquet 移至 external/data/hf；删除暂未使用的 HF processed 及排除清单 | 正式训练仍只用 MeltedToast；需要 HF 时用 convert --source hf 重新生成，外部数据继续不进 git |
| 2026-12-06 | 精简根目录：删除缓存、egg-info、Python 版本提示、源码哈希锁和环境示例；保留公共上游加载，补丁归入 external/patches | 用户要求减少文件；依赖版本继续由 pyproject.toml 管理，账号字段说明并入 README；保留 .gitattributes 与协作规则，关闭 pytest 磁盘缓存 |
| 2026-12-05 | 架构归统：删除 master 对照副本，将 legacy 改名 generals-bot；协议、会话、公共策略、设置、规则和上游加载各归一处 | 用户明确授权。保留模型/动作/特征兼容；试玩默认当前规则，可显式选择 replay。NBK 移至本地环境配置；引擎源码不再被 git 忽略，AverageJoe 本地改动保存为 patch |
| 2026-12-05 | 两份 generals-bots 联网客户端按参考 `main.js` 补全全部 7 类带 detectionKey 的事件：显示名、FFA、1v1、2v2、随机 Big Team、指定 Big Team、私房；均传 None | 用户要求全部覆盖；新增多人排队接口只发请求，由调用方处理后续事件，当前模型/启动入口仍为 1v1。保留 `online.py` 的 allowBot=True；离线协议测试通过，未验证非空 detectionKey 或多人实战 |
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

正式使用的 MeltedToast 原始数据在 `data/raw/`，暂未使用的外部数据在 `external/data/`（均不进 git）。

> generals.io 服务器出现问题，绝大多数历史回放已经无法下载，这些数据基本是绝版的。

| 数据 | 位置 | 规模 | 格式/备注 |
|---|---|---|---|
| MeltedToast 1v1 回放（GOAT） | `data/raw/meltedtoast/{replays_win,replays_lose}` | 6,569 局（胜 5,931 / 负 638），2020–2024 年，约 326 万步（双方合计，其中 MeltedToast 约 168 万） | generals.io 回放 JSON：`id, mapWidth, mapHeight, usernames, cities, cityArmies, generals, mountains, moves, ranking`；`moves` 为 dict（`index,start,end,is50,turn`）；无 `stars/afks/version`，也无日期；星数和日期在 `newdata_MeltedToast.json`（已删，用户有备份；要按星数或日期筛选时请用户加回）。优先级为旧的交替规则：全量旧规则重放 6,564/6,569 局通过（检查方式见 `raobot/convert.py`） |
| 公开数据集 | `external/data/hf/train.parquet`（HF `strakammm/generals_io_replays`） | 18,803 局，至少一方 ≥70 星 | Parquet，Apache-2.0，旧优先级规则（作者称可泛化到新规则）。历史转换有 18,590 局通过；processed 已删除，暂未用于正式训练。约 13% 的玩家方按名字疑似 bot（`Human.exe` 3,310 方等） |
| 处理后数据 | `data/processed/meltedtoast.npz` | 6,564 局 | 由 `python -m raobot.convert --source meltedtoast` 生成；含每方动作率、玩家名、星数，筛选在 `raobot/bc.py` 加载时做 |

需要重新启用 HF 时，在项目的 WSL Python 环境中运行 `python -m raobot.convert --source hf`，会从 `external/data/hf/train.parquet` 重建 `data/processed/hf.npz` 和 `hf_excluded.json`。不带 `--source` 会转换两个来源。现有 BC 测试中的 HF 数据校验仍需先重建该文件。

## 目录与职责

```text
RaoZero/
├── raobot/
│   ├── __init__.py       轻量包初始化，只暴露 ROOT
│   ├── settings.py       模型尺寸、配置/权重路径、启动默认值、读取本地凭据
│   ├── upstream.py       显式选择固定引擎与 AverageJoe
│   ├── rules.py          REPLAY（历史规则）与 CURRENT（当前规则）
│   ├── policy.py         共享 blocked / select / choose，不导入 GUI 或 BC 训练
│   ├── remote/           联网端全部归项目所有
│   │   ├── __init__.py   轻量包标记，不加载模型或连接服务器
│   │   ├── online.py     模型适配、命令行、重连/重排和对局日志
│   │   ├── client.py     会话接收循环、动作换算、断线检测
│   │   ├── protocol.py   Socket.IO 参数定义与发送
│   │   └── state.py      服务器地图增量解析，转换为引擎 Observation
│   ├── play.py           本地人机窗口入口，显式传入模型、环境与日志目录
│   ├── convert.py        回放校验和转换
│   ├── bc.py             监督学习与数据重放
│   ├── ppo.py            自博弈训练编排
│   ├── evaluate.py       对战评测
│   └── demo.py           从线上日志展示模型计算
├── third_party/
│   ├── generals-bot/     唯一引擎（原 legacy）；本地依赖，不随 Git 提交
│   └── AverageJoe/       独立上游 checkout（不进根仓库 git）
├── external/
│   ├── data/             暂存外部数据（hf/train.parquet、ResBot.zip）
│   ├── references/       外部参考资料（如协议参考 bot ZIP）
│   └── patches/          AverageJoe 与 generals-bot 联网客户端的补丁
├── pyproject.toml        已验证的直接依赖版本；gpu / dev 可选依赖
├── tests/
├── play.sh, online.sh    薄启动器，模型/模式参数由 Python 统一处理
└── data/, checkpoints/   原始数据、处理数据、权重、缓存与日志（不进 git）
```

- `RaoZero` 是项目名，`raobot` 是 Python 包；这些模块在同一个 Python 进程内协作，不是多个后台服务。官方 generals.io 负责匹配和真实对局结算。
- 数据转换、BC、PPO、评测、试玩、上线全部使用 `generals-bot`。原 master 对照目录已删除。上游项目的正式名称/URL 仍为 `strakam/generals-bots`，本地目录名为 `generals-bot`，Python 导入名仍为 `generals`。
- `import raobot` 不改变 sys.path、不加载 JAX。需要上游的模块显式调用 `upstream.activate()`；它只允许当前引擎与 AverageJoe，拒绝混用其他已导入的同名包。
- BC 重放使用 REPLAY；PPO、正式对战评测和本地试玩默认 CURRENT（含 general_trade）。`play --rules replay` 可复现历史规则。训练仍随机采样，部署仍用 select；统一实现不改变这两者的用途差异。
- 联网端集中在 `raobot/remote/`。地图解析已迁入 `remote/state.py`，保留上游 MIT 许可；仍复用引擎的 Observation、合法动作与特征计算，但不再导入 `generals.remote`。引擎的 remote、旧联网示例和 egg-info 已删除，未保留兼容转接。
- 全部 7 类带 detectionKey 的事件集中在 `remote/protocol.py`，默认 None。FFA/2v2/Big Team 仅提供请求接口，当前模型、观测适配与 CLI 仍为 1v1。
- 2024 年的旧实验、下载脚本和报告已删除；旧决策/进度记录中的目录名和操作描述仅作为历史，不代表当前架构。
- `external/` 保存外部数据、参考资料与上游补丁；MeltedToast 转换读取根目录 `data/raw/`，HF 转换读取 `external/data/hf/`，处理结果统一输出到 `data/processed/`。整个 external、third_party、data 和 checkpoints 都由 Git 忽略，本地内容保留。
- 根目录 `.env*`、PROGRESS.md、AGENTS.md、CLAUDE.md 及本地 agent 配置不提交；`.gitattributes`、`pyproject.toml`、README、docs、代码与测试继续由 Git 管理。停止跟踪不等于从历史提交中删除。

## 环境与上游重建

训练与验证使用 Python 3.12、WSL2 / Linux，JAX 固定 0.9.2。开发、训练和运行统一在 WSL 原生目录 `~/RaoZero`，下面第 3 步的两个可编辑安装都从这里执行；不再使用 Windows 目录的副本。

1. 恢复本地保存的 `third_party/generals-bot` 和 `external/patches`；这些内容不随仓库提交。引擎基于 `strakam/generals-bots` 的 `9a9c1eb`，但此工作区已将联网端迁入 raobot/remote，具体本地修改保存在补丁中。不要再安装另一份引擎覆盖它。
2. AverageJoe 缺失时，克隆 `strakam/AverageJoe` 到 `third_party/AverageJoe`，checkout `5041e635dcf6c87b8b844cb2e244ad3e0abe40d7`，然后在该目录运行 `git apply ../../external/patches/averagejoe.patch`。已有修改后的副本不要重复应用 patch。
3. 在项目根目录安装：

```bash
~/venvs/uvtool/bin/uv pip install --python ~/venvs/raozero/bin/python -e ".[gpu,dev]"
~/venvs/uvtool/bin/uv pip install --python ~/venvs/raozero/bin/python --no-deps -e third_party/generals-bot
python -m pytest tests -q
```

当前虚拟环境由 uv 管理且未安装 pip；上面的命令使用已有 `~/venvs/uvtool/bin/uv`。若环境自带 pip，也可用等价的 `python -m pip install`。CPU 环境使用 `.[dev]`，不装 gpu extra。虚拟环境可继续使用 `~/venvs/raozero`。上游来源通过这里的提交号和补丁记录；项目不再维护逐文件哈希锁。pytest 已关闭磁盘缓存，常规运行测试不会重新生成根目录 `.pytest_cache`；重新安装项目可能生成 egg-info，可按需清理。

AverageJoe patch 包含原有 API 兼容、Z 分兵/方向键调速、Esc 暂停、R 重开、静音与退出修复；本次另外让 GUI 显式接收环境和日志目录，取消项目入口的运行时 monkey patch 和 chdir。

## 启动与联网配置

- 真实 `.env` 支持 `GENERALS_USER_ID`、`GENERALS_BOT_KEY`；环境变量优先。NBK 是后者的协议参数，不是账号 ID 或 detectionKey。新环境在项目根目录创建 `.env`，字段格式如下（仅占位，不填入文档中的真实凭据）：

```dotenv
GENERALS_USER_ID=replace_with_your_user_id
GENERALS_BOT_KEY=replace_with_the_client_protocol_nbk
```

- `online.py` 和 `online.sh` 默认均使用 PPO `checkpoints/ppo/ppo1/best.eqx`，`--bc` 切换 BC；`play.py` 和 `play.sh` 默认均使用 BC `checkpoints/bc/bc_long3/bc.eqx`。显式 `--model`（线上）或模型位置参数（试玩）可以换权重。
- `./online.sh [--bc] [房间名|--1v1] [局数]` 保留原用法，默认私房 raozero。`--bc` 可放在任意位置。也可使用完整 Python 选项，如 `./online.sh --server bot --lobby test --games 1`。
- `./online.sh --1v1 5` 打 5 局天梯，`./online.sh --bc test1 5` 在 test1 用 BC 打 5 局，`./online.sh 5` 在 raozero 打 5 局。不填局数持续重排，Ctrl+C 停。默认 allowBot=True。
- `./play.sh [seed] [其他试玩参数]`；不填种子时随机生成并打印。例：`./play.sh 7 --rules replay`。按键：Z 分兵、↑/↓ 调速、Esc 暂停、R 换图重开；1 倍速每秒 2 步。
- 两个 Shell 脚本默认使用 `~/venvs/raozero/bin/python`，可用 `RAOZERO_PYTHON` 指定解释器；也可直接 `python -m raobot.remote.online` / `python -m raobot.play`。
- 线上日志：`checkpoints/logs/online/`；试玩日志：`checkpoints/logs/play/`。窗口退出与重开都会保留日志。

## 模型、日志与缓存

```text
checkpoints/
├── bc/                  BC 实验：bc_short、bc_short2、bc_long、bc_long2、bc_long3
├── ppo/                 PPO 实验：ppo_pilot、ppo1
└── logs/
│   ├── online/          线上对局日志及 results.jsonl
│   └── play/            本地试玩对局日志
```

每次训练的权重、续训状态和评估记录保存在对应实验内。原先散落的 BC `.log` 已归入各自实验目录并命名为 `train.log`；PPO 的 `train.log`、`evals.jsonl` 保持随实验保存。

重构验证档案与现有 `cache/` 已于 2026-12-06 按用户要求删除。PPO 的 `cache/jax/` 保存编译后的计算程序，用于减少重复编译时间；删除不影响权重、训练进度或数据。下次 PPO 运行时会重新编译并按缓存设置重新生成，因此首次运行会更慢。用途见 [JAX 官方说明](https://docs.jax.dev/en/latest/persistent_compilation_cache.html)。转换器另有 `data/processed/.jax_cache/` 缓存，与这里的 PPO 缓存分开。

历史验证结果仍见进度与实验文档，其原始重构验证档案已删除；当前启动路径以本节和 `raobot/settings.py` 为准。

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
