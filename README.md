# APEX: A Decoupled Memory-based Explorer for Asynchronous Aerial Object Goal Navigation
<img src="main.png">

## AirSim 多无人机平台

CabinLake 机队配置包含 `SearchA` 到 `SearchE`。可选 2–5 架在同一个 AirSim 场景中运行。每架飞机有独立的出生点、安全分区、飞控连接和 RGB-D 数据，机体与相机数据统一转换到场景 NED。超过两架时，默认 RGB 长边为 512 像素，机队同时发起的 RGB-D 采集最多两路。

```bash
uv run --locked python -m uav_search.cli fleet-check --fleet-size 5 --output outputs/fleet-5
```

`fleet-check` 用本地配置启动飞机、读取机载 RGB-D 和位姿，并验证逐机转向。结果写入 `fleet_platform.json`。平台启动和飞控使用本地配置。

### LLM 全局规划接口

`--objective` 接收任务目标。LLM 根据已知站点、搜索区和平台能力生成 DAG。每个节点声明动作、所需能力、前置节点、输入和交付结果。下游节点的输入可引用前置节点的实际交付结果。

```bash
uv run --locked python -m uav_search.global_planner plan \
  --objective '巡检泵站，读取水位并检查设备有无异常升温' \
  --catalog configs/mission_pump_station_example.json --output outputs/pump-station
```

泵站目录提供联调示例。A 先到已知观察位，再由同一架飞机调用 APEX 搜索位置未知的水尺。C 并行对已知位置的配电柜做热检。B 收到仍有效且可达的水尺坐标后，前往可读视角，拍照并识别读数。汇总服务等待水位读数和热检结果。

- `mission_plan.json` 保存目标和 DAG。调度器按节点所需能力、可达区和平台状态匹配执行者，每个平台同时执行一个节点。可通过 `platform_status.json` 更新当前可用性，文件格式为 `{"A": true, "B": false}`。执行 `global_planner dispatch --output outputs/pump-station` 可重新判断就绪节点。
- 执行模块从 `dispatch/<platform_id>/<step_id>.json` 读取分派，按 `executor` 和 `action` 路由。执行端回传包含原任务的 `schema_version`、`dispatch_id`、`step_id`、`platform_id` 的 JSON，以及 `status` 和 `outputs`。失败回执使用 `status: "failed"`、空的 `outputs` 和 `reason`。
- `arrival` 携带站点 ID、实际到达坐标和坐标系。APEX 的 `localization` 携带估计位置 `position`、`coordinate_system`、采集时刻 `observed_at`（Unix 秒）和 `evidence_ref`。读取任务在执行前核对分派携带的 `valid_until`。过期定位、不可达定位或失败回执会阻止依赖任务启动。
- `reading` 包含 `value`、`unit` 和原图的 `evidence_ref`，`thermal` 包含热图的 `evidence_ref` 和 `anomalies`，`photo` 与 `report` 携带各自产物的 `evidence_ref`。

```bash
uv run --locked python -m uav_search.global_planner feedback \
  --output outputs/pump-station --result path/to/executor-result.json
```

APEX 执行入口为 `uav_search.dag_flight.execute_apex_search(pilot, assignment)`，由平台在已启用的 AirSim 机队运行时调用。它使用任务里的目标描述和搜索区执行搜索，返回可提交给调度器的定位回执。航点、拍照、读数、热检和报告节点通过各自的执行器接口接入。

当前搜索入口使用检测与深度定位。单机工程模式可用多视角一致性确认，机队和 DAG 复核使用跨机几何一致性。本页历史演示中的 Qwen 候选外观核验只描述当时的运行。

### 三机搜索与接收方信息需求

第十三次实验把采集线索、交付证据、接收回执和最终定位分开核验。用项目的 JEV 教师判断接收方还可能选择哪些目标，筛出需要条件积分的飞行动作，再以团队回报训练三机。见[实验记录](docs/grpo-stage13.md)、[方法与相关工作](docs/jev-analysis/receiver-grpo.md)和[离线复核与复现](docs/grpo-stage13-run.md)。

之前的实验依次检查了[同一动作在不同历史中的作用](docs/grpo-stage9.md)、[三机联合训练](docs/grpo-stage10.md)、[异构双信标搜索](docs/grpo-stage11.md)和[教师筛选的局限](docs/grpo-stage12.md)。

### 双机 GRPO 与百炼逐动作评分

第八阶段用双机交接实验干预共享地图，检查队友决策及定位结果。见[实验报告](docs/grpo-stage8.md)和[交互式证据记录](outputs/grpo_stage8/report.html)。

第七阶段在联合搜索后分别替换提供地图线索与利用线索的动作，用各自的重飞结果训练共享策略。保留 APEX 建图和最终定位。运行记录、复现条件和分角色信用见[双端反事实实验](docs/grpo-stage7.md)。

第六阶段使用 APEX 的 Qwen 语义建图和单目标定位，从保存的双机运动状态替换关键中间动作。训练、重复验证、审计和派生权重见[动作替换实验](docs/grpo-stage6.md)。

共享地图证据链的训练与回放见[协同动作归因实验](docs/grpo-chain-credit.md)。第五阶段使用 `uav_search.grpo_stage5`，从第四阶段权重续训。第五阶段的训练与评估采用 Grounding DINO、深度投影和跨机几何配对。

训练入口直接使用 CabinLake 双机搜索配置。自然语言规划、DAG 派发和在线 PPO 入口保持独立。将工作空间域名和密钥放在本机 `.env` 的 `BAILIAN_DECISION_API_HOST` 和 `BAILIAN_DECISION_API_KEY`，域名形如 `ws-xxx.cn-beijing.maas.aliyuncs.com`。百炼模式会向该服务发送任务描述和联合轨迹，按动作计请求。仅跑纯 GRPO 时指定 `--modes baseline`。

```bash
uv run --locked python -m uav_search.train_fleet --algorithm grpo \
  --output outputs/grpo_pilot --modes baseline hand bailian \
  --train-episodes 4 --episodes-per-update 4 --eval-episodes 1 \
  --steps 4 --seconds 100 --teacher-weight 0.25 --detector-device cuda
```

每次使用新的输出目录。首组共用同一份冻结策略采样，后续各模式分别用各自更新后的权重采样，每组固定起始航向扰动。共享策略读取三层地图和各机局部裁剪、位姿、分区与队友特征，逐机裁剪概率比。百炼 `decision-model` 回看完整轨迹，组内有效评分只减均值，少于 4 个有效评分时该组只用团队优势。每组更新 3 轮，裁剪系数 0.2。评估使用贪心动作，无教师调用。

`initial/` 保存首组轨迹、指标、网络输入及旧动作概率。各模式目录中的 `actor.pt` 为共享策略权重，`updates.json` 记录组内奖励和更新诊断，`bailian/scores-*.json` 保存逐动作评分与状态。`comparison.json` 汇总评估。短跑用于验证数据链路。评估教师收益需要多次更新、多种子和独立布局。

单独验证已保存的策略时，运行以下命令。可通过 `--profile` 和 `--reference` 指向配套的任务与参考位置。

```bash
uv run --locked python -m uav_search.train_fleet --eval-actor outputs/grpo_pilot/bailian/actor.pt \
  --output outputs/grpo_eval --eval-episodes 4 --steps 4 --seconds 100 --detector-device cuda
```

### AirSim 搜索机队 DAG

```bash
uv run --locked python -m uav_search.global_planner plan --fleet-size 3 \
  --instruction 'A 机搜索绿屋顶木屋，B 机并行搜索木栈桥。两机搜索成功后，由 C 机复核 A 机的木屋候选。' \
  --output outputs/global-plan
```

规划器默认复用现有 Qwen 配置，也可通过 `APEX_PLANNER_BASE_URL`、`APEX_PLANNER_MODEL` 和 `APEX_PLANNER_API_KEY` 单独配置。它把任务理解摘要和经过校验的 DAG 写入 `mission_plan.json`。节点支持在配置分区内巡检、搜索和复核已有候选，`depends_on` 表示必须成功的前置节点。

每架 UAV 的接入程序从 `dispatch/<uav_id>/<step_id>.json` 读取任务。消息包含真实车辆名、分区、预算和稳定的 `dispatch_id`。复核节点还携带搜索端返回的 `candidate_ref`。单机一次接收一个节点，独立节点可以并行。前置失败会阻塞其依赖分支。

接入程序可以调用下面的反馈入口。将节点 ID 和候选引用替换为任务消息及实际观测产物中的值。它记录终态并派发新就绪的节点。

```bash
uv run --locked python -m uav_search.global_planner feedback --output outputs/global-plan \
  --uav-id A --step-id search_A --status succeeded --artifact-ref observations/actual-candidate.json
```

### 从自然语言到五机 AirSim 巡检

```bash
uv run --locked python -m uav_search.cli fleet-dag --fleet-size 5 \
  --fleet-profile outputs/fleet_dag_20261128_high/fleet_profile.json \
  --instruction '在 CabinLake 做五机分区 RGB-D 巡检。每机在自己的分区完成两次安全水平平移，每次移动后采集 RGB-D。A、B 先并行，A 成功后 C 执行，B 成功后 D 执行，C 和 D 都成功后 E 执行。' \
  --output outputs/fleet-dag
```

`fleet-dag` 调用真实 LLM 并从逐机收件箱执行 `survey_area` 节点。上例使用存档机队配置，巡航高度为场景 NED `z=-24 m`。当前执行器为每架 UAV 启动一个独立的 CPU PPO 进程，各进程分别加载已有权重和归一化参数。控制器结合 RGB-D 几何地图、各机分区和前视深度约束执行动作，在完成节点规定的有效位移和采图后写入终态反馈。后继任务根据真实回执释放。执行摘要见 `dag_flight_result.json`，逐机证据见 `survey/`，任务派发和终态分别存于 `dispatch/` 和 `feedback/`。

### 五机分区搜索与跨机复核

```bash
uv run --locked python -m uav_search.cli fleet-dag --fleet-size 5 \
  --fleet-profile outputs/fleet_dag_search_20261128/fleet_profile.json --detector-device cuda:0 \
  --instruction '在 CabinLake 寻找水上木栈道旁的苔绿色斜屋顶木屋。五机并行分区搜索，每机至少安全平移两次。A 必须找到候选，B、C、D、E 可回报无匹配。检测标签用 hut、wooden house、cabin。A 返回候选且 B 完成本区搜索后，由 B 以新 RGB-D 视角复核 A 的候选。' \
  --output outputs/fleet-dag-search
```

DAG 的每个搜索节点分别携带目标描述和检测词。各机共享几何地图，搜索节点维护各自的目标吸引力图。机载检测候选用深度投影到当前节点的吸引力图，送入所分配无人机的 PPO 进程。日志记录实际 PID、任务节点及吸引力通道的摘要。

搜索节点用 Grounding DINO 提议候选，结合深度定位。覆盖型回执区分未匹配和候选发现。复核节点在候选来源与其他前置任务成功后派发。复核机在自身分区重新采集 RGB-D，独立检测并检查两视角基线与定位一致性。证据分别写入 `search/` 和 `verify/`。

### 分区搜索

搜索入口默认启动两架飞机，可用 `--fleet-size 3` 到 `--fleet-size 5` 选择更多飞机。搜索模块在统一坐标下共享探索、障碍和吸引力地图。一机发现候选后，另一机可从自身分区复核。

```bash
uv run --locked python -m uav_search.cli fleet --detector-device cuda:0 --output outputs/fleet-cabinlake
uv run --locked python -m uav_search.fleet_validation outputs/fleet-cabinlake
```

搜索沿用下文的 CabinLake、模型权重和 Qwen 配置。用 `--detector-device cpu` 可让目标检测在 CPU 上运行。任务、飞机顺序、分区和预算见 [机队配置](configs/fleet_cabinlake_hut.json)，可通过 `--fleet-profile` 指定其他配置。输出目录需为本次运行单独指定。

- `fleet_result.json` 和 `evidence/` 保存目标估计、两机图像与原始深度、检测框、位姿及检测分数。
- `fleet_events.jsonl`、`fleet_telemetry.jsonl` 和 `fleet_maps.npz` 保存任务、复核派发、逐机轨迹和按来源归属的共享地图。
- 离线核验重算两次深度反投影，核对分区、机间距、地图共享、异步行动与复核证据，并生成 `fleet_acceptance.json` 和 `fleet_evidence.png`。

### 已有双机仿真用例

确认后接近配置给一架无人机分配接近资格。接近飞机保持在自己的分区和巡航高度约束内，每段移动前重新检查前视深度。无法在分区内达到观察距离时，任务记录受阻原因并结束。

```bash
uv run --locked python -m uav_search.cli fleet \
  --fleet-profile configs/fleet_cabinlake_approach.json \
  --detector-device cuda:0 --output outputs/fleet-approach
uv run --locked python -m uav_search.fleet_validation outputs/fleet-approach \
  --target-reference configs/fleet_cabinlake_hut_reference.json
```

离线参考点来自另一趟飞行的手工屋顶像素标注与 RGB-D 反投影，仅由验收器读取。原始轨迹和生效过的任务分区分别存于 `fleet_telemetry.jsonl` 和 `fleet_assignments.json`。`fleet_acceptance.json` 同时记录分区内覆盖、决策间隔和地图年龄。

[FleetPorts](uav_search/fleet_contracts.py) 提供进程内的全局任务规划接入点。需要联调时，用 `--fleet-command-inbox` 指向已存在的本地 JSONL 文件，并逐行追加命令。消息字段和来源检查见 [JSONL 适配器](uav_search/fleet_inbox.py)。每条消息携带 `schema_version`、`source`、`kind`、`command_id` 和有效期，事件流记录受理结果及实际生效结果。任务修订在各机完成在途动作并悬停后校验当前机位，保留有效几何记忆，并使旧版候选、接近资格和吸引力结果失效。生产环境的传输与身份认证留给后续适配器。

```bash
uv run --locked python -m uav_search.cli fleet --fleet-degraded-exercise \
  --detector-device cuda:0 --output outputs/fleet-degraded
```

故障用例在 AirSim 飞行期间注入应用层地图断链、恢复和单机掉线，写出 `fleet_degradation.json`。演练验证健康机继续更新地图和移动，随后由规划端取消任务。完整范围见 [多无人机需求文档](docs/multi-uav-requirements.md)。

## 成功实验：以找到目标并实际接近为完成条件

已完成实例（2026-10-21）：官方验证集 **CabinLake task 15 / Dumpster**，难度 Medium、参考路径 89 m。**流程 7/7 完成，终止原因 `detection_success`，实际终点距离 6.75 m，全程 0 次碰撞。** 两次有效外观确认的实际位置相距 43.34 m；执行 67 个主循环动作，飞行记录耗时 1677.71 s。

[完整实验流程报告](outputs/task15_success_20261021_attempt15/index.html) · [完整原速视频](outputs/task15_success_20261021_attempt15/demo.mp4) · [独立验收结果](outputs/task15_success_20261021_attempt15/experiment_result.json)。报告如实包含首次换位复核未通过、恢复搜索、再次确认后接近成功的过程。这是经过调试的单任务工程演示，不作论文性能复现或成功率结论。

Windows 离线查看请复制 [便携查看包](outputs/task15_success_20261021_attempt15/task15_windows_view.zip)（约 23 MB），解压后打开 `index.html`。报告为白底，全部证据图片、轨迹图及小型验收附件已内嵌，单独传 HTML 也能查看完整图文；包内另含 [中文流程视频](outputs/task15_success_20261021_attempt15/workflow_demo.mp4)（3 分 14.5 秒），标注搜索倍速、复核失败后继续搜索的过程及确认静帧，最终接近保持原速。完整原速录像另行复制 `demo.mp4`，页面支持选择本地视频和按章节跳转。

基于已有成功实验重新生成展示（不连接仿真或调用模型）：

```bash
uv run --locked python scripts/package_experiment.py outputs/task15_success_20261021_attempt15
```

```bash
bash scripts/run_successful_experiment.sh --output outputs/my-successful-experiment
```

验收必须同时满足：官方原始起点与目标描述不变；真实环境理解、建图和动作推理已执行；同一目标在两个实际位置上通过外观复核；三段最终接近全部执行；实际终点距标注目标小于 10 m；无碰撞；在预算内以 `detection_success` 成功停止。`max_steps_reached`、人工中止或仅链路正常均不能算实验完成。`uav_search.experiment` 会独立核对这些条件，失败时返回非零退出码。

报告首先梳理 **初始化 → 环境理解与三维记忆 → 主动搜索 → 首次确认 → 换位复核 → 安全接近 → 成功停止**，逐阶段说明目的、实际操作、是否完成及证据。原始过程数据放在附录。以已有模型和三模块架构为基础，增加图像候选提议、主动观察和深度约束控制；目标标注不参与航点或动作选择，不训练模型，不做全套评测。

## 失败诊断：发布策略跑满预算，未找到目标

```bash
bash scripts/run_official_demo.sh --output outputs/my-official-demo
```

入口会自动生成视频、完整报告和离线重放结果。已有录制可用 `uv run --locked python scripts/verify_trace.py outputs/my-official-demo` 与 `uv run --locked python scripts/render_trace.py outputs/my-official-demo` 重新核验和导出。

固定使用官方验证集 **CabinLake task 15（Dumpster）**：原始出生点、完整英文目标描述、200 步主循环预算，官方参考路径 89 m。按参考路径在本仓库 120 个验证任务中排第二；官方统一标为 Medium，不自行标成 Hard。仅执行一个任务，不训练、不运行完整评估。

失败运行记录：[诊断报告](outputs/official_task15_released_demo_20261020/index.html) · [原速视频](outputs/official_task15_released_demo_20261020/demo.mp4) · [数据完整性](outputs/official_task15_released_demo_20261020/trace/integrity.json) · [离线重放](outputs/official_task15_released_demo_20261020/trace/replay_validation.json)。本次发布策略跑满 **200 步 / 913.71 秒**，26 轮语义建图、62 轮独立检测，实际路径 1797.63 m、无碰撞；**没有找到目标，不是完整成功实验**。终止原因为 `max_steps_reached`，原始结果保留作诊断。

最终入口使用 `configs/official_task15_released_demo.json`：直接加载发布 PPO 和归一化权重，保留三模块异步框架，使用原始 512×512 / 90° 相机、DINO 0.3 / 0.7 阈值和论文描述的 ray casting 建图。关闭主动扫视、动作过滤、语义航点、颜色候选和 Qwen 外观复核；已有几何和 API 兼容修正仍生效。目标标注只用于记录和结果验收，不参与航点或动作选择。任务正常终止后保留实际结果，搜索失败也不改写成成功。只做单任务 Demo，不作全基准性能结论。

工程调试另存 `configs/official_task15_demo.json`：初始扫视、通用箱体低分候选、外观复核、上下文记忆引导和 NED 高度恢复。这些结果与发布策略分开保存，不混成成功率。`observed_context_fallback` 明确表示未访问的已观察区域，不是目标确认；通用箱体或低分候选也不是确认。最终报告保留调试记录的链接。

`index.html` 汇总视频、实际流程和每次模型交互；`trace/` 保存完整应用层 HTTP / AirSim RPC 参数及返回值，包括真实图片、深度、位姿、相机配置和飞行命令。HTTP 正文保留实际 base64 图片、完整提示词及原始响应，省略鉴权头。检测原始 logits / 框、SAM 掩码及分数、每轮三维地图、每步 PPO 地图裁剪、归一化输入、动作概率及最终执行动作均可追溯。数组以 NPZ 无损保存，含形状、dtype 和 SHA256；事件按同机单调时钟排序，以 `id/request_id` 关联请求响应。

`trace/integrity.json` 核验全部引用数据；`trace/replay_validation.json` 离线重放建图、地图传递、PPO 输入和策略输出，并核对实际飞行 RPC。重放不连接仿真、不请求模型服务。录制有磁盘开销，实测时延包含它。`source_snapshot/`、`source_manifest.json` 和 `task_provenance.json` 保留实现、模型指纹与官方任务来源。结果以当次 `demo_result.json` 为准，未完成也如实保留。

## 论文图 4 的目标外观：红白阳伞推理 Demo

```bash
uv sync --locked
bash scripts/run_paper_demo.sh --output outputs/paper-umbrella-demo
```

论文主图展示红白阳伞，并在第 47 步后 STOP。此入口使用作者原始 `rl_tasks.json` 中的 Venice task 26：原始起点 `[64,83,-10]`、原始描述、200 步预算。目标外观与原图相符，但论文没有给出该图的任务编号，不能确认起点或轨迹完全相同。它来自作者训练任务文件，只执行已有权重推理，不训练；结果不能算测试集泛化性能。

`configs/paper_umbrella_demo.json` 直接使用发布 PPO、原始 512×512 / 90° 相机、DINO 0.3 / 0.7 阈值和发布实现的 `source` 建图路径；关闭增强动作过滤、全景扫描、颜色候选及外观复核，标注只用于验收。视频原速并保留加载等待。任务文件没有给出 geodesic_distance，因此该 Demo 的 `spl_reference` 留空，直线代理另列。发布实现的 source 探索图近似视锥与论文描述的 ray casting 有差异，CNN / Flatten 权重结构差异也仍存在；此入口是发布版本完整推理，不代表统计复现论文。固定测试子集另使用论文描述的 ray casting，结果见下一节。工程开发配置另存 `configs/engineered_paper_umbrella.json`，其结果不进入发布策略统计。

## 官方任务复跑与论文性能对照（不训练）

```bash
uv sync --locked
uv run --locked python -m uav_search.benchmark --output outputs/official-subset
```

预先固定官方任务 15（CabinLake 垃圾箱，参考路径 89 m）、65（Venice 雨伞，58 m）和 62（Venice 烧烤炉，63 m）。Venice 缺失时自动下载官方 UAV-ON 打包环境。雨伞与论文图 4 类别相同，未确认是原图同一个 episode。所有任务保留原始起点、目标描述和 200 步预算，不按运行结果挑选或重跑；全程记录 10 Hz 真实轨迹和原速完整视频，保留加载等待。

此模式关闭演示增加的动作过滤、主动俯视扫描、语义航点、颜色候选与 Qwen 目标外观复核，保留三模块异步框架、Grounding DINO 原阈值和发布的 PPO 权重；几何与 API 兼容修正仍生效。最终按真实机体接近距离验收，而非作者脚本使用的检测坐标误差。RGB 512×512、深度 256×256、90° 视场来自作者原始 settings；探索图使用论文描述的 ray casting。

入口 `outputs/official-subset/index.html` 汇总所有结果与论文参考值。三个任务只是诊断子集，**不能证明复现论文整体性能**。论文总体 SR 为 13.33%、NE 为 54.59 m、OSR 为 20.00%、SPL 为 10.14%，表 2 动作间隔为 0.97 s。发布 checkpoint 的实际特征提取器是三个 Flatten 分支，与论文描述的三个 CNN 分支不同；已配置 Qwen 3.8 Flash 也替代了论文引用的 Qwen2.5-VL。纯策略计算耗时与包含飞行动作的实测间隔分别报告。[论文实验原文](https://arxiv.org/html/2602.00551v1#S4)。

完整模式与此模式的输出独立保存；前者的成功案例不能替代此处的性能对照。

## 完整复杂任务与性能验收（不训练）

```bash
uv sync --locked
bash scripts/run_full_task.sh --output outputs/my-full-task
```

配置为 `configs/full_search.json`，在官方 CabinLake task 13 中寻找黄色橙条纹冲浪板，动作预算 200 步。完整完成必须同时满足：真实图像外观核对通过、不同观察位姿上两次确认、飞到目标 10 米以内、全程无碰撞，并以成功原因终止。标注位置仅用于日志和离线评估，控制器不使用标注位置、场景对象名称查询或预设航点。

在已有三模块框架上，完整模式启用俯视相机、按实际位移触发的地面全景扫视、深度可行性过滤和视觉候选接近。扫视会等待本方向实际采集的图像处理完成再转向；相邻误检物不能抑制真实目标的复核。它保留现有 PPO 权重并不训练，但增加了工程控制逻辑，因此不能把结果等同于论文原策略的性能复现。第二轮语义服务仍人工延迟 30 秒，以检查异步运行机制。

完整配置将独立目标检测放在 `cuda:0`，PPO 和语义建图仍使用 CPU，以控制显存峰值。无 CUDA 时可在命令末尾加 `--detector-device cpu`。本机 GTX 1070 Ti 的独立检测前向推理预热后约 0.50 秒，单模型实测峰值约 1.76 GiB；这是诊断图片推理耗时，实际任务性能以完整报告为准。

完整验收前还修正了相机颜色契约：此打包场景的未压缩字节是 BGR，原读取方式会把黄色物体看成蓝色。现在 DINO、SAM 和 Qwen 共同使用同一张 PNG 解码后的 RGB，测试校验红蓝通道及深度元数据。此前开发记录保留原样，用于诊断。

小目标模式将真实 RGB 设置为 1024×1024，深度仍为 256×256；分割掩码按实际深度尺寸对齐。在 DINO 候选之外，额外按描述中的黄色提取小区域，记录 `proposal_source=language_color_region` 与独立的颜色支持度，不冒充 DINO 检出或置信度。复核同时提供标记区域的全景上下文和干净的放大裁剪，颜色区域周围保留白色板体等未着色部分。强颜色支持，或较弱颜色支持加外观模型请求近看，可触发一次最多 25 秒的地面候选观察接近，**不算确认**；只有两次明确的外观匹配才能进入最终接近。该颜色候选通道是此任务的工程扩展，所有区域都从整张实际相机图像提取，不含标注框或目标坐标。

完整配置还开启 `semantic_memory_scan_heading` 和 `semantic_waypoint_control`：扫描结束后，从已保存三维吸引力地图选取尚未靠近的高分语义区域，朝该区域执行可行的前进；到约 20 米观察距离后重新扫描并标记已访问。前路受阻时用 PPO 选择可行动作脱困，多次受阻则换区域。选择的区域、分数和地图版本写入 `semantic_memory_heading` 事件，主循环动作分别标记 `ppo`、`semantic_memory_guidance`、`candidate_inspection`。这是额外的工程搜索调度，不能宣称为原论文 PPO 的任务表现。

俯视 RGB-D 与前向避障深度分开：相机 0 用于找目标和语义建图，相机 1 始终朝机头，用于动作前更新障碍图。两者均使用经 API 设置并读取校验的 60° 视场；扫描用 8 个朝向覆盖周围，提升小物体的真实成像像素。搜索高度限制为 15–25 米；未确认的候选不触发下降，确认后才执行最终接近。额外用观测深度估计地面高度，过滤高于地面的颜色杂物；不查询场景对象坐标。

`performance.html` / `performance.json` 是完整任务验收入口，提供 NE、OSR、SPL、实测路径、碰撞、耗时和平均/P95 动作及决策耗时。`flight_telemetry.jsonl` 以约 10 Hz 保存实际机体位置，路径长度包含转向漂移、扫视和最终接近；`trajectory_metrics.png` 展示实际轨迹与三维目标距离。SPL 使用任务文件的 `geodesic_distance=82 m`，遵循 [UAV-ON 评估实现](https://github.com/iLearn-Lab/ACMMM25-UAV_ON/blob/main/utils/classify_metric.py)；另列直线距离代理值。旧 `experiment_*.json` 的端点路径和直线 SPL 仅用于兼容，不作为完整报告的最终指标。

`mission.html` / `mission_summary.json` 单独报告历史语义记忆、延迟期间继续动作与更新障碍等机制，机制通过不能代替任务完成。视频、候选核对图、原始相机和三维地图保存在同一目录。每份报告只代表该次任务，不能推算全部基准的成功率或宣称达到论文硬件上的吞吐性能。

### 完整任务已通过验收（2026-10-17）

[完整性能报告](outputs/full_task13_attempt14/performance.html) · [完整视频](outputs/full_task13_attempt14/demo.mp4) · [任务过程与候选核对](outputs/full_task13_attempt14/mission.html) · [真实轨迹](outputs/full_task13_attempt14/trajectory_metrics.png) · [调试记录索引](outputs/full_task13_evaluation/index.html)

CabinLake task 13 完成了搜索、两次明确的冲浪板外观确认和最终接近，以 `detection_success` 正常结束。两次确认均来自真实 Grounding DINO 候选（分数 0.277、0.283）和 Qwen 外观复核（均为 0.95），观察位置相距约 15 米。最终估计目标点来自相机深度反投影，标注位置没有用于导航。

| 指标 | 本次实测 |
|---|---:|
| 最终三维距离 NE | 5.39 m（要求 <10 m） |
| 碰撞 | 0 |
| 实际路径长度 / SPL | 119.18 m / 0.688 |
| 完整任务飞行耗时 | 174.96 s |
| 主循环动作 | 22 / 200：10 个 PPO、12 个候选观察 |
| 含额外旋转、悬停及最终接近的命令数上界 | 61，仍小于 200 |
| 平均 / P95 动作间隔 | 6.70 / 28.78 s，包含动作执行和扫描 |
| 平均 / P95 决策计算 | 5.87 / 7.26 ms，不含采图、转向和执行 |

本轮 6 项机制检查全部通过：语义地图更新 6 次、目标扫描 33 次；人为延迟期间仍完成 6 个动作及 6 次障碍更新，最多 7 个动作复用同一版语义图，保留 224 个当前视野外历史体素。语义航点引导虽在配置中启用，本轮未触发，不将它算作本次成功原因。

这是针对单个复杂任务调试后完成的演示案例，不是未调参测试集成功率，也不代表原始 PPO 的性能复现。之前的调试中断、接口错误和启动尝试均保留在索引中。最终验证为 38 项测试通过；视频完整解码无错误，仿真和工作进程均已退出。使用 `bash scripts/run_full_task.sh --output outputs/my-full-task` 重跑；完整配置、原始遥测、模型文件指纹和实现快照保存在成功目录。


## 复杂任务：岩石遮挡下的海岸目标搜索

```bash
bash scripts/run_complex_demo.sh
```

任务配置在 `configs/complex_search.json`：从 CabinLake 官方 task 13 的岩石遮挡起点出发，用自然语言寻找“黄色、带橙色条纹的冲浪板”，最多运行 36 个动作。不给控制器目标坐标或预设航点。原目标坐标只保留在已有日志的评估字段中。

任务刻意让第二轮语义服务延迟 30 秒，记录此时 PPO 是否继续读取已有语义地图、障碍图是否仍按动作更新，以及转向后是否保留视锥外的历史体素。该延迟是**人工注入的演示条件**，不是测得的 Qwen 延迟。

复杂模式额外启用两个明确的演示增强：

- PPO 可行性过滤：通过新深度、已有障碍体素、地图边界和配置的飞行高度，屏蔽不可行动作，再从剩余动作中取 PPO 概率最高的一项。5 米体素较粗，若实时深度确认前方飞行通道畅通，会覆盖该方向的保守体素占用判断，防止被树冠或地面所在的大体素困住。不会更改模型参数，也不会用目标位置做路径规划；每次过滤均记录原因。
- 候选目标核对：Grounding DINO 给出候选框后，Qwen 按文字外观核对；同一空间簇必须在相距至少 3 米或朝向相差至少 20° 的观察位姿上获得两次匹配，才触发接近。角度差只是观察位姿差异，不等同于独立三维重建。

输出包括 `mission.html`、带实时地图年龄及干预原因的 `demo.mp4`、`mission_timeline.png`、`mission_summary.json`、原始 `mission_events.jsonl` 和候选核对图片。报告分别展示“机制是否得到验证”和“目标是否确认”，搜索未完成也会如实说明。

历史体素的“视锥外”以当前位姿和近似 90° 视锥计算，未加入遮挡判定。时间线展示本次并行机制，不能据此宣称相对其他算法的性能提升。论文参考：[APEX 的三维记忆与异步框架](https://arxiv.org/html/2602.00551v1)。

### 复杂任务实测（2026-10-17）

[机制演示报告（本次未完成目标搜索）](outputs/complex_coast_v2_20261017/mission.html) · [演示视频](outputs/complex_coast_v2_20261017/demo.mp4) · [并行时间线](outputs/complex_coast_v2_20261017/mission_timeline.png)

本次约 180.5 秒、362 帧，执行 36 个动作、6 轮语义地图更新和 16 轮目标扫描，最大位移约 69.9 米。人工加入的 30 秒语义延迟期间完成 8 个动作和 8 次新障碍图更新；同一版语义地图最多支持连续 12 个动作，动作时所读语义图最大年龄约 51 秒。最多保留 130 个当前近似视锥外的初始语义体素，之后语义服务正常恢复。

已通过记忆持久性、语义/动作异步执行和独立扫描的机制检查。本次没有确认冲浪板，未触发候选外观核对或多视角确认，不宣称目标搜索成功。相关图片和事件原始记录可从报告查看。首次保守体素过滤导致原地盘旋的诊断记录保留在 `outputs/complex_coast_20261017/`；正式报告对应修正后的 v2 运行。

## 一键仿真 Demo（无需训练）

```bash
bash scripts/run_demo.sh
```

自动启动 CabinLake，加载已有 PPO / Grounding DINO / SAM 权重，调用已配置的 Qwen3.8-Flash，运行 12 个策略动作并导出带解说信息的视频。默认使用 raycast 地图模式，录制真实 RGB、逐帧遥测和三张地图；模块保持异步运行。通过 `--max-steps 20` 调整演示长度，通过 `--map-mode source` 切换作者原始地图模式。

输出目录为 `outputs/时间戳/`，也可用 `--output outputs/my-demo` 指定新的目录：

- `demo.html`：直接用浏览器打开的本地演示报告，内含视频和运行证据。
- `demo.mp4`：H.264 演示视频，同屏显示真实机载相机、吸引力/探索/障碍地图、实测飞行轨迹、PPO 动作及模块运行次数；约 2 倍速。
- `demo.png`：视频最终画面的预览。
- `demo_summary.json`：技术链路验收，确认真实相机采集、三张非空地图、PPO 动作、实际位移和独立检测进程均已运行。
- `recording/`：原始相机 JPEG、逐帧地图 NPZ、时间与遥测 JSONL，可审查视频对应的实际运行数据。

Demo 的通过条件是 `demo_summary.json` 中 `pipeline_operational: true`；目标是否找到不影响该判定，不需要训练或复现任何导航指标。视频可随时从已有录制重新导出：`uv run python -m uav_search.demo outputs/你的运行目录`。

### 已生成的演示（2026-10-17）

[打开本地演示报告](outputs/demo_cabinlake_20261017/demo.html) · [观看 MP4](outputs/demo_cabinlake_20261017/demo.mp4) · [查看运行证据](outputs/demo_cabinlake_20261017/demo_summary.json)

实际录制约 79 秒、159 帧，PPO 执行 12 个动作，语义地图更新 3 轮，目标检测执行 7 轮，遥测最大位移约 58 米；三张地图均非空，技术链路检查全部通过。使用已有权重，未训练模型。

## Abstract
Aerial Object Goal Navigation, a challenging frontier in Embodied AI, requires an Unmanned Aerial Vehicle (UAV) agent to autonomously explore, reason, and identify a specific target using only visual perception and language description. However, existing methods struggle with the memorization of complex spatial representations in aerial environments, reliable and interpretable action decision-making, and inefficient exploration and information gathering. To address these challenges, we introduce **APEX** (Aerial Parallel Explorer), a novel hierarchical agent designed for efficient exploration and target acquisition in complex aerial settings. APEX is built upon a modular, three-part architecture: 1) Dynamic Spatio-Semantic Mapping Memory, which leverages the zero-shot capability of a Vision-Language Model (VLM) to dynamically construct high-resolution 3D Attraction, Exploration, and Obstacle maps, serving as an interpretable memory mechanism. 2) Action Decision Module, trained with reinforcement learning, which translates this rich spatial understanding into a fine-grained and robust control policy. 3) Target Grounding Module, which employs an open-vocabulary detector to achieve definitive and generalizable target identification. All these components are integrated into a hierarchical, asynchronous, and parallel framework, effectively bypassing the VLM's inference latency and boosting the agent's proactivity in exploration. Extensive experiments show that APEX outperforms the previous state of the art by +4.2\% SR and +2.8\% SPL on challenging UAV-ON benchmarks, demonstrating its superior efficiency and the effectiveness of its hierarchical asynchronous design. Our source code is provided in https://github.com/4amGodvzx/apex.




## 本地推理运行（uv，不训练）

论文：[APEX, CVPR 2026](https://arxiv.org/abs/2602.00551)。保留三个异步模块：Qwen + Grounding DINO + SAM 生成语义地图；已有 PPO + VecNormalize 进行动作推理；独立 Grounding DINO 进行目标检测与三维定位。所有入口均不执行训练。

```bash
uv sync --locked
# 首次配置时复制模板；已有 .env 时不要覆盖
cp .env.example .env
# 在 .env 中填写 DASHSCOPE_API_KEY
uv run python scripts/download_models.py
uv run python scripts/download_environment.py
uv run python -m uav_search.cli doctor
uv run python -m uav_search.cli qwen-check --image main.png
uv run python -m uav_search.cli simulator-check --launch cabinlake
uv run python -m uav_search.cli run --launch cabinlake --task-id 10 --max-steps 20
```

本机已配置 `.env`，权限为 600，Git 忽略该文件。千问官网接口使用 `https://maas.qianwenaiapi.com/compatible-mode/v1`，模型为 `qwen3.8-flash`，关闭思考模式以降低语义规划延迟。它接受真实 RGB 图像并输出对象名称与吸引力分数；无假模型或假检测兜底。更换供应商时可设置 `QWEN_BASE_URL` 和 `QWEN_MODEL`。

`outputs/时间戳/` 保存仿真日志、任务、每步动作与最终指标（路径长度按动作端点估计，SPL 的最短距离使用直线距离，不能当作严格基准指标）、运行状态、最近一次真实 RGB 图像、语义对象及分数与 `latest_maps.npz`（attraction / exploration / obstacle）。指定 `--output outputs/my-run` 可以固定输出目录。`--max-steps 200` 可运行完整步数；短跑用于验证链路，不代表论文指标复现。

仿真使用官方 [UAV-ON 场景](https://github.com/iLearn-Lab/ACMMM25-UAV_ON) 中的 CabinLake test 包（约 2.12 GB 压缩包），无需重新编译 Unreal。已有的 UE4.27 / AirSim Blocks 提供了 `simulator-check --launch blocks` 入口，但本机 Blocks 尚缺 ShaderCompileWorker，暂未验证，建议使用已打包 CabinLake。Blocks 不含 UAV-ON 任务目标，不能用于计算该基准的成功率。启动参数通过绝对路径传入本项目 settings.json，不覆盖其他项目的 AirSim 设置。默认端口 41460；连接已启动的其他场景时不传 `--launch`，通过 `.env` 设置 `AIRSIM_HOST` / `AIRSIM_PORT`。

默认 `APEX_DEVICE=cpu`，让 GTX 1070 Ti 的 8 GB 显存优先用于仿真。环境固定 Python 3.10、SB3 2.7、NumPy 2.2.6，与已发布策略的保存环境匹配；PyTorch 2.6 + CUDA 12.4 支持本机 Pascal 显卡，可传 `--device cuda:0` 使用 GPU 推理，但需关注仿真和两个检测进程的总显存。

### 论文与已发布实现的边界

- 直接加载仓库 `models/` 下的 PPO 与归一化统计，不进行重新训练。已发布 checkpoint 的 policy_kwargs 为空，使用 SB3 默认 MultiInputPolicy / CombinedExtractor；这与论文描述的独立 CNN 特征提取器有差异，不能在不更换权重的情况下宣称完全一致。
- 默认 `--map-mode source` 保留作者发布代码的视锥式探索更新，以兼容现有策略。`--map-mode raycast` 使用深度射线更新探索图；它仍沿用作者的半体素采样射线算法，并非精确 DDA，数值也未重新训练或校准。
- 修复了向量投影的四元数顺序和相机 NED 轴、较远观测错误覆盖吸引力、无效深度参与建图、硬编码 GPU 和权重路径等问题。几何修复可能改变相对原代码的策略行为。
- 首次语义地图和检测器就绪后开始控制，此后三模块异步运行。工作进程失败会使运行明确失败并清理资源，避免空地图运行被误认为整条链路已打通。
- 当前只安装一个基准场景；其余任务需下载对应场景、启动后传入对应 `--task-id`。不会把短跑结果作为 120 个任务的 SR/SPL。

地图预览：`uv run python scripts/render_results.py outputs/你的运行目录`。

验证命令：`uv run pytest -q`。测试覆盖 NED 投影、最近观测优先、无效深度、策略输入边界与 Qwen 返回值约束。`doctor` 另外实际加载 PPO 与归一化统计并执行一次动作推理。


### 本机实测记录（2026-10-15）

- `uv sync --locked` 成功；`uv run pytest -q`：9 passed；`doctor` 真实加载 PPO 和归一化统计，输出动作 3。
- 千问 `qwen3.8-flash` 已对真实 CabinLake RGB 图像成功返回对象与分数。场景 RGB 为 512×512，深度为 256×256。
- `outputs/cabinlake_task10_retry/`：source 模式，2 轮语义地图更新、4 个 PPO 动作、4 轮目标检测。检测触发接近流程，但定位与目标不符，最终 NE 约 33.20 m，正确记为失败。
- `outputs/cabinlake_task11_raycast/`：raycast 模式，2 轮语义地图更新、8 个 PPO 动作、5 轮目标检测，正常达到短跑步数限制；最终未找到目标，NE 约 75.04 m。
- 两次运行均保存 RGB、对象分数、非空地图、逐步动作和终止原因；`maps.png` 可直接查看三个地图的高度最大投影。运行结束已关闭自启动的仿真程序及工作进程。
- 完整任务首次启动曾遇到 `VK_ERROR_DEVICE_LOST`，重新启动成功；后续在启动与 RPC 连接后限制渲染为 20 FPS，下一次运行正常。该显卡/驱动组合仍可能偶发启动错误，原始错误保留在 `outputs/cabinlake_task10/simulator.log`。
