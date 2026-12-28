# 第十三次实验 · 复现与检查

[实测结果](grpo-stage13.md) · [方法推导与文献定位](jev-analysis/receiver-grpo.md)

## 目录与模型来源

- `outputs/grpo_stage13` 保存八个训练场景、第一批四个留出场景，以及初版直接问方向的开发记录。根目录下的初版策略只用于追溯历史。
- `outputs/grpo_stage13/final` 保存接收方相容度表、第一阶段条件 GRPO 及在线原始记录。
- `outputs/grpo_stage13/response` 保存从父模型继续训练的最终策略、另外八个留出场景和补救能力实验。训练使用父目录的八个训练场景。两个阶段的 `test00` 指不同的布置，索引时须带上阶段名。
- 每个 `1301`、`1302`、`1303` 目录的 `actor.pt` 是三机策略。每个 `windowNN` 包含独立探测事件、提名、逐轮核验、优化轨迹和后缀分布。同一探测在窗口内重新核验多次，统计教师命中率只取初次判断。
- 这些产物来自本地仿真。RGB-D 帧用 PyTorch 序列化，仅读取可信本地来源。原始图像与权重位于本地输出目录，仓库的忽略规则可能不把它们纳入版本控制。

## 已有数据的无网络复核

在项目根目录使用已有的 Python 3.10 环境。以下流程不发教师请求，也不启动 AirSim。`--audit` 用缓存重算每一步更新，逐张量核对权重和冻结清单，不训练新方法。

```bash
export OMP_NUM_THREADS=1
py=.venv/bin/python
base=outputs/grpo_stage13
"$py" -m pytest -q
"$py" -m uav_search.stage13_belief "$base" --offline
for stage in final response
do
    dir="$base/$stage"
    "$py" -m uav_search.grpo_stage13 "$dir" --audit
    "$py" -m uav_search.stage13_validation "$dir"
    "$py" -m uav_search.stage13_report "$dir"
    "$py" -m uav_search.stage13_mining "$dir" --offline
    "$py" -m uav_search.stage13_demand "$dir"
done
"$py" -m uav_search.stage13_forecast "$base/response"
```

可另行验证原始帧和现场记录。此步需要本地 Grounding DINO 权重、CUDA 和完整的 `.pt`、`.png`，不依赖百炼或 TypeSafe。只检查在线动作时可在命令末尾加 `--live-only`。已存在的记录会逐项比对。换硬件后模型分数的浮点差异可能导致检测阈值附近的样本变化。

```bash
"$py" -m uav_search.stage13_integrity "$base/final"
"$py" -m uav_search.stage13_integrity "$base/response"
```

## 从头执行

需要项目的 CabinLake 可执行环境、三机 AirSim 配置、GPU 和本地 Grounding DINO 模型。先在 `.env` 里按项目惯例配置相应的教师服务。以下用新目录。`stage13_belief` 只有在本地没有完整缓存时才会请求教师，一次完整相容度表为 27 个请求，每个含四个问题。请求只包含候选描述和抽象字段，不外发图像、动作日志或定位真值。方法研究的初版诊断无需重跑。

```bash
set -e
export OMP_NUM_THREADS=1
py=.venv/bin/python
base=outputs/grpo_stage13_reproduction
"$py" -m uav_search.stage13_scene "$base"
"$py" -m uav_search.stage13_scene "$base" --parse
"$py" -m uav_search.stage13_belief "$base" --provider bailian
"$py" -m uav_search.grpo_stage13 "$base/final"
"$py" -m uav_search.stage13_response "$base"
"$py" -m uav_search.grpo_stage13 "$base/response"
"$py" -m uav_search.stage13_scene "$base/response"
"$py" -m uav_search.stage13_scene "$base/response" --parse
for stage in final response
do
    dir="$base/$stage"
    "$py" -m uav_search.grpo_stage13 "$dir" --audit
    "$py" -m uav_search.stage13_validation "$dir"
    "$py" -m uav_search.stage13_report "$dir"
    "$py" -m uav_search.stage13_mining "$dir"
    "$py" -m uav_search.stage13_demand "$dir"
done
"$py" -m uav_search.stage13_forecast "$base/response"
"$py" -m uav_search.stage13_live "$base/final"
"$py" -m uav_search.stage13_live "$base/final" --loss
"$py" -m uav_search.stage13_live "$base/response"
"$py" -m uav_search.stage13_integrity "$base/final"
"$py" -m uav_search.stage13_integrity "$base/response"
```

百炼需要 `BAILIAN_DECISION_API_HOST` 和 `BAILIAN_DECISION_API_KEY`。运行记录里的 `model` 为 `decision-model`。若在独立的新目录中执行原生 TypeSafe 版本，用 `TYPESAFE_API_KEY` 并把上面的 `stage13_belief` 命令替换为下一条。可将别名换成有访问权限的固定版本。原生适配器按 [TypeSafe API 契约](https://api.typesafe.ai/openapi.json)实现并用模拟响应做了单元测试，这次环境没有该凭据，未报告原生权重的测量。

```bash
"$py" -m uav_search.stage13_belief "$base" --provider typesafe --model jev-latest
```

续训继承教师表和父权重校验值。禁止在同一实验目录中切换服务，以免把一种教师的轨迹标到另一种教师名下。可直接使用本地缓存的场景 JSON 复核训练，不必重新渲染。若启动新采集，物理曝光会有细微差异，尤其在画面包含其他船只时，在线检测并非逐像素确定。

遇到进程中断，使用原命令附加 `--resume` 恢复在线飞行。已记录的成功和失败都保留。未完成的片段移入同级 `hN-interruptedK`，同一条件重新起飞。若因安全检查停飞，程序会保留原因。图像采集使用端口 44933 与 44934，脚本按阶段分开执行。

## 查看一个更新

1. 打开 [实际例子](../outputs/grpo_stage13/final/chain-example.json)。`seed/window/step/pair` 均是实际记录，其中窗口、步和样本从 0 开始计。`pilot.state` 是可观测的探测摘要，`pilot.y` 只用于本地追溯，教师输入另见 [27 个信箱](../outputs/grpo_stage13/final/teacher-inputs.json)。
2. `forecast_at_nomination` 是窗口初始策略上的预测。`verified_at_update` 是第 `step` 次更新前的真实核验，因此两处策略版本可能不同。`values` 顺序是无新包、仅 B、仅 C、两包都在。保留的 `verified` 数值用于解释，条件 GRPO 只使用其中的历史、前缀与动作集合。
3. `examples` 的两项分别展示两个历史中的优化抽样。`peer` 是其余 15 条轨迹的平均效用。`conditional_returns` 的空值表示该动作未被选中积分。`positive` 和 `negative` 分别乘以裁剪后的比值上界与下界。
4. `rollouts.npz` 中的 `partition[step,pair,history,prefix,action]` 是实际激活的集合。前缀 0 属于 B，1–3 表示 C 收到第 0–2 维的回执，4 表示无回执。`atoms` 追加命中与剩余飞行次数两维。C 的原始分布只记录 C 以后的成本，计算系数时恢复 B 实际已经花费的成本。`control` 保存解释量，正式估计器不把这列加到奖励。
5. `evaluation.csv` 按种子、策略解码方式、场景、链路、历史、真实泊位展开，每行已经积分了所有送达分支。`forecast-*.csv` 给出同一动作两侧的飞行净效用、提案估计及实际选择。`live/results.csv` 每行对应一次完整在线试飞。
