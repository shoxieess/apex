# 第十二次实验记录 · 教师筛选能否稳定选出有用的飞行动作

[协议](../configs/grpo_stage12.json) · [挖掘记录](../outputs/grpo_stage12/mining.json) · [训练结果](../outputs/grpo_stage12/results.json) · [逐动作信用](../outputs/grpo_stage12/action_credit.csv) · [复核](../outputs/grpo_stage12/audit.json)

这是第十三次实验之前已执行的探索，保留它是为了说明方法变化的原因。项目沿用百炼 decision-model 承担 JEV 角色。三架机中主动补测的侦察机有两步可选，第二步要付出 0.045 的成本。两个接收方使用第十一次实验冻结的 111 号策略，另用 112、113 号检查迁移。信号、链路与接收回执是仿真变量。192 个训练布局、64 个校准布局、192 个留出布局均来自既有航点图的新组合。

第一轮中，每个布局有两种历史和两个首步候选。教师看不到终局，给出是否有用、是否浪费两个判断。核验器计算撤包、替代首步和重放后续策略的期望差。按协议的效应与需求差阈值共有 63 个阳性布局。在 48 个核验名额内，融合分数命中 39 个，单用可见特征命中 37 个，规则命中 41 个，直接按教师分数命中 22 个。融合与特征的精度差区间为 −6.25 至 +12.50 个百分点，无法认定教师有独立增益。首轮融合训练后的平均效用为 0.378656，普通团队 GRPO 为 0.378735。所有首轮策略贪心执行时都放弃第二步。

[后续协议](../configs/grpo_stage12_rescue.json) · [回执实验](../outputs/grpo_stage12/rescue/results.json) · [挖掘记录](../outputs/grpo_stage12/rescue/mining.json) · [复核](../outputs/grpo_stage12/rescue/audit.json)

后续在新抽样的组合上专门询问首包送达或丢失后是否值得补测，增加后续信用和探索。融合与特征各命中 36/48。融合效用 0.350430，只用匹配的首步信用为 0.346693，普通团队 GRPO 为 0.352304。两轮分别有 10、9 个条件，各 5 个随机种子，每策略 60 × 48 × 2 × 12 局，合计 6,566,400 条有限图训练轨迹。两轮共 3,584 个双问题教师请求。四次按锁定动作重飞的 AirSim 记录中，A 定位成功，B 均未命中，整队全部失败。不能把离线期望解释为在线成功率。

这次挖掘主要影响哪些布局获得核验。接收方固定，无法追踪同一证据怎样改变后续协作者的动作以及接收方训练期间的响应。下一步用独立采集的船只与标志物视图，直接提名带有时间、提供方、接收方和回执的动作路径，随后重算每条路径的贡献。

已有结果可离线复核，不需要再请求教师或训练其他方法。

```bash
export OMP_NUM_THREADS=1
root=outputs/grpo_stage12
.venv/bin/python -m uav_search.grpo_stage12 "$root" --audit
.venv/bin/python -m uav_search.grpo_stage12 "$root/rescue" --rescue --audit
.venv/bin/python -m uav_search.stage12_check "$root"
```
