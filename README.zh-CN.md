# 当首步接受率最高时，扩散采样一定更快吗？

**Beyond One-Step Optimality: Exact Speculative Tree Verification for Gaussian Diffusions**<br>
刘旭（Xu Liu） · 电子科技大学 · 2026 年 12 月预印本

[阅读论文](Gaussian-Trees.pdf) · [下载 PDF](https://github.com/petterlittin-a11y/gaussian-trees/releases/download/v1.0.0/Gaussian-Trees.pdf) · [数据与复算说明](docs/reproduction.md) · [引用格式](CITATION.bib) · [English](README.md)

假设扩散策略可以先猜几条未来的动作序列，再让去噪模型一次检查所有候选。选哪一条，才能在保持原策略采样分布的前提下，少调用几次模型？

**Pair** 解决单步问题。在独立高斯候选与目标协方差相同的条件下，它让保留某个候选的概率达到最优。**Merge** 在选择分支前还会利用后续步骤的验证结果。哪一种更快，取决于一次能留下多少步，以及设备处理额外候选要花多长时间。

[![论文图 1。左图展示交换优先级和校正的位置，中图展示目标分布，右图对比达到 99% 接受率所需的候选数量。](docs/pair.png)](paper/gaussian_rule.pdf)

## 用普通电脑试一次

下面的例子有两条分支，每条分支各猜两步。四个候选都是独立标准正态随机数。目标分布第一步的均值为 `d`，第二步为 1，方差均为 1。建议在 Python 3.12 的独立环境中运行。

```sh
git clone https://github.com/petterlittin-a11y/gaussian-trees.git
cd gaussian-trees
python -m pip install -r requirements.txt
python -m reference.two_steps
```

程序会同时输出保留概率和最终样本均值。下表用论文第 3.1 节的积分值，模拟结果会有小幅随机波动。平均保留步数等于「保留首步的概率」加上「两步都保留的概率」。

| 首步偏移 | 方法 | 保留首步 | 保留两步 | 平均保留步数 |
|---:|:---|---:|---:|---:|
| 0.25 | Pair | **0.9997** | 0.6170 | 1.6167 |
| 0.25 | Merge | 0.9741 | **0.7261** | **1.7002** |
| 1.00 | Pair | **0.7920** | 0.5378 | **1.3298** |
| 1.00 | Merge | 0.7440 | **0.5577** | 1.3017 |

当 `d = 0.25`，Merge 的首步接受率低约 2.6 个百分点，两步全保留的概率却高约 10.9 个百分点，因此整体进度更快。当 `d = 1`，后续收益不足以弥补首步损失，Pair 平均能多保留一些步数。

## 机器人策略上的实测结果

在 Push-T、Lift 和 Can 的真实录像上，研究使用了 9 个训练得到的策略，离线评估其推理开销。在同一批为 Merge 调优的树上，Pair 和 Merge 在分叉处的首步接受率分别为 95.0% 和 93.0%，平均每个请求却分别需要调用去噪模型 6.056 次和 5.572 次。Race 的调用次数略少于 Merge，但总耗时更长。

另一组实验使用模拟器观测和公开的 PushT 策略，在 RTX 4090 上测量端到端推理时间。

| 调度方式 | 单个请求耗时（毫秒） | 16 个并发请求整批耗时（毫秒） |
|:---|---:|---:|
| 调优后的单路径 Chain | 6.39 | 72.67 |
| 原分支方案 Merge | **6.13** | 77.77 |
| 按 16 路并发重新估算代价后选出的无分支方案 | — | **65.59** |

两列来自不同计时场次。论文另做了[固定执行引擎、输入和随机种子的分组实验](paper/gaussian_regroup.pdf)。三个模拟任务合并后的提速区间跨过了零。16 路下重新调度虽然降低了平均用时，观测到的第 99 百分位耗时却有所上升。

实验衡量的是离线推理，未验证实体机器人执行效果或闭环任务成功率。保持分布的理论结论以理想算术为前提。浮点误差、适用范围和 AI 辅助情况见[第 7 节](paper/discussion.tex)。

## 怎样核查

| 目标 | 入口 |
|:---|:---|
| 测试 CPU 实现并重算论文主表 | `python check.py` |
| 加上区间计算和 10 万条 Merge 轨迹的检查 | `python check.py --full` |
| 查看核心算法 | [Pair](reference/pair.py) · [Merge](reference/merge.py) · [调度代价](reference/calibrate.py) |
| 查看原论文数据说明 | [15 个 CSV 文件及其字段含义](paper/anc/README.txt) |
| 重新生成 PDF 和源码包 | 安装 TeX Live 后运行 `python tools/build_paper.py` |
| 引用本版 | [BibTeX](CITATION.bib) · [固定版本](https://github.com/petterlittin-a11y/gaussian-trees/releases/tag/v1.0.0) |

仓库中的 CPU 代码用于演示算法。随附数据可用于核对数值和统计结果。原始录像、训练权重和原始 GPU 计时环境不在本次发布范围内。
