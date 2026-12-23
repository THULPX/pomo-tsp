# 强化学习与自适应邻域搜索

在 20 个城市的旅行商问题中，神经网络能给后续搜索提供怎样的初始路线？

在 **384 张 TSP20 测试图**上，多起点 2-opt 将平均额外搜索耗时从 ALNS 的 **18.84 降至 0.41 毫秒**，平均回路长度从 **3.8608 降至 3.8575**。逐图比较有 **39 张更短、345 张持平**。

[演示文稿](ppt/pomo-tsp.pptx)　[原版与首轮](docs/baseline.md)　[逐次记录](benchmarks/v2/runs.csv)　[结果汇总](benchmarks/v2/summary.csv)　[依赖来源](sources.md)

## 结果图与实验示例

![同一批二十个城市的 POMO、ALNS 和多起点 2-opt 回路](docs/images/tsp-tour-comparison.png)

测试种子 2026，图编号 84。三种方法共享城市坐标，回路长度分别为 4.6785、4.5980 和 4.5718。这是 39 个改进实例中按改进量取中位位置的实例。

![384 个实例的 ALNS 与多起点 2-opt 搜索延迟分位数](docs/images/search-latency-percentiles.png)

P10 至 P99 均按同一批 384 张图统计。仅计预热后逐例搜索，排除网络解码和首次 JIT 编译。

![三个测试种子的改善图数和改善量分布](docs/images/paired-tour-improvements.png)

较 ALNS 进一步缩短回路的图数分别为 13、7、19 张。右图只统计这 39 个实例的路程缩短量。

[查看 13 页 PPT](ppt/pomo-tsp.pptx)。以上图片分别取自第 11、12、13 页。

## 方法

参照 RL4CO 实现小型注意力模型和 TSP 环境，训练与推理使用 RTX 3050。每轮寻找最能缩短回路的一对边，翻转中间路径，直到找不到更短的方案。前 20 轮使用不同起点，后 60 轮在停滞时增加随机交换次数。Numba 编译搜索内核。

使用三个测试图种子 2026、2027 和 2028。两种后处理交替计时，各进行 80 轮，单轮操作量不同。后处理不包含 POMO 解码。

## 第二轮实测

三组共 384 张 TSP20 测试图，使用同一个 POMO 策略。

| 方法 | 平均路程 | 路程标准差 | 额外搜索（毫秒） |
| --- | ---: | ---: | ---: |
| 仅 POMO | 3.9198 | 0.3167 | 0 |
| 首轮 ALNS | 3.8608 | 0.3044 | 18.84 |
| 多起点 2-opt | 3.8575 | 0.3025 | 0.41 |

### 384 张图中有 39 张进一步缩短了回路

相对首轮 ALNS，另有 345 张图持平，没有回路变长。

| 图生成种子 | 图数 | POMO | 首轮 ALNS | 多起点 2-opt |
| --- | ---: | ---: | ---: | ---: |
| 2026 | 128 | 3.9022 | 3.8492 | 3.8465 |
| 2027 | 128 | 3.9027 | 3.8412 | 3.8384 |
| 2028 | 128 | 3.9544 | 3.8922 | 3.8877 |

对比首轮 ALNS，平均路程只再缩短约 0.09%。这次的主要收益是减少计算时间，尚未验证更大城市规模。

## 复现实验

实验环境为 Windows 11、Python 3.12.4 和 RTX 3050 Laptop 4 GB。复跑先训练小型注意力策略，再用同一权重比较两套搜索器。首次 JIT 编译不计入搜索耗时。

在仓库根目录用 PowerShell 创建环境并运行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

首次运行需要 Git 和网络。后续命令中的 python 均指该虚拟环境的解释器。可单独执行 `python prepare.py` 下载必要输入，使用 `--references` 可同时获取参考仓库。准备完成后，使用上述虚拟环境运行 `python reproduce.py --offline` 可离线重跑。已有首轮结果时可加 `--v2-only`。脚本会先将旧结果备份至 history。

- [run.py](run.py) 实现原版和首轮对照，[run_v2.py](run_v2.py) 实现本轮方法。
- [analyze.py](analyze.py) 从本地详细输出重算统计并检查一致性。复跑写入 results 与 results_v2，不会改写 benchmarks 下的交付快照。
- [benchmarks/v1](benchmarks/v1) 与 [benchmarks/v2](benchmarks/v2) 只保留小型记录。大文件和上游仓库由 .gitignore 排除。
- `python -m unittest discover -s tests -v` 用标准库离线检查结果快照与 PPT 结构，无需显卡或训练。GitHub Actions 运行相同检查。

本地重写策略网络和 POMO 训练循环，使用上游 ALNS。单次训练，测试图相同。改进阈值为 1e-8。

[第三方许可说明](LICENSE.md)。
