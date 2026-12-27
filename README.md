# LightCCF 复现：在 ReChorus 上验证“对比损失的邻域聚合能力”

本仓库是课程期末作业的代码部分：在推荐系统框架 [ReChorus](https://github.com/THUwangcy/ReChorus) 中复现 SIGIR 2025 论文
*Unveiling Contrastive Learning's Capability of Neighborhood Aggregation for Collaborative Filtering*（LightCCF），
并在框架自带的两个数据集（Amazon Grocery、MovieLens-1M）上与同类算法做对比实验。

- 复现的算法：**LightCCF**（基础编码器 + BPR 损失 + 邻域聚合 NA 损失，不用图卷积）
- 对比的算法（均为 ReChorus 内置或同一范式的隐式反馈协同过滤模型）：**BPRMF、BUIR、DirectAU、LightGCN、SimGCL**
- 数据集：**Grocery_and_Gourmet_Food**（ReChorus 自带）、**ml-1m**（ReChorus 1.0 分支的数据预处理）
- 评估：全量排序（论文协议，候选集为全部物品）与采样协议（ReChorus 默认，1 正 + 99 负）两种协议同时报告，3 个随机种子

## 目录结构

```
LightCCF-ReChorus/
├─ src/                          ReChorus 框架 + 本次的实现
│  ├─ main.py                    入口（新增 --runner 参数，用于选择 FullRankRunner）
│  ├─ models/general/
│  │  ├─ LightCCF.py             ★ 论文算法复现（含论文第 3 节的 CL-SS / CL-UI 变体与消融开关）
│  │  ├─ SimGCL.py               ★ 按authors官方代码 (SELFRec) 重写的 SimGCL，作为对比基线
│  │  ├─ LightGCN.py             修改：CPU 友好的图卷积、全量打分接口 score_all()
│  │  └─ BPRMF.py BUIR.py DirectAU.py   修改：新增 score_all()；DirectAU 的 uniformity 改为矩阵形式
│  ├─ helpers/FullRankRunner.py  ★ 新增：全量排序评估 + 按批构造训练数据 + 融合 Adam
│  └─ utils/layers.py            新增 BipartitePropagator（用户-物品二部图上的 LightGCN 传播）
├─ scripts/
│  ├─ run_experiments.py         批量实验驱动（并发、CPU 绑核、断点续跑、日志解析）
│  ├─ collect_results.py         汇总结果 → results/table_*.csv、results/summary.md
│  ├─ plot_results.py            绘制报告中的图 → results/figures/
│  ├─ benchmark_efficiency.py    单核效率基准（每 epoch 训练时间、每次评估时间）
│  └─ reparse_logs.py            从原始日志重建结果行（日志解析器更新后使用）
├─ tests/test_lightccf_loss.py   与官方 LightCCF 损失函数的数值对拍（损失值与梯度）
├─ data/                         两个数据集（train/dev/test csv）；BaseReader.pkl 首次运行时自动生成
├─ results/                      运行记录（results/runs_*.csv）、汇总表、图
├─ docs/                         ReChorus 原有文档
└─ requirements.txt
```

★ 为本次新增的文件。

## 环境

- Python 3.10+（开发环境 3.13.5）、PyTorch 2.x（开发环境 2.9.1 CPU 版），不需要 GPU
- `pip install -r requirements.txt`

数据已包含在 `data/` 下。首次运行时 ReChorus 会把数据缓存为 `data/<dataset>/BaseReader.pkl`（ml-1m 约 70 MB，已在 `.gitignore` 中）。
若需要重新生成 ml-1m 数据，使用 ReChorus 1.0 分支的 `data/MovieLens.ipynb`（按时间排序、留一划分）。

## 运行

进入 `src/` 目录运行。所有实验都在 CPU 上完成，图模型在 ML-1M 上单 epoch 需要几十秒。

```bash
cd src

# LightCCF（论文算法）
python main.py --model_name LightCCF --dataset Grocery_and_Gourmet_Food --path ../data --gpu ''
python main.py --model_name LightCCF --dataset ml-1m --path ../data --gpu '' --batch_size 512 --tau 0.25 --alpha 1

# 对比基线（ReChorus 内置模型 + 全量排序 runner）
python main.py --model_name BPRMF     --dataset Grocery_and_Gourmet_Food --path ../data --gpu '' --emb_size 64 --lr 1e-3 --l2 1e-6 --batch_size 256 --runner helpers.FullRankRunner.FullRankRunner
python main.py --model_name DirectAU  --dataset Grocery_and_Gourmet_Food --path ../data --gpu '' --emb_size 64 --lr 1e-3 --l2 1e-5 --gamma 0.3 --batch_size 256 --runner helpers.FullRankRunner.FullRankRunner
python main.py --model_name LightGCN  --dataset Grocery_and_Gourmet_Food --path ../data --gpu '' --emb_size 64 --n_layers 3 --lr 1e-3 --l2 1e-8 --batch_size 2048 --runner helpers.FullRankRunner.FullRankRunner
python main.py --model_name SimGCL    --dataset Grocery_and_Gourmet_Food --path ../data --gpu '' --emb_size 64 --n_layers 3 --eps 0.1 --tau 0.2 --cl_weight 0.5 --batch_size 2048

# LightCCF 的消融开关
#   --na_mode none|ss|ui|na   对比目标：无 / 自配对 (u,u)（论文 CL-SS）/ 用户-物品对，负样本只有物品（论文 CL-UI）/ NA（论文完整方法）
#   --gcn 0|1|2|3             编码器中的 LightGCN 层数（论文表 6）
#   --sym 1                   扩展：物品侧对称的 NA 损失
#   --fn_mask 1               扩展：屏蔽批内假负样本（与锚点用户在训练集中有交互的物品对）
#   --n_pos 2                 扩展：每个用户采样多个正样本物品
```

全量排序评估由 `FullRankRunner` 完成（`LightCCF`、`SimGCL` 默认使用；其余模型通过 `--runner` 指定）。
它把用户在训练集中交互过的物品分数置为 −∞，再计算测试物品在全部剩余物品中的排名；
同时给出 ReChorus 默认的采样协议指标（`samp_` 前缀），模型选择按 `--main_protocol`（默认 `full`）的验证集 NDCG@5 进行。

### 批量实验

```bash
python scripts/run_experiments.py --list                      # 查看实验分组
python scripts/run_experiments.py --groups tune_Grocery --out runs_tune.csv        # 运行调参组
python scripts/run_experiments.py --groups main_base_Grocery main_lightccf --out runs_main.csv
python scripts/collect_results.py                            # 汇总 → results/table_*.csv、summary.md
python scripts/plot_results.py                               # 绘图 → results/figures/
python scripts/benchmark_efficiency.py                       # 效率基准（需在其它实验结束后运行）
```

驱动脚本每个运行绑定一个逻辑 CPU、单线程 BLAS，10 个运行并行；日志在 `results/raw/`，
已完成的运行（日志含 `Test After Training:`）会被跳过，因此中断后可直接重启。

### 与官方实现的数值对拍

```bash
python tests/test_lightccf_loss.py
```

脚本把官方仓库 `LightCCF.py` 中的 `get_neighbor_aggregate_loss` / `get_InfoNCE_loss` 原样拷贝进来，
与本实现的 NA / CL-SS / CL-UI 损失比较损失值与每个锚点的梯度（float64）。

## 实验设置

| 项目 | 设置 |
|---|---|
| 划分 | 框架自带的时间序留一划分：每个用户最后一次交互为测试，倒数第二次为验证 |
| 嵌入维度 | 64，Xavier 初始化，Adam，学习率 1e-3 |
| 早停 | 验证集 NDCG@5 连续 10 个 epoch 不升（ReChorus 默认） |
| 随机种子 | 0、1、2，报告均值 ± 标准差 |
| 模型选择 | 每个配置按验证集（全量排序）NDCG@5 选择 epoch |
| 超参数 | 每个数据集上用单种子在验证集上选择（`tune_*` 分组），再用选中的配置跑 3 个种子 |

超参数搜索范围：LightCCF 的温度 τ ∈ {0.2, 0.25, 0.3, 0.35, 0.4}、权重 α ∈ {0.5, 1, 5}、batch ∈ {512, 1024, 2048, 4096}（Grocery 上 batch > 512 时只跑 τ = 0.3）；
ML-1M 上 LightGCN 的 batch 与学习率、DirectAU 的 batch 与 γ；Grocery 上 SimGCL 的层数、对比损失权重与学习率。
BPRMF 与 BUIR 使用框架官方脚本（`docs/demo_scripts_results/Topk_Amazon.sh`）给出的设置，未另外调参；
LightGCN 与 DirectAU 在 Grocery 上同样使用官方脚本的设置。
