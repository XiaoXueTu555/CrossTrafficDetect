# YOLO26 机动车检测训练与对比

实验独立保存在本目录，既有业务代码和原 model/ 权重没有被替换。训练和推理使用 PyTorch `.pt`，机动车统一为类别 0。

- [实验结果与限制](reports/RESULTS.md)
- [环境、命令和复现步骤](docs/REPRODUCE.md)
- [原始实验归档的 SHA-256 清单](SHA256SUMS.txt)
- [对比 CSV](reports/evaluation/comparison.csv)

```text
datasets/raw/               原始拼接副本、导出标签与元数据（含隔离样本）
datasets/vehicle_temporal/  可训练数据与映射后的标签
datasets/split_*.json       固定划分、哈希、来源与排除原因
datasets/video_benchmark/  可复现的连续视频测速片段与来源清单
pretrained/                官方 n/x 权重、发布链接和 SHA-256
configs/                   训练策略、数据路径解析、跟踪及计数配置
scripts/                   审计、整理、训练、评测、报告、打包入口
scripts/project_snapshot/  离线视频测试使用的原项目计数代码快照
runs/train/                本地两模型 best.pt、参数、曲线和 CSV
runs/eval/                 四模型测试集 PR/混淆矩阵等
runs/logs/                 控制台日志，含初次失败和恢复记录
environment/               环境信息、完整依赖、Conda 导出
reports/                   报告、图、原始预测、速度样本与过线事件
docs/                      复现命令及使用说明
```

Git 提供实验脚本、配置、报告和测速短片。数据集图像、标签、模型权重及训练输出保留在本地，完整归档另存。使用本地微调权重 best.pt 时，业务配置需明确 `TARGET_CLASS_IDS={0}`。官方权重类别是 COCO 的 2/5/7，不能直接套用自训练类别过滤。由于类别被合并，本模型不区分小汽车、公交车和货车。

实验没有调用联网控制业务，也没有调整现有 ROI/计数线。视频性能测试使用独立快照；计数结果没有人工真值，不能充当计数准确率。
