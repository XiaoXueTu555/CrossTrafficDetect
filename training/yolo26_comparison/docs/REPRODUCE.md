# 环境、执行命令与复现

所有 PowerShell 命令从 CrossTrafficDetect 根目录执行；路径含中文时保留引号。脚本依据自身位置解析路径，迁移整个目录后会重新生成 configs/data.resolved.yaml。直接使用 datasets/vehicle_temporal/data.yaml 的 path: . 不会自动指向本实验数据，请通过脚本运行。

## 1. 使用已验证环境

```powershell
$Py = 'C:\Users\xiaoxuetu\Miniconda3\envs\yolo_dev\python.exe'
$Exp = 'training/yolo26_comparison'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $Py -B -c "import torch,ultralytics; print(torch.__version__, torch.version.cuda, ultralytics.__version__); print(torch.cuda.get_device_name(0))"
```

实际环境、驱动与显卡信息在 environment/environment.json。requirements-lock.txt 和 Conda 导出包含原开发环境所有包，含与训练无关的 TensorRT、IoT SDK；完整保留用于审计，不意味着训练依赖这些组件。

在新机器可建立新环境，然后安装与本次一致的 CUDA PyTorch 和核心依赖：

```powershell
conda create -n cross_traffic_yolo26 python=3.10.20 pip -y
conda run -n cross_traffic_yolo26 python -m pip install torch==2.12.0+cu130 torchvision==0.27.0+cu130 --index-url https://download.pytorch.org/whl/cu130
conda run -n cross_traffic_yolo26 python -m pip install -r training/yolo26_comparison/environment/requirements-training.txt
# 将 $Py 改为新环境的 python.exe 后执行以下步骤。
```

需使用支持对应 CUDA runtime 的 NVIDIA 驱动。新环境安装步骤未在第二个环境重做；本实验已在原 yolo_dev 环境实测完成。固定配置、种子和 deterministic 不能保证不同显卡/驱动下逐位一致，指标允许小幅波动。

## 2. 校验已归档数据与官方权重

```powershell
& $Py -B "$Exp/scripts/verify_dataset.py"
& $Py -B "$Exp/scripts/package_experiment.py" --verify-only
Get-FileHash "$Exp/pretrained/yolo26n.pt" -Algorithm SHA256
Get-FileHash "$Exp/pretrained/yolo26x.pt" -Algorithm SHA256
```

官方链接、校验摘要在 pretrained/manifest.json。权重可从对应官方链接重新下载；备份里的现有权重与官方发布摘要完全一致，无需重新下载。

## 3. 原始数据重新整理（仅限全新实验目录）

交付包已包含原始副本和可训练数据，通常不必重复此步。prepare_experiment.py 拒绝覆盖已存在的 datasets/raw/assembled_original；重做数据整理时应在另一份干净的实验目录中进行，保留现有实验。

```powershell
& $Py -B "$Exp/scripts/audit_dataset.py" --source-root 'E:\备份\交通AI标注数据集'
& $Py -B "$Exp/scripts/prepare_experiment.py" --source-root 'E:\备份\交通AI标注数据集'
& $Py -B "$Exp/scripts/verify_dataset.py"
```

上述外部路径仅用于从备份重新生成；训练与测试均使用本实验内部副本。所有映射、原始分组与哈希可查 datasets/split_manifest.json。两张漏标空标签与 10 张时间间隔样本只归档，不用于训练/验证/测试。

## 4. 试跑、训练与断点

```powershell
& $Py -B -u "$Exp/scripts/train.py" --scale n --batch 16 --smoke
& $Py -B -u "$Exp/scripts/train.py" --scale x --batch 2 --smoke
& $Py -B -u "$Exp/scripts/train.py" --scale n --batch 16
& $Py -B -u "$Exp/scripts/train.py" --scale x --batch 4
```

完整参数在 configs/train_common.yaml，运行时覆盖项和实际参数分别保存在 runs/status/*.json 和 runs/train/*/args.yaml。正式 n/x 均最高 100 轮，patience=25，因此实际分别完成 51/31 轮，最佳 26/6 轮。两模型物理 batch 不同，名义累积 batch nbs=16 相同，预热和 BatchNorm 差异仍存在。

已有训练目录会由 Ultralytics 自动递增命名；首次运行结果为 yolo26n_finetuned / yolo26x_finetuned。复现实验应使用另一份干净目录，避免评测脚本仍指向旧的 best.pt。中断时可使用尚未完成收尾的 last.pt；最终收尾会剥离 best/last 优化器，周期 checkpoint epoch*.pt 可用于恢复。恢复归档中的对应文件后，可执行以下命令。

```powershell
& $Py -B -u "$Exp/scripts/train.py" --scale x --batch 4 --resume "$Exp/runs/train/yolo26x_finetuned/weights/epoch30.pt"
```

resume 示例是从已存 checkpoint 继续，不是重现现有 best.pt 的必要步骤；仍会延续 checkpoint 中的原总轮数/学习率计划。

## 5. 四模型准确率与 PyTorch 速度测试

```powershell
& $Py -B -u "$Exp/scripts/evaluate.py"
# 初次测量出现异常后的额外复核；本次已执行，保留首轮和复测原始样本。
& $Py -B -u "$Exp/scripts/recheck_speed.py"
```

固定测试集 44 张/1895 框，四模型输入均为 FP32、batch=1、640×640、rect=False。官方模型过滤 COCO 2/5/7 后映射成 0；微调模型本身就是 0。脚本保留原始预测框、固定 conf=0.25 的 TP/FP/FN，以及 Ultralytics 的最佳 F1 点 P/R、mAP50、mAP50–95。AP 使用低置信度 0.001，不能用业务阈值 0.25 的 P/R 替代 AP。

速度测试另用 FP32/FP16、20 次预热、132 次 API 及 150 次 forward。复测两轮后平均延迟，再以 1000/平均 ms 换算 FPS。GPU 任务顺序执行，勿同时运行另一个训练/测速以免争用。速度主要比较 FP32；FP16 是否更快以本机实测为准。

## 6. 连续视频离线检测、跟踪与计数测速

```powershell
# 交付包已有片段，可直接运行。
& $Py -B -u "$Exp/scripts/benchmark_video.py"
# 若在全新目录中重新提取片段，才需原始视频：
& $Py -B -u "$Exp/scripts/benchmark_video.py" --source-video 'E:\video\FFactory\Embedded Net DVR_218.22.27.78_20_20161011071726_20161011075238_1477317081790.mp4'
```

片段源位置为零基帧 50000 起连续 240 帧，25FPS，使用 mp4v 重编码；完整来源与两文件哈希见 datasets/video_benchmark/manifest.json。编码后的片段固定用于所有模型测速，不作为额外标注测试图。代码快照与 configs/video_counting.json 固定了原项目计数行为，tracker 为归档的 BoT-SORT 配置。

该脚本只做离线速度与输出检查，不调用 main.py、IoT 或信号灯控制。没有人工越线真值，因此只报告速度与原始输出事件，不报告计数/跟踪准确率。视频 input imgsz=(640,864)、rect=True，和检测测试的 640 方形输入不同。

## 7. 报告、检查、打包

```powershell
& $Py -B "$Exp/scripts/verify_results.py"
& $Py -B "$Exp/scripts/make_report.py"
& $Py -B "$Exp/scripts/package_experiment.py"
& $Py -B "$Exp/scripts/package_experiment.py" --verify-only
```

完整 ZIP 另行归档，包含图像、权重、检查点、日志、报告、脚本、环境和视频片段。SHA256SUMS.txt 是制作归档时记录的主要产物清单，可用于核对归档中恢复的文件。

## 8. 一键流程与本次恢复记录

```powershell
& $Py -B -u "$Exp/scripts/run_pipeline.py" --resume
```

在已准备好数据、权重及视频片段的目录中运行。启动前检查所有阶段脚本存在；--resume 校验所需产物后跳过已完成阶段，失败立即停止并保存日志。历史 pipeline_initial_failure.json 保留本次最初因缺少 evaluate.py 而失败的记录；恢复后未重训，评测/测速/报告和打包已补做。

## 9. 使用已训练权重

```python
from ultralytics import YOLO
model = YOLO('training/yolo26_comparison/runs/train/yolo26n_finetuned/weights/best.pt')
results = model.predict(source='your_video.mp4', device=0, imgsz=640, classes=[0])
# 需要跟踪时：model.track(..., persist=True, tracker='botsort.yaml')
```

微调模型的 0 是合并机动车；Ultralytics single_cls=True 将权重内的显示名称写为 item，这不改变类别含义，data.yaml 和报告将其称为 vehicle。更换为官方模型时需 classes=[2,5,7]。本实验没有替换旧 model/best.pt，也没有变更业务代码。实际部署请先在目标视频检查 ROI、计数线及漏检情况。
