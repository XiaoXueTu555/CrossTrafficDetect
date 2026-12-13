"""Build human-readable Chinese reports, figures, examples, and reproduction commands."""
import csv
import json
from pathlib import Path

from common import ROOT, write_json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf-8'))


def main():
    results = read('reports/evaluation/comparison.json')
    assert len(results) == 4
    by_name = {r['model']: r for r in results}
    video = read('reports/video_benchmark/comparison.json')
    assert len(video) == 4
    vb = {r['model']: r for r in video}
    reports = ROOT/'reports'
    docs = ROOT/'docs'
    docs.mkdir(exist_ok=True)
    summary = read('datasets/split_summary.json')
    rows = []
    for r in results:
        rows.append({'model':r['model'], 'mAP50':r['map50'], 'mAP50_95':r['map50_95'],
                     'precision_best_F1':r['precision_best_f1'], 'recall_best_F1':r['recall_best_f1'],
                     'precision_conf025':r['fixed_conf025_iou050']['precision'],
                     'recall_conf025':r['fixed_conf025_iou050']['recall'],
                     'FP32_API_ms':r['speed']['fp32']['api']['mean_ms'],
                     'FP32_API_FPS':r['speed']['fp32']['api']['fps'],
                     'FP16_API_ms':r['speed']['fp16']['api']['mean_ms'],
                     'FP16_API_FPS':r['speed']['fp16']['api']['fps'],
                     'video_FP32_FPS':vb[r['model']]['overall']['fps'], 'weight_bytes':r['model_size_bytes']})
    with (ROOT/'reports/evaluation/comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = ['Official n','Fine-tuned n','Official x','Fine-tuned x']
    fig, axes = plt.subplots(1,3,figsize=(15,4.4))
    x=np.arange(4)
    axes[0].bar(x-0.17,[r['map50']*100 for r in results],width=.34,label='mAP50')
    axes[0].bar(x+0.17,[r['map50_95']*100 for r in results],width=.34,label='mAP50-95')
    axes[0].set_ylabel('AP (%)'); axes[0].legend(); axes[0].set_ylim(0,105)
    axes[1].bar(x,[r['speed']['fp32']['api']['fps'] for r in results],color=['#829ab1','#26828e','#829ab1','#26828e'])
    axes[1].set_ylabel('FPS'); axes[1].set_title('PyTorch FP32, 640 square, batch 1')
    axes[2].bar(x,[vb[r['model']]['overall']['fps'] for r in results],color=['#829ab1','#26828e','#829ab1','#26828e'])
    axes[2].set_ylabel('FPS'); axes[2].set_title('Video decode + detection + tracking + count')
    for ax in axes:
        ax.set_xticks(x,labels,rotation=18,ha='right'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    axes[0].set_title('Held-out test: 44 images / 1895 boxes')
    fig.tight_layout(); fig.savefig(reports/'comparison.png',dpi=170); plt.close(fig)
    train_rows=[]
    for scale in ('n','x'):
        with (ROOT/f'runs/train/yolo26{scale}_finetuned/results.csv').open(encoding='utf-8-sig') as f:
            history=list(csv.DictReader(f))
        best=max(history,key=lambda row:float(row['metrics/mAP50-95(B)']))
        status=read(f'runs/status/yolo26{scale}_finetuned.json')
        train_rows.append({'scale':scale,'epochs_completed':len(history),'best_epoch':int(best['epoch']),
                           'validation_mAP50':float(best['metrics/mAP50(B)']),
                           'validation_mAP50_95':float(best['metrics/mAP50-95(B)']),
                           'elapsed_seconds':status['elapsed_seconds'],'batch':status['actual_batch'],
                           'peak_cuda_allocated_bytes':status['peak_cuda_allocated_bytes']})
        # Correct the status callback's final-validation off-by-one using the actual history.
        status['epoch']=len(history)
        status['epochs_completed']=len(history)
        status['best_epoch']=int(best['epoch'])
        write_json(ROOT/f'runs/status/yolo26{scale}_finetuned.json',status)
    write_json(reports/'training_summary.json',train_rows)

    predictions = {r['model']:{row['filename']:row for row in read(f"reports/evaluation/{r['model']}_predictions.json")} for r in results}
    ordered=sorted(predictions['finetuned_n'],key=lambda name:predictions['finetuned_n'][name]['fn_at_conf025_iou050'],reverse=True)
    sample_names=[ordered[0], ordered[len(ordered)//2], ordered[-1]]
    canvas=Image.new('RGB',(5*360,len(sample_names)*300),'white')
    draw=ImageDraw.Draw(canvas)
    for row,name in enumerate(sample_names):
        source=ROOT/'datasets/vehicle_temporal/images/test'/name
        for col,model_name in enumerate(['ground_truth']+[r['model'] for r in results]):
            im=Image.open(source).convert('RGB'); painter=ImageDraw.Draw(im)
            if col==0:
                label=ROOT/'datasets/vehicle_temporal/labels/test'/(Path(name).stem+'.txt')
                for line in label.read_text().splitlines():
                    _,cx,cy,w,h=map(float,line.split())
                    painter.rectangle(((cx-w/2)*im.width,(cy-h/2)*im.height,(cx+w/2)*im.width,(cy+h/2)*im.height),outline='lime',width=2)
                caption='Ground truth'
            else:
                rec=predictions[model_name][name]
                for x1,y1,x2,y2,conf in rec['predictions_xyxy_conf']:
                    if conf>=.25:
                        painter.rectangle((x1,y1,x2,y2),outline='orange',width=2)
                caption=f"{model_name} TP={rec['tp_at_conf025_iou050']} FP={rec['fp_at_conf025_iou050']} FN={rec['fn_at_conf025_iou050']}"
            im.thumbnail((354,245)); canvas.paste(im,(col*360,row*300+35))
            draw.text((col*360+3,row*300+2),caption,fill='black')
        draw.text((3,row*300+282),name,fill='black')
    canvas.save(reports/'prediction_comparison.jpg',quality=93)

    n,x=by_name['finetuned_n'],by_name['finetuned_x']
    table='\n'.join(f"| {r['model']} | {100*r['map50']:.2f}% | {100*r['map50_95']:.2f}% | {100*r['precision_best_f1']:.2f}% | {100*r['recall_best_f1']:.2f}% | {r['speed']['fp32']['api']['fps']:.1f} | {vb[r['model']]['overall']['fps']:.1f} |" for r in results)
    train_table='\n'.join(f"| YOLO26{r['scale']} | {r['epochs_completed']} | {r['best_epoch']} | {r['elapsed_seconds']/60:.2f} 分钟 | {r['batch']} | {r['peak_cuda_allocated_bytes']/1024**3:.2f} GiB |" for r in train_rows)
    fixed_table='\n'.join(f"| {r['model']} | {r['fixed_conf025_iou050']['tp']} | {r['fixed_conf025_iou050']['fp']} | {r['fixed_conf025_iou050']['fn']} | {100*r['fixed_conf025_iou050']['precision']:.2f}% | {100*r['fixed_conf025_iou050']['recall']:.2f}% |" for r in results)
    speed_table='\n'.join(f"| {r['model']} | {p.upper()} | {r['speed'][p]['api']['mean_ms']:.2f} | {r['speed'][p]['api']['p95_ms']:.2f} | {r['speed'][p]['api']['fps']:.1f} | {r['speed'][p]['forward_cuda']['mean_ms']:.2f} | {r['speed'][p]['peak_cuda_allocated_bytes']/1024**2:.1f} |" for r in results for p in ('fp32','fp16'))
    text=f'''# YOLO26 交通检测模型实验报告

本实验从 Ultralytics 官方 YOLO26n / YOLO26x 的 COCO 预训练权重出发，使用本项目机动车标注做全网络微调，保存 PyTorch `.pt` 权重。官方权重 SHA-256 已与 GitHub v8.4.0 发布资产摘要核对。官方预训练模型并非随机初始化或“未经过标注训练”。

## 独立测试集结果

| 模型 | mAP50 | mAP50–95 | Precision（最佳 F1 点） | Recall（最佳 F1 点） | 检测 FP32 FPS | 视频链路 FP32 FPS |
|---|---:|---:|---:|---:|---:|---:|
{table}

- n 微调后 mAP50 提升 {(n['map50']-by_name['official_n']['map50'])*100:.2f} 个百分点，mAP50–95 提升 {(n['map50_95']-by_name['official_n']['map50_95'])*100:.2f} 个百分点。
- x 微调后 mAP50 提升 {(x['map50']-by_name['official_x']['map50'])*100:.2f} 个百分点，但 mAP50–95 变化 {(x['map50_95']-by_name['official_x']['map50_95'])*100:+.2f} 个百分点。大模型没有在所有定位精度指标上获益。
- 本次微调 n 的 mAP50 和 mAP50–95 均高于微调 x；检测 API FP32 速度为 x 的 {n['speed']['fp32']['api']['fps']/x['speed']['fp32']['api']['fps']:.2f} 倍，连续视频链路速度为 {vb['finetuned_n']['overall']['fps']/vb['finetuned_x']['overall']['fps']:.2f} 倍。当前单次实验更支持优先采用 n；不能把 x 预设为实测高精度赢家。

![对比图](comparison.png)

以上检测 FPS 是预加载图片下的逐张 PyTorch API 测速，视频 FPS 是另一组输入尺寸、含解码/跟踪/计数的测量。两列分别比较同一工作负载，不能互相当作同一指标。

## 数据与标注

- 原始拼接数据：319 张、7793 框、全部 861×587，匹配到 12 个 Label Studio 导出目录，无逐字节重复图。
- 原 data.yaml 使用旧绝对路径，并将 val 指向 images/train；实验配置已重新生成。
- 原始拼接标签 ID 2、导出元数据 ID 0 均名为 car，抽查实际含公交车/货车。本实验统一定义 `0: vehicle`；官方模型仅保留 COCO 的 car=2、bus=5、truck=7 再映射为 0。未纳入自行车、摩托车和行人。
- 训练 {summary['train']['images']} 张/{summary['train']['boxes']} 框，验证 {summary['val']['images']} 张/{summary['val']['boxes']} 框，测试 {summary['test']['images']} 张/{summary['test']['boxes']} 框。以抽帧文件名序号为时间代理：训练 ≤400，验证 426–600，测试 ≥823。边界 401–425 中实际存在的 10 张排除。
- 两张空标签图片实际可见车辆，已隔离，不作为背景图训练。原始内容完整保留。未擅自添加人工框或把模型预测作为真值。
- 每个导出分组只进入一个实验集合，图片哈希不交叉。只有同一个摄像头/路口，文件序号和导出分组不能证明独立视频来源；背景相同、片段内帧相关，结果只支持该路口时段内的有限结论。没有对其余每个框逐一重新标注，仍可能有漏标/框不一致。

## 训练设置与实际进度

共享配置见 `../configs/train_common.yaml`：imgsz=640、最高 100 轮、patience=25、seed=42、AdamW、lr0=0.001、余弦衰减、AMP、nbs=16，全网络微调。每个模型从官方权重独立开始；smoke 试跑权重没有用于正式训练。

| 模型 | 实际训练轮数 | 最佳轮次 | 总耗时（含准备/最终验证） | 物理 batch | 峰值训练显存 |
|---|---:|---:|---:|---:|---:|
{train_table}

两个模型均因连续 25 轮验证 mAP50–95 没有提升而早停，最终评测使用验证集选出的 best.pt。n 和 x 的物理 batch 不同，nbs=16 的梯度累积不能消除 BatchNorm 与预热更新差异；这是同硬件下统一训练规则的实用比较，不是完全只改变网络规模的控制实验。仅运行一个随机种子，未报告多次训练置信区间。

训练曲线、PR 曲线、混淆矩阵、标签可视化、results.csv、args.yaml 与 checkpoint 均在 `../runs/train/`。Ultralytics 在收尾时会剥离 best/last 的优化器，周期保存的 epoch*.pt 保留断点训练状态。

## 固定运行阈值的检测结果

以下使用 conf≥0.25、IoU≥0.50 匹配，与最佳 F1 点的 P/R 分开列出。mAP 使用 conf≥0.001、IoU 0.50:0.95、max_det=300，按 Ultralytics 标准流程计算。

| 模型 | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
{fixed_table}

预测原始框、分数、逐图 TP/FP/FN 存于 `evaluation/*_predictions.json`；可据此复查误检和漏检。

![真值与四模型预测](prediction_comparison.jpg)

上图选择微调 n 漏检最多、中间、最少的三张测试图；绿框为真值、橙框为 conf≥0.25 的预测，不代表随机抽样效果。

## 速度测量细节

硬件为 RTX 5070 Laptop 8GB，环境 Python 3.10.20 / torch 2.12.0+cu130 / Ultralytics 8.4.67。检测固定 batch=1、640×640、rect=False、相同类别口径与阈值。FP32 与 FP16 分别重新加载模型，先预热，再逐次 CUDA 同步。API 时间包括 CPU BGR 图片预处理、H2D、推理、后处理与 CPU 框，不含磁盘解码。纯 forward 使用 CUDA event，包含 YOLO26 模型内部端到端 top-k。

初次 n 测速出现阶段性延迟异常，保留在 `evaluation/initial_timing_run/`。随后在没有其他 GPU 实验同时运行时，对四模型以相同方法各复测两轮，每轮 132 次 API 和 150 次 forward；本表平均两轮完整测量，p95 列是两轮 p95 的平均值。所有原始样本保留。笔记本功耗/温度/后台负载仍会影响时间，不能把短时 FPS 当作长期部署保证。

| 模型 | 精度 | API 平均 ms | API p95 ms（两轮平均） | API FPS | CUDA forward ms | 峰值 allocated MiB |
|---|---|---:|---:|---:|---:|---:|
{speed_table}

连续视频使用归档的 240 帧/25FPS 真实片段，每个模型重复两轮。沿用项目 ROI、计数线与计数算法快照，使用固定 BoT-SORT、FP32、imgsz=(640,864)、rect=True。计时包括解码、ROI、检测、跟踪、CPU 框转换与越线计数；不含画面显示、写视频、Webster 后台线程或网络请求。实际输出事件和截图在 `video_benchmark/`，片段及来源哈希在 `../datasets/video_benchmark/`。

**没有人工越线事件真值，因此本实验没有计算跟踪准确率、IDF1/MOTA 或车流计数准确率。** 不同模型输出的过线数量只能用于检查行为，不能据此断定谁数得更准。云上传/配时不属于此次模型训练评测。

## 文件与复现

- [完整命令与复现](../docs/REPRODUCE.md)
- [结构与使用](../README.md)
- [CSV 对比表](evaluation/comparison.csv)
- [完整机器可读结果](evaluation/comparison.json)
- 模型：`../runs/train/yolo26n_finetuned/weights/best.pt` 与 `../runs/train/yolo26x_finetuned/weights/best.pt`。

最初流水线在训练结束后因评测脚本尚未写入而失败。训练权重没有重跑或替换；随后补齐脚本完成评测与归档，原失败日志保留在 runs/logs/evaluation.log，恢复过程见 runs/status/pipeline.json。验证集与测试集指标明确分开，未用测试集选择训练轮数。
'''
    (reports/'RESULTS.md').write_text(text,encoding='utf-8')
    (ROOT/'README.md').write_text('''# YOLO26 机动车检测训练与对比

实验独立保存在本目录，既有业务代码和原 model/ 权重没有被替换。训练和推理使用 PyTorch `.pt`，机动车统一为类别 0。

- [实验结果与限制](reports/RESULTS.md)
- [环境、命令和复现步骤](docs/REPRODUCE.md)
- [模型与数据文件 SHA-256 清单](SHA256SUMS.txt)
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
runs/train/                两模型 best/last、周期 checkpoint、参数、曲线和 CSV
runs/smoke/                硬件试跑，单独归档，不参与最终结论
runs/eval/                 四模型测试集 PR/混淆矩阵等
runs/logs/                 控制台日志，含初次失败和恢复记录
environment/               环境信息、完整依赖、Conda 导出
reports/                   报告、图、原始预测、速度样本与过线事件
docs/                      复现命令及使用说明
archives/                  ZIP 包及其校验值
```

可直接使用 best.pt，但业务配置需明确 `TARGET_CLASS_IDS={0}`。官方权重类别是 COCO 的 2/5/7，不能直接套用自训练类别过滤。由于类别被合并，本模型不区分小汽车、公交车和货车。

实验没有调用联网控制业务，也没有调整现有 ROI/计数线。视频性能测试使用独立快照；计数结果没有人工真值，不能充当计数准确率。
''',encoding='utf-8')
    (docs/'REPRODUCE.md').write_text('''# 环境、执行命令与复现

所有 PowerShell 命令从 CrossTrafficDetect 根目录执行；路径含中文时保留引号。脚本依据自身位置解析路径，迁移整个目录后会重新生成 configs/data.resolved.yaml。直接使用 datasets/vehicle_temporal/data.yaml 的 path: . 不会自动指向本实验数据，请通过脚本运行。

## 1. 使用已验证环境

```powershell
$Py = 'C:\\Users\\xiaoxuetu\\Miniconda3\\envs\\yolo_dev\\python.exe'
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
& $Py -B "$Exp/scripts/audit_dataset.py" --source-root 'E:\\备份\\交通AI标注数据集'
& $Py -B "$Exp/scripts/prepare_experiment.py" --source-root 'E:\\备份\\交通AI标注数据集'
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

已有训练目录会由 Ultralytics 自动递增命名；首次运行结果为 yolo26n_finetuned / yolo26x_finetuned。复现实验应使用另一份干净目录，避免评测脚本仍指向旧的 best.pt。中断时可使用尚未完成收尾的 last.pt；最终收尾会剥离 best/last 优化器，周期 checkpoint epoch*.pt 可用于恢复，如：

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
& $Py -B -u "$Exp/scripts/benchmark_video.py" --source-video 'E:\\video\\FFactory\\Embedded Net DVR_218.22.27.78_20_20161011071726_20161011075238_1477317081790.mp4'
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

ZIP 按完整数据/训练结果归档，含原始与整理后的图像、官方权重、两模型 best/last/周期 checkpoint、日志、报告、脚本、环境与视频片段，不含原项目 .env 或云端凭证。SHA256SUMS.txt 覆盖主要产物，archives/ 中另存 ZIP 校验值与包内容清单。ZIP 自身不嵌入自身，避免递归打包。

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
''',encoding='utf-8')
    (ROOT/'environment/requirements-training.txt').write_text('''# Install matching torch/torchvision separately from the cu130 index; see docs/REPRODUCE.md.
ultralytics==8.4.67
ultralytics-thop==2.0.20
numpy==2.2.6
opencv-python==4.13.0.92
pillow==12.2.0
PyYAML==6.0.3
matplotlib==3.10.9
scipy==1.15.3
psutil==7.2.2
lap==0.5.13
''',encoding='utf-8')
    print('Reports, commands, figures and training summaries generated.')


if __name__=='__main__':
    main()
