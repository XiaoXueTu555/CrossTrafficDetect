"""
extract_frames.py  (极速版：只抽 ROI 帧 + 直接跳帧)

每隔一定帧数抽取一帧，仅保存 ROI 裁剪后的图片。
通过 seek 跳帧方式，跳过中间帧解码，处理 7 小时视频只需几秒钟。

使用方法：
    1. config.py 中正确配置 ROI（必须）
    2. 修改本文件顶部的 VIDEO_PATH、FRAME_INTERVAL、OUTPUT_BASE_DIR
    3. python extract_frames.py
"""

import os
import cv2

# ---------- 可修改配置 ----------
FRAME_INTERVAL = 25          # 抽取间隔（帧数）
OUTPUT_BASE_DIR = "E:/video/FFactory/traffic_data"
VIDEO_PATH = "E:/video/FFactory/Embedded Net DVR_218.22.27.78_20_20161011071726_20161011075238_1477317081790.mp4"
# ---------------------------------

# 从 config 读 ROI
try:
    import config
    ROI = config.ROI
    if ROI is None:
        raise ValueError("ROI 不能为 None，本脚本只输出 ROI 图片")
except ImportError:
    print("❌ 未找到 config.py，请确保脚本与 config.py 同目录")
    exit(1)
except Exception as e:
    print(f"❌ config.py 配置错误: {e}")
    exit(1)

ROI_FRAMES_DIR = os.path.join(OUTPUT_BASE_DIR, "roi_frames")
LABEL_STUDIO_DIR = os.path.join(OUTPUT_BASE_DIR, "label_studio_exports")
YOLO_IMAGES_TRAIN = os.path.join(OUTPUT_BASE_DIR, "yolo_dataset", "images", "train")
YOLO_IMAGES_VAL   = os.path.join(OUTPUT_BASE_DIR, "yolo_dataset", "images", "val")
YOLO_IMAGES_TEST  = os.path.join(OUTPUT_BASE_DIR, "yolo_dataset", "images", "test")
YOLO_LABELS_TRAIN = os.path.join(OUTPUT_BASE_DIR, "yolo_dataset", "labels", "train")
YOLO_LABELS_VAL   = os.path.join(OUTPUT_BASE_DIR, "yolo_dataset", "labels", "val")
YOLO_LABELS_TEST  = os.path.join(OUTPUT_BASE_DIR, "yolo_dataset", "labels", "test")


def create_dirs():
    for d in [ROI_FRAMES_DIR, LABEL_STUDIO_DIR, YOLO_IMAGES_TRAIN, YOLO_IMAGES_VAL,
              YOLO_IMAGES_TEST, YOLO_LABELS_TRAIN, YOLO_LABELS_VAL, YOLO_LABELS_TEST]:
        os.makedirs(d, exist_ok=True)
    print("✅ 目录结构已创建")


def extract_frames():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {VIDEO_PATH}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    print(f"📹 视频总帧数: {total_frames}，FPS: {fps:.1f}")

    # 计算需要抽取的帧序号列表（基于0的帧索引）
    # 从索引0开始，每隔 FRAME_INTERVAL 抽取一帧
    target_frames = list(range(0, total_frames, FRAME_INTERVAL))
    print(f"🔢 预计抽取 {len(target_frames)} 帧")

    x1, y1, x2, y2 = ROI
    saved_count = 0

    for idx, frame_idx in enumerate(target_frames, start=1):
        # 直接跳转到目标帧（避免解码中间帧）
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            print(f"⚠️ 无法读取帧 #{frame_idx}，跳过")
            continue

        # ROI 裁剪
        h, w = frame.shape[:2]
        # 边界安全裁剪
        rx1 = max(0, min(x1, w - 1))
        ry1 = max(0, min(y1, h - 1))
        rx2 = max(0, min(x2, w))
        ry2 = max(0, min(y2, h))
        roi_frame = frame[ry1:ry2, rx1:rx2]

        filename = f"frame_{idx:06d}.jpg"
        out_path = os.path.join(ROI_FRAMES_DIR, filename)
        cv2.imwrite(out_path, roi_frame)
        saved_count += 1

        if idx % 100 == 0:
            print(f"📸 已完成 {idx}/{len(target_frames)} 帧 (当前第 {frame_idx} 帧)")

    cap.release()
    print(f"\n🎉 抽帧完成！共保存 {saved_count} 张 ROI 图片")
    print(f"   输出目录: {ROI_FRAMES_DIR}")


if __name__ == "__main__":
    create_dirs()
    extract_frames()