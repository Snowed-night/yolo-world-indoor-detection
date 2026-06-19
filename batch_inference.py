#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLO-World 批量推理脚本 — 可选择连续 N 张图片检测
使用方法:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python batch_inference.py \
        --image-dir path/to/images --result-dir outputs/batch --start 1 --count 10
    # Grounding 模式（自然语言短语描述）:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python batch_inference.py \
        --image-dir path/to/images --grounding
"""

import argparse
import os
import glob
import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import yolo_world  # noqa: F401

from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.runner import load_checkpoint
from mmengine import DefaultScope
from mmdet.utils import get_test_pipeline_cfg
from mmyolo.registry import MODELS

from inference import (EN_TO_CN, GROUNDING_CN, INDOOR_GROUNDING_TEXTS,
                       get_cn_label)

FONT_PATH = os.environ.get(
    "YOLOWORLD_FONT",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
RESULT_DIR = "outputs/batch"

DEFAULT_TEXTS = (
    "person,chair,table,sofa,bed,tv,laptop,phone,book,cup,bottle,"
    "lamp,clock,vase,pillow,curtain,mirror,shelf,cabinet,"
    "door,window,refrigerator,backpack,bag,shoes,shirt,pants,"
    "jacket,hat,glasses,bowl,plate,remote,keyboard,mouse"
)


def parse_args():
    parser = argparse.ArgumentParser(description='YOLO-World 批量推理')
    parser.add_argument('--image-dir', type=str,
                        default='demo/sample_images')
    parser.add_argument('--result-dir', type=str, default=RESULT_DIR)
    parser.add_argument('--texts', type=str, default=DEFAULT_TEXTS)
    parser.add_argument('--config', type=str,
                        default='configs/pretrain/yolo_world_v2_x_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py')
    parser.add_argument('--checkpoint', type=str,
                        default='weights/yolo_world_v2_x_pretrain.pth')
    parser.add_argument('--score-thr', type=float, default=0.15)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--start', type=int, default=None,
                        help='起始图片序号（从1开始），不指定则交互选择')
    parser.add_argument('--count', type=int, default=10,
                        help='连续处理的图片数量')
    parser.add_argument('--grounding', action='store_true',
                        help='Grounding 模式：用自然语言短语描述检测目标')
    return parser.parse_args()


def build_model(config_file, checkpoint, device):
    cfg = Config.fromfile(config_file)
    DefaultScope.get_instance('batch_infer', scope_name='mmyolo')
    model = MODELS.build(cfg.model)
    load_checkpoint(model, checkpoint, map_location='cpu')
    model = model.to(device).eval()
    test_pipeline_cfg = get_test_pipeline_cfg(cfg=cfg)
    test_pipeline_cfg[0].type = 'mmdet.LoadImageFromNDArray'
    test_pipeline = Compose(test_pipeline_cfg)
    return model, test_pipeline


def detect_single(model, image_path, text_list, test_pipeline, score_thr):
    image = cv2.imread(image_path)
    if image is None:
        print(f"  警告: 无法读取 {image_path}，跳过")
        return None, None
    image_rgb = image[:, :, [2, 1, 0]]
    data_info = test_pipeline(dict(img=image_rgb, img_id=0, texts=text_list))
    data_batch = dict(inputs=data_info['inputs'].unsqueeze(0),
                      data_samples=[data_info['data_samples']])
    with torch.no_grad():
        output = model.test_step(data_batch)[0]
    pred = output.pred_instances
    pred = pred[pred.scores.float() > score_thr]
    pred = pred.cpu().numpy()
    results = []
    for box, label, score in zip(pred['bboxes'], pred['labels'], pred['scores']):
        en_name = text_list[label][0]
        results.append({
            'class': en_name,
            'class_cn': get_cn_label(en_name),
            'score': float(score),
            'bbox': box.tolist()
        })
    return results, image


def draw_and_save(image, results, output_path):
    colors = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 255, 0), (255, 128, 0), (0, 128, 255),
        (255, 128, 128), (128, 255, 128), (128, 128, 255),
    ]
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_img)
    h, w = image.shape[:2]
    font_size = max(16, int(min(h, w) * 0.02))
    try:
        font = ImageFont.truetype(FONT_PATH, font_size)
    except Exception:
        font = ImageFont.load_default()

    for i, r in enumerate(results):
        x1, y1, x2, y2 = [int(v) for v in r['bbox']]
        color = colors[i % len(colors)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{r['class_cn']} {r['score']:.2f}"
        bbox = font.getbbox(label)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        p = 4
        ty = max(0, y1 - th - p * 2)
        draw.rectangle([x1, ty, x1 + tw + p * 2, ty + th + p * 2], fill=color)
        draw.text((x1 + p, ty + p), label, fill=(255, 255, 255), font=font)

    result_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode('.jpg', result_bgr)
    if success:
        with open(output_path, 'wb') as f:
            f.write(encoded.tobytes())


def main():
    args = parse_args()
    os.makedirs(args.result_dir, exist_ok=True)

    # Grounding 模式
    if args.grounding:
        args.texts = INDOOR_GROUNDING_TEXTS
        if args.score_thr == 0.15:
            args.score_thr = 0.1

    # 扫描图片并自然排序
    exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    images = []
    for ext in exts:
        images.extend(glob.glob(os.path.join(args.image_dir, ext)))

    import re
    def natural_sort_key(s):
        return [int(c) if c.isdigit() else c.lower()
                for c in re.split(r'(\d+)', os.path.basename(s))]
    images = sorted(images, key=natural_sort_key)

    if not images:
        print(f"错误: {args.image_dir} 中没有找到图片")
        return

    print(f"在 {args.image_dir} 中找到 {len(images)} 张图片")

    # 交互选择起始位置
    if args.start is None:
        print("\n图片列表:")
        for i, img in enumerate(images):
            print(f"  [{i+1:3d}] {os.path.basename(img)}")
            if i >= 19 and i < len(images) - 1:
                print(f"  ... 共 {len(images)} 张 ...")
                break
        print()
        start_input = input(f"请输入起始序号 (1-{len(images)}): ").strip()
        start_idx = int(start_input) - 1
    else:
        start_idx = args.start - 1

    start_idx = max(0, min(start_idx, len(images) - 1))
    end_idx = min(start_idx + args.count, len(images))
    selected = images[start_idx:end_idx]

    print(f"\n将处理第 {start_idx+1} ~ {end_idx} 张，共 {len(selected)} 张")
    mode_str = "Grounding 模式" if args.grounding else "普通检测模式"
    print(f"模式: {mode_str}")

    print("\n正在加载模型...")
    model, test_pipeline = build_model(args.config, args.checkpoint, args.device)
    print("模型加载完成!\n")

    text_list = [[t.strip()] for t in args.texts.split(',')] + [[' ']]

    for i, img_path in enumerate(selected):
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        output_path = os.path.join(args.result_dir, f"result_{img_name}.jpg")

        results, image = detect_single(model, img_path, text_list,
                                       test_pipeline, args.score_thr)
        if results is None:
            continue

        draw_and_save(image, results, output_path)

        obj_summary = ", ".join([r['class_cn'] for r in results[:5]])
        if len(results) > 5:
            obj_summary += f" 等{len(results)}个"
        print(f"  [{i+1}/{len(selected)}] {os.path.basename(img_path)} "
              f"→ {len(results)} 个目标: {obj_summary}")

    print(f"\n全部完成! 结果保存在: {args.result_dir}")


if __name__ == '__main__':
    main()
