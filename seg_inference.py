#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLO-World 实例分割推理脚本（中文标注）
使用方法:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python seg_inference.py --image <图片路径>
"""

import argparse
import os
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

EN_TO_CN = {
    "person": "人", "bicycle": "自行车", "car": "汽车", "bus": "公交车",
    "chair": "椅子", "table": "桌子", "sofa": "沙发", "bed": "床",
    "tv": "电视", "laptop": "笔记本电脑", "phone": "手机", "mouse": "鼠标",
    "remote": "遥控器", "keyboard": "键盘", "bottle": "瓶子", "cup": "杯子",
    "book": "书", "clock": "时钟", "vase": "花瓶", "lamp": "台灯",
    "pillow": "枕头", "blanket": "毯子", "curtain": "窗帘", "mirror": "镜子",
    "shelf": "架子", "cabinet": "柜子", "door": "门", "window": "窗户",
    "fan": "风扇", "refrigerator": "冰箱", "microwave": "微波炉",
    "backpack": "背包", "handbag": "手提包", "umbrella": "雨伞",
    "shoes": "鞋子", "shirt": "衬衫", "pants": "裤子", "jacket": "夹克",
    "coat": "外套", "dress": "连衣裙", "hat": "帽子", "bag": "包",
    "glasses": "眼镜", "bowl": "碗", "plate": "盘子", "fork": "叉子",
    "knife": "刀", "spoon": "勺子", "sink": "水槽", "toilet": "马桶",
    "potted plant": "盆栽", "teddy bear": "泰迪熊",
}

FONT_PATH = os.environ.get(
    "YOLOWORLD_FONT",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")

DEFAULT_TEXTS = (
    "person,chair,table,sofa,bed,tv,laptop,phone,book,cup,bottle,"
    "lamp,clock,vase,pillow,curtain,mirror,shelf,cabinet,"
    "door,window,refrigerator,microwave,backpack,bag,shoes,"
    "shirt,pants,jacket,hat,glasses,bowl,plate,remote,keyboard,mouse"
)


def get_cn(en):
    return EN_TO_CN.get(en.strip().lower(), en)


def parse_args():
    parser = argparse.ArgumentParser(description='YOLO-World 实例分割推理')
    parser.add_argument('--image', type=str,
                        default='demo/sample_images/bus.jpg')
    parser.add_argument('--texts', type=str, default=DEFAULT_TEXTS)
    parser.add_argument('--config', type=str,
                        default='configs/segmentation/yolo_world_seg_l_dual_vlpan_2e-4_80e_8gpus_allmodules_finetune_lvis.py')
    parser.add_argument('--checkpoint', type=str,
                        default='weights/yolo_world_seg_l.pth')
    parser.add_argument('--score-thr', type=float, default=0.15)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--text-model', type=str, default=None,
                        help='本地 CLIP 文本编码器路径；不指定时使用配置文件默认值')
    return parser.parse_args()


def build_model(config_file, checkpoint, device, text_model=None):
    cfg = Config.fromfile(config_file)
    if text_model:
        cfg.model.backbone.text_model.model_name = text_model
    DefaultScope.get_instance('seg_infer', scope_name='mmyolo')
    model = MODELS.build(cfg.model)
    load_checkpoint(model, checkpoint, map_location='cpu')
    model = model.to(device)
    model.eval()
    test_pipeline_cfg = get_test_pipeline_cfg(cfg=cfg)
    test_pipeline_cfg[0].type = 'mmdet.LoadImageFromNDArray'
    test_pipeline = Compose(test_pipeline_cfg)
    return model, test_pipeline


def inference(model, image_path, text_list, test_pipeline, score_thr):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    image_rgb = image[:, :, [2, 1, 0]]
    data_info = dict(img=image_rgb, img_id=0, texts=text_list)
    data_info = test_pipeline(data_info)
    data_batch = dict(inputs=data_info['inputs'].unsqueeze(0),
                      data_samples=[data_info['data_samples']])
    with torch.no_grad():
        output = model.test_step(data_batch)[0]

    pred = output.pred_instances
    pred = pred[pred.scores.float() > score_thr]
    pred_cpu = pred.cpu()

    results = []
    masks = []
    for i in range(len(pred_cpu.scores)):
        box = pred_cpu.bboxes[i].numpy()
        label = int(pred_cpu.labels[i])
        score = float(pred_cpu.scores[i])
        results.append({
            'class': text_list[label][0],
            'class_cn': get_cn(text_list[label][0]),
            'score': score,
            'bbox': box.tolist()
        })
        if hasattr(pred_cpu, 'masks') and pred_cpu.masks is not None:
            masks.append(pred_cpu.masks[i].numpy())

    return results, masks, image


def draw_seg_results(image, results, masks, output_path):
    """绘制分割结果：半透明 mask + 边框 + 中文标签"""
    colors_rgb = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 255, 0), (255, 128, 0), (0, 128, 255),
        (255, 128, 128), (128, 255, 128), (128, 128, 255),
    ]
    h, w = image.shape[:2]
    overlay = image.copy()

    for i, mask in enumerate(masks):
        color_bgr = colors_rgb[i % len(colors_rgb)][::-1]
        mask_resized = cv2.resize(mask.astype(np.uint8), (w, h),
                                  interpolation=cv2.INTER_NEAREST)
        overlay[mask_resized > 0] = (
            np.array(overlay[mask_resized > 0]) * 0.5 +
            np.array(color_bgr) * 0.5
        ).astype(np.uint8)

    image_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_img)
    font_size = max(16, int(min(h, w) * 0.02))
    try:
        font = ImageFont.truetype(FONT_PATH, font_size)
    except Exception:
        font = ImageFont.load_default()

    for i, r in enumerate(results):
        x1, y1, x2, y2 = [int(v) for v in r['bbox']]
        color = colors_rgb[i % len(colors_rgb)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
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
        print(f"\n图片已保存到: {output_path}")


def main():
    args = parse_args()

    if args.output is None:
        img_dir = os.path.dirname(os.path.abspath(args.image))
        img_name = os.path.splitext(os.path.basename(args.image))[0]
        result_dir = os.path.join(img_dir, 'result')
        os.makedirs(result_dir, exist_ok=True)
        args.output = os.path.join(result_dir, f'seg_{img_name}.jpg')

    print("正在加载分割模型...")
    model, test_pipeline = build_model(args.config, args.checkpoint,
                                       args.device, args.text_model)
    print("模型加载完成!")

    text_list = [[t.strip()] for t in args.texts.split(',')] + [[' ']]

    print(f"正在检测+分割: {args.image}")
    results, masks, image = inference(model, args.image, text_list,
                                      test_pipeline, args.score_thr)

    print(f"\n检测到 {len(results)} 个目标 (含 {len(masks)} 个分割mask):")
    for r in results:
        print(f"  {r['class_cn']}({r['class']}): {r['score']:.3f}")

    draw_seg_results(image, results, masks, args.output)


if __name__ == '__main__':
    main()
