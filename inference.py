#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLO-World 室内物品检测 - 推理脚本（中文标注版）
使用方法:
    conda activate yoloworld
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python inference.py --image <图片路径>
"""

import argparse
import os
import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 必须在其他 mm 导入前导入
import yolo_world  # noqa: F401

from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.runner import load_checkpoint
from mmengine import DefaultScope
from mmdet.utils import get_test_pipeline_cfg
from mmyolo.registry import MODELS

# ============ 英文→中文 类别映射表 ============
EN_TO_CN = {
    # COCO 80 类
    "person": "人", "bicycle": "自行车", "car": "汽车", "motorcycle": "摩托车",
    "airplane": "飞机", "bus": "公交车", "train": "火车", "truck": "卡车",
    "boat": "船", "traffic light": "红绿灯", "fire hydrant": "消防栓",
    "stop sign": "停车标志", "parking meter": "停车计时器", "bench": "长凳",
    "bird": "鸟", "cat": "猫", "dog": "狗", "horse": "马", "sheep": "羊",
    "cow": "牛", "elephant": "大象", "bear": "熊", "zebra": "斑马",
    "giraffe": "长颈鹿", "backpack": "背包", "umbrella": "雨伞",
    "handbag": "手提包", "tie": "领带", "suitcase": "行李箱",
    "frisbee": "飞盘", "skis": "滑雪板", "snowboard": "单板滑雪",
    "sports ball": "球", "kite": "风筝", "baseball bat": "棒球棒",
    "baseball glove": "棒球手套", "skateboard": "滑板", "surfboard": "冲浪板",
    "tennis racket": "网球拍", "bottle": "瓶子", "wine glass": "酒杯",
    "cup": "杯子", "fork": "叉子", "knife": "刀", "spoon": "勺子",
    "bowl": "碗", "banana": "香蕉", "apple": "苹果", "sandwich": "三明治",
    "orange": "橙子", "broccoli": "西兰花", "carrot": "胡萝卜",
    "hot dog": "热狗", "pizza": "披萨", "donut": "甜甜圈", "cake": "蛋糕",
    "chair": "椅子", "couch": "沙发", "sofa": "沙发",
    "potted plant": "盆栽", "bed": "床",
    "dining table": "餐桌", "table": "桌子", "toilet": "马桶",
    "tv": "电视", "laptop": "笔记本电脑", "mouse": "鼠标",
    "remote": "遥控器", "keyboard": "键盘", "cell phone": "手机",
    "phone": "手机", "microwave": "微波炉", "oven": "烤箱",
    "toaster": "烤面包机", "sink": "水槽", "refrigerator": "冰箱",
    "book": "书", "clock": "时钟", "vase": "花瓶", "scissors": "剪刀",
    "teddy bear": "泰迪熊", "hair drier": "吹风机", "toothbrush": "牙刷",
    # 室内物品扩展
    "lamp": "台灯", "pillow": "枕头", "blanket": "毯子", "curtain": "窗帘",
    "carpet": "地毯", "mirror": "镜子", "painting": "画", "shelf": "架子",
    "cabinet": "柜子", "drawer": "抽屉", "door": "门", "window": "窗户",
    "fan": "风扇", "air conditioner": "空调", "washing machine": "洗衣机",
    "towel": "毛巾", "toy": "玩具", "box": "箱子", "basket": "篮子",
    "plate": "盘子",
    # 衣物类
    "shoes": "鞋子", "shirt": "衬衫", "t-shirt": "T恤", "pants": "裤子",
    "jeans": "牛仔裤", "jacket": "夹克", "coat": "外套", "dress": "连衣裙",
    "skirt": "裙子", "sweater": "毛衣", "hoodie": "卫衣", "hat": "帽子",
    "cap": "鸭舌帽", "scarf": "围巾", "gloves": "手套", "socks": "袜子",
    # 配饰
    "bag": "包", "glasses": "眼镜", "watch": "手表",
}


def get_cn_label(en_name):
    """获取中文标签，找不到就返回英文"""
    key = en_name.strip().lower()
    if key in EN_TO_CN:
        return EN_TO_CN[key]
    # 短语描述模式：直接用 GROUNDING_CN 映射
    if key in GROUNDING_CN:
        return GROUNDING_CN[key]
    return en_name


# ============ Grounding 短语→中文映射（用于自然语言描述检测） ============
GROUNDING_CN = {
    "person wearing red clothes": "穿红色衣服的人",
    "person wearing black clothes": "穿黑色衣服的人",
    "person wearing white clothes": "穿白色衣服的人",
    "person wearing blue clothes": "穿蓝色衣服的人",
    "person wearing dark clothes": "穿深色衣服的人",
    "person wearing light clothes": "穿浅色衣服的人",
    "person wearing jacket": "穿夹克的人",
    "person wearing dress": "穿裙子的人",
    "person wearing suit": "穿西装的人",
    "person wearing t-shirt": "穿T恤的人",
    "person sitting on chair": "坐在椅子上的人",
    "person standing": "站着的人",
    "man": "男人", "woman": "女人", "child": "小孩",
    "red chair": "红色椅子", "wooden chair": "木椅",
    "wooden table": "木桌", "glass table": "玻璃桌",
    "leather sofa": "皮沙发", "fabric sofa": "布沙发",
    "green plant": "绿植", "potted flower": "盆花",
    "white wall": "白墙", "wooden floor": "木地板",
    "ceiling light": "吊灯", "floor lamp": "落地灯",
    "table lamp": "台灯", "wall painting": "墙画",
    "bookshelf": "书架", "wardrobe": "衣柜",
    "yellow bus": "黄色公交车", "road": "道路",
}

# 室内场景 Grounding 预设短语
INDOOR_GROUNDING_TEXTS = (
    "person wearing dark clothes,"
    "person wearing light clothes,"
    "person sitting on chair,"
    "man,woman,"
    "red chair,wooden chair,leather sofa,fabric sofa,"
    "wooden table,glass table,"
    "bed,pillow,blanket,"
    "tv,laptop,phone,"
    "bookshelf,wardrobe,cabinet,shelf,"
    "green plant,potted flower,"
    "ceiling light,floor lamp,table lamp,"
    "wall painting,mirror,curtain,window,door,"
    "cup,bottle,bowl,vase,clock,book,"
    "bag,backpack,shoes,hat,glasses"
)


# 中文字体路径
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def parse_args():
    parser = argparse.ArgumentParser(description='YOLO-World 推理脚本')
    parser.add_argument('--image', type=str,
                        default='demo/sample_images/bus.jpg',
                        help='输入图片路径')
    parser.add_argument('--texts', type=str,
                        default='person,bus,car',
                        help='检测类别（英文，逗号分隔）')
    parser.add_argument('--config', type=str,
                        default='configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py',
                        help='配置文件路径')
    parser.add_argument('--checkpoint', type=str,
                        default='weights/yolo_world_v2_l_pretrain.pth',
                        help='权重文件路径')
    parser.add_argument('--score-thr', type=float, default=0.3,
                        help='置信度阈值')
    parser.add_argument('--grounding', action='store_true',
                        help='启用 Grounding 模式：用自然语言短语描述检测目标（如"穿红衣服的人"）')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='设备')
    parser.add_argument('--output', type=str, default=None,
                        help='输出图片路径（默认保存到同目录 result/result_原文件名.jpg）')
    return parser.parse_args()


def build_model(config_file, checkpoint, device):
    """构建模型"""
    cfg = Config.fromfile(config_file)
    DefaultScope.get_instance('inference', scope_name='mmyolo')

    model = MODELS.build(cfg.model)
    load_checkpoint(model, checkpoint, map_location='cpu')
    model = model.to(device)
    model.eval()

    test_pipeline_cfg = get_test_pipeline_cfg(cfg=cfg)
    test_pipeline_cfg[0].type = 'mmdet.LoadImageFromNDArray'
    test_pipeline = Compose(test_pipeline_cfg)

    return model, test_pipeline


def inference(model, image_path, texts, test_pipeline, score_thr=0.3):
    """推理"""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    image_rgb = image[:, :, [2, 1, 0]]

    # 准备文本：每个类别一个列表 + 末尾空字符串
    text_list = [[t.strip()] for t in texts.split(',')] + [[' ']]

    data_info = dict(img=image_rgb, img_id=0, texts=text_list)
    data_info = test_pipeline(data_info)
    data_batch = dict(
        inputs=data_info['inputs'].unsqueeze(0),
        data_samples=[data_info['data_samples']])

    with torch.no_grad():
        output = model.test_step(data_batch)[0]

    pred = output.pred_instances
    pred = pred[pred.scores.float() > score_thr]
    pred = pred.cpu().numpy()

    results = []
    for box, label, score in zip(pred['bboxes'], pred['labels'], pred['scores']):
        class_name = text_list[label][0]
        results.append({
            'class': class_name,
            'class_cn': get_cn_label(class_name),
            'score': float(score),
            'bbox': box.tolist()
        })

    return results, image


def draw_results(image, results, output_path):
    """使用 PIL 在图片上绘制中文标注的检测结果"""
    colors = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 255, 0), (255, 128, 0), (0, 128, 255),
    ]

    # OpenCV BGR -> PIL RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_img)

    # 根据图片大小自动调整字体
    img_h, img_w = image.shape[:2]
    font_size = max(16, int(min(img_h, img_w) * 0.02))
    try:
        font = ImageFont.truetype(FONT_PATH, font_size)
    except Exception:
        font = ImageFont.load_default()
        print("警告: 未找到中文字体，使用默认字体")

    for i, r in enumerate(results):
        x1, y1, x2, y2 = [int(v) for v in r['bbox']]
        color = colors[i % len(colors)]

        # 画框
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # 中文标签
        label = f"{r['class_cn']} {r['score']:.2f}"

        # 计算文字背景框大小
        bbox = font.getbbox(label)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        padding = 4

        # 文字背景位置（框上方）
        text_y = max(0, y1 - text_h - padding * 2)
        draw.rectangle(
            [x1, text_y, x1 + text_w + padding * 2, text_y + text_h + padding * 2],
            fill=color)
        draw.text((x1 + padding, text_y + padding), label,
                  fill=(255, 255, 255), font=font)

    # PIL RGB -> OpenCV BGR 保存
    result_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # 使用 imencode 避免中文路径问题
    success, encoded = cv2.imencode('.jpg', result_bgr)
    if success:
        with open(output_path, 'wb') as f:
            f.write(encoded.tobytes())
        print(f"\n图片已保存到: {output_path}")
    else:
        print("图片编码失败")


def main():
    args = parse_args()

    # 生成默认输出路径
    if args.output is None:
        img_dir = os.path.dirname(os.path.abspath(args.image))
        img_name = os.path.splitext(os.path.basename(args.image))[0]
        result_dir = os.path.join(img_dir, 'result')
        os.makedirs(result_dir, exist_ok=True)
        args.output = os.path.join(result_dir, f'result_{img_name}.jpg')

    print("正在加载模型...")
    model, test_pipeline = build_model(args.config, args.checkpoint, args.device)
    print("模型加载完成!")

    # Grounding 模式：使用室内场景短语描述
    if args.grounding:
        args.texts = INDOOR_GROUNDING_TEXTS
        if args.score_thr == 0.3:
            args.score_thr = 0.1  # grounding 模式默认降低阈值

    print(f"正在检测: {args.image}")
    results, image = inference(model, args.image, args.texts,
                                test_pipeline, args.score_thr)

    print(f"\n检测到 {len(results)} 个目标:")
    for r in results:
        print(f"  {r['class_cn']}({r['class']}): {r['score']:.3f}")

    draw_results(image, results, args.output)


if __name__ == '__main__':
    main()
