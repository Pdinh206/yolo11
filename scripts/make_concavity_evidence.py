#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Reproduce per-object evidence of orthogonal hull overfill against fixed GT.

Uses the existing compare_mask_hull protocol, not a synthetic illustration.
Run with the project's requirements and local YOLO11-L segmentation weights.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import compare_mask_hull as cmp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output-dir', type=Path, default=cmp.ROOT/'results/evaluation/concavity-evidence')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cache = out/'candidates'
    cache.mkdir(exist_ok=True)
    root, load_gt = cmp.DATASETS['vietnam']
    manifest = list(csv.DictReader((root/'manifest.csv').open(encoding='utf-8')))
    device = cmp.resolve_device(args.device)
    model = cmp.YOLO(str(cmp.MODELS['large']))
    names = {i: n.lower() for i, n in model.names.items()}
    classes = [i for i, n in names.items() if n in cmp.CLASSES]
    rows = []
    for index, source in enumerate(manifest):
        image = cv2.imread(str(root/source['image_path']))
        targets, _ = load_gt(root/source['label_path'], image.shape[:2])
        predictions = cmp.predict(model, classes, names, image, device)
        pairs, _ = cmp.pair(predictions, targets)
        for i, j in pairs.items():
            p, t = predictions[i], targets[j]
            gt = cmp.full_mask(t['region'], image.shape[:2]).astype(bool)
            mask, hull = p['mask'].astype(bool), p['hull'].astype(bool)
            added = hull & ~mask
            row = dict(filename=source['filename'], image_path=source['image_path'],
                       label_path=source['label_path'], prediction_index=i, gt_index=j,
                       class_name=cmp.CLASSES[t['class']], confidence=p['score'],
                       gt_area=int(gt.sum()), mask_area=int(mask.sum()), hull_area=int(hull.sum()),
                       mask_iou=cmp.region_iou(cmp.region(mask), t['region']),
                       hull_iou=cmp.region_iou(cmp.region(hull), t['region']),
                       added_pixels=int(added.sum()), added_background=int((added & ~gt).sum()),
                       removed_pixels=int((mask & ~hull).sum()),
                       mask_fp=int((mask & ~gt).sum()), hull_fp=int((hull & ~gt).sum()))
            for key, region in [('mask', mask), ('hull', hull)]:
                tp = int((region & gt).sum())
                row[key+'_precision'] = tp/int(region.sum()) if region.any() else 0.
                row[key+'_recall'] = tp/int(gt.sum())
                row[key+'_dice'] = 2*tp/(int(region.sum())+int(gt.sum()))
            row['iou_drop_pp'] = 100*(row['mask_iou']-row['hull_iou'])
            row['id'] = f'{index:03d}_p{i:02d}_gt{j:02d}'
            rows.append(row)
            if row['gt_area'] >= 1600 and row['iou_drop_pp'] > 3:
                yy, xx = np.where(mask | hull | gt)
                pad = max(12, int(.14*max(np.ptp(xx), np.ptp(yy))))
                x1, x2 = max(0, xx.min()-pad), min(image.shape[1], xx.max()+pad+1)
                y1, y2 = max(0, yy.min()-pad), min(image.shape[0], yy.max()+pad+1)
                np.savez_compressed(cache/(row['id']+'.npz'), image=image[y1:y2, x1:x2, ::-1],
                                    gt=gt[y1:y2, x1:x2], mask=mask[y1:y2, x1:x2],
                                    hull=hull[y1:y2, x1:x2], crop_xyxy=[x1, y1, x2, y2])
        print(f'{index+1}/{len(manifest)} images; {len(rows)} fixed pairs', flush=True)
    with (out/'per_object.csv').open('w', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(images=len(manifest), pairs=len(rows), device=device,
                   weights_sha256=hashlib.sha256(cmp.MODELS['large'].read_bytes()).hexdigest(),
                   manifest_sha256=hashlib.sha256((root/'manifest.csv').read_bytes()).hexdigest(),
                   mask_mean_iou=float(np.mean([r['mask_iou'] for r in rows])),
                   hull_mean_iou=float(np.mean([r['hull_iou'] for r in rows])),
                   worse=sum(r['iou_drop_pp'] > 0 for r in rows),
                   equal=sum(r['iou_drop_pp'] == 0 for r in rows),
                   better=sum(r['iou_drop_pp'] < 0 for r in rows),
                   protocol='Same GT pairing as compare_mask_hull.py: confidence >= .20, same class, YOLO mask IoU >= .50; fixed pairs for both regions; imgsz=960, retina_masks=True, NMS=.7. IoU, Dice, precision, recall are pixel metrics per paired object, not AP or detection F1.')
    (out/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
