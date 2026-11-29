#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Render two real examples: GT mask, YOLO mask, orthogonal hull."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from compare_mask_hull import outline

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'results/evaluation/concavity-evidence'
IDS = ['060_p02_gt04', '042_p00_gt04']


def main():
    rows = list(csv.DictReader((FOLDER/'per_object.csv').open(encoding='utf-8')))
    chosen = [next(r for r in rows if r['id'] == ident) for ident in IDS]
    for number, row in enumerate(chosen, 1):
        d = np.load(FOLDER/'candidates'/(row['id']+'.npz'))
        fig, axes = plt.subplots(1, 3, figsize=(14, 5.8))
        fig.patch.set_facecolor('white')
        for ax, key, title, color in zip(axes, ['gt', 'mask', 'hull'],
                ['Mask gốc (nhãn chuẩn GT)', 'Mask YOLO11-L', 'Bao lồi trực giao'],
                ['#209c55', '#157bd0', '#ec7918']):
            image = d['image'].astype(float)/255
            image[d[key]] = .86*image[d[key]] + .14*np.array(to_rgb(color))
            ax.imshow(image, interpolation='nearest')
            outline(ax, d[key], color, 2.0)
            ax.set_title(title, fontsize=17, fontweight='bold', pad=14)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color('#d5dbe1')
            ax.set_xlabel('Mốc đối chiếu' if key == 'gt' else
                          f"IoU với GT = {float(row[key+'_iou']):.4f}", fontsize=15, labelpad=12)
        fig.suptitle(f"Ví dụ {number}: phần lõm bị lấp khi tạo bao lồi trực giao", fontsize=20, fontweight='bold', y=.98)
        fig.text(.5, .14, f"IoU: {float(row['mask_iou']):.4f} → {float(row['hull_iou']):.4f}  |  Giảm {float(row['iou_drop_pp']):.2f} điểm phần trăm",
                 ha='center', fontsize=17, fontweight='bold', color='#b83b28')
        fig.text(.5, .065, f"Ảnh: {row['filename']}\nCùng một xe máy, cùng nhãn chuẩn; chỉ thay mask YOLO bằng bao lồi trực giao (O-Graham).",
                 ha='center', fontsize=10, color='#536173', linespacing=1.6)
        fig.subplots_adjust(left=.025, right=.975, bottom=.28, top=.84, wspace=.09)
        fig.savefig(FOLDER/f'vi_du_{number}.png', dpi=200, facecolor='white')
        plt.close(fig)
    (FOLDER/'selected_examples.json').write_text(json.dumps(chosen, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
