#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Draw the report's mask-versus-hull chart from saved results."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METHODS = [('bbox_region', 'Hình chữ nhật'), ('convex', 'Bao lồi thường'), ('oquickhull', 'Bao trực giao'), ('yolo_mask', 'Mặt nạ YOLO')]
METRICS = [('map50', 'mAP50', '#2a78d6'), ('map50_95', 'mAP50–95', '#eb6834')]
GRID, AXIS, MUTED = '#e4e3df', '#52514e', '#52514e'


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(AXIS)
    ax.tick_params(colors=AXIS, length=3)
    ax.grid(axis='y', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def quality(evaluation, path):
    overall = json.loads((evaluation/'vietnam-seg-100-large/metrics.json').read_text(encoding='utf-8'))['overall']
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    width = .36
    for m, (key, name, color) in enumerate(METRICS):
        for i, (method, _) in enumerate(METHODS):
            value = overall[method][key]*100
            x = i+(m-.5)*width
            ax.bar(x, value, width-.02, color=color, label=name if i == 0 else None)
            ax.text(x, value+1, f'{value:.1f}'.replace('.', ','), ha='center', fontsize=8.5, color=MUTED)
    ax.set_xticks(range(len(METHODS)), [name for _, name in METHODS])
    ax.set_ylabel('Giá trị (%)')
    ax.set_ylim(0, 90)
    ax.legend(frameon=False, ncol=2, loc='upper left')
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-dir', type=Path, default=ROOT/'results/evaluation')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quality(args.evaluation_dir, args.output_dir/'mask_vs_hull_map.png')


if __name__ == '__main__':
    main()
