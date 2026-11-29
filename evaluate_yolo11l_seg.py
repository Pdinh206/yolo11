# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Lê Viễn Bằng, Nguyễn Thành Long, Đinh Hữu Phúc
# Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và mục Giấy phép trong README.
"""Evaluate the 100 Vietnam images with YOLO11l-seg (COCO) and every region output."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_vietnam_segmentation import main

if __name__ == '__main__':
    main(ROOT / 'weights/yolo-large/yolo11l-seg.pt', ROOT / 'outputs/evaluation/vietnam-seg-100-large')
