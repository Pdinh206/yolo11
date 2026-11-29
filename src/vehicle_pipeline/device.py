# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Lê Viễn Bằng, Nguyễn Thành Long, Đinh Hữu Phúc
# Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và mục Giấy phép trong README.
"""Pick an inference device: --device auto -> CUDA, then Apple MPS, then CPU."""


def resolve_device(name):
    if name != 'auto':
        return name
    import torch
    if torch.cuda.is_available():
        return '0'
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'
