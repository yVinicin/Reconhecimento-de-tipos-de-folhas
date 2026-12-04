# -*- coding: utf-8 -*-
"""
Mapeamento fixo pasta de origem → class_id YOLO (0..5).

Ordem alinhada ao enunciado:
  Folhado, Araçá, Quaresmeira, Pessegueiro, Coleus, Uva_do_mato
"""

from __future__ import annotations

# Nomes canônicos (índice = class_id) — data.yaml e C++
CLASS_NAMES: list[str] = [
    "Folhado",
    "Araçá",
    "Quaresmeira",
    "Pessegueiro",
    "Coleus",
    "Uva_do_mato",
]

# Pasta em dataset/imagens para treino/ → class_id
FOLDER_TO_CLASS_ID: dict[str, int] = {
    "Folhado": 0,
    "Araçá": 1,
    "Quaresmeira": 2,
    "Pessegueiro": 3,
    "Coleus": 4,
    "Uva do mato": 5,  # pasta com espaços; YOLO usa underscore
}

IMAGE_EXTENSIONS: set[str] = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
