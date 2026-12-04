# -*- coding: utf-8 -*-
"""
Exporta models/best.pt (YOLOv8) para ONNX (models/best.onnx).

Uso (a partir de src/python):
    python export_onnx.py
    python export_onnx.py --weights ../../models/best.pt --imgsz 640
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO


def find_project_root() -> Path:
    """Raiz do projeto = pasta acima de src/ (este arquivo vive em src/python/)."""
    return Path(__file__).resolve().parent.parent.parent


def main() -> None:
    root = find_project_root()
    parser = argparse.ArgumentParser(description="Exporta YOLOv8 .pt → .onnx")
    parser.add_argument(
        "--weights",
        type=Path,
        default=root / "models" / "best.pt",
        help="Checkpoint PyTorch (.pt)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Tamanho de entrada do export")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset")
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "models" / "best.onnx",
        help="Caminho de saída .onnx",
    )
    args = parser.parse_args()

    weights = args.weights.resolve()
    if not weights.is_file():
        raise SystemExit(
            f"Weights não encontrados: {weights}\n"
            "Treine antes com: python train_yolo.py"
        )

    print(f"Carregando: {weights}")
    model = YOLO(str(weights))
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=True,
        dynamic=False,
    )

    # Ultralytics grava ao lado do .pt ou devolve o path; copia para --out se preciso
    exported_path = Path(str(exported))
    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if exported_path.resolve() != out_path:
        if exported_path.is_file():
            shutil.copy2(exported_path, out_path)
        else:
            sibling = weights.with_suffix(".onnx")
            if sibling.is_file():
                shutil.copy2(sibling, out_path)
            else:
                raise SystemExit(f"Export ONNX não encontrado: {exported_path}")

    print(f"ONNX salvo em: {out_path}")
    print("Pronto para inferência C++ (OpenCV DNN).")


if __name__ == "__main__":
    main()
