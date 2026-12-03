# -*- coding: utf-8 -*-
"""
Treina YOLOv8s (Ultralytics) no dataset gerado por generate_yolo_dataset.py.

Uso:
    pip install ultralytics
    python train_yolo.py
    python train_yolo.py --epochs 100 --imgsz 640 --batch 16 --device 0
    python train_yolo.py --model yolov8n.pt   # override se quiser nano

Defaults: 100 épocas, early stopping (--patience 25) e augs mais fortes
adequadas a crops de folha única (rótulos YOLO centrados / quase full-frame).

Ao final, copia o melhor checkpoint para models/best.pt
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def find_project_root() -> Path:
    """Raiz do projeto = pasta acima de src/ (este arquivo vive em src/python/)."""
    return Path(__file__).resolve().parent.parent.parent


def main() -> None:
    root = find_project_root()
    parser = argparse.ArgumentParser(description="Treina YOLOv8s nas 6 espécies de folhas.")
    parser.add_argument(
        "--data",
        type=Path,
        default=root / "dataset" / "data.yaml",
        help="Caminho para data.yaml",
    )
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Checkpoint base Ultralytics")
    parser.add_argument("--epochs", type=int, default=100, help="Épocas de treino (default 100)")
    parser.add_argument(
        "--patience",
        type=int,
        default=25,
        help="Early stopping: épocas sem melhora no fitness (default 25)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Tamanho de entrada")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Dispositivo: '' (auto), 'cpu', '0' (GPU), etc.",
    )
    parser.add_argument("--project", type=Path, default=root / "runs" / "detect", help="Pasta de runs")
    parser.add_argument("--name", type=str, default="folhas_yolov8s", help="Nome do experimento")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Só valida caminhos / importa ultralytics, sem treinar",
    )
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    if not data_yaml.is_file():
        raise SystemExit(
            f"data.yaml não encontrado: {data_yaml}\n"
            "Execute antes: python generate_yolo_dataset.py --clean"
        )

    train_imgs = data_yaml.parent / "images" / "train"
    n_train = len(list(train_imgs.glob("*"))) if train_imgs.is_dir() else 0
    print(f"data.yaml : {data_yaml}")
    print(f"imagens train: {n_train}")
    if n_train < 6:
        raise SystemExit("Poucas imagens de treino — regenere o dataset.")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Pacote ultralytics não instalado.\n"
            "  pip install ultralytics\n"
            f"Detalhe: {exc}"
        ) from exc

    if args.dry_run:
        print("[dry-run] Ultralytics OK — abortando antes do treino.")
        print(
            f"[dry-run] defaults → epochs={args.epochs} patience={args.patience} "
            f"imgsz={args.imgsz} batch={args.batch}"
        )
        return

    model = YOLO(args.model)
    # Augs: crops de folha única com bbox quase full-frame — rotação/HSV/flips
    # ajudam; mosaic moderado (0.8) evita over-mosaic sem quebrar labels YOLO.
    train_kwargs = dict(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        # geometric / flip
        degrees=20.0,
        flipud=0.5,
        fliplr=0.5,
        # color
        hsv_h=0.02,
        hsv_s=0.8,
        hsv_v=0.5,
        # composition (Ultralytics ajusta boxes automaticamente)
        mosaic=0.8,
    )
    if args.device:
        train_kwargs["device"] = args.device

    print(
        f"Iniciando treino ({args.model}) — epochs={args.epochs}, "
        f"patience={args.patience}, mosaic=0.8, degrees=20…"
    )
    results = model.train(**train_kwargs)

    # Caminho típico: runs/detect/folhas_yolov8s/weights/best.pt
    save_dir = Path(getattr(results, "save_dir", args.project / args.name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        # Fallback: último run com esse nome
        alt = args.project / args.name / "weights" / "best.pt"
        best_pt = alt if alt.is_file() else best_pt

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / "best.pt"
    if best_pt.is_file():
        shutil.copy2(best_pt, dest)
        print(f"best.pt copiado para: {dest}")
    else:
        print(f"[aviso] best.pt não encontrado em {best_pt}")
        print("Procure em runs/detect/*/weights/best.pt e copie para models/best.pt")


if __name__ == "__main__":
    main()
