# -*- coding: utf-8 -*-
"""
Gera dataset YOLO a partir dos crops por espécie.

Para cada imagem de crop, cria um .txt com uma anotação cobrindo quase
toda a imagem (folha já recortada):

    class_id  cx  cy  w  h   (normalizado 0–1)
    ex.:      0   0.5 0.5 0.98 0.98

Ao copiar, pixels de fundo quase branco (legado) viram cinza Ultralytics
letterbox (114,114,114), alinhado ao pad do crop C++ na inferência.

Também faz split train/val, copia imagens para dataset/images/{train,val}
e gera data.yaml na raiz de dataset/.

Uso (a partir de src/python):
    python generate_yolo_dataset.py
    python generate_yolo_dataset.py --src "../../dataset/imagens para treino" --out ../../dataset --val-ratio 0.2
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from classes import CLASS_NAMES, FOLDER_TO_CLASS_ID, IMAGE_EXTENSIONS

# Bbox YOLO: centro (0.5, 0.5), quase a imagem inteira (0.98 evita clip nas bordas)
DEFAULT_BBOX = (0.5, 0.5, 0.98, 0.98)

# Ultralytics letterbox fill (mesmo valor do C++ cropQuadradoFolha / letterbox)
LETTERBOX_PAD_BGR = (114, 114, 114)


def find_project_root() -> Path:
    """Raiz do projeto = pasta acima de src/ (este arquivo vive em src/python/)."""
    return Path(__file__).resolve().parent.parent.parent


def collect_samples(src_root: Path) -> list[tuple[Path, int]]:
    """
    Percorre pastas de espécie e retorna lista (caminho_imagem, class_id).
    Pastas desconhecidas ou _unlabeled são ignoradas com aviso.
    """
    samples: list[tuple[Path, int]] = []
    if not src_root.is_dir():
        raise FileNotFoundError(f"Pasta de origem não encontrada: {src_root}")

    for folder in sorted(src_root.iterdir()):
        if not folder.is_dir():
            continue
        name = folder.name
        if name not in FOLDER_TO_CLASS_ID:
            print(f"[aviso] Pasta ignorada (sem class_id): {name}")
            continue
        class_id = FOLDER_TO_CLASS_ID[name]
        for img_path in sorted(folder.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if not img_path.is_file():
                continue
            samples.append((img_path, class_id))
    return samples


def safe_stem(path: Path, class_id: int, index: int) -> str:
    """
    Nome único e ASCII-friendly para arquivo no dataset YOLO.
    Evita colisões entre pastas e caracteres problemáticos.
    """
    # Mantém extensão original; limpa espaços do stem
    clean = "".join(c if c.isalnum() or c in "-_" else "_" for c in path.stem)
    return f"{CLASS_NAMES[class_id]}_{index:04d}_{clean}"


def write_label(label_path: Path, class_id: int, bbox: tuple[float, float, float, float]) -> None:
    """Escreve uma linha YOLO: class_id cx cy w h."""
    cx, cy, w, h = bbox
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n", encoding="utf-8")


def copy_crop_with_letterbox_pad(src_img: Path, dst_img: Path, white_thresh: int = 248) -> None:
    """
    Copia o crop; fundo quase branco (B,G,R >= white_thresh) → cinza 114.
    Se a leitura falhar, faz copy2 sem alteração.
    """
    bgr = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
    if bgr is None:
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, dst_img)
        return
    white = (
        (bgr[:, :, 0] >= white_thresh)
        & (bgr[:, :, 1] >= white_thresh)
        & (bgr[:, :, 2] >= white_thresh)
    )
    if np.any(white):
        bgr = bgr.copy()
        bgr[white] = LETTERBOX_PAD_BGR
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_img), bgr)


def write_data_yaml(dataset_root: Path) -> Path:
    """Gera data.yaml apontando para train/val relativos à pasta dataset/."""
    yaml_path = dataset_root / "data.yaml"
    names_block = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    # path absoluto facilita o Ultralytics achar as pastas em qualquer cwd
    content = f"""# Dataset YOLO — folhas (6 espécies)
# Gerado por python/generate_yolo_dataset.py

path: {dataset_root.as_posix()}
train: images/train
val: images/val

nc: {len(CLASS_NAMES)}
names:
{names_block}
"""
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def prepare_split_dirs(dataset_root: Path, clean: bool) -> None:
    """Cria (e opcionalmente limpa) images/labels train e val."""
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            d = dataset_root / kind / split
            if clean and d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


def main() -> None:
    root = find_project_root()
    parser = argparse.ArgumentParser(
        description="Gera labels YOLO + split train/val a partir dos crops por espécie."
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=root / "dataset" / "imagens para treino",
        help="Pasta com subpastas por espécie",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "dataset",
        help="Destino do dataset YOLO",
    )
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Fração de validação (0–1)")
    parser.add_argument("--seed", type=int, default=42, help="Semente do split aleatório")
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("CX", "CY", "W", "H"),
        default=list(DEFAULT_BBOX),
        help="Bbox normalizado YOLO (padrão: 0.5 0.5 0.98 0.98)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Apaga images/labels train/val antes de regenerar",
    )
    args = parser.parse_args()

    src_root: Path = args.src.resolve()
    out_root: Path = args.out.resolve()
    bbox = tuple(float(x) for x in args.bbox)

    print(f"Origem : {src_root}")
    print(f"Destino: {out_root}")
    print(f"Bbox   : class_id {' '.join(f'{v:.2f}' for v in bbox)}  (cx cy w h)")
    print("Classes:")
    for folder, cid in sorted(FOLDER_TO_CLASS_ID.items(), key=lambda x: x[1]):
        print(f"  {cid}: {CLASS_NAMES[cid]}  <- pasta '{folder}'")

    samples = collect_samples(src_root)
    if not samples:
        raise SystemExit("Nenhuma imagem encontrada nas pastas de espécie.")

    # Contagem por classe
    counts: dict[int, int] = {i: 0 for i in range(len(CLASS_NAMES))}
    for _, cid in samples:
        counts[cid] += 1
    print("\nContagem por classe:")
    for cid, n in counts.items():
        print(f"  [{cid}] {CLASS_NAMES[cid]}: {n}")
    print(f"  Total: {len(samples)}")

    # Split estratificado simples por classe
    rng = random.Random(args.seed)
    by_class: dict[int, list[Path]] = {i: [] for i in range(len(CLASS_NAMES))}
    for path, cid in samples:
        by_class[cid].append(path)

    train_items: list[tuple[Path, int]] = []
    val_items: list[tuple[Path, int]] = []
    for cid, paths in by_class.items():
        paths = list(paths)
        rng.shuffle(paths)
        n_val = max(1, int(round(len(paths) * args.val_ratio))) if len(paths) > 1 else 0
        # Garante pelo menos 1 em train se houver 2+ imagens
        if len(paths) > 1 and n_val >= len(paths):
            n_val = len(paths) - 1
        val_paths = paths[:n_val]
        train_paths = paths[n_val:]
        train_items.extend((p, cid) for p in train_paths)
        val_items.extend((p, cid) for p in val_paths)

    prepare_split_dirs(out_root, clean=args.clean)

    def copy_and_label(items: list[tuple[Path, int]], split: str) -> int:
        n = 0
        for idx, (src_img, cid) in enumerate(items):
            stem = safe_stem(src_img, cid, idx)
            dst_img = out_root / "images" / split / f"{stem}{src_img.suffix.lower()}"
            dst_lbl = out_root / "labels" / split / f"{stem}.txt"
            copy_crop_with_letterbox_pad(src_img, dst_img)
            write_label(dst_lbl, cid, bbox)
            n += 1
        return n

    n_train = copy_and_label(train_items, "train")
    n_val = copy_and_label(val_items, "val")
    yaml_path = write_data_yaml(out_root)

    print(f"\nSplit (val_ratio={args.val_ratio}, seed={args.seed}):")
    print(f"  train: {n_train} imagens + labels")
    print(f"  val  : {n_val} imagens + labels")
    print(f"data.yaml: {yaml_path}")
    print("Concluído.")


if __name__ == "__main__":
    main()
