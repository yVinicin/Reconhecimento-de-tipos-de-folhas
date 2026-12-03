# Reconhecimento de tipos de folhas

> Pipeline YOLOv8s → ONNX → C++ (OpenCV DNN) para classificar 6 espécies de folhas, com recorte por borda em cenas multi-folha. Trabalho final da disciplina de Processamento de Imagens Digitais.

![Badge Language](https://img.shields.io/badge/Language-C%2B%2B%20%7C%20Python-00599C?logo=cplusplus&logoColor=white)
![Badge Topic](https://img.shields.io/badge/Topic-Leaf%20Recognition%20%2F%20YOLOv8-orange)
![Badge Academic](https://img.shields.io/badge/Type-Academic%20Project-blue)

## Sobre o Projeto

Este projeto reconhece **seis espécies** de folhas a partir de fotos:

| id | Classe        |
|----|---------------|
| 0  | Folhado       |
| 1  | Araçá         |
| 2  | Quaresmeira   |
| 3  | Pessegueiro   |
| 4  | Coleus        |
| 5  | Uva_do_mato   |

O treino usa **YOLOv8s** (Ultralytics, Python). O peso é exportado para **ONNX** e a inferência roda em **C++** com OpenCV `cv::dnn` (`detectar_folhas.exe`).

### Como o fluxo funciona?

1. **Treino (Python):** crops em `dataset/imagens para treino/` → labels YOLO → treino YOLOv8s → `models/best.pt` → export → `models/best.onnx`.
2. **Inferência (C++):** carrega a imagem (CLI ou diálogo Windows).
3. **Segmentação:** binarização conservadora + componentes conexos + separação de folhas coladas (DT / watershed) + fronteira de Moore.
4. **Uma folha:** YOLO na imagem inteira.
5. **Várias folhas:** crop quadrado por folha → YOLO em cada crop → uma janela por vez; resultados em `saidas/`.

## Estrutura do Projeto

```bash
Trabalho 02 - Parte 2/
├── src/
│   ├── python/                 # Dataset YOLO, treino YOLOv8s, export ONNX
│   │   ├── generate_yolo_dataset.py
│   │   ├── train_yolo.py       # default: yolov8s.pt
│   │   ├── export_onnx.py
│   │   ├── classes.py
│   │   └── requirements.txt
│   ├── cpp/                    # Inferência OpenCV DNN + segmentação
│   │   ├── main.cpp
│   │   ├── folha_segmentacao.cpp / .hpp
│   │   ├── morfologia_matematica.cpp   # referência Parte 1 (Moore)
│   │   └── CMakeLists.txt
│   ├── opencv/                 # SDK OpenCV (sources no repo; build/ NÃO versionado)
│   ├── compilar.bat            # Build Windows (Ninja + MSVC)
│   └── detectar_folhas.exe     # Binário (após compilar; opcional no git)
├── dataset/
│   ├── imagens para treino/    # Crops por espécie (fonte)
│   ├── images/{train,val}/
│   ├── labels/{train,val}/
│   └── data.yaml
├── models/                     # best.pt / best.onnx (pesos treinados)
├── images/                     # Fotos multi-folha para teste
├── saidas/                     # Resultados anotados (únicos, sem overwrite)
├── runs/                       # Saídas Ultralytics (gitignored)
└── README.md
```

## Após o clone — o que vem e o que falta

Por causa do limite de 100 MB do GitHub, o `.gitignore` **não versiona** o OpenCV pré-compilado nem as DLLs grandes.

| Item | No clone? | Observação |
|------|-----------|------------|
| Código `src/python`, `src/cpp` | Sim | Treino + inferência |
| `dataset/` (crops + labels) | Sim* | *se foi commitado |
| `models/best.onnx` / `best.pt` | Sim* | *se foi commitado (~12 MB / ~6 MB) — dá para inferir sem retreinar |
| `images/` de teste | Sim* | *se foi commitado |
| `src/opencv/build/` (OpenCVConfig, libs, bins) | **Não** | Ignorado |
| `src/opencv_world*.dll` | **Não** | Ignorado; necessárias ao lado do `.exe` |
| `src/cpp/build/`, `*.pdb` | **Não** | Ignorado |
| `yolov8s.pt` base | **Não** | Baixado pelo Ultralytics no 1º treino |

**Resumo:** clone + `pip` ≈ dá para **treinar/exportar** em Python. Clone **sozinho não** roda a detecção C++ até instalar o OpenCV Windows pack em `src/opencv/build/` (e as DLLs).

## Como Executar

### 1. Treino e export ONNX (Python)

Na raiz do projeto:

```bat
cd src\python
pip install -r requirements.txt

python generate_yolo_dataset.py --clean
python train_yolo.py --imgsz 640 --batch 16 --device 0
python export_onnx.py
```

Defaults do `train_yolo.py`: **100 épocas**, early stopping `--patience 25`, augs mais fortes (rotação 20°, flipud/fliplr 0.5, HSV, mosaic 0.8).

- GPU (recomendado): `python train_yolo.py --device 0 --batch 16`
- GPU (explícito): `python train_yolo.py --epochs 100 --patience 25 --imgsz 640 --batch 16 --device 0`
- CPU: `python train_yolo.py --device cpu --batch 4`
- Checagem sem treinar: `python train_yolo.py --dry-run`

O treino grava em `runs/detect/folhas_yolov8s/` e copia o melhor peso para `models/best.pt`. O export gera `models/best.onnx`.

Se `models/best.onnx` já veio no clone, pode pular o treino e ir direto à inferência C++ (depois de configurar o OpenCV).

### 2. OpenCV no Windows (obrigatório para C++)

1. Baixe o **OpenCV Windows pack** (ex.: 4.14.x) em [opencv.org/releases](https://opencv.org/releases/).
2. Extraia e copie a pasta **`build`** para:

```text
src\opencv\build\
```

   Deve existir, entre outros:

```text
src\opencv\build\OpenCVConfig.cmake
src\opencv\build\x64\vc16\bin\opencv_worldXXXX.dll
```

3. (Opcional) Se o repositório trouxer `src/opencv/sources/`, isso é só código-fonte — **não substitui** o `build/` pré-compilado.

### 3. Compilar a inferência (C++)

Requisitos: Visual Studio (MSVC), CMake, Ninja + `src/opencv/build` como acima.

```bat
src\compilar.bat
```

Gera / atualiza `src\detectar_folhas.exe` e copia as DLLs OpenCV para `src\` (pasta do executável).

### 4. Rodar a detecção

```bat
cd src
detectar_folhas.exe ..\images\IMG_20230504_090748.bmp ..\models\best.onnx
```

- Sem argumentos (duplo clique): diálogo para escolher a imagem.
- Argumentos: `<imagem> [modelo.onnx] [conf] [nms] [saida.jpg] [--no-show]`
- Padrão de confiança: `0.30` (3º arg `[conf]` para override); modelo padrão: `..\models\best.onnx` (relativo ao `.exe`).
- Multi-folha: um crop por folha, YOLO por crop, janelas OpenCV em sequência; arquivos em `saidas\resultado_<stem>_folhaN_<timestamp>.jpg`.
- Uma folha: um resultado em `saidas\resultado_<stem>_<timestamp>.jpg`.
- `--no-show`: só salva, sem abrir janelas.
- Pad do crop quadrado / letterbox: cinza **114** (padrão Ultralytics), não branco.

## Notas

- O C++ **não retreina** o YOLO: usa o ONNX já exportado (`models/best.onnx`).
- Separação de folhas que se tocam usa distância transform + watershed (além do seguidor de Moore nas regiões).
- Crops de treino usam bbox YOLO `0.5 0.5 0.98 0.98` (folha já recortada). `generate_yolo_dataset.py` troca fundo branco legado por cinza 114 ao regenerar `dataset/images/` (regen + retrain quando for retreinar).
- Não faça commit de `src/opencv/build/`, `*.pdb` nem `opencv_world*.dll` — o GitHub rejeita arquivos &gt; 100 MB.
