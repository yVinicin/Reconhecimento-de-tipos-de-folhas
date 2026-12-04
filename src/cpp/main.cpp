/**
 * Inferência YOLOv8 (ONNX) com OpenCV DNN — reconhecimento de 6 espécies de folhas.
 *
 * Fluxo:
 *   1) Carrega imagem (CLI ou diálogo Windows)
 *   2) Segmenta folhas (binarização conservadora + Moore / Parte 1)
 *   3) 1 folha  → YOLO na imagem inteira (comportamento clássico)
 *   4) N folhas → crop quadrado por folha → YOLO em cada crop → mostra/salva
 *
 * Espécies (class_id):
 *   0 Folhado, 1 Araçá, 2 Quaresmeira, 3 Pessegueiro, 4 Coleus, 5 Uva_do_mato
 *
 * Uso:
 *   ./detectar_folhas <imagem> [modelo.onnx] [conf] [nms] [saida.jpg]
 *   ./detectar_folhas          → diálogo Windows para escolher a imagem
 *   ./detectar_folhas ... --no-show  → salva sem abrir janelas
 *
 * Exibição: uma janela OpenCV por vez (imshow); a próxima só após fechar a atual.
 */

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// API de segmentação (implementada em folha_segmentacao.cpp)
struct FolhaRegiao {
    cv::Mat mask;                       // CV_8UC1, 0/255, tamanho da imagem
    std::vector<cv::Point> fronteira;   // cadeia Moore (coords na imagem)
    cv::Rect bbox;
    int area = 0;
};

inline cv::Scalar letterboxPadBgr() { return cv::Scalar(114, 114, 114); }

std::vector<FolhaRegiao> segmentarFolhas(const cv::Mat& bgr);

cv::Mat cropQuadradoFolha(const cv::Mat& bgr,
                          const FolhaRegiao& folha,
                          int margem = 12,
                          const cv::Scalar& fundo = letterboxPadBgr(),
                          bool usarMascara = true);

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#endif

namespace fs = std::filesystem;

namespace {

const std::vector<std::string> CLASS_NAMES = {
    "Folhado",
    "Araca",
    "Quaresmeira",
    "Pessegueiro",
    "Coleus",
    "Uva_do_mato"
};

const int INPUT_WIDTH  = 640;
const int INPUT_HEIGHT = 640;

struct Detection {
    cv::Rect box;
    float confidence = 0.f;
    int classId = -1;
};

cv::Mat letterbox(const cv::Mat& src,
                  float& scale,
                  int& padLeft,
                  int& padTop)
{
    const int w = src.cols;
    const int h = src.rows;
    scale = std::min(static_cast<float>(INPUT_WIDTH) / w,
                     static_cast<float>(INPUT_HEIGHT) / h);
    const int newW = static_cast<int>(std::round(w * scale));
    const int newH = static_cast<int>(std::round(h * scale));

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(newW, newH));

    padLeft = (INPUT_WIDTH  - newW) / 2;
    padTop  = (INPUT_HEIGHT - newH) / 2;
    const int padRight  = INPUT_WIDTH  - newW - padLeft;
    const int padBottom = INPUT_HEIGHT - newH - padTop;

    cv::Mat out;
    cv::copyMakeBorder(resized, out, padTop, padBottom, padLeft, padRight,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return out;
}

std::vector<Detection> parseYoloV8Output(const cv::Mat& raw,
                                         float confThreshold,
                                         float nmsThreshold,
                                         float scale,
                                         int padLeft,
                                         int padTop,
                                         int origW,
                                         int origH)
{
    const int nc = static_cast<int>(CLASS_NAMES.size());
    const int attrs = 4 + nc;

    cv::Mat predictions;

    CV_Assert(raw.dims == 2 || raw.dims == 3);

    if (raw.dims == 3) {
        const int d1 = raw.size[1];
        const int d2 = raw.size[2];
        cv::Mat plane(d1, d2, raw.type(), const_cast<uchar*>(raw.ptr<uchar>(0)));

        if (d1 == attrs) {
            cv::transpose(plane, predictions);
        } else if (d2 == attrs) {
            predictions = plane;
        } else if (d1 < d2) {
            cv::transpose(plane, predictions);
            std::cerr << "[aviso] Layout de saída inesperado ["
                      << raw.size[0] << "," << d1 << "," << d2
                      << "] — usando heurística.\n";
        } else {
            predictions = plane;
            std::cerr << "[aviso] Layout de saída inesperado ["
                      << raw.size[0] << "," << d1 << "," << d2
                      << "] — usando heurística.\n";
        }
    } else {
        if (raw.rows == attrs) {
            cv::transpose(raw, predictions);
        } else if (raw.cols == attrs) {
            predictions = raw;
        } else if (raw.rows < raw.cols) {
            cv::transpose(raw, predictions);
        } else {
            predictions = raw;
        }
    }

    cv::Mat preds;
    predictions.convertTo(preds, CV_32F);
    if (!preds.isContinuous()) {
        preds = preds.clone();
    }

    const int numPreds = preds.rows;
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;

    for (int i = 0; i < numPreds; ++i) {
        const float* row = preds.ptr<float>(i);

        float bestScore = 0.f;
        int bestCls = -1;
        for (int c = 0; c < nc; ++c) {
            const float s = row[4 + c];
            if (s > bestScore) {
                bestScore = s;
                bestCls = c;
            }
        }
        if (bestScore < confThreshold || bestCls < 0) {
            continue;
        }

        const float cx = row[0];
        const float cy = row[1];
        const float bw = row[2];
        const float bh = row[3];

        float x = (cx - bw * 0.5f - static_cast<float>(padLeft)) / scale;
        float y = (cy - bh * 0.5f - static_cast<float>(padTop))  / scale;
        float w = bw / scale;
        float h = bh / scale;

        int left   = std::max(0, static_cast<int>(std::floor(x)));
        int top    = std::max(0, static_cast<int>(std::floor(y)));
        int width  = static_cast<int>(std::ceil(w));
        int height = static_cast<int>(std::ceil(h));
        if (left + width > origW)  width  = origW - left;
        if (top  + height > origH) height = origH - top;
        if (width <= 0 || height <= 0) {
            continue;
        }

        boxes.emplace_back(left, top, width, height);
        scores.push_back(bestScore);
        classIds.push_back(bestCls);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, confThreshold, nmsThreshold, keep);

    std::vector<Detection> dets;
    dets.reserve(keep.size());
    for (int idx : keep) {
        Detection d;
        d.box = boxes[idx];
        d.confidence = scores[idx];
        d.classId = classIds[idx];
        dets.push_back(d);
    }
    return dets;
}

void drawDetections(cv::Mat& image, const std::vector<Detection>& dets)
{
    static const cv::Scalar COLORS[] = {
        {0, 200, 0},
        {0, 140, 255},
        {255, 100, 0},
        {200, 0, 200},
        {0, 220, 220},
        {80, 80, 255}
    };

    for (const auto& d : dets) {
        const cv::Scalar color = COLORS[d.classId % 6];
        cv::rectangle(image, d.box, color, 2);

        const std::string label = CLASS_NAMES[d.classId]
            + " " + cv::format("%.2f", d.confidence);

        int baseline = 0;
        const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                           0.55, 1, &baseline);
        const int yText = std::max(d.box.y, ts.height + 4);
        cv::rectangle(image,
                      cv::Point(d.box.x, yText - ts.height - 4),
                      cv::Point(d.box.x + ts.width + 4, yText + baseline - 2),
                      color, cv::FILLED);
        cv::putText(image, label, cv::Point(d.box.x + 2, yText - 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 1);
    }
}

void drawSemDeteccao(cv::Mat& image)
{
    const std::string label = "Sem deteccao";
    int baseline = 0;
    const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                       0.8, 2, &baseline);
    const int x = std::max(8, (image.cols - ts.width) / 2);
    const int y = std::max(ts.height + 8, 32);
    cv::rectangle(image,
                  cv::Point(x - 6, y - ts.height - 6),
                  cv::Point(x + ts.width + 6, y + baseline + 4),
                  cv::Scalar(0, 0, 200), cv::FILLED);
    cv::putText(image, label, cv::Point(x, y),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);
}

void annotateLeafResult(cv::Mat& image, const std::vector<Detection>& dets)
{
    if (dets.empty()) {
        drawSemDeteccao(image);
    } else {
        drawDetections(image, dets);
    }
}

// Após NMS, mantém só a detecção de maior confiança (um rótulo por folha). 
std::vector<Detection> keepBestDetection(std::vector<Detection> dets)
{
    if (dets.size() <= 1) {
        return dets;
    }
    const auto best = std::max_element(
        dets.begin(), dets.end(),
        [](const Detection& a, const Detection& b) {
            return a.confidence < b.confidence;
        });
    return {*best};
}

// Região de Interesse sem pad 114/branco legado, inferência no recorte apertado melhora o score. 
cv::Rect contentRoiNonPad(const cv::Mat& bgr, int margin = 12)
{
    if (bgr.empty()) {
        return {};
    }
    CV_Assert(bgr.type() == CV_8UC3);
    std::vector<cv::Mat> ch;
    cv::split(bgr, ch);
    cv::Mat d0, d1, d2, maxDiff;
    cv::absdiff(ch[0], 114, d0);
    cv::absdiff(ch[1], 114, d1);
    cv::absdiff(ch[2], 114, d2);
    cv::max(d0, d1, maxDiff);
    cv::max(maxDiff, d2, maxDiff);
    cv::Mat nearPad114 = maxDiff <= 12;
    cv::Mat nearWhite =
        (ch[0] >= 248) & (ch[1] >= 248) & (ch[2] >= 248);
    cv::Mat isPad;
    cv::bitwise_or(nearPad114, nearWhite, isPad);
    cv::Mat mask;
    cv::bitwise_not(isPad, mask);

    std::vector<cv::Point> pts;
    cv::findNonZero(mask, pts);
    if (pts.size() < 50) {
        return cv::Rect(0, 0, bgr.cols, bgr.rows);
    }
    cv::Rect r = cv::boundingRect(pts);
    r.x = std::max(0, r.x - margin);
    r.y = std::max(0, r.y - margin);
    r.width = std::min(bgr.cols - r.x, r.width + 2 * margin);
    r.height = std::min(bgr.rows - r.y, r.height + 2 * margin);
    if (r.width < 8 || r.height < 8) {
        return cv::Rect(0, 0, bgr.cols, bgr.rows);
    }
    return r;
}

std::vector<Detection> inferYoloRaw(cv::dnn::Net& net,
                                    const cv::Mat& image,
                                    float confThresh,
                                    float nmsThresh)
{
    float scale = 1.f;
    int padLeft = 0, padTop = 0;
    cv::Mat inputImg = letterbox(image, scale, padLeft, padTop);
    cv::Mat blob = cv::dnn::blobFromImage(
        inputImg,
        1.0 / 255.0,
        cv::Size(INPUT_WIDTH, INPUT_HEIGHT),
        cv::Scalar(),
        true,
        false
    );
    net.setInput(blob);
    cv::Mat output;
    net.forward(output);
    return keepBestDetection(parseYoloV8Output(
        output, confThresh, nmsThresh, scale, padLeft, padTop,
        image.cols, image.rows));
}

std::vector<Detection> inferYolo(cv::dnn::Net& net,
                                 const cv::Mat& image,
                                 float confThresh,
                                 float nmsThresh)
{
    // Preferência: Região de Interesse sem pad (crops alongados); fallback = imagem inteira
    const cv::Rect roi = contentRoiNonPad(image);
    const bool useRoi = (roi.width > 0 && roi.height > 0) &&
        (roi.width * roi.height < image.cols * image.rows * 0.92);

    if (useRoi) {
        cv::Mat tight = image(roi).clone();
        auto dets = inferYoloRaw(net, tight, confThresh, nmsThresh);
        for (auto& d : dets) {
            d.box.x += roi.x;
            d.box.y += roi.y;
            d.box &= cv::Rect(0, 0, image.cols, image.rows);
        }
        if (!dets.empty()) {
            return dets;
        }
    }

    return inferYoloRaw(net, image, confThresh, nmsThresh);
}

void setupConsoleUtf8()
{
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

void printUsage(const char* argv0)
{
    std::cout
        << "\nUso:\n  " << argv0
        << " <imagem> [modelo.onnx] [conf] [nms] [saida.jpg] [--no-show]\n"
        << "  (sem args = dialogo para escolher a imagem)\n"
        << "  --no-show = apenas salvar, sem janelas\n\n";
}

void printBanner()
{
    std::cout
        << "\n"
        << "========================================\n"
        << "  detectar_folhas  —  YOLOv8 / OpenCV\n"
        << "========================================\n\n";
}

void printSection(const char* title)
{
    std::cout << "--- " << title << " ---\n";
}

std::string pickImageDialog()
{
#ifdef _WIN32
    char fileBuf[MAX_PATH] = {0};
    OPENFILENAMEA ofn;
    ZeroMemory(&ofn, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = nullptr;
    ofn.lpstrFile = fileBuf;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrFilter =
        "Imagens\0*.bmp;*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.webp\0"
        "Todos os arquivos\0*.*\0";
    ofn.nFilterIndex = 1;
    ofn.lpstrTitle = "Selecionar imagem para deteccao de folhas";
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_HIDEREADONLY;
    if (GetOpenFileNameA(&ofn) == TRUE) {
        return std::string(fileBuf);
    }
#endif
    return {};
}

void pauseIfInteractive(bool interactive)
{
    if (!interactive) {
        return;
    }
#ifdef _WIN32
    std::cout << "\n";
    std::system("pause");
#else
    std::cout << "\nPressione Enter para sair...";
    std::cin.get();
#endif
}

fs::path executableDir(const char* argv0)
{
#ifdef _WIN32
    char modulePath[MAX_PATH] = {0};
    const DWORD n = GetModuleFileNameA(nullptr, modulePath, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        return fs::path(modulePath).parent_path();
    }
#endif
    fs::path p(argv0 ? argv0 : "");
    if (!p.empty()) {
        std::error_code ec;
        p = fs::absolute(p, ec);
        if (!ec && p.has_parent_path()) {
            return p.parent_path();
        }
    }
    return fs::current_path();
}

std::string pathFromExe(const fs::path& exeDir, const fs::path& relative)
{
    std::error_code ec;
    fs::path joined = exeDir / relative;
    fs::path canon = fs::weakly_canonical(joined, ec);
    return (ec ? joined : canon).string();
}

std::string safeStem(const fs::path& imagePath)
{
    std::string stem = imagePath.stem().string();
    std::string out;
    out.reserve(stem.size());
    for (unsigned char ch : stem) {
        if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
            (ch >= '0' && ch <= '9') || ch == '-' || ch == '_') {
            out.push_back(static_cast<char>(ch));
        } else if (ch == ' ' || ch == '.') {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        out = "imagem";
    }
    if (out.size() > 40) {
        out.resize(40);
    }
    return out;
}

std::string timestampNow()
{
    using clock = std::chrono::system_clock;
    const std::time_t t = clock::to_time_t(clock::now());
    std::tm tmLocal{};
#ifdef _WIN32
    localtime_s(&tmLocal, &t);
#else
    localtime_r(&t, &tmLocal);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tmLocal, "%Y%m%d_%H%M%S");
    return oss.str();
}

// saidas/resultado_<stem>[_folhaN]_<YYYYMMDD_HHMMSS>.jpg relativo ao .exe 
std::string defaultOutputPath(const fs::path& exeDir,
                              const std::string& imagePath,
                              int folhaIdx = -1)
{
    std::ostringstream name;
    name << "resultado_" << safeStem(imagePath);
    if (folhaIdx >= 0) {
        name << "_folha" << folhaIdx;
    }
    name << "_" << timestampNow() << ".jpg";
    return pathFromExe(exeDir, fs::path("..") / "saidas" / name.str());
}

bool saveImage(const std::string& outPath, const cv::Mat& image)
{
    try {
        const fs::path outFs(outPath);
        if (outFs.has_parent_path() && !outFs.parent_path().empty()) {
            fs::create_directories(outFs.parent_path());
        }
    } catch (const fs::filesystem_error& e) {
        std::cerr << "  Aviso ao criar pasta: " << e.what() << "\n";
    }
    if (!cv::imwrite(outPath, image)) {
        std::cerr << "  Erro ao salvar: " << outPath << "\n";
        return false;
    }
    return true;
}

// Exibe a imagem (lado maior → 960 px) e bloqueia até fechar a janela; arquivo salvo intacto. 
void showResultBlocking(const std::string& title, const cv::Mat& image)
{
    if (image.empty()) {
        return;
    }
    constexpr int kDisplayLongSide = 960;
    const int longSide = std::max(image.cols, image.rows);
    const double scale = (longSide > 0)
        ? (static_cast<double>(kDisplayLongSide) / static_cast<double>(longSide))
        : 1.0;

    cv::Mat view;
    if (std::abs(scale - 1.0) > 0.01) {
        const int interp = (scale > 1.0) ? cv::INTER_LINEAR : cv::INTER_AREA;
        cv::resize(image, view, cv::Size(), scale, scale, interp);
    } else {
        view = image;
    }

    const std::string win = title.empty() ? "resultado" : title;
    cv::namedWindow(win, cv::WINDOW_NORMAL);
    cv::resizeWindow(win, view.cols, view.rows);
#ifdef _WIN32
    {
        const int screenW = GetSystemMetrics(SM_CXSCREEN);
        const int screenH = GetSystemMetrics(SM_CYSCREEN);
        const int x = std::max(0, (screenW - view.cols) / 2);
        const int y = std::max(0, (screenH - view.rows) / 2);
        cv::moveWindow(win, x, y);
    }
#endif
    cv::imshow(win, view);
    std::cout << "  tela    : " << view.cols << "x" << view.rows
              << " (exibicao; original " << image.cols << "x" << image.rows
              << ") — feche a janela (ou tecla) para continuar\n";
    for (;;) {
        const int key = cv::waitKey(30);
        bool closed = false;
        try {
            closed = (cv::getWindowProperty(win, cv::WND_PROP_VISIBLE) < 1.0);
        } catch (const cv::Exception&) {
            closed = true;
        }
        if (closed || key >= 0) {
            break;
        }
    }
    try {
        cv::destroyWindow(win);
    } catch (const cv::Exception&) {
    }
    cv::waitKey(1);
}
void printDetections(const std::vector<Detection>& dets)
{
    std::cout << "  total   : " << dets.size() << "\n";
    if (dets.empty()) {
        std::cout << "  (nenhuma caixa acima do limiar)\n";
    }
    for (size_t i = 0; i < dets.size(); ++i) {
        const auto& d = dets[i];
        const std::string& name =
            (d.classId >= 0 && d.classId < static_cast<int>(CLASS_NAMES.size()))
                ? CLASS_NAMES[d.classId]
                : "?";
        std::cout << "  [" << i << "] " << name
                  << "   conf=" << cv::format("%.3f", d.confidence)
                  << "   box=(" << d.box.x << ", " << d.box.y
                  << ", " << d.box.width << ", " << d.box.height << ")\n";
    }
}

}

int main(int argc, char** argv)
{
    setupConsoleUtf8();

    bool showWindows = true;
    std::vector<std::string> posArgs;
    posArgs.reserve(static_cast<size_t>(std::max(0, argc - 1)));
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-show") {
            showWindows = false;
            continue;
        }
        posArgs.push_back(a);
    }

    const bool interactive = posArgs.empty();
    const fs::path exeDir = executableDir(argv[0]);
    std::string imagePath;

    printBanner();

    if (interactive) {
        std::cout << "Selecione uma imagem no dialogo...\n\n";
        imagePath = pickImageDialog();
        if (imagePath.empty()) {
            std::cerr << "Nenhuma imagem selecionada.\n";
            printUsage(argv[0]);
            pauseIfInteractive(true);
            return 1;
        }
    } else {
        imagePath = posArgs[0];
    }

    const std::string modelPath = (posArgs.size() >= 2)
        ? posArgs[1]
        : pathFromExe(exeDir, fs::path("..") / "models" / "best.onnx");
    // Default 0.30 (override no 3º arg); Região de Interesse apertado cobre crops com pad
    const float confThresh = (posArgs.size() >= 3) ? std::stof(posArgs[2]) : 0.30f;
    const float nmsThresh  = (posArgs.size() >= 4) ? std::stof(posArgs[3]) : 0.45f;
    std::string outPathOverride = (posArgs.size() >= 5) ? posArgs[4] : "";

    printSection("Imagem");
    cv::Mat image = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "  Erro: nao foi possivel ler:\n  " << imagePath << "\n";
        if (!interactive) {
            printUsage(argv[0]);
        }
        pauseIfInteractive(interactive);
        return 1;
    }
    std::cout << "  arquivo : " << imagePath << "\n"
              << "  tamanho : " << image.cols << " x " << image.rows << " px\n\n";

    printSection("Modelo");
    std::cout << "  onnx    : " << modelPath << "\n"
              << "  conf    : " << confThresh << "\n"
              << "  nms iou : " << nmsThresh << "\n\n";

    cv::dnn::Net net;
    try {
        net = cv::dnn::readNetFromONNX(modelPath);
    } catch (const cv::Exception& e) {
        std::cerr << "  Erro ao carregar ONNX:\n  " << e.what() << "\n";
        pauseIfInteractive(interactive);
        return 1;
    }
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    // Segmentação: 1 folha → cena inteira; N → crop por folha
    printSection("Segmentacao");
    const auto folhas = segmentarFolhas(image);
    const int nFolhas = static_cast<int>(folhas.size());
    std::cout << "  folhas  : " << nFolhas
              << "  (Moore + segmentacao conservadora)\n";
    for (int i = 0; i < nFolhas; ++i) {
        std::cout << "  [" << (i + 1) << "] area=" << folhas[i].area
                  << "  bbox=(" << folhas[i].bbox.x << "," << folhas[i].bbox.y
                  << "," << folhas[i].bbox.width << "," << folhas[i].bbox.height
                  << ")  fronteira=" << folhas[i].fronteira.size() << " pts\n";
    }
    std::cout << "\n";

    const bool multi = (nFolhas > 1);

    if (!multi) {
        // Uma folha (ou nenhuma): YOLO na imagem inteira
        printSection("Modo");
        std::cout << "  unica folha / cena unica → YOLO na imagem completa\n\n";

        auto dets = inferYolo(net, image, confThresh, nmsThresh);

        printSection("Deteccoes");
        printDetections(dets);
        std::cout << "\n";

        printSection("Saida");
        cv::Mat annotated = image.clone();
        annotateLeafResult(annotated, dets);

        const std::string outPath = outPathOverride.empty()
            ? defaultOutputPath(exeDir, imagePath)
            : outPathOverride;
        if (!saveImage(outPath, annotated)) {
            pauseIfInteractive(interactive);
            return 1;
        }
        std::cout << "  arquivo : " << outPath << "\n";
        if (showWindows) {
            showResultBlocking("Resultado", annotated);
        }
        std::cout << "\nConcluido.\n";
        pauseIfInteractive(interactive);
        return 0;
    }

    // Multi-folha: crop quadrado + YOLO por folha (sem mosaico)
    printSection("Modo");
    std::cout << "  multi-folha → crop quadrado + YOLO por folha\n\n";

    int salvos = 0;
    for (int i = 0; i < nFolhas; ++i) {
        const std::string secTitle = "Folha " + std::to_string(i + 1);
        printSection(secTitle.c_str());
        cv::Mat crop = cropQuadradoFolha(image, folhas[i], 12);
        std::cout << "  crop    : " << crop.cols << " x " << crop.rows << " px\n";

        auto dets = inferYolo(net, crop, confThresh, nmsThresh);
        printDetections(dets);

        cv::Mat annotated = crop.clone();
        annotateLeafResult(annotated, dets);

        std::string outPath;
        if (!outPathOverride.empty()) {
            fs::path base(outPathOverride);
            const std::string stem = base.stem().string();
            const std::string ext = base.extension().empty()
                ? ".jpg" : base.extension().string();
            outPath = (base.parent_path() /
                       (stem + "_folha" + std::to_string(i + 1) + ext)).string();
        } else {
            outPath = defaultOutputPath(exeDir, imagePath, i + 1);
        }

        if (!saveImage(outPath, annotated)) {
            continue;
        }
        std::cout << "  arquivo : " << outPath << "\n";
        if (showWindows) {
            showResultBlocking(secTitle, annotated);
        }
        ++salvos;
        std::cout << "\n";
    }

    std::cout << "Concluido (" << salvos << "/" << nFolhas
              << " folhas salvas).\n";
    pauseIfInteractive(interactive);
    return (salvos > 0) ? 0 : 1;
}
