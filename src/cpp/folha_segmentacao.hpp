/**
 * Segmentação de folhas + seguidor de fronteiras de Moore (Parte 1).
 *
 * Pipeline: binarização conservadora (borda + croma), descasque de sombra,
 * open/close, preenchimento de buracos, CCs, separação maximin/watershed
 * de folhas coladas, Moore externo por região.
 */
#pragma once

#include <opencv2/core.hpp>
#include <vector>

struct FolhaRegiao {
    cv::Mat mask;                       // CV_8UC1, 0/255, tamanho da imagem
    std::vector<cv::Point> fronteira;   // cadeia Moore (coords na imagem)
    cv::Rect bbox;
    int area = 0;
};

/**
 * Identifica regiões de folha na imagem BGR.
 * Retorna componentes ordenados por área (maior primeiro).
 */
std::vector<FolhaRegiao> segmentarFolhas(const cv::Mat& bgr);

/** Preenchimento estilo Ultralytics letterbox (cinza 114), BGR. */
inline cv::Scalar letterboxPadBgr() { return cv::Scalar(114, 114, 114); }

/**
 * Recorte quadrado centrado no bbox da folha, com margem em pixels.
 * Área fora da imagem (ou fora da máscara opcionalmente) preenchida com fundo
 * (default = letterbox 114, alinhado ao treino Ultralytics).
 * Se usarMascara=true, pixels fora da máscara viram fundo (crop “limpo”).
 */
cv::Mat cropQuadradoFolha(const cv::Mat& bgr,
                          const FolhaRegiao& folha,
                          int margem = 12,
                          const cv::Scalar& fundo = letterboxPadBgr(),
                          bool usarMascara = true);
