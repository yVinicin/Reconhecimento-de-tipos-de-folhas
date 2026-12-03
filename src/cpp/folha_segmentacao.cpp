/**
 * Implementação da segmentação + Moore (portado de morfologia_matematica.cpp).
 */

#include "folha_segmentacao.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

namespace {

constexpr int kVizDx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
constexpr int kVizDy[8] = {0, 1, 1, 1, 0, -1, -1, -1};

int cromaBgr(const cv::Vec3b& p)
{
    const int b = p[0], g = p[1], r = p[2];
    return std::max({std::abs(r - g), std::abs(r - b), std::abs(g - b)});
}

int cinzaBgr(const cv::Vec3b& p)
{
    // BT.601 aproximado
    return (p[2] * 77 + p[1] * 150 + p[0] * 29) >> 8;
}

/** Limiar de borda (fundo−40) + croma mínimo suave — evita sombra cinza fraca. */
cv::Mat binarizarFolhaConservadora(const cv::Mat& bgr, int margem = 5)
{
    CV_Assert(bgr.type() == CV_8UC3);
    const int W = bgr.cols, H = bgr.rows;
    margem = std::max(1, std::min({margem, W / 4, H / 4}));

    std::vector<int> amostras;
    amostras.reserve(static_cast<size_t>((W + H) * 4 * margem));
    for (int x = 0; x < W; ++x) {
        for (int t = 0; t < margem; ++t) {
            amostras.push_back(cinzaBgr(bgr.at<cv::Vec3b>(t, x)));
            amostras.push_back(cinzaBgr(bgr.at<cv::Vec3b>(H - 1 - t, x)));
        }
    }
    for (int y = 0; y < H; ++y) {
        for (int t = 0; t < margem; ++t) {
            amostras.push_back(cinzaBgr(bgr.at<cv::Vec3b>(y, t)));
            amostras.push_back(cinzaBgr(bgr.at<cv::Vec3b>(y, W - 1 - t)));
        }
    }
    const size_t mid = amostras.size() / 2;
    std::nth_element(amostras.begin(), amostras.begin() + mid, amostras.end());
    const int fundo = amostras[mid];
    const int limiar = fundo - 40;

    cv::Mat bin(H, W, CV_8UC1);
    for (int y = 0; y < H; ++y) {
        const cv::Vec3b* row = bgr.ptr<cv::Vec3b>(y);
        uint8_t* out = bin.ptr<uint8_t>(y);
        for (int x = 0; x < W; ++x) {
            const int g = cinzaBgr(row[x]);
            const int c = cromaBgr(row[x]);
            // Objeto: mais escuro que o fundo OU croma razoável; rejeita cinza fraco
            const bool escuro = (g < limiar);
            const bool cromado = (c >= 14);
            const bool bemEscuro = (g < limiar - 25);
            out[x] = (escuro && (cromado || bemEscuro)) ? 255 : 0;
        }
    }
    return bin;
}

/**
 * Remove franja cinza (sombra) que toca o fundo — não fura o miolo.
 * Até maxPasses varreduras de pixels de borda com croma baixo.
 */
void descasqueSombra(cv::Mat& bin, const cv::Mat& bgr, int maxPasses = 10)
{
    CV_Assert(bin.size() == bgr.size());
    const int W = bin.cols, H = bin.rows;

    for (int pass = 0; pass < maxPasses; ++pass) {
        std::vector<cv::Point> remover;
        remover.reserve(1024);
        for (int y = 1; y < H - 1; ++y) {
            const uint8_t* row = bin.ptr<uint8_t>(y);
            const uint8_t* up = bin.ptr<uint8_t>(y - 1);
            const uint8_t* dn = bin.ptr<uint8_t>(y + 1);
            for (int x = 1; x < W - 1; ++x) {
                if (row[x] == 0) continue;
                const bool tocaFundo =
                    (row[x - 1] == 0) || (row[x + 1] == 0) ||
                    (up[x] == 0) || (dn[x] == 0);
                if (!tocaFundo) continue;
                if (cromaBgr(bgr.at<cv::Vec3b>(y, x)) < 18) {
                    remover.emplace_back(x, y);
                }
            }
        }
        if (remover.empty()) break;
        for (const auto& p : remover) {
            bin.at<uint8_t>(p) = 0;
        }
    }
}

void preencherBuracos(cv::Mat& bin)
{
    // Flood-fill do fundo a partir das bordas; buracos = o que não tocou o fundo
    cv::Mat flood = bin.clone();
    cv::Mat pad;
    cv::copyMakeBorder(flood, pad, 1, 1, 1, 1, cv::BORDER_CONSTANT, 0);
    cv::floodFill(pad, cv::Point(0, 0), 255);
    cv::Mat flooded = pad(cv::Rect(1, 1, bin.cols, bin.rows));
    for (int y = 0; y < bin.rows; ++y) {
        uint8_t* b = bin.ptr<uint8_t>(y);
        const uint8_t* f = flooded.ptr<uint8_t>(y);
        for (int x = 0; x < bin.cols; ++x) {
            if (b[x] == 0 && f[x] == 0) {
                b[x] = 255;  // buraco interno → objeto
            }
        }
    }
}

/** Distância chamfer 3-4 aproximada (inteiros) sobre máscara 0/255. */
cv::Mat distanciaChamfer(const cv::Mat& bin)
{
    const int W = bin.cols, H = bin.rows;
    const int INF = 1'000'000;
    cv::Mat dist(H, W, CV_32SC1, cv::Scalar(INF));

    for (int y = 0; y < H; ++y) {
        const uint8_t* b = bin.ptr<uint8_t>(y);
        int* d = dist.ptr<int>(y);
        for (int x = 0; x < W; ++x) {
            if (b[x]) d[x] = 0;  // placeholder; recalcula abaixo
        }
    }
    // Seed: borda do objeto (pixel objeto com vizinho fundo) → DT=1; interior cresce
    // Implementação clássica: fundo=0, objeto inicia INF e propaga
    for (int y = 0; y < H; ++y) {
        const uint8_t* b = bin.ptr<uint8_t>(y);
        int* d = dist.ptr<int>(y);
        for (int x = 0; x < W; ++x) {
            d[x] = b[x] ? INF : 0;
        }
    }

    auto relax = [&](int x, int y, int cand) {
        int& v = dist.at<int>(y, x);
        if (cand < v) v = cand;
    };

    // Forward
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (bin.at<uint8_t>(y, x) == 0) continue;
            int best = dist.at<int>(y, x);
            if (x > 0) best = std::min(best, dist.at<int>(y, x - 1) + 3);
            if (y > 0) best = std::min(best, dist.at<int>(y - 1, x) + 3);
            if (x > 0 && y > 0) best = std::min(best, dist.at<int>(y - 1, x - 1) + 4);
            if (x + 1 < W && y > 0) best = std::min(best, dist.at<int>(y - 1, x + 1) + 4);
            dist.at<int>(y, x) = best;
        }
    }
    // Backward
    for (int y = H - 1; y >= 0; --y) {
        for (int x = W - 1; x >= 0; --x) {
            if (bin.at<uint8_t>(y, x) == 0) continue;
            int best = dist.at<int>(y, x);
            if (x + 1 < W) best = std::min(best, dist.at<int>(y, x + 1) + 3);
            if (y + 1 < H) best = std::min(best, dist.at<int>(y + 1, x) + 3);
            if (x + 1 < W && y + 1 < H) best = std::min(best, dist.at<int>(y + 1, x + 1) + 4);
            if (x > 0 && y + 1 < H) best = std::min(best, dist.at<int>(y + 1, x - 1) + 4);
            dist.at<int>(y, x) = best;
        }
    }

    // Objeto sem caminho (não deveria) → 0
    for (int y = 0; y < H; ++y) {
        int* d = dist.ptr<int>(y);
        for (int x = 0; x < W; ++x) {
            if (d[x] >= INF / 2) d[x] = 0;
        }
    }
    (void)relax;
    return dist;
}

bool picosConectadosAcima(const cv::Mat& dist, const cv::Mat& bin,
                          cv::Point a, cv::Point b, int tau)
{
    if (dist.at<int>(a) < tau || dist.at<int>(b) < tau) return false;
    const int W = bin.cols, H = bin.rows;
    cv::Mat visit(H, W, CV_8UC1, cv::Scalar(0));
    std::queue<cv::Point> q;
    q.push(a);
    visit.at<uint8_t>(a) = 1;
    while (!q.empty()) {
        const cv::Point p = q.front();
        q.pop();
        if (p == b) return true;
        for (int k = 0; k < 8; ++k) {
            const int nx = p.x + kVizDx[k];
            const int ny = p.y + kVizDy[k];
            if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
            if (visit.at<uint8_t>(ny, nx)) continue;
            if (bin.at<uint8_t>(ny, nx) == 0) continue;
            if (dist.at<int>(ny, nx) < tau) continue;
            visit.at<uint8_t>(ny, nx) = 1;
            q.emplace(nx, ny);
        }
    }
    return false;
}

/**
 * Separação universal de folhas coladas / quase tocando:
 * DT → multi-picos → pescoço maximin → watershed (e abertura leve como fallback).
 *
 * Regra geral: dois picos de DT bem separados no espaço + constricção (pescoço
 * claramente menor que os miolos) ⇒ dois corpos; corta com watershed.
 * Cobre haste fina e contato mais largo (ex.: folhas uma acima da outra).
 */
std::vector<cv::Mat> separarSeDoisPicos(const cv::Mat& blobMask, int profundidade = 0)
{
    std::vector<cv::Mat> out;
    const int area = cv::countNonZero(blobMask);
    if (area < 50) {
        return out;
    }

    cv::Rect bbox = cv::boundingRect(blobMask);
    const double diag = std::hypot(static_cast<double>(bbox.width),
                                   static_cast<double>(bbox.height));

    // DT euclidiana (L2): escalas de pescoço/separação em pixels reais.
    // Chamfer 3-4 inflava dmax e falhava o critério sep ≥ 1.15·dmax em pares
    // quase tocando (ex.: Uva acima/abaixo).
    cv::Mat distF;
    cv::distanceTransform(blobMask, distF, cv::DIST_L2, 5);
    cv::Mat dist;
    distF.convertTo(dist, CV_32S);  // arredonda para critérios inteiros
    int dmax = 0;
    cv::Point pMax(0, 0);
    for (int y = 0; y < dist.rows; ++y) {
        const int* row = dist.ptr<int>(y);
        for (int x = 0; x < dist.cols; ++x) {
            if (row[x] > dmax) {
                dmax = row[x];
                pMax = {x, y};
            }
        }
    }
    if (dmax < 8) {
        out.push_back(blobMask.clone());
        return out;
    }

    // Picos locais (2ª folha pode ter DT bem menor que dmax)
    const int pisoPico = std::max(8, static_cast<int>(0.18 * dmax));
    std::vector<std::pair<int, cv::Point>> picos;
    for (int y = 1; y < dist.rows - 1; ++y) {
        for (int x = 1; x < dist.cols - 1; ++x) {
            if (blobMask.at<uint8_t>(y, x) == 0) continue;
            const int v = dist.at<int>(y, x);
            if (v < pisoPico) continue;
            bool localMax = true;
            for (int dy = -1; dy <= 1 && localMax; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    if (dist.at<int>(y + dy, x + dx) > v) {
                        localMax = false;
                        break;
                    }
                }
            }
            if (localMax) picos.push_back({v, {x, y}});
        }
    }
    std::sort(picos.begin(), picos.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const int rNms = std::max(16, dmax / 4);
    std::vector<std::pair<int, cv::Point>> keep;
    for (const auto& pk : picos) {
        bool perto = false;
        for (const auto& k : keep) {
            const int dx = pk.second.x - k.second.x;
            const int dy = pk.second.y - k.second.y;
            if (dx * dx + dy * dy < rNms * rNms) {
                perto = true;
                break;
            }
        }
        if (!perto) keep.push_back(pk);
        if (keep.size() >= 8) break;
    }
    if (keep.empty()) {
        keep.push_back({dmax, pMax});
    }

    const cv::Point A = keep[0].second;
    const int vA = keep[0].first;
    // Distância mínima: NMS, ~dmax, ou fração da diagonal do blob
    const int minDist = std::max({rNms,
                                  static_cast<int>(0.9 * dmax),
                                  static_cast<int>(0.22 * diag)});
    const int minDist2 = minDist * minDist;
    int vB = -1;
    cv::Point B(-1, -1);
    for (size_t i = 1; i < keep.size(); ++i) {
        // 2º pico precisa ser corpo razoável (≥30% do maior)
        if (keep[i].first < static_cast<int>(0.30 * vA)) continue;
        const int dx = keep[i].second.x - A.x;
        const int dy = keep[i].second.y - A.y;
        if (dx * dx + dy * dy < minDist2) continue;
        if (keep[i].first > vB) {
            vB = keep[i].first;
            B = keep[i].second;
        }
    }

    auto watershedDois = [&](cv::Point pA, cv::Point pB) -> std::vector<cv::Mat> {
        std::vector<cv::Mat> partes;
        cv::Mat markers(blobMask.size(), CV_32SC1, cv::Scalar(0));
        const int seedR = std::max(2, dmax / 25);
        cv::circle(markers, pA, seedR, cv::Scalar(1), -1);
        cv::circle(markers, pB, seedR, cv::Scalar(2), -1);
        for (int y = 0; y < blobMask.rows; ++y) {
            for (int x = 0; x < blobMask.cols; ++x) {
                if (blobMask.at<uint8_t>(y, x) == 0) {
                    markers.at<int>(y, x) = -1;
                }
            }
        }
        cv::Mat bgr3;
        cv::cvtColor(blobMask, bgr3, cv::COLOR_GRAY2BGR);
        cv::watershed(bgr3, markers);

        cv::Mat m1 = cv::Mat::zeros(blobMask.size(), CV_8UC1);
        cv::Mat m2 = cv::Mat::zeros(blobMask.size(), CV_8UC1);
        for (int y = 0; y < markers.rows; ++y) {
            for (int x = 0; x < markers.cols; ++x) {
                if (blobMask.at<uint8_t>(y, x) == 0) continue;
                const int lab = markers.at<int>(y, x);
                if (lab == 1) {
                    m1.at<uint8_t>(y, x) = 255;
                } else if (lab == 2) {
                    m2.at<uint8_t>(y, x) = 255;
                } else {
                    const int dA = (x - pA.x) * (x - pA.x) + (y - pA.y) * (y - pA.y);
                    const int dB = (x - pB.x) * (x - pB.x) + (y - pB.y) * (y - pB.y);
                    if (dA <= dB) m1.at<uint8_t>(y, x) = 255;
                    else m2.at<uint8_t>(y, x) = 255;
                }
            }
        }
        if (cv::countNonZero(m1) > 0) partes.push_back(m1);
        if (cv::countNonZero(m2) > 0) partes.push_back(m2);
        return partes;
    };

    bool fezSplit = false;
    if (vB > 0 && B.x >= 0) {
        const int picoMin = std::min(vA, vB);
        const int dx = B.x - A.x;
        const int dy = B.y - A.y;
        const double sep = std::sqrt(static_cast<double>(dx * dx + dy * dy));

        int lo = 1, hi = picoMin, neck = 1;
        while (lo <= hi) {
            const int mid = (lo + hi) / 2;
            if (picosConectadosAcima(dist, blobMask, A, B, mid)) {
                neck = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }

        // (1) Haste fina
        const bool hasteFina =
            (neck <= std::max(12, static_cast<int>(0.18 * dmax))) &&
            (neck < static_cast<int>(0.45 * picoMin));
        // (2) Dois corpos / quase tocando (contato mais largo; ex. Uva cima/baixo)
        const bool doisCorpos =
            (sep >= 1.15 * dmax) &&
            (neck < static_cast<int>(0.70 * picoMin)) &&
            (neck < static_cast<int>(0.65 * dmax));
        // (3) Blob alongado com 2 picos e constricção moderada
        const double aspect = static_cast<double>(std::max(bbox.width, bbox.height))
            / std::max(1, std::min(bbox.width, bbox.height));
        const bool alongado =
            (aspect >= 1.6) &&
            (sep >= 0.85 * dmax) &&
            (neck < static_cast<int>(0.68 * picoMin));
        // (4) Picos distantes com qualquer constricção (retry 091321: neck~0.57)
        const bool picosDistantes =
            (sep >= std::max(1.35 * dmax, 0.28 * diag)) &&
            (vB >= static_cast<int>(0.40 * vA)) &&
            (neck < static_cast<int>(0.75 * picoMin));

        // (5) Cue de vão: mínimo da projeção entre os picos (linha/coluna)
        bool vaoEntrePicos = false;
        if (std::abs(dy) >= std::abs(dx)) {
            // Empilhadas: projecção horizontal por linha
            const int y0 = std::min(A.y, B.y);
            const int y1 = std::max(A.y, B.y);
            if (y1 > y0 + 4) {
                double peakA = 0, peakB = 0, minMid = 1e300;
                for (int y = std::max(0, A.y - 3); y <= std::min(blobMask.rows - 1, A.y + 3); ++y) {
                    peakA += cv::countNonZero(blobMask.row(y));
                }
                for (int y = std::max(0, B.y - 3); y <= std::min(blobMask.rows - 1, B.y + 3); ++y) {
                    peakB += cv::countNonZero(blobMask.row(y));
                }
                peakA /= 7.0;
                peakB /= 7.0;
                for (int y = y0; y <= y1; ++y) {
                    minMid = std::min(minMid,
                        static_cast<double>(cv::countNonZero(blobMask.row(y))));
                }
                const double ref = std::min(peakA, peakB);
                vaoEntrePicos = (ref > 1.0) && (minMid < 0.58 * ref);
            }
        } else {
            const int x0 = std::min(A.x, B.x);
            const int x1 = std::max(A.x, B.x);
            if (x1 > x0 + 4) {
                double peakA = 0, peakB = 0, minMid = 1e300;
                for (int x = std::max(0, A.x - 3); x <= std::min(blobMask.cols - 1, A.x + 3); ++x) {
                    peakA += cv::countNonZero(blobMask.col(x));
                }
                for (int x = std::max(0, B.x - 3); x <= std::min(blobMask.cols - 1, B.x + 3); ++x) {
                    peakB += cv::countNonZero(blobMask.col(x));
                }
                peakA /= 7.0;
                peakB /= 7.0;
                for (int x = x0; x <= x1; ++x) {
                    minMid = std::min(minMid,
                        static_cast<double>(cv::countNonZero(blobMask.col(x))));
                }
                const double ref = std::min(peakA, peakB);
                vaoEntrePicos = (ref > 1.0) && (minMid < 0.58 * ref);
            }
        }
        const bool vaoCue = vaoEntrePicos && (sep >= 0.9 * dmax) &&
            (neck < static_cast<int>(0.80 * picoMin));

        if (hasteFina || doisCorpos || alongado || picosDistantes || vaoCue) {
            auto partes = watershedDois(A, B);
            if (partes.size() >= 2) {
                for (auto& p : partes) {
                    preencherBuracos(p);
                    if (profundidade < 2) {
                        auto sub = separarSeDoisPicos(p, profundidade + 1);
                        if (sub.size() >= 2) {
                            for (auto& s : sub) out.push_back(std::move(s));
                            continue;
                        }
                    }
                    out.push_back(std::move(p));
                }
                fezSplit = (out.size() >= 2);
            }
        }
    }

    // Fallback: abertura elíptica crescente até partir em 2 CCs significativos
    if (!fezSplit) {
        const int areaMinParte = std::max(400, area / 8);
        const int kMax = std::min(51, std::max(9, dmax / 3));
        for (int k = 5; k <= kMax; k += 2) {
            cv::Mat ee = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
            cv::Mat aberta;
            cv::morphologyEx(blobMask, aberta, cv::MORPH_OPEN, ee);
            cv::Mat labels, stats, cents;
            const int n = cv::connectedComponentsWithStats(
                aberta, labels, stats, cents, 8, CV_32S);
            std::vector<int> ids;
            for (int i = 1; i < n; ++i) {
                if (stats.at<int>(i, cv::CC_STAT_AREA) >= areaMinParte) {
                    ids.push_back(i);
                }
            }
            if (ids.size() < 2) continue;

            // Usa centroides das 2 maiores partes abertas como sementes no blob original
            std::sort(ids.begin(), ids.end(), [&](int a, int b) {
                return stats.at<int>(a, cv::CC_STAT_AREA)
                    > stats.at<int>(b, cv::CC_STAT_AREA);
            });
            const cv::Point seedA(
                static_cast<int>(cents.at<double>(ids[0], 0)),
                static_cast<int>(cents.at<double>(ids[0], 1)));
            const cv::Point seedB(
                static_cast<int>(cents.at<double>(ids[1], 0)),
                static_cast<int>(cents.at<double>(ids[1], 1)));
            auto partes = watershedDois(seedA, seedB);
            if (partes.size() < 2) continue;

            out.clear();
            for (auto& p : partes) {
                preencherBuracos(p);
                if (cv::countNonZero(p) >= areaMinParte) {
                    out.push_back(std::move(p));
                }
            }
            if (out.size() >= 2) {
                fezSplit = true;
                break;
            }
            out.clear();
        }
    }

    if (!fezSplit || out.empty()) {
        out.clear();
        out.push_back(blobMask.clone());
    }
    return out;
}

int indiceDirecao(int fx, int fy, int tx, int ty)
{
    const int dx = tx - fx, dy = ty - fy;
    for (int i = 0; i < 8; ++i) {
        if (kVizDx[i] == dx && kVizDy[i] == dy) return i;
    }
    return 0;
}

/**
 * Seguidor de fronteiras de Moore (Gonzalez & Woods) — mesma lógica de
 * morfologia_matematica.cpp::seguidorDeFronteiras.
 * Máscara: 0 fundo, ≠0 objeto. Retorna cadeia em coords da imagem.
 */
std::vector<cv::Point> seguidorDeFronteirasMoore(const cv::Mat& regiao)
{
    CV_Assert(regiao.type() == CV_8UC1);
    const int W = regiao.cols, H = regiao.rows;

    int b0x = -1, b0y = -1;
    for (int y = 0; y < H && b0y < 0; ++y) {
        const uint8_t* row = regiao.ptr<uint8_t>(y);
        for (int x = 0; x < W; ++x) {
            if (row[x]) {
                b0x = x;
                b0y = y;
                break;
            }
        }
    }
    if (b0x < 0) return {};

    int c0x = b0x - 1, c0y = b0y;

    auto dentro = [&](int x, int y) {
        return x >= 0 && y >= 0 && x < W && y < H;
    };
    auto ehUm = [&](int x, int y) {
        return dentro(x, y) && regiao.at<uint8_t>(y, x) != 0;
    };

    auto primeiroUmHorario = [&](int bx, int by, int cx, int cy,
                                 int& outBx, int& outBy, int& outCx, int& outCy) {
        const int inicio = indiceDirecao(bx, by, cx, cy);
        for (int k = 0; k < 8; ++k) {
            const int i = (inicio + k) % 8;
            const int nx = bx + kVizDx[i];
            const int ny = by + kVizDy[i];
            if (!ehUm(nx, ny)) continue;
            outBx = nx;
            outBy = ny;
            const int pi = (i + 7) % 8;
            outCx = bx + kVizDx[pi];
            outCy = by + kVizDy[pi];
            return true;
        }
        return false;
    };

    int b1x, b1y, c1x, c1y;
    if (!primeiroUmHorario(b0x, b0y, c0x, c0y, b1x, b1y, c1x, c1y)) {
        return {{b0x, b0y}};
    }

    std::vector<cv::Point> fronteira;
    fronteira.reserve(256);
    fronteira.emplace_back(b0x, b0y);

    int bx = b1x, by = b1y;
    int cx = c1x, cy = c1y;
    fronteira.emplace_back(bx, by);

    const int maxPassos = W * H * 2 + 10;
    int passos = 0;
    while (passos++ < maxPassos) {
        int nbx, nby, ncx, ncy;
        if (!primeiroUmHorario(bx, by, cx, cy, nbx, nby, ncx, ncy)) break;

        if (nbx == b0x && nby == b0y) {
            int tbx, tby, tcx, tcy;
            if (primeiroUmHorario(b0x, b0y, ncx, ncy, tbx, tby, tcx, tcy)) {
                if (tbx == b1x && tby == b1y) break;
            } else {
                break;
            }
        }
        if (nbx == b0x && nby == b0y && bx == b1x && by == b1y) break;

        bx = nbx;
        by = nby;
        cx = ncx;
        cy = ncy;
        if (bx == b0x && by == b0y) break;
        fronteira.emplace_back(bx, by);
    }
    return fronteira;
}

FolhaRegiao montarRegiao(const cv::Mat& maskFull)
{
    FolhaRegiao f;
    f.mask = maskFull;
    f.area = cv::countNonZero(maskFull);
    std::vector<cv::Point> pts;
    cv::findNonZero(maskFull, pts);
    if (!pts.empty()) {
        f.bbox = cv::boundingRect(pts);
    }
    // Padding de 1 px de zeros para Moore (como Parte 1)
    cv::Mat padded;
    cv::copyMakeBorder(maskFull, padded, 1, 1, 1, 1, cv::BORDER_CONSTANT, 0);
    auto chain = seguidorDeFronteirasMoore(padded);
    f.fronteira.reserve(chain.size());
    for (const auto& p : chain) {
        f.fronteira.emplace_back(p.x - 1, p.y - 1);
    }
    return f;
}

}  // namespace

std::vector<FolhaRegiao> segmentarFolhas(const cv::Mat& bgr)
{
    std::vector<FolhaRegiao> folhas;
    if (bgr.empty() || bgr.type() != CV_8UC3) return folhas;

    cv::Mat bin = binarizarFolhaConservadora(bgr);
    descasqueSombra(bin, bgr);
    cv::Mat ee = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(bin, bin, cv::MORPH_OPEN, ee);
    cv::morphologyEx(bin, bin, cv::MORPH_CLOSE, ee);
    preencherBuracos(bin);

    const int areaMinima = std::max(500, (bgr.cols * bgr.rows) / 2000);

    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(bin, labels, stats, centroids, 8, CV_32S);

    std::vector<cv::Mat> regioes;
    for (int i = 1; i < n; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < areaMinima) continue;
        cv::Mat comp = (labels == i);
        comp.convertTo(comp, CV_8UC1, 255);
        preencherBuracos(comp);
        auto partes = separarSeDoisPicos(comp);
        for (auto& p : partes) {
            preencherBuracos(p);
            if (cv::countNonZero(p) >= areaMinima) {
                regioes.push_back(std::move(p));
            }
        }
    }

    folhas.reserve(regioes.size());
    for (const auto& m : regioes) {
        folhas.push_back(montarRegiao(m));
    }
    std::sort(folhas.begin(), folhas.end(),
              [](const FolhaRegiao& a, const FolhaRegiao& b) {
                  return a.area > b.area;
              });

    // Descarta satélites/ruído: área < 12% da maior folha (crops de treino
    // com mancha residual não viram "multi-folha" por engano).
    if (!folhas.empty()) {
        const int areaRef = folhas.front().area;
        const int corteRel = std::max(areaMinima, static_cast<int>(0.12 * areaRef));
        folhas.erase(std::remove_if(folhas.begin(), folhas.end(),
                                    [corteRel](const FolhaRegiao& f) {
                                        return f.area < corteRel;
                                    }),
                     folhas.end());
    }
    return folhas;
}

cv::Mat cropQuadradoFolha(const cv::Mat& bgr,
                          const FolhaRegiao& folha,
                          int margem,
                          const cv::Scalar& fundo,
                          bool usarMascara)
{
    CV_Assert(!bgr.empty());
    cv::Rect box = folha.bbox;
    if (box.width <= 0 || box.height <= 0) {
        // Fallback: bbox da fronteira
        if (!folha.fronteira.empty()) {
            box = cv::boundingRect(folha.fronteira);
        } else {
            return bgr.clone();
        }
    }

    box.x -= margem;
    box.y -= margem;
    box.width += 2 * margem;
    box.height += 2 * margem;

    const int side = std::max(box.width, box.height);
    const int cx = box.x + box.width / 2;
    const int cy = box.y + box.height / 2;
    int x0 = cx - side / 2;
    int y0 = cy - side / 2;

    cv::Mat crop(side, side, bgr.type(), fundo);

    // Região de interesse na imagem de origem
    const int srcX0 = std::max(0, x0);
    const int srcY0 = std::max(0, y0);
    const int srcX1 = std::min(bgr.cols, x0 + side);
    const int srcY1 = std::min(bgr.rows, y0 + side);
    if (srcX1 <= srcX0 || srcY1 <= srcY0) {
        return crop;
    }

    const int dstX0 = srcX0 - x0;
    const int dstY0 = srcY0 - y0;
    const cv::Rect srcRoi(srcX0, srcY0, srcX1 - srcX0, srcY1 - srcY0);
    const cv::Rect dstRoi(dstX0, dstY0, srcRoi.width, srcRoi.height);

    if (usarMascara && !folha.mask.empty() && folha.mask.size() == bgr.size()) {
        for (int y = 0; y < srcRoi.height; ++y) {
            const cv::Vec3b* src = bgr.ptr<cv::Vec3b>(srcY0 + y);
            const uint8_t* m = folha.mask.ptr<uint8_t>(srcY0 + y);
            cv::Vec3b* dst = crop.ptr<cv::Vec3b>(dstY0 + y);
            for (int x = 0; x < srcRoi.width; ++x) {
                const int sx = srcX0 + x;
                if (m[sx]) {
                    dst[dstX0 + x] = src[sx];
                }
            }
        }
    } else {
        bgr(srcRoi).copyTo(crop(dstRoi));
    }
    return crop;
}
