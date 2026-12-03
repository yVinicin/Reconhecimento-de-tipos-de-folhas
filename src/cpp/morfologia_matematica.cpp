/*
 * Trabalho PID 2026 - Parte 01: Morfologia Matematica (imagens binarias)
 *
 * - Carrega BMP 24-bit (I/O proprio; OpenCV nao e usada)
 * - Binarizacao por amostragem do fundo
 * - Erosao, dilatacao, abertura, fechamento (implementacao propria)
 * - Extracao de contornos: beta(A) = A - (A ⊖ B)
 * - Extracao de componentes conectados
 * - Seguidor de fronteiras (Moore, Gonzalez 814-816)
 *
 * Compilar (na raiz Trabalho 02):
 *   compilar.bat
 *   g++ -O2 -std=c++17 src\morfologia_matematica.cpp -o src\morfologia_matematica.exe -lcomdlg32 -lgdi32
 *
 * Uso (exe em src\; saidas em .\resultados na raiz):
 *   src\morfologia_matematica.exe
 *   src\morfologia_matematica.exe images\arquivo.bmp
 *   src\morfologia_matematica.exe --batch images
 *   src\morfologia_matematica.exe --no-pause images\arquivo.bmp
 */

#define NOMINMAX
#include <windows.h>
#include <commdlg.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

// ---------------------------------------------------------------------------
// Caminhos sem filesystem (MinGW falha com acentos / "°" no caminho).
// ---------------------------------------------------------------------------
static string juntarCaminho(const string& a, const string& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    const char ultimo = a.back();
    if (ultimo == '\\' || ultimo == '/') return a + b;
    return a + "\\" + b;
}

static string apenasNomeArquivo(const string& caminho) {
    const size_t barra = caminho.find_last_of("\\/");
    return (barra == string::npos) ? caminho : caminho.substr(barra + 1);
}

static string nomeSemExtensao(const string& caminho) {
    string nome = apenasNomeArquivo(caminho);
    const size_t ponto = nome.find_last_of('.');
    if (ponto != string::npos && ponto > 0) nome.resize(ponto);
    return nome;
}

static bool garantirPasta(const string& pasta) {
    if (CreateDirectoryA(pasta.c_str(), nullptr)) return true;
    return GetLastError() == ERROR_ALREADY_EXISTS;
}

// Pasta onde esta o .exe (tipicamente ...\Trabalho 02\src).
static string pastaDoExecutavel() {
    char buf[MAX_PATH] = {0};
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return ".";
    string caminho(buf);
    const size_t barra = caminho.find_last_of("\\/");
    if (barra == string::npos) return ".";
    return caminho.substr(0, barra);
}

// Raiz do Trabalho 02: pai de src\ se o exe estiver em src\; senao a pasta do exe.
static string pastaRaizProjeto() {
    string dir = pastaDoExecutavel();
    const string nome = apenasNomeArquivo(dir);
    bool eSrc = (nome.size() == 3 &&
                 (nome[0] == 's' || nome[0] == 'S') &&
                 (nome[1] == 'r' || nome[1] == 'R') &&
                 (nome[2] == 'c' || nome[2] == 'C'));
    if (eSrc) {
        const size_t barra = dir.find_last_of("\\/");
        if (barra != string::npos) return dir.substr(0, barra);
    }
    return dir;
}

// Saidas sempre em <raiz Trabalho 02>\resultados (nunca src\resultados).
static string pastaResultados() {
    return juntarCaminho(pastaRaizProjeto(), "resultados");
}

static bool pareceArquivoDeSaida(const string& nome) {
    // Nao reler BMPs gerados pelo proprio programa
    if (nome.find("_fronteiras.bmp") != string::npos) return true;
    if (nome.find("_folha_") != string::npos) return true;
    return false;
}

static vector<string> listarArquivosBmp(const string& pasta) {
    vector<string> arquivos;
    const string padrao = juntarCaminho(pasta, "*.bmp");
    WIN32_FIND_DATAA dados{};
    HANDLE busca = FindFirstFileA(padrao.c_str(), &dados);
    if (busca == INVALID_HANDLE_VALUE) return arquivos;
    do {
        if (dados.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        const string nome = dados.cFileName;
        if (pareceArquivoDeSaida(nome)) continue;
        arquivos.push_back(juntarCaminho(pasta, nome));
    } while (FindNextFileA(busca, &dados));
    FindClose(busca);
    sort(arquivos.begin(), arquivos.end());
    return arquivos;
}

// ---------------------------------------------------------------------------
// Imagens
// ---------------------------------------------------------------------------
struct ImagemCinza {
    int largura = 0, altura = 0;
    vector<uint8_t> pixels; // 0..255 (binaria: 0 ou 1)

    ImagemCinza() = default;
    ImagemCinza(int L, int A, uint8_t v = 0)
        : largura(L), altura(A), pixels(L * A, v) {}

    uint8_t& em(int x, int y) { return pixels[y * largura + x]; }
    uint8_t  em(int x, int y) const { return pixels[y * largura + x]; }
    bool dentro(int x, int y) const {
        return x >= 0 && y >= 0 && x < largura && y < altura;
    }
};

struct ImagemRgb {
    int largura = 0, altura = 0;
    vector<uint8_t> bgr; // B,G,R intercalados

    ImagemRgb() = default;
    ImagemRgb(int L, int A) : largura(L), altura(A), bgr(L * A * 3, 0) {}

    uint8_t* pixel(int x, int y) { return &bgr[(y * largura + x) * 3]; }
    const uint8_t* pixel(int x, int y) const { return &bgr[(y * largura + x) * 3]; }
};

// ---------------------------------------------------------------------------
// BMP 24-bit (layout binario do formato; nomes dos campos seguem o padrao BMP)
// ---------------------------------------------------------------------------
#pragma pack(push, 1)
struct CabecalhoArquivoBmp {
    uint16_t tipo;
    uint32_t tamanho;
    uint16_t reservado1;
    uint16_t reservado2;
    uint32_t offsetBits;
};
struct CabecalhoInfoBmp {
    uint32_t tamanho;
    int32_t  largura;
    int32_t  altura;
    uint16_t planos;
    uint16_t bitsPorPixel;
    uint32_t compressao;
    uint32_t tamanhoImagem;
    int32_t  xPelsPorMetro;
    int32_t  yPelsPorMetro;
    uint32_t coresUsadas;
    uint32_t coresImportantes;
};
#pragma pack(pop)

bool carregarBmp24(const string& caminho, ImagemRgb& saida) {
    ifstream arquivo(caminho, ios::binary);
    if (!arquivo) return false;

    CabecalhoArquivoBmp cabArquivo{};
    CabecalhoInfoBmp cabInfo{};
    arquivo.read(reinterpret_cast<char*>(&cabArquivo), sizeof(cabArquivo));
    arquivo.read(reinterpret_cast<char*>(&cabInfo), sizeof(cabInfo));
    if (!arquivo || cabArquivo.tipo != 0x4D42) return false;
    if (cabInfo.bitsPorPixel != 24 || cabInfo.compressao != 0) {
        cerr << "Apenas BMP 24-bit sem compressao e suportado.\n";
        return false;
    }

    const int L = cabInfo.largura;
    const int A = abs(cabInfo.altura);
    const bool deBaixoParaCima = cabInfo.altura > 0;
    const int bytesPorLinha = ((L * 3 + 3) / 4) * 4;

    saida = ImagemRgb(L, A);
    arquivo.seekg(cabArquivo.offsetBits, ios::beg);
    vector<uint8_t> linha(bytesPorLinha);

    for (int i = 0; i < A; ++i) {
        arquivo.read(reinterpret_cast<char*>(linha.data()), bytesPorLinha);
        if (!arquivo) return false;
        const int y = deBaixoParaCima ? (A - 1 - i) : i;
        memcpy(saida.pixel(0, y), linha.data(), L * 3);
    }
    return true;
}

bool salvarBmp24(const string& caminho, const ImagemRgb& img) {
    const int L = img.largura, A = img.altura;
    const int bytesPorLinha = ((L * 3 + 3) / 4) * 4;
    const uint32_t bytesPixels = bytesPorLinha * A;

    CabecalhoArquivoBmp cabArquivo{};
    cabArquivo.tipo = 0x4D42;
    cabArquivo.offsetBits = sizeof(CabecalhoArquivoBmp) + sizeof(CabecalhoInfoBmp);
    cabArquivo.tamanho = cabArquivo.offsetBits + bytesPixels;

    CabecalhoInfoBmp cabInfo{};
    cabInfo.tamanho = sizeof(CabecalhoInfoBmp);
    cabInfo.largura = L;
    cabInfo.altura = A;
    cabInfo.planos = 1;
    cabInfo.bitsPorPixel = 24;
    cabInfo.compressao = 0;
    cabInfo.tamanhoImagem = bytesPixels;

    ofstream arquivo(caminho, ios::binary);
    if (!arquivo) return false;
    arquivo.write(reinterpret_cast<const char*>(&cabArquivo), sizeof(cabArquivo));
    arquivo.write(reinterpret_cast<const char*>(&cabInfo), sizeof(cabInfo));

    vector<uint8_t> linha(bytesPorLinha, 0);
    for (int y = A - 1; y >= 0; --y) {
        memcpy(linha.data(), img.pixel(0, y), L * 3);
        arquivo.write(reinterpret_cast<const char*>(linha.data()), bytesPorLinha);
    }
    return static_cast<bool>(arquivo);
}

// ---------------------------------------------------------------------------
// Pre-processamento
// ---------------------------------------------------------------------------
ImagemCinza paraCinza(const ImagemRgb& rgb) {
    ImagemCinza cinza(rgb.largura, rgb.altura);
    for (int y = 0; y < rgb.altura; ++y) {
        for (int x = 0; x < rgb.largura; ++x) {
            const uint8_t* p = rgb.pixel(x, y);
            // BT.601 aproximado: R*77 + G*150 + B*29
            cinza.em(x, y) = static_cast<uint8_t>(
                (p[2] * 77 + p[1] * 150 + p[0] * 29) >> 8);
        }
    }
    return cinza;
}

// Fundo amostrado nas bordas; folha (objeto) = 1.
ImagemCinza imagemBinaria(const ImagemCinza& cinza, int margem = 5) {
    vector<int> amostras;
    amostras.reserve((cinza.largura + cinza.altura) * 4);
    for (int x = 0; x < cinza.largura; ++x) {
        for (int t = 0; t < margem && t < cinza.altura; ++t) {
            amostras.push_back(cinza.em(x, t));
            amostras.push_back(cinza.em(x, cinza.altura - 1 - t));
        }
    }
    for (int y = 0; y < cinza.altura; ++y) {
        for (int t = 0; t < margem && t < cinza.largura; ++t) {
            amostras.push_back(cinza.em(t, y));
            amostras.push_back(cinza.em(cinza.largura - 1 - t, y));
        }
    }
    nth_element(amostras.begin(),
                     amostras.begin() + amostras.size() / 2,
                     amostras.end());
    const int fundo = amostras[amostras.size() / 2];
    const int limiar = fundo - 40;

    ImagemCinza binaria(cinza.largura, cinza.altura, 0);
    for (int y = 0; y < cinza.altura; ++y)
        for (int x = 0; x < cinza.largura; ++x)
            binaria.em(x, y) = (cinza.em(x, y) < limiar) ? 1 : 0;
    return binaria;
}

ImagemCinza adicionarBordaDeZeros(const ImagemCinza& a, int pad = 1) {
    ImagemCinza saida(a.largura + 2 * pad, a.altura + 2 * pad, 0);
    for (int y = 0; y < a.altura; ++y)
        for (int x = 0; x < a.largura; ++x)
            saida.em(x + pad, y + pad) = a.em(x, y);
    return saida;
}

// ---------------------------------------------------------------------------
// Morfologia matematica (imagens binarias)
// ---------------------------------------------------------------------------
struct ElementoEstruturante {
    vector<pair<int, int>> deslocamentos; // (dx, dy)

    static ElementoEstruturante tresPorTres() {
        ElementoEstruturante ee;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                ee.deslocamentos.push_back({dx, dy});
        return ee;
    }
};

ImagemCinza erosao(const ImagemCinza& A, const ElementoEstruturante& B) {
    ImagemCinza R(A.largura, A.altura, 0);
    for (int y = 0; y < A.altura; ++y) {
        for (int x = 0; x < A.largura; ++x) {
            bool cabe = true;
            for (auto [dx, dy] : B.deslocamentos) {
                const int nx = x + dx, ny = y + dy;
                if (!A.dentro(nx, ny) || A.em(nx, ny) == 0) {
                    cabe = false;
                    break;
                }
            }
            R.em(x, y) = cabe ? 1 : 0;
        }
    }
    return R;
}

ImagemCinza dilatacao(const ImagemCinza& A, const ElementoEstruturante& B) {
    // B simetrico (quadrado): reflexao = B
    ImagemCinza R(A.largura, A.altura, 0);
    for (int y = 0; y < A.altura; ++y) {
        for (int x = 0; x < A.largura; ++x) {
            if (A.em(x, y) == 0) continue;
            for (auto [dx, dy] : B.deslocamentos) {
                const int nx = x + dx, ny = y + dy;
                if (A.dentro(nx, ny)) R.em(nx, ny) = 1;
            }
        }
    }
    return R;
}

ImagemCinza abertura(const ImagemCinza& A, const ElementoEstruturante& B) {
    return dilatacao(erosao(A, B), B);
}

ImagemCinza fechamento(const ImagemCinza& A, const ElementoEstruturante& B) {
    return erosao(dilatacao(A, B), B);
}

// beta(A) = A - (A ⊖ B)
ImagemCinza extracaoDeContornos(const ImagemCinza& A,
                                 const ElementoEstruturante& B) {
    ImagemCinza erodida = erosao(A, B);
    ImagemCinza R(A.largura, A.altura, 0);
    for (size_t i = 0; i < A.pixels.size(); ++i)
        R.pixels[i] = (A.pixels[i] && !erodida.pixels[i]) ? 1 : 0;
    return R;
}

ImagemCinza diferenca(const ImagemCinza& A, const ImagemCinza& B) {
    ImagemCinza R(A.largura, A.altura, 0);
    for (size_t i = 0; i < A.pixels.size(); ++i)
        R.pixels[i] = (A.pixels[i] && !B.pixels[i]) ? 1 : 0;
    return R;
}

struct Ponto { int x, y; };

bool encontrarPontoSemente(const ImagemCinza& A, int& sx, int& sy) {
    for (int y = 0; y < A.altura; ++y)
        for (int x = 0; x < A.largura; ++x)
            if (A.em(x, y)) { sx = x; sy = y; return true; }
    return false;
}

// X0={p}; Xk=(Xk-1 ⊕ B) ∩ A — fila = dilatacao geodesica equivalente
ImagemCinza extracaoComponenteConectado(const ImagemCinza& A, int px, int py,
                                    const ElementoEstruturante& B) {
    ImagemCinza X(A.largura, A.altura, 0);
    if (!A.dentro(px, py) || !A.em(px, py)) return X;
    vector<Ponto> fila;
    fila.reserve(1024);
    X.em(px, py) = 1;
    fila.push_back({px, py});
    for (size_t i = 0; i < fila.size(); ++i) {
        const int x = fila[i].x, y = fila[i].y;
        for (auto [dx, dy] : B.deslocamentos) {
            const int nx = x + dx, ny = y + dy;
            if (!A.dentro(nx, ny)) continue;
            if (A.em(nx, ny) && !X.em(nx, ny)) {
                X.em(nx, ny) = 1;
                fila.push_back({nx, ny});
            }
        }
    }
    return X;
}

struct ComponenteConectado {
    ImagemCinza mascara;
    int area = 0;
};

vector<ComponenteConectado> extracaoComponentesConectados(ImagemCinza A,
                                                const ElementoEstruturante& B,
                                                int areaMinima) {
    vector<ComponenteConectado> componentes;
    int sx, sy;
    while (encontrarPontoSemente(A, sx, sy)) {
        ImagemCinza C = extracaoComponenteConectado(A, sx, sy, B);
        int area = 0;
        for (uint8_t v : C.pixels) area += v;
        A = diferenca(A, C);
        if (area >= areaMinima) {
            ComponenteConectado c;
            c.mascara = move(C);
            c.area = area;
            componentes.push_back(move(c));
        }
    }
    sort(componentes.begin(), componentes.end(),
              [](const ComponenteConectado& a, const ComponenteConectado& b) {
                  return a.area > b.area;
              });
    return componentes;
}

// ---------------------------------------------------------------------------
// Seguidor de fronteiras de Moore (Gonzalez & Woods, p. 814-816)
// ---------------------------------------------------------------------------
static const int DELTA_X8[8] = { 1, 1, 0, -1, -1, -1, 0, 1 };
static const int DELTA_Y8[8] = { 0, 1, 1, 1, 0, -1, -1, -1 };

int indiceDirecao(int fx, int fy, int tx, int ty) {
    const int dx = tx - fx, dy = ty - fy;
    for (int i = 0; i < 8; ++i)
        if (DELTA_X8[i] == dx && DELTA_Y8[i] == dy) return i;
    return 0;
}

vector<Ponto> seguidorDeFronteiras(const ImagemCinza& regiao) {
    // b0 = ponto 1 mais alto e mais a esquerda
    int b0x = -1, b0y = -1;
    for (int y = 0; y < regiao.altura && b0y < 0; ++y)
        for (int x = 0; x < regiao.largura; ++x)
            if (regiao.em(x, y)) { b0x = x; b0y = y; break; }
    if (b0x < 0) return {};

    // c0 = vizinho oeste de b0
    int c0x = b0x - 1, c0y = b0y;

    auto primeiroUmHorario = [&](int bx, int by, int cx, int cy,
                                 int& outBx, int& outBy, int& outCx, int& outCy) {
        const int inicio = indiceDirecao(bx, by, cx, cy);
        for (int k = 0; k < 8; ++k) {
            const int i = (inicio + k) % 8;
            const int nx = bx + DELTA_X8[i];
            const int ny = by + DELTA_Y8[i];
            if (!regiao.dentro(nx, ny)) continue;
            if (regiao.em(nx, ny) == 1) {
                outBx = nx; outBy = ny;
                const int pi = (i + 7) % 8; // vizinho imediatamente anterior
                outCx = bx + DELTA_X8[pi];
                outCy = by + DELTA_Y8[pi];
                return true;
            }
        }
        return false;
    };

    int b1x, b1y, c1x, c1y;
    if (!primeiroUmHorario(b0x, b0y, c0x, c0y, b1x, b1y, c1x, c1y))
        return {{b0x, b0y}}; // pixel isolado

    vector<Ponto> fronteira;
    fronteira.push_back({b0x, b0y});

    int bx = b1x, by = b1y;
    int cx = c1x, cy = c1y;
    fronteira.push_back({bx, by});

    const int maxPassos = regiao.largura * regiao.altura * 2 + 10;
    int passos = 0;
    while (passos++ < maxPassos) {
        int nbx, nby, ncx, ncy;
        if (!primeiroUmHorario(bx, by, cx, cy, nbx, nby, ncx, ncy)) break;

        // Criterio de Jacob: voltou a b0 e o proximo seria b1
        if (nbx == b0x && nby == b0y) {
            int tbx, tby, tcx, tcy;
            if (primeiroUmHorario(b0x, b0y, ncx, ncy, tbx, tby, tcx, tcy)) {
                if (tbx == b1x && tby == b1y) break;
            } else {
                break;
            }
        }
        if (nbx == b0x && nby == b0y && bx == b1x && by == b1y) break;

        bx = nbx; by = nby; cx = ncx; cy = ncy;
        if (bx == b0x && by == b0y) break;
        fronteira.push_back({bx, by});
    }
    return fronteira;
}

int numeroPixelsFronteira(const ImagemCinza& mascaraFronteira) {
    int n = 0;
    for (uint8_t v : mascaraFronteira.pixels) n += v;
    return n;
}

void assinalarFronteiraVermelha(ImagemRgb& img, const vector<Ponto>& fronteira,
                             int pad) {
    for (const auto& p : fronteira) {
        const int x = p.x - pad;
        const int y = p.y - pad;
        if (x < 0 || y < 0 || x >= img.largura || y >= img.altura) continue;
        uint8_t* px = img.pixel(x, y);
        px[0] = 0;   // B
        px[1] = 0;   // G
        px[2] = 255; // R
    }
}

void assinalarMascaraVermelha(ImagemRgb& img, const ImagemCinza& mascara, int pad) {
    for (int y = 0; y < mascara.altura; ++y) {
        for (int x = 0; x < mascara.largura; ++x) {
            if (!mascara.em(x, y)) continue;
            const int xx = x - pad, yy = y - pad;
            if (xx < 0 || yy < 0 || xx >= img.largura || yy >= img.altura) continue;
            uint8_t* px = img.pixel(xx, yy);
            px[0] = 0; px[1] = 0; px[2] = 255;
        }
    }
}

// ---------------------------------------------------------------------------
// Interface
// ---------------------------------------------------------------------------
string dialogoAbrirArquivo() {
    char arquivo[MAX_PATH] = {0};
    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = "Imagens BMP\0*.bmp\0Todos\0*.*\0";
    ofn.lpstrFile = arquivo;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    ofn.lpstrTitle = "Selecione uma imagem de folhas (BMP)";
    if (GetOpenFileNameA(&ofn)) return string(arquivo);
    return {};
}

struct ResultadoFolha {
    int indice = 0;
    int area = 0;
    int pixelsSeguidorDeFronteiras = 0;
    int pixelsExtracaoDeContornos = 0;
};

struct ResultadoAnalise {
    int quantidadeFolhas = 0;
    vector<ResultadoFolha> folhas;
    string caminhoSaida;
};

ResultadoAnalise analisarImagem(const string& caminho, bool pausarEntreFolhas) {
    ResultadoAnalise resultado;
    const string pastaSaida = pastaResultados(); // <raiz>\resultados

    ImagemRgb rgb;
    if (!carregarBmp24(caminho, rgb)) {
        cerr << "Falha ao abrir: " << caminho << "\n";
        return resultado;
    }
    cout << "Imagem: " << caminho << " (" << rgb.largura << "x"
              << rgb.altura << ")\n";

    ImagemCinza cinza = paraCinza(rgb);
    ImagemCinza binaria = imagemBinaria(cinza);

    const ElementoEstruturante B = ElementoEstruturante::tresPorTres();
    binaria = abertura(binaria, B);
    binaria = fechamento(binaria, B);

    constexpr int PAD = 1;
    ImagemCinza comPadding = adicionarBordaDeZeros(binaria, PAD);

    const int areaMinima = max(500, (rgb.largura * rgb.altura) / 2000);
    auto componentes = extracaoComponentesConectados(comPadding, B, areaMinima);
    resultado.quantidadeFolhas = static_cast<int>(componentes.size());
    cout << "Folhas detectadas: " << resultado.quantidadeFolhas
              << " (area minima=" << areaMinima << ")\n\n";

    ImagemRgb anotada = rgb;
    garantirPasta(pastaSaida);
    const string base = nomeSemExtensao(caminho);

    for (int i = 0; i < static_cast<int>(componentes.size()); ++i) {
        const auto& comp = componentes[i];

        ImagemCinza contornoBeta = extracaoDeContornos(comp.mascara, B);
        const int nPixelsBeta = numeroPixelsFronteira(contornoBeta);

        auto ordenada = seguidorDeFronteiras(comp.mascara);
        const int nPixelsSeguidor = static_cast<int>(ordenada.size());

        if (!ordenada.empty())
            assinalarFronteiraVermelha(anotada, ordenada, PAD);
        else
            assinalarMascaraVermelha(anotada, contornoBeta, PAD);

        ResultadoFolha folha;
        folha.indice = i + 1;
        folha.area = comp.area;
        folha.pixelsSeguidorDeFronteiras = nPixelsSeguidor;
        folha.pixelsExtracaoDeContornos = nPixelsBeta;
        resultado.folhas.push_back(folha);

        cout << "Folha " << folha.indice
                  << " | pixels de fronteira (Moore): " << nPixelsSeguidor
                  << " | pixels fronteira morfologica: " << nPixelsBeta
                  << " | area: " << folha.area << "\n";

        const string parcial = juntarCaminho(
            pastaSaida, base + "_folha_" + to_string(folha.indice) + ".bmp");
        salvarBmp24(parcial, anotada);

        if (pausarEntreFolhas) {
            cout << "  [imagem parcial salva em " << parcial << "]\n"
                      << "  Pressione Enter para a proxima folha...\n";
            string linha;
            getline(cin, linha);
        }
    }

    resultado.caminhoSaida = juntarCaminho(pastaSaida, base + "_fronteiras.bmp");
    salvarBmp24(resultado.caminhoSaida, anotada);
    cout << "\nResultado final: " << resultado.caminhoSaida << "\n";
    cout << "Total de folhas: " << resultado.quantidadeFolhas << "\n";
    return resultado;
}

void processarLote(const string& pasta) {
    const string pastaSaida = pastaResultados();
    garantirPasta(pastaSaida);
    const string caminhoCsv = juntarCaminho(pastaSaida, "fronteiras_todas.csv");
    ofstream csv(caminhoCsv);
    csv << "arquivo,folha,pixels_seguidor_fronteiras,pixels_extracao_contornos,area\n";

    const vector<string> arquivos = listarArquivosBmp(pasta);
    cout << "Batch: " << arquivos.size() << " imagens em " << pasta << "\n";

    for (const auto& caminho : arquivos) {
        const string nome = apenasNomeArquivo(caminho);
        cout << "\n======== " << nome << " ========\n";
        auto r = analisarImagem(caminho, false);
        for (const auto& folha : r.folhas) {
            csv << nome << ","
                << folha.indice << ","
                << folha.pixelsSeguidorDeFronteiras << ","
                << folha.pixelsExtracaoDeContornos << ","
                << folha.area << "\n";
        }
        if (!r.folhas.empty()) {
            long long soma = 0;
            for (const auto& folha : r.folhas) soma += folha.pixelsSeguidorDeFronteiras;
            csv << nome << ",TODAS_SOMA," << soma << ",,\n";
            csv << nome << ",TODAS_MEDIA,"
                << (soma / static_cast<long long>(r.folhas.size())) << ",,\n";
        }
    }
    csv.close();
    cout << "\nCSV salvo em: " << caminhoCsv << "\n";
}

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);

    bool modoLote = false;
    bool pausarEntreFolhas = true;
    string alvo;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--batch") {
            modoLote = true;
            if (i + 1 < argc) alvo = argv[++i];
            else alvo = "images";
        } else if (arg == "--no-pause") {
            pausarEntreFolhas = false;
        } else if (arg == "--help" || arg == "-h") {
            cout << "Uso: src\\morfologia_matematica.exe [imagem.bmp] | --batch [pasta] | --no-pause\n";
            return 0;
        } else {
            alvo = arg;
        }
    }

    if (modoLote) {
        processarLote(alvo.empty() ? "images" : alvo);
        return 0;
    }

    if (alvo.empty()) {
        alvo = dialogoAbrirArquivo();
        if (alvo.empty()) {
            cout << "Nenhuma imagem selecionada.\n";
            return 0;
        }
    }

    analisarImagem(alvo, pausarEntreFolhas);
    return 0;
}
