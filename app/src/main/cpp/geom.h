// Construction de maillages (positions, normales, couleurs) + police bitmap 5x7
#pragma once
#include "maths.h"
#include <vector>
#include <cstring>

// Un sommet = 10 floats : position(3) normale(3) couleur(4)
struct MB {
    std::vector<float> v;
    void vert(V3 p, V3 n, C4 c) {
        float d[10] = {p.x, p.y, p.z, n.x, n.y, n.z, c.r, c.g, c.b, c.a};
        v.insert(v.end(), d, d + 10);
    }
    void tri(V3 a, V3 b, V3 c, C4 k) {
        V3 n = norm(cross(b - a, c - a));
        vert(a, n, k); vert(b, n, k); vert(c, n, k);
    }
    void quad(V3 a, V3 b, V3 c, V3 d, C4 k) { tri(a, b, c, k); tri(a, c, d, k); }
    void clear() { v.clear(); }
    size_t count() const { return v.size() / 10; }
};

// Ajoute src transformé par M, avec couleur imposée (si force) ou d'origine
inline void appendX(MB& dst, const MB& src, const M4& M, C4 col, bool force) {
    size_t n = src.count();
    for (size_t i = 0; i < n; i++) {
        const float* s = &src.v[i * 10];
        V3 p = xform(M, v3(s[0], s[1], s[2]));
        V3 nn = norm(xdir(M, v3(s[3], s[4], s[5])));
        C4 c = force ? col : c4(s[6], s[7], s[8], s[9]);
        dst.vert(p, nn, c);
    }
}

inline void addBox(MB& b, const M4& M, V3 s, C4 c) {
    float x = s.x / 2, y = s.y / 2, z = s.z / 2;
    V3 p[8];
    for (int i = 0; i < 8; i++) p[i] = xform(M, v3((i & 1) ? x : -x, (i & 2) ? y : -y, (i & 4) ? z : -z));
    static const int f[6][4] = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
    for (int i = 0; i < 6; i++) b.quad(p[f[i][0]], p[f[i][1]], p[f[i][2]], p[f[i][3]], c);
}

// Cylindre (ou cône tronqué) d'axe Y, centré, à facettes
inline void addCyl(MB& b, const M4& M, float rt, float rb, float h, int seg, C4 c, bool caps = true) {
    const float PI2 = 6.2831853f;
    for (int i = 0; i < seg; i++) {
        float a0 = PI2 * i / seg, a1 = PI2 * (i + 1) / seg;
        V3 b0 = xform(M, v3(std::cos(a0) * rb, -h / 2, std::sin(a0) * rb));
        V3 b1 = xform(M, v3(std::cos(a1) * rb, -h / 2, std::sin(a1) * rb));
        V3 t0 = xform(M, v3(std::cos(a0) * rt, h / 2, std::sin(a0) * rt));
        V3 t1 = xform(M, v3(std::cos(a1) * rt, h / 2, std::sin(a1) * rt));
        b.quad(b0, b1, t1, t0, c);
        if (caps) {
            V3 ct = xform(M, v3(0, h / 2, 0)), cb = xform(M, v3(0, -h / 2, 0));
            if (rt > 0) b.tri(ct, t1, t0, c);
            if (rb > 0) b.tri(cb, b0, b1, c);
        }
    }
}

inline void addSphere(MB& b, const M4& M, float r, int seg, int rings, C4 c) {
    const float PI = 3.14159265f;
    for (int j = 0; j < rings; j++) {
        float p0 = PI * j / rings - PI / 2, p1 = PI * (j + 1) / rings - PI / 2;
        for (int i = 0; i < seg; i++) {
            float a0 = 2 * PI * i / seg, a1 = 2 * PI * (i + 1) / seg;
            auto P = [&](float a, float p) { return xform(M, v3(std::cos(a) * std::cos(p) * r, std::sin(p) * r, std::sin(a) * std::cos(p) * r)); };
            b.quad(P(a0, p0), P(a1, p0), P(a1, p1), P(a0, p1), c);
        }
    }
}

// Tour (révolution d'un profil [rayon, hauteur]) ; smooth = normales lissées
inline void addLathe(MB& b, const M4& M, const float* prof, int np, int seg, C4 c, bool smooth) {
    const float PI2 = 6.2831853f;
    std::vector<V3> n2(np);
    for (int i = 0; i < np; i++) {
        int a = i > 0 ? i - 1 : i, z = i < np - 1 ? i + 1 : i;
        float tx = prof[z * 2] - prof[a * 2], ty = prof[z * 2 + 1] - prof[a * 2 + 1];
        float l = std::sqrt(tx * tx + ty * ty);
        n2[i] = l > 1e-9f ? v3(ty / l, -tx / l, 0) : v3(0, 1, 0);
    }
    for (int i = 0; i < np - 1; i++)
        for (int k = 0; k < seg; k++) {
            float a0 = PI2 * k / seg, a1 = PI2 * (k + 1) / seg;
            auto P = [&](int j, float a) { return xform(M, v3(prof[j * 2] * std::cos(a), prof[j * 2 + 1], prof[j * 2] * std::sin(a))); };
            auto N = [&](int j, float a) { return norm(xdir(M, v3(n2[j].x * std::cos(a), n2[j].y, n2[j].x * std::sin(a)))); };
            V3 p00 = P(i, a0), p01 = P(i, a1), p11 = P(i + 1, a1), p10 = P(i + 1, a0);
            if (smooth) {
                b.vert(p00, N(i, a0), c); b.vert(p01, N(i, a1), c); b.vert(p11, N(i + 1, a1), c);
                b.vert(p00, N(i, a0), c); b.vert(p11, N(i + 1, a1), c); b.vert(p10, N(i + 1, a0), c);
            } else b.quad(p00, p01, p11, p10, c);
        }
}

// Disque dans le plan XY local (face +Z)
inline void addDisc(MB& b, const M4& M, float r, int seg, C4 c) {
    const float PI2 = 6.2831853f;
    V3 o = xform(M, v3(0, 0, 0));
    for (int i = 0; i < seg; i++) {
        float a0 = PI2 * i / seg, a1 = PI2 * (i + 1) / seg;
        b.tri(o, xform(M, v3(std::cos(a0) * r, std::sin(a0) * r, 0)), xform(M, v3(std::cos(a1) * r, std::sin(a1) * r, 0)), c);
    }
}

inline void addRect(MB& b, const M4& M, float x, float y, float w, float h, C4 c) {
    b.quad(xform(M, v3(x, y, 0)), xform(M, v3(x + w, y, 0)), xform(M, v3(x + w, y + h, 0)), xform(M, v3(x, y + h, 0)), c);
}

// ---------- Police bitmap 5x7 ----------
static uint8_t FONT[128][7];
inline void initFont() {
    struct G { char c; uint8_t r[7]; };
    static const G g[] = {
        {'0', {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}}, {'1', {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}},
        {'2', {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F}}, {'3', {0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E}},
        {'4', {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}}, {'5', {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}},
        {'6', {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}}, {'7', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}},
        {'8', {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}}, {'9', {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}},
        {'A', {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}}, {'B', {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}},
        {'C', {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E}}, {'D', {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C}},
        {'E', {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}}, {'F', {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}},
        {'G', {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F}}, {'H', {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}},
        {'I', {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}}, {'J', {0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C}},
        {'K', {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11}}, {'L', {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}},
        {'M', {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}}, {'N', {0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11}},
        {'O', {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}}, {'P', {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10}},
        {'Q', {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D}}, {'R', {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11}},
        {'S', {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}}, {'T', {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}},
        {'U', {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}}, {'V', {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04}},
        {'W', {0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A}}, {'X', {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11}},
        {'Y', {0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04}}, {'Z', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F}},
        {':', {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00}}, {'/', {0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00}},
        {'%', {0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03}}, {'+', {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00}},
        {'.', {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C}}, {'!', {0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04}},
        {'-', {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00}},
    };
    std::memset(FONT, 0, sizeof(FONT));
    for (const G& e : g) std::memcpy(FONT[(int)e.c], e.r, 7);
}

// Texte dans le plan XY local de M. '^' = É. align : 0 gauche, 1 centre, 2 droite. (x,y) = ancre, y au milieu
inline float textWidth(const char* s, float px) { int n = (int)std::strlen(s); return n > 0 ? (n * 6 - 1) * px : 0; }
inline void addText(MB& b, const M4& M, const char* s, float px, C4 c, int align, float x, float y) {
    int n = (int)std::strlen(s);
    float w = textWidth(s, px);
    float x0 = align == 0 ? x : (align == 1 ? x - w / 2 : x - w);
    float ytop = y + 3.5f * px;
    for (int i = 0; i < n; i++) {
        unsigned char ch = (unsigned char)s[i];
        bool acc = false;
        if (ch == '^') { ch = 'E'; acc = true; }
        if (ch >= 128) ch = ' ';
        const uint8_t* g = FONT[ch];
        for (int r = 0; r < 7; r++) {
            int bits = g[r], cx = 0;
            while (cx < 5) {
                if (bits & (1 << (4 - cx))) {
                    int s0 = cx;
                    while (cx < 5 && (bits & (1 << (4 - cx)))) cx++;
                    addRect(b, M, x0 + (i * 6 + s0) * px, ytop - (r + 1) * px, (cx - s0) * px, px, c);
                } else cx++;
            }
        }
        if (acc) {
            addRect(b, M, x0 + (i * 6 + 2) * px, ytop + 0.5f * px, px, px, c);
            addRect(b, M, x0 + (i * 6 + 3) * px, ytop + 1.5f * px, px, px, c);
        }
    }
}
