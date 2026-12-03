// Petite bibliothèque de maths 3D (vecteurs, quaternions, matrices colonne-major pour OpenGL)
#pragma once
#include <cmath>
#include <cstdint>

struct V3 { float x = 0, y = 0, z = 0; };
inline V3 v3(float x, float y, float z) { V3 v; v.x = x; v.y = y; v.z = z; return v; }
inline V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
inline V3 operator*(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
inline V3 operator-(V3 a) { return v3(-a.x, -a.y, -a.z); }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
inline float len(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 norm(V3 a) { float l = len(a); return l > 1e-12f ? a * (1.0f / l) : v3(0, 1, 0); }
inline V3 lerp(V3 a, V3 b, float t) { return a + (b - a) * t; }

struct Q { float x = 0, y = 0, z = 0, w = 1; };
inline V3 qrot(Q q, V3 v) {
    V3 u = v3(q.x, q.y, q.z);
    float s = q.w;
    return u * (2.0f * dot(u, v)) + v * (s * s - dot(u, u)) + cross(u, v) * (2.0f * s);
}

// Rotation autour de Y, identique à la matrice RY
inline V3 rotY(V3 v, float a) {
    float c = std::cos(a), s = std::sin(a);
    return v3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

struct M4 { float m[16]; };
inline M4 I4() { M4 r{}; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1; return r; }
inline M4 operator*(const M4& a, const M4& b) {
    M4 r{};
    for (int c = 0; c < 4; c++)
        for (int rr = 0; rr < 4; rr++) {
            float s = 0;
            for (int k = 0; k < 4; k++) s += a.m[k * 4 + rr] * b.m[c * 4 + k];
            r.m[c * 4 + rr] = s;
        }
    return r;
}
inline M4 T(V3 p) { M4 r = I4(); r.m[12] = p.x; r.m[13] = p.y; r.m[14] = p.z; return r; }
inline M4 T(float x, float y, float z) { return T(v3(x, y, z)); }
inline M4 S(float s) { M4 r = I4(); r.m[0] = r.m[5] = r.m[10] = s; return r; }
inline M4 S3(float x, float y, float z) { M4 r = I4(); r.m[0] = x; r.m[5] = y; r.m[10] = z; return r; }
inline M4 RX(float a) { M4 r = I4(); float c = std::cos(a), s = std::sin(a); r.m[5] = c; r.m[6] = s; r.m[9] = -s; r.m[10] = c; return r; }
inline M4 RY(float a) { M4 r = I4(); float c = std::cos(a), s = std::sin(a); r.m[0] = c; r.m[2] = -s; r.m[8] = s; r.m[10] = c; return r; }
inline M4 RZ(float a) { M4 r = I4(); float c = std::cos(a), s = std::sin(a); r.m[0] = c; r.m[1] = s; r.m[4] = -s; r.m[5] = c; return r; }
inline M4 fromQ(Q q) {
    M4 r = I4();
    float x = q.x, y = q.y, z = q.z, w = q.w;
    r.m[0] = 1 - 2 * (y * y + z * z); r.m[1] = 2 * (x * y + w * z); r.m[2] = 2 * (x * z - w * y);
    r.m[4] = 2 * (x * y - w * z); r.m[5] = 1 - 2 * (x * x + z * z); r.m[6] = 2 * (y * z + w * x);
    r.m[8] = 2 * (x * z + w * y); r.m[9] = 2 * (y * z - w * x); r.m[10] = 1 - 2 * (x * x + y * y);
    return r;
}
inline M4 poseM(V3 p, Q q) { return T(p) * fromQ(q); }
inline M4 basisM(V3 right, V3 up, V3 back, V3 p) {
    M4 r = I4();
    r.m[0] = right.x; r.m[1] = right.y; r.m[2] = right.z;
    r.m[4] = up.x; r.m[5] = up.y; r.m[6] = up.z;
    r.m[8] = back.x; r.m[9] = back.y; r.m[10] = back.z;
    r.m[12] = p.x; r.m[13] = p.y; r.m[14] = p.z;
    return r;
}
inline V3 xform(const M4& M, V3 p) {
    return v3(M.m[0] * p.x + M.m[4] * p.y + M.m[8] * p.z + M.m[12],
              M.m[1] * p.x + M.m[5] * p.y + M.m[9] * p.z + M.m[13],
              M.m[2] * p.x + M.m[6] * p.y + M.m[10] * p.z + M.m[14]);
}
inline V3 xdir(const M4& M, V3 d) {
    return v3(M.m[0] * d.x + M.m[4] * d.y + M.m[8] * d.z,
              M.m[1] * d.x + M.m[5] * d.y + M.m[9] * d.z,
              M.m[2] * d.x + M.m[6] * d.y + M.m[10] * d.z);
}
// Inverse d'une matrice rotation + translation (caméra)
inline M4 invRigid(const M4& a) {
    M4 r = I4();
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) r.m[j * 4 + i] = a.m[i * 4 + j];
    V3 t = v3(a.m[12], a.m[13], a.m[14]);
    r.m[12] = -(r.m[0] * t.x + r.m[4] * t.y + r.m[8] * t.z);
    r.m[13] = -(r.m[1] * t.x + r.m[5] * t.y + r.m[9] * t.z);
    r.m[14] = -(r.m[2] * t.x + r.m[6] * t.y + r.m[10] * t.z);
    return r;
}
// Projection asymétrique à partir des angles OpenXR
inline M4 projFov(float aL, float aR, float aU, float aD, float n, float f) {
    float l = std::tan(aL), r = std::tan(aR), u = std::tan(aU), d = std::tan(aD);
    float w = r - l, h = u - d;
    M4 m{};
    m.m[0] = 2 / w; m.m[8] = (r + l) / w;
    m.m[5] = 2 / h; m.m[9] = (u + d) / h;
    m.m[10] = -(f + n) / (f - n); m.m[14] = -(2 * f * n) / (f - n);
    m.m[11] = -1;
    return m;
}

struct C4 { float r = 1, g = 1, b = 1, a = 1; };
inline float toLin(float c) { return std::pow(c, 2.2f); }
// Couleur sRGB hexadécimale -> couleur linéaire
inline C4 hexc(uint32_t h, float a = 1.0f) {
    C4 c;
    c.r = toLin(((h >> 16) & 255) / 255.0f);
    c.g = toLin(((h >> 8) & 255) / 255.0f);
    c.b = toLin((h & 255) / 255.0f);
    c.a = a;
    return c;
}
inline C4 c4(float r, float g, float b, float a = 1) { C4 c; c.r = r; c.g = g; c.b = b; c.a = a; return c; }
inline C4 shade(C4 c, float k) { return c4(c.r * k, c.g * k, c.b * k, c.a); }
