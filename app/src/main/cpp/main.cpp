// =====================================================================
//  Stand de tir VR — application native Meta Quest (OpenXR + OpenGL ES 3)
//  Un revolver, 16 bouteilles en verre de 5 à 45 m, au coucher du soleil.
// =====================================================================
#include <android/log.h>
#include <android_native_app_glue.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <jni.h>

#define XR_USE_PLATFORM_ANDROID
#define XR_USE_GRAPHICS_API_OPENGL_ES
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "maths.h"
#include "geom.h"
#include "audio.h"

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "StandDeTir", __VA_ARGS__)
#define XRCHK(x) do { XrResult r_ = (x); if (XR_FAILED(r_)) LOG("Echec %s : %d", #x, (int)r_); } while (0)

static const float PI = 3.14159265f;
static std::mt19937 rng(42);
static float R01() { return std::uniform_real_distribution<float>(0.f, 1.f)(rng); }

// ---------------------------------------------------------------------
//  Rendu : maillages GPU et shader unique
// ---------------------------------------------------------------------
struct Mesh {
    GLuint vao = 0, vbo = 0;
    GLsizei n = 0;
    void upload(const MB& b, bool dyn) {
        if (!vao) {
            glGenVertexArrays(1, &vao);
            glGenBuffers(1, &vbo);
            glBindVertexArray(vao);
            glBindBuffer(GL_ARRAY_BUFFER, vbo);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 40, (void*)0);
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 40, (void*)12);
            glEnableVertexAttribArray(2);
            glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, 40, (void*)24);
        } else {
            glBindVertexArray(vao);
            glBindBuffer(GL_ARRAY_BUFFER, vbo);
        }
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(b.v.size() * sizeof(float)), b.v.empty() ? nullptr : b.v.data(),
                     dyn ? GL_DYNAMIC_DRAW : GL_STATIC_DRAW);
        n = (GLsizei)b.count();
        glBindVertexArray(0);
    }
    void draw(GLenum mode = GL_TRIANGLES) const {
        if (!n) return;
        glBindVertexArray(vao);
        glDrawArrays(mode, 0, n);
    }
};

static const char* VS = R"(#version 300 es
layout(location=0) in vec3 aP; layout(location=1) in vec3 aN; layout(location=2) in vec4 aC;
uniform mat4 uVP; uniform mat4 uM; uniform int uMode;
out vec3 vN; out vec4 vC; out vec3 vW;
void main(){ vec4 w=uM*vec4(aP,1.0); vW=w.xyz; vN=(uMode==3)?aN:mat3(uM)*aN; vC=aC; gl_Position=uVP*w; }
)";

// uMode : 0 éclairé (normale tournée vers l'œil), 1 éclairé lisse, 2 sans éclairage, 3 particule douce
static const char* FS = R"(#version 300 es
precision highp float;
precision highp int;
in vec3 vN; in vec4 vC; in vec3 vW;
uniform vec4 uTint; uniform vec3 uEye; uniform int uMode; uniform vec3 uFog; uniform float uFogOn;
uniform vec3 uSun; uniform float uSpec; uniform vec4 uFlash; uniform float uGamma;
out vec4 o;
void main(){
  vec4 base=vC*uTint; vec3 c;
  if(uMode>=2){
    c=base.rgb;
    if(uMode==3){ float r=clamp(1.0-length(vN.xy),0.0,1.0); base.a*=r*r; }
  } else {
    vec3 n=normalize(vN); vec3 v=normalize(uEye-vW);
    if(uMode==0 && dot(n,v)<0.0) n=-n;
    float hemi=n.y*0.5+0.5;
    vec3 amb=mix(vec3(0.26,0.15,0.08),vec3(0.55,0.50,0.44),hemi);
    float d=max(dot(n,uSun),0.0);
    float f=max(dot(n,normalize(vec3(0.4,0.4,-0.8))),0.0)*0.3;
    vec3 h=normalize(uSun+v); float s=pow(max(dot(n,h),0.0),80.0)*uSpec;
    vec3 fl=vec3(0.0);
    if(uFlash.w>0.0){ vec3 L=uFlash.xyz-vW; float dd=dot(L,L); fl=vec3(1.0,0.55,0.25)*uFlash.w*max(dot(n,normalize(L)),0.0)/(1.0+40.0*dd); }
    c=base.rgb*(amb+vec3(1.0,0.75,0.5)*d*1.25+vec3(f)+fl)+vec3(1.0,0.85,0.7)*s;
  }
  if(uFogOn>0.5){ float dist=length(vW-uEye); c=mix(c,uFog,clamp((dist-35.0)/300.0,0.0,1.0)); }
  if(uGamma>0.5) c=pow(max(c,vec3(0.0)),vec3(1.0/2.2));
  o=vec4(c,base.a);
}
)";

struct Prog {
    GLuint id = 0;
    GLint uVP, uM, uTint, uEye, uMode, uFog, uFogOn, uSun, uSpec, uFlash, uGamma;
};
static GLuint compile(GLenum t, const char* src) {
    GLuint s = glCreateShader(t);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[1024]; glGetShaderInfoLog(s, 1024, nullptr, log); LOG("Shader : %s", log); }
    return s;
}
static Prog makeProg() {
    Prog p;
    p.id = glCreateProgram();
    glAttachShader(p.id, compile(GL_VERTEX_SHADER, VS));
    glAttachShader(p.id, compile(GL_FRAGMENT_SHADER, FS));
    glLinkProgram(p.id);
    GLint ok = 0;
    glGetProgramiv(p.id, GL_LINK_STATUS, &ok);
    if (!ok) { char log[1024]; glGetProgramInfoLog(p.id, 1024, nullptr, log); LOG("Programme : %s", log); }
    p.uVP = glGetUniformLocation(p.id, "uVP"); p.uM = glGetUniformLocation(p.id, "uM");
    p.uTint = glGetUniformLocation(p.id, "uTint"); p.uEye = glGetUniformLocation(p.id, "uEye");
    p.uMode = glGetUniformLocation(p.id, "uMode"); p.uFog = glGetUniformLocation(p.id, "uFog");
    p.uFogOn = glGetUniformLocation(p.id, "uFogOn"); p.uSun = glGetUniformLocation(p.id, "uSun");
    p.uSpec = glGetUniformLocation(p.id, "uSpec"); p.uFlash = glGetUniformLocation(p.id, "uFlash");
    p.uGamma = glGetUniformLocation(p.id, "uGamma");
    return p;
}

// ---------------------------------------------------------------------
//  Monde du jeu
// ---------------------------------------------------------------------
struct Collider { V3 c; float ry; V3 h; int tag; };  // boîte tournée autour de Y ; tag 0 décor, 1 cible REJOUER
struct Bottle { V3 p; float ry, sc; int col; float cx, cz, sr, dist; bool alive; };
struct Shard { V3 p, v, rot, spin; float life, max, s0; int b; bool neck; };
struct Puff { V3 p, v; float life, max, s0, a; C4 c; bool add; };
struct Popup { V3 p; std::string s; float life, sc; };

static const int MAG = 6;
static const float RELOAD = 0.9f;
static const V3 HUD_POS = {-2.3f, 0, -3.2f};
static const V3 REPLAY_POS = {2.3f, 0, -3.2f};

struct Game {
    // rendu
    Prog prog;
    Mesh world, sky, bottle, stub, gun, drum, ball, hud, shards, fxSoft, fxAdd, pops, lines;
    MB neckSrc, shardSrc;
    bool gammaOut = false;
    C4 fog = hexc(0xf0b07c);
    V3 sun = norm(v3(-0.5f, 0.5f, 0.7f));
    C4 glassCol[5] = {hexc(0x2f8f4e, .55f), hexc(0x7a3d12, .6f), hexc(0xbfe3ee, .5f), hexc(0x2b5fae, .55f), hexc(0x3d7a2a, .55f)};

    // monde
    std::vector<Collider> cols;
    std::vector<Bottle> bottles;
    std::vector<Shard> shardList;
    std::vector<Puff> puffs;
    std::vector<Popup> popups;
    float hudRy = 0, replayRy = 0;

    // état
    int ammo = MAG, shots = 0, hitsN = 0, score = 0, bonus = 0, total = 0, best = 0;
    double startT = 0, endT = 0, now = 0;
    bool finished = false, reloading = false, laserOn = true, hudDirty = true;
    float reloadT = 0, recoil = 0, drumAng = 0, drumTarget = 0, flashT = 0, tracerT = 0, lastHud = 0;
    V3 tracerA, tracerB;

    // mains
    int gunHand = 1;
    bool handValid[2] = {false, false};
    V3 handP[2];
    Q handQ[2];
    float prevTrig[2] = {0, 0}, prevSqz[2] = {0, 0};
    bool prevBtn[2] = {false, false};
    V3 headP, headR = {1, 0, 0}, headU = {0, 1, 0};

    // sortie
    Mixer audio;
    std::string savePath;
    std::vector<float> hapticReq[2];  // demandes de vibration : amplitude, durée(ms)

    // -------------------------------------------------------------
    void solidBox(MB& w, V3 c, V3 s, float ry, C4 col, int tag = 0) {
        addBox(w, T(c) * RY(ry), s, col);
        cols.push_back({c, ry, s * 0.5f, tag});
    }
    void addBottle(float x, float y, float z, float cx, float cz, float sr) {
        Bottle b;
        b.p = v3(x, y, z); b.ry = R01() * 6.28f; b.sc = 0.92f + R01() * 0.16f; b.col = (int)(R01() * 4.999f);
        b.cx = cx; b.cz = cz; b.sr = sr; b.dist = std::sqrt(x * x + z * z); b.alive = true;
        bottles.push_back(b);
    }
    float table(MB& w, float x, float z, float h = .9f, float wd = 1.2f, float d = .6f) {
        C4 wood = hexc(0x9a6638), dark = hexc(0x6e4a30);
        solidBox(w, v3(x, h - .025f, z), v3(wd, .05f, d), 0, wood);
        for (int sx = -1; sx <= 1; sx += 2)
            for (int sz = -1; sz <= 1; sz += 2)
                addBox(w, T(x + sx * (wd / 2 - .06f), (h - .05f) / 2, z + sz * (d / 2 - .06f)), v3(.06f, h - .05f, .06f), dark);
        return h;
    }
    float barrel(MB& w, float x, float z) {
        static const float pr[] = {0, 0, .26f, 0, .3f, .2f, .31f, .45f, .3f, .7f, .26f, .9f, 0, .9f};
        addLathe(w, T(x, 0, z), pr, 7, 14, hexc(0x8a5a36), false);
        for (float y : {.15f, .75f}) addCyl(w, T(x, y, z), .305f, .305f, .035f, 14, hexc(0x3a3632), false);
        cols.push_back({v3(x, .45f, z), 0, v3(.3f, .45f, .3f), 0});
        return .9f;
    }
    float crates(MB& w, float x, float z) {
        C4 wood = hexc(0xa06a3a);
        solidBox(w, v3(x, .3f, z), v3(.6f, .6f, .6f), 0, wood);
        solidBox(w, v3(x + .03f, .875f, z), v3(.55f, .55f, .55f), .25f, shade(wood, 1.1f));
        return 1.15f;
    }
    float fence(MB& w, float z, const std::vector<float>& xs) {
        C4 dark = hexc(0x6e4a30), wood = hexc(0x9a6638);
        for (float x : xs) solidBox(w, v3(x, .575f, z), v3(.1f, 1.15f, .1f), 0, dark);
        float a = xs.front(), b = xs.back();
        for (float y : {.45f, .9f}) solidBox(w, v3((a + b) / 2, y, z + .07f), v3(b - a, .08f, .04f), 0, wood);
        return 1.15f;
    }
    float rock(MB& w, float x, float z) {
        addSphere(w, T(x, .35f, z) * S3(1.4f, .75f, 1.1f), .6f, 7, 4, hexc(0xa8714c));
        cols.push_back({v3(x, .4f, z), 0, v3(.8f, .42f, .62f), 0});
        solidBox(w, v3(x, .83f, z), v3(.42f, .07f, .42f), 0, hexc(0x9c6844));
        return .865f;
    }
    void sign(MB& w, float x, float z, const char* txt) {
        float a = std::atan2(-x, -z);
        addBox(w, T(x, .4f, z), v3(.06f, .8f, .06f), hexc(0x6e4a30));
        addBox(w, T(x, .8f, z) * RY(a), v3(.5f, .25f, .03f), hexc(0xe8d2a8));
        addText(w, T(x, .8f, z) * RY(a) * T(0, 0, .017f), txt, .016f, hexc(0x3a1f0b), 1, 0, 0);
    }
    void cactus(MB& w, float x, float z, float s) {
        C4 g = hexc(0x5d8a3c);
        M4 B = T(x, 0, z) * RY(R01() * 6.28f) * S(s);
        addCyl(w, B * T(0, 1.5f, 0), .2f, .25f, 3, 7, g);
        addSphere(w, B * T(0, 3, 0), .2f, 7, 4, g);
        float arms[2][2] = {{1, 1.3f}, {-1, 1.8f}};
        for (auto& a : arms) {
            addCyl(w, B * T(a[0] * .38f, a[1], 0) * RZ(PI / 2), .13f, .13f, .5f, 6, g, false);
            addCyl(w, B * T(a[0] * .6f, a[1] + .45f, 0), .13f, .13f, .9f, 6, g);
            addSphere(w, B * T(a[0] * .6f, a[1] + .9f, 0), .13f, 6, 3, g);
        }
    }

    void buildWorld() {
        MB w;
        // --- sol : grille plus fine près du joueur
        std::vector<float> xs;
        for (float x = -40; x <= 40.01f; x += 2) xs.push_back(x);
        for (float x = 40 * 1.15f; x < 480; x *= 1.15f) { xs.push_back(x); xs.insert(xs.begin(), -x); }
        auto hcol = [&](float x, float z) {
            unsigned h = (unsigned)((int)(x * 7.3f) * 73856093) ^ (unsigned)((int)(z * 5.1f) * 19349663);
            float k = 0.86f + (h % 1000) / 1000.f * 0.24f;
            return shade(hexc(0xd69c63), k);
        };
        for (size_t i = 0; i + 1 < xs.size(); i++)
            for (size_t j = 0; j + 1 < xs.size(); j++) {
                float x0 = xs[i], x1 = xs[i + 1], z0 = xs[j], z1 = xs[j + 1];
                V3 n = v3(0, 1, 0);
                V3 a = v3(x0, 0, z0), b = v3(x1, 0, z0), c = v3(x1, 0, z1), d = v3(x0, 0, z1);
                C4 ca = hcol(x0, z0), cb = hcol(x1, z0), cc = hcol(x1, z1), cd = hcol(x0, z1);
                w.vert(a, n, ca); w.vert(c, n, cc); w.vert(b, n, cb);
                w.vert(a, n, ca); w.vert(d, n, cd); w.vert(c, n, cc);
            }
        // touffes d'herbe sèche et cailloux
        for (int i = 0; i < 220; i++) {
            float a = R01() * 6.28f, r = 3 + R01() * 50;
            float x = std::cos(a) * r, z = -std::fabs(std::sin(a) * r) + 8 * R01();
            if (std::fabs(x) < 1.5f && z > -2) continue;
            if (R01() < .6f) addCyl(w, T(x, .12f, z) * RY(R01() * 6), 0, .12f + R01() * .1f, .25f + R01() * .2f, 4, hexc(0xb59a55), false);
            else addSphere(w, T(x, .03f, z) * S3(1, .6f, 1), .05f + R01() * .1f, 5, 3, hexc(0x9a7a5c));
        }
        // mesas au loin
        float mesas[6][4] = {{-110, -190, 40, 32}, {70, -230, 55, 40}, {170, -130, 35, 26}, {-190, -80, 45, 30}, {10, -300, 70, 50}, {-40, -250, 30, 22}};
        for (auto& m : mesas) addCyl(w, T(m[0], m[3] / 2, m[1]), m[2] * .8f, m[2], m[3], 7, hexc(0xb8643a));
        // cactus
        for (int i = 0; i < 26; i++) cactus(w, (R01() < .5f ? -1 : 1) * (7 + R01() * 45), 15 - R01() * 95, .6f + R01() * .7f);
        for (int i = 0; i < 10; i++) cactus(w, -30 + R01() * 60, -55 - R01() * 60, .7f + R01() * .7f);

        // --- le stand
        C4 wood = hexc(0x9a6638), dark = hexc(0x6e4a30);
        solidBox(w, v3(0, 1.0f, -.8f), v3(2.6f, .08f, .55f), 0, wood);
        solidBox(w, v3(0, .48f, -1.05f), v3(2.6f, .96f, .06f), 0, dark);
        for (float sx : {-1.3f, 1.3f})
            for (float sz : {-1.05f, 1.1f}) addBox(w, T(sx, 1.35f, sz), v3(.1f, 2.7f, .1f), dark);
        addBox(w, T(0, 2.73f, 0) * RX(.06f), v3(3, .06f, 2.6f), wood);
        // une lanterne et une boîte de balles sur le comptoir
        addBox(w, T(-.9f, 1.09f, -.8f) * RY(.4f), v3(.16f, .1f, .1f), hexc(0x7a2a1a));
        addCyl(w, T(.95f, 1.12f, -.78f), .05f, .06f, .16f, 8, hexc(0x2e2a26));

        // --- supports et bouteilles (distances 5 à 45 m)
        float top = table(w, 0, -5);
        for (float dx : {-.4f, 0.f, .4f}) addBottle(dx, top, -5, 0, -5, .65f);
        sign(w, 1.1f, -5.1f, "5 M");
        top = barrel(w, -1.8f, -9);
        addBottle(-1.93f, top, -9, -1.8f, -9, .3f); addBottle(-1.67f, top, -9.05f, -1.8f, -9, .3f);
        top = barrel(w, 1.7f, -9.6f);
        addBottle(1.57f, top, -9.6f, 1.7f, -9.6f, .3f); addBottle(1.83f, top, -9.55f, 1.7f, -9.6f, .3f);
        sign(w, 3.0f, -9.4f, "9 M");
        top = crates(w, -.6f, -14);
        addBottle(-.74f, top, -14, -.6f, -14, .3f); addBottle(-.46f, top, -13.95f, -.6f, -14, .3f);
        sign(w, .5f, -14, "14 M");
        top = fence(w, -20, {-3, -1.5f, 0, 1.5f, 3});
        for (float x : {-3.f, -1.5f, 1.5f, 3.f}) addBottle(x, top, -20, x, -20, .06f);
        sign(w, 4.2f, -20, "20 M");
        top = table(w, 2.2f, -30);
        addBottle(1.95f, top, -30, 2.2f, -30, .65f); addBottle(2.45f, top, -30, 2.2f, -30, .65f);
        sign(w, 3.4f, -30, "30 M");
        top = rock(w, -2.6f, -45);
        addBottle(-2.6f, top, -45, -2.6f, -45, .22f);
        sign(w, -1.3f, -45, "45 M");

        // --- tableau des scores (le texte est dynamique)
        hudRy = std::atan2(-HUD_POS.x, -HUD_POS.z);
        M4 H = T(HUD_POS) * RY(hudRy);
        for (float sx : {-.7f, .7f}) addBox(w, H * T(sx, 1.22f, -.04f), v3(.08f, 2.45f, .08f), dark);
        addBox(w, H * T(0, 1.75f, -.03f), v3(1.62f, 1.37f, .04f), hexc(0x3a2412));
        for (int i = 0; i < 5; i++) addRect(w, H * T(0, 0, -.005f), -.75f, 1.125f + i * .25f, 1.5f, .245f, hexc(i % 2 ? 0x56361c : 0x4c3018));
        cols.push_back({xform(H, v3(0, 1.75f, -.03f)), hudRy, v3(.81f, .69f, .04f), 0});

        // --- cible REJOUER
        replayRy = std::atan2(-REPLAY_POS.x, -REPLAY_POS.z);
        M4 P = T(REPLAY_POS) * RY(replayRy);
        addBox(w, P * T(0, .65f, -.05f), v3(.08f, 1.3f, .08f), dark);
        addCyl(w, P * T(0, 1.5f, -.02f) * RX(PI / 2), .37f, .37f, .04f, 24, dark);
        float rr[5] = {.36f, .29f, .22f, .15f, .08f};
        for (int i = 0; i < 5; i++) addDisc(w, P * T(0, 1.5f, .001f + i * .002f), rr[i], 32, hexc(i % 2 ? 0xf3e3c7 : 0xc0392b));
        addRect(w, P * T(0, 1.5f, .013f), -.37f, -.06f, .74f, .12f, hexc(0x2a1608));
        addText(w, P * T(0, 1.5f, .016f), "REJOUER", .012f, hexc(0xffd27a), 1, 0, 0);
        cols.push_back({xform(P, v3(0, 1.5f, 0)), replayRy, v3(.37f, .37f, .04f), 1});

        world.upload(w, false);
        LOG("Monde : %zu sommets", w.count());
    }

    void buildSky() {
        MB s;
        C4 top = c4(.3f, .48f, .78f), hor = c4(.94f, .69f, .486f), low = c4(.86f, .6f, .42f);
        int seg = 48, rings = 24;
        auto col = [&](V3 d) {
            float h = d.y;
            C4 c;
            if (h > 0) {
                float k = std::pow(std::min(1.f, std::max(0.f, h / .6f)), .7f);
                c = c4(hor.r + (top.r - hor.r) * k, hor.g + (top.g - hor.g) * k, hor.b + (top.b - hor.b) * k);
            } else {
                float k = std::min(1.f, -h / .2f);
                c = c4(hor.r + (low.r - hor.r) * k, hor.g + (low.g - hor.g) * k, hor.b + (low.b - hor.b) * k);
            }
            float sv = std::max(0.f, dot(d, sun));
            float g = std::pow(sv, 8.f) * .35f + std::pow(sv, 120.f) * .8f;
            return c4(toLin(std::min(1.f, c.r + g)), toLin(std::min(1.f, c.g + g * .75f)), toLin(std::min(1.f, c.b + g * .45f)));
        };
        for (int j = 0; j < rings; j++) {
            float p0 = PI * j / rings - PI / 2, p1 = PI * (j + 1) / rings - PI / 2;
            for (int i = 0; i < seg; i++) {
                float a0 = 2 * PI * i / seg, a1 = 2 * PI * (i + 1) / seg;
                auto D = [&](float a, float p) { return v3(std::cos(a) * std::cos(p), std::sin(p), std::sin(a) * std::cos(p)); };
                V3 d[4] = {D(a0, p0), D(a1, p0), D(a1, p1), D(a0, p1)};
                int idx[6] = {0, 1, 2, 0, 2, 3};
                for (int k : idx) s.vert(d[k] * 500.f, v3(0, 1, 0), col(d[k]));
            }
        }
        sky.upload(s, false);
    }

    void buildProps() {
        // bouteille (profil en mètres)
        static const float bp[] = {0, 0, .033f, 0, .036f, .006f, .036f, .17f, .032f, .2f, .016f, .235f, .013f, .29f, .015f, .295f, .015f, .305f, 0, .305f};
        MB b; addLathe(b, I4(), bp, 10, 20, c4(1, 1, 1), true); bottle.upload(b, false);
        static const float np[] = {.03f, 0, .016f, .035f, .013f, .09f, .015f, .095f, .015f, .105f, 0, .105f};
        addLathe(neckSrc, I4(), np, 6, 10, c4(1, 1, 1), false);
        // culot cassé : cylindre ouvert au bord déchiqueté
        MB st;
        for (int i = 0; i < 12; i++) {
            float a0 = 2 * PI * i / 12, a1 = 2 * PI * (i + 1) / 12;
            float h0 = .05f - std::fmod(i * 0.37f, 1.f) * .035f, h1 = .05f - std::fmod((i + 1) * 0.37f, 1.f) * .035f;
            if (i == 11) h1 = .05f;
            V3 p0 = v3(std::cos(a0) * .036f, 0, std::sin(a0) * .036f), p1 = v3(std::cos(a1) * .036f, 0, std::sin(a1) * .036f);
            st.quad(p0, p1, p1 + v3(0, h1, 0), p0 + v3(0, h0, 0), c4(1, 1, 1));
            st.tri(v3(0, .004f, 0), p0 + v3(0, .004f, 0), p1 + v3(0, .004f, 0), c4(1, 1, 1));
        }
        stub.upload(st, false);
        // éclat de verre : petit tétraèdre aplati
        V3 t[4] = {v3(.016f, .006f, .02f), v3(-.016f, .006f, .02f), v3(0, -.006f, -.022f), v3(0, .006f, -.01f)};
        shardSrc.tri(t[0], t[1], t[2], c4(1, 1, 1)); shardSrc.tri(t[0], t[2], t[3], c4(1, 1, 1));
        shardSrc.tri(t[1], t[3], t[2], c4(1, 1, 1)); shardSrc.tri(t[0], t[3], t[1], c4(1, 1, 1));

        // revolver (le canon pointe vers -Z, comme le rayon de visée de la manette)
        MB g;
        C4 steel = hexc(0x3b3d42), wood = hexc(0x6e3b1c), light = hexc(0x8c8f96);
        addCyl(g, T(0, .015f, -.11f) * RX(PI / 2), .0085f, .0085f, .16f, 10, steel);
        addBox(g, T(0, .024f, -.11f), v3(.008f, .008f, .16f), steel);
        addBox(g, T(0, .031f, -.186f), v3(.004f, .009f, .006f), steel);
        addBox(g, T(0, .008f, 0), v3(.026f, .042f, .075f), steel);
        addBox(g, T(0, .034f, .04f) * RX(-.5f), v3(.008f, .02f, .012f), steel);
        addBox(g, T(0, -.048f, .052f) * RX(.42f), v3(.024f, .105f, .038f), wood);
        addCyl(g, T(0, -.094f, .074f) * RZ(PI / 2), .014f, .014f, .025f, 10, steel);
        for (int k = 0; k <= 6; k++) {
            float a = PI * k / 6;
            addBox(g, T(0, -.014f - .016f * std::sin(a), -.012f + .016f * std::cos(a)) * RX(-a), v3(.004f, .004f, .009f), steel);
        }
        addBox(g, T(0, -.02f, -.008f) * RX(.3f), v3(.004f, .016f, .005f), light);
        gun.upload(g, false);
        MB d; addCyl(d, RX(PI / 2), .02f, .02f, .042f, 6, light); drum.upload(d, false);
        MB bl; addSphere(bl, I4(), .028f, 10, 6, hexc(0x5a3a22)); ball.upload(bl, false);
    }

    // -------------------------------------------------------------
    //  Tableau des scores
    // -------------------------------------------------------------
    double elapsed() const { return finished ? endT - startT : (startT > 0 ? now - startT : 0); }
    void buildHud() {
        MB h;
        M4 B = T(HUD_POS) * RY(hudRy) * T(0, 1.75f, .004f);
        C4 gold = hexc(0xffd27a), cream = hexc(0xf3e3c7), white = c4(1, 1, 1);
        addText(h, B, "STAND DE TIR", .017f, gold, 1, 0, .5f);
        char buf[64];
        const char* labels[5] = {"SCORE", "BOUTEILLES", "PR^CISION", "TEMPS", "RECORD"};
        std::string vals[5];
        vals[0] = std::to_string(finished ? total : score);
        snprintf(buf, sizeof buf, "%d/%d", hitsN, (int)bottles.size()); vals[1] = buf;
        if (shots) { snprintf(buf, sizeof buf, "%d%%", (int)std::lround(100.0 * hitsN / shots)); vals[2] = buf; } else vals[2] = "-";
        snprintf(buf, sizeof buf, "%.1f S", elapsed()); vals[3] = buf;
        vals[4] = best ? std::to_string(best) : "-";
        for (int i = 0; i < 5; i++) {
            float y = .3f - i * .11f;
            addText(h, B, labels[i], .011f, cream, 0, -.66f, y);
            addText(h, B, vals[i].c_str(), .012f, white, 2, .66f, y);
        }
        addText(h, B, "BARILLET", .011f, cream, 0, -.66f, -.27f);
        for (int i = 0; i < MAG; i++) {
            float x = .66f - .04f - (MAG - 1 - i) * .075f;
            C4 c = (i < ammo && !reloading) ? hexc(0xe2b043) : hexc(0x2a1a0c);
            addRect(h, B, x - .02f, -.29f, .04f, .04f, c);
        }
        const char* m1 = "";
        const char* m2 = "";
        std::string tmp;
        if (finished) { tmp = "TERMIN^ ! BONUS +" + std::to_string(bonus); m1 = tmp.c_str(); m2 = "TIRE SUR LA CIBLE REJOUER"; }
        else if (reloading) m1 = "RECHARGEMENT...";
        else if (ammo == 0) { m1 = "BARILLET VIDE !"; m2 = "POIGN^E OU CANON VERS LE SOL"; }
        else if (startT == 0) { m1 = "TIRE SUR UNE BOUTEILLE"; m2 = "POUR LANCER LE CHRONO"; }
        addText(h, B, m1, .0105f, gold, 1, 0, -.42f);
        addText(h, B, m2, .0078f, cream, 1, 0, -.53f);
        hud.upload(h, true);
        hudDirty = false;
    }

    // -------------------------------------------------------------
    //  Tir
    // -------------------------------------------------------------
    static bool rayBox(V3 o, V3 d, const Collider& k, float& t) {
        V3 lo = rotY(o - k.c, -k.ry), ld = rotY(d, -k.ry);
        float tmin = 0, tmax = 1e9f;
        float oo[3] = {lo.x, lo.y, lo.z}, dd[3] = {ld.x, ld.y, ld.z}, hh[3] = {k.h.x, k.h.y, k.h.z};
        for (int i = 0; i < 3; i++) {
            if (std::fabs(dd[i]) < 1e-8f) { if (oo[i] < -hh[i] || oo[i] > hh[i]) return false; continue; }
            float t1 = (-hh[i] - oo[i]) / dd[i], t2 = (hh[i] - oo[i]) / dd[i];
            if (t1 > t2) std::swap(t1, t2);
            tmin = std::max(tmin, t1); tmax = std::min(tmax, t2);
            if (tmin > tmax) return false;
        }
        t = tmin;
        return tmin > 0;
    }
    static bool rayCyl(V3 o, V3 d, V3 base, float r, float h, float& t) {
        float ox = o.x - base.x, oz = o.z - base.z;
        float a = d.x * d.x + d.z * d.z;
        if (a < 1e-9f) return false;
        float b = 2 * (ox * d.x + oz * d.z), c = ox * ox + oz * oz - r * r;
        float disc = b * b - 4 * a * c;
        if (disc < 0) return false;
        float s = std::sqrt(disc);
        for (float tt : {(-b - s) / (2 * a), (-b + s) / (2 * a)}) {
            if (tt <= 0) continue;
            float y = o.y + d.y * tt;
            if (y >= base.y && y <= base.y + h) { t = tt; return true; }
        }
        return false;
    }
    // kind : 0 rien, 1 décor, 2 bouteille, 3 REJOUER
    int cast(V3 o, V3 d, float far, float& tHit, int& idx) {
        int kind = 0; tHit = far; idx = -1;
        if (d.y < -1e-6f) { float t = -o.y / d.y; if (t > 0 && t < tHit) { tHit = t; kind = 1; } }
        for (const Collider& k : cols) {
            float t;
            if (rayBox(o, d, k, t) && t < tHit) { tHit = t; kind = k.tag == 1 ? 3 : 1; }
        }
        for (size_t i = 0; i < bottles.size(); i++) {
            const Bottle& b = bottles[i];
            if (!b.alive) continue;
            float t;
            if (rayCyl(o, d, b.p, .05f * b.sc, .33f * b.sc, t) && t < tHit) { tHit = t; kind = 2; idx = (int)i; }
        }
        return kind;
    }

    M4 gunPose() const { return poseM(handP[gunHand], handQ[gunHand]); }
    V3 muzzle() const { return xform(gunPose(), v3(0, .015f, -.192f)); }
    V3 aimDir() const { return qrot(handQ[gunHand], v3(0, 0, -1)); }
    float panOf(V3 p) const { return dot(norm(p - headP), headR); }
    void haptic(float amp, float ms) { hapticReq[gunHand].push_back(amp); hapticReq[gunHand].push_back(ms); }

    void puff(V3 p, C4 c, int n, float size, float speed, bool add) {
        for (int i = 0; i < n; i++) {
            Puff f;
            f.p = p; f.v = v3(R01() - .5f, R01() * .8f + .2f, R01() - .5f) * speed;
            f.life = 0; f.max = .5f + R01() * .5f; f.s0 = size * (.6f + R01() * .8f); f.a = .65f; f.c = c; f.add = add;
            puffs.push_back(f);
        }
    }

    void fire() {
        if (reloading || !handValid[gunHand]) return;
        if (ammo <= 0) { audio.play(audio.clickLow, 1, panOf(muzzle())); haptic(.2f, 20); hudDirty = true; return; }
        ammo--;
        if (!finished) { shots++; if (startT == 0) startT = now; }
        drumTarget += PI / 3; recoil = 1; flashT = .05f;
        V3 o = muzzle(), d = aimDir();
        audio.play(audio.shot, 1, panOf(o) * .5f);
        haptic(1, 80);
        float t; int idx;
        int kind = cast(o, d, 250, t, idx);
        tracerA = o; tracerB = o + d * t; tracerT = .06f;
        puff(o, c4(.6f, .6f, .6f), 3, .04f, .25f, false);
        if (kind == 2) breakBottle(idx, d);
        else if (kind == 3) { puff(tracerB, c4(1, 1, 1), 6, .08f, 1, false); resetGame(); return; }
        else if (kind == 1) {
            puff(tracerB, hexc(0xc89a66), 6, .08f + t * .006f, .8f, false);
            if (R01() < .35f) audio.play(audio.ricochet, 1 / (1 + t / 15), panOf(tracerB), t / 343.f);
        }
        hudDirty = true;
    }

    void breakBottle(int i, V3 dir) {
        Bottle& b = bottles[i];
        b.alive = false;
        int pts = 10 + (int)std::lround(b.dist * 2);
        if (!finished) { hitsN++; score += pts; }
        for (int k = 0; k < 28; k++) {
            float a = R01() * 2 * PI, r = R01() * .035f;
            Shard s;
            s.p = v3(b.p.x + std::cos(a) * r, b.p.y + .06f + R01() * .24f, b.p.z + std::sin(a) * r);
            s.v = v3(std::cos(a), 0, std::sin(a)) * (.6f + R01() * 2.2f) + dir * (.8f + R01() * 2.5f);
            s.v.y += .8f + R01() * 2.6f;
            s.rot = v3(R01() * 6, R01() * 6, R01() * 6);
            s.spin = v3(R01() - .5f, R01() - .5f, R01() - .5f) * 30;
            s.life = 0; s.max = 5 + R01() * 2; s.s0 = .5f + R01() * 1.1f; s.b = i; s.neck = false;
            shardList.push_back(s);
        }
        Shard n;
        n.p = b.p + v3(0, .2f, 0);
        n.v = dir * (1.5f + R01()) + v3(R01() - .5f, 2.5f + R01(), R01() - .5f);
        n.rot = v3(0, 0, 0); n.spin = v3(R01() - .5f, R01() - .5f, R01() - .5f) * 20;
        n.life = 0; n.max = 6; n.s0 = b.sc; n.b = i; n.neck = true;
        shardList.push_back(n);
        V3 pos = b.p + v3(0, .15f, 0);
        puff(pos, c4(1, 1, 1), 8, .05f + b.dist * .003f, 2.2f, true);
        audio.play(audio.glass[(int)(R01() * 2.999f)], 1 / (1 + b.dist / 7), panOf(pos), b.dist / 343.f);
        haptic(.5f, 40);
        if (!finished) {
            popups.push_back({pos, "+" + std::to_string(pts), 0, .25f + b.dist * .035f});
            bool all = true;
            for (const Bottle& x : bottles) if (x.alive) all = false;
            if (all) finish();
        }
    }

    void finish() {
        finished = true; endT = now;
        double t = endT - startT, acc = (double)hitsN / std::max(1, shots);
        bonus = std::max(0, (int)std::lround((120 - t) * 4)) + (int)std::lround(acc * 150);
        total = score + bonus;
        if (total > best) { best = total; saveBest(); }
        audio.play(audio.win, 1, 0);
        hudDirty = true;
    }
    void resetGame() {
        for (Bottle& b : bottles) b.alive = true;
        shardList.clear();
        ammo = MAG; shots = hitsN = score = bonus = total = 0; startT = endT = 0;
        finished = false; reloading = false;
        audio.play(audio.reload, 1, 0);
        hudDirty = true;
    }
    void reload() {
        if (reloading || ammo == MAG) return;
        reloading = true; reloadT = RELOAD;
        audio.play(audio.reload, 1, panOf(muzzle()) * .5f);
        haptic(.3f, 30);
        hudDirty = true;
    }
    void loadBest() {
        FILE* f = fopen(savePath.c_str(), "r");
        if (f) { if (fscanf(f, "%d", &best) != 1) best = 0; fclose(f); }
    }
    void saveBest() {
        FILE* f = fopen(savePath.c_str(), "w");
        if (f) { fprintf(f, "%d\n", best); fclose(f); }
    }

    // -------------------------------------------------------------
    //  Entrées (appelé à chaque image avec l'état des manettes)
    // -------------------------------------------------------------
    void input(int h, float trig, float sqz, bool btn) {
        if (trig > .6f && prevTrig[h] <= .6f) {
            if (h != gunHand && handValid[h]) { gunHand = h; audio.play(audio.click, 1, panOf(handP[h])); }
            else fire();
        }
        if (h == gunHand && sqz > .6f && prevSqz[h] <= .6f) reload();
        if (h == gunHand && btn && !prevBtn[h]) { laserOn = !laserOn; audio.play(audio.clickHigh, 1, 0); }
        prevTrig[h] = trig; prevSqz[h] = sqz; prevBtn[h] = btn;
    }

    void update(float dt) {
        now += dt;
        if (handValid[gunHand] && aimDir().y < -.82f && ammo < MAG && !reloading) reload();
        recoil = std::max(0.f, recoil - dt * 7);
        if (reloading) {
            reloadT -= dt;
            if (reloadT <= 0) { reloading = false; ammo = MAG; hudDirty = true; }
        }
        drumAng += (drumTarget - drumAng) * std::min(1.f, dt * 25);
        flashT -= dt; tracerT -= dt;
        // éclats
        for (size_t i = 0; i < shardList.size();) {
            Shard& s = shardList[i];
            s.life += dt;
            s.v.y -= 9.8f * dt;
            s.p = s.p + s.v * dt;
            s.rot = s.rot + s.spin * dt;
            const Bottle& b = bottles[s.b];
            float floorY = (s.p.y > b.p.y - .04f && std::hypot(s.p.x - b.cx, s.p.z - b.cz) < b.sr) ? b.p.y : 0.f;
            if (s.p.y < floorY + .004f) {
                s.p.y = floorY + .004f;
                if (s.v.y < 0) s.v.y *= -.25f;
                s.v.x *= .5f; s.v.z *= .5f; s.spin = s.spin * .4f;
            }
            if (s.life >= s.max) { s = shardList.back(); shardList.pop_back(); } else i++;
        }
        for (size_t i = 0; i < puffs.size();) {
            Puff& p = puffs[i];
            p.life += dt; p.p = p.p + p.v * dt; p.v = p.v * (1 - dt * 2);
            if (p.life >= p.max) { p = puffs.back(); puffs.pop_back(); } else i++;
        }
        for (size_t i = 0; i < popups.size();) {
            Popup& p = popups[i];
            p.life += dt; p.p.y += dt * .5f * p.sc;
            if (p.life >= 1.4f) { p = popups.back(); popups.pop_back(); } else i++;
        }
        if (startT > 0 && !finished && now - lastHud > .1) { lastHud = (float)now; hudDirty = true; }
        if (hudDirty) buildHud();
    }

    // -------------------------------------------------------------
    //  Géométrie dynamique (une fois par image, partagée par les deux yeux)
    // -------------------------------------------------------------
    M4 gunDrawM;
    M4 drumDrawM;
    V3 laserEnd;
    bool laserHit = false;
    void buildDynamic() {
        // revolver : recul et bascule pendant le rechargement
        float tilt = reloading ? std::sin(std::min(1.f, 1 - reloadT / RELOAD) * PI) * .8f : 0;
        gunDrawM = gunPose() * T(0, 0, recoil * .035f) * RX(recoil * recoil * .55f) * RZ(tilt);
        drumDrawM = gunDrawM * T(tilt * .028f, .012f, -.012f) * RZ(drumAng);

        MB sh;
        for (const Shard& s : shardList) {
            float k = s.life > s.max - 1 ? std::max(0.f, s.max - s.life) : 1.f;
            M4 M = T(s.p) * RX(s.rot.x) * RY(s.rot.y) * RZ(s.rot.z) * S(s.s0 * k);
            C4 c = glassCol[bottles[s.b].col];
            c.a = std::min(.8f, c.a + .2f);
            appendX(sh, s.neck ? neckSrc : shardSrc, M, c, true);
        }
        shards.upload(sh, true);

        MB soft, add, pp, ln;
        auto bb = [&](MB& m, V3 p, float s, C4 c) {
            V3 r = headR * s, u = headU * s;
            V3 a = p - r - u, b = p + r - u, cc = p + r + u, d = p - r + u;
            m.vert(a, v3(-1, -1, 0), c); m.vert(b, v3(1, -1, 0), c); m.vert(cc, v3(1, 1, 0), c);
            m.vert(a, v3(-1, -1, 0), c); m.vert(cc, v3(1, 1, 0), c); m.vert(d, v3(-1, 1, 0), c);
        };
        for (const Puff& p : puffs) {
            float k = p.life / p.max;
            C4 c = p.c; c.a = p.a * (1 - k);
            bb(p.add ? add : soft, p.p, p.s0 * (1 + k * 3), c);
        }
        if (flashT > 0 && handValid[gunHand]) bb(add, xform(gunPose(), v3(0, .015f, -.23f)), .04f, c4(1, .75f, .4f, 1));
        laserHit = false;
        if (laserOn && handValid[gunHand]) {
            float t; int idx;
            V3 o = muzzle(), d = aimDir();
            int kind = cast(o, d, 80, t, idx);
            laserEnd = o + d * t;
            laserHit = kind != 0;
            ln.vert(o, v3(0, 0, 0), c4(1, .08f, .03f, .45f));
            ln.vert(laserEnd, v3(0, 0, 0), c4(1, .08f, .03f, .45f));
            if (laserHit) bb(add, laserEnd - d * .01f, .012f + t * .004f, c4(1, .15f, .08f, 1));
        }
        if (tracerT > 0) {
            float a = tracerT / .06f * .9f;
            ln.vert(tracerA, v3(0, 0, 0), c4(1, .85f, .55f, a));
            ln.vert(tracerB, v3(0, 0, 0), c4(1, .85f, .55f, a));
        }
        for (const Popup& p : popups) {
            float k = p.life / 1.4f;
            C4 c = hexc(0xffd27a, 1 - std::max(0.f, (k - .5f) * 2));
            V3 back = cross(headR, headU);
            M4 M = basisM(headR, headU, back, p.p + v3(0, .25f + p.sc * .3f, 0));
            addText(pp, M, p.s.c_str(), p.sc * .06f, c, 1, 0, 0);
        }
        fxSoft.upload(soft, true); fxAdd.upload(add, true); pops.upload(pp, true); lines.upload(ln, true);
    }

    // -------------------------------------------------------------
    //  Dessin d'un œil
    // -------------------------------------------------------------
    void setM(const M4& m) { glUniformMatrix4fv(prog.uM, 1, GL_FALSE, m.m); }
    void setTint(C4 c) { glUniform4f(prog.uTint, c.r, c.g, c.b, c.a); }
    void render(const M4& VP, V3 eye) {
        glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LEQUAL); glDisable(GL_CULL_FACE);
        C4 cc = fog;
        if (gammaOut) cc = c4(std::pow(fog.r, 1 / 2.2f), std::pow(fog.g, 1 / 2.2f), std::pow(fog.b, 1 / 2.2f));
        glClearColor(cc.r, cc.g, cc.b, 1);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(prog.id);
        glUniformMatrix4fv(prog.uVP, 1, GL_FALSE, VP.m);
        glUniform3f(prog.uEye, eye.x, eye.y, eye.z);
        glUniform3f(prog.uSun, sun.x, sun.y, sun.z);
        glUniform3f(prog.uFog, fog.r, fog.g, fog.b);
        glUniform1f(prog.uGamma, gammaOut ? 1.f : 0.f);
        V3 mz = handValid[gunHand] ? muzzle() : v3(0, -100, 0);
        glUniform4f(prog.uFlash, mz.x, mz.y, mz.z, flashT > 0 ? 3.f : 0.f);
        setTint(c4(1, 1, 1));

        // ciel
        glDepthMask(GL_FALSE);
        glUniform1i(prog.uMode, 2); glUniform1f(prog.uFogOn, 0); setM(T(eye)); sky.draw();
        glDepthMask(GL_TRUE);
        glUniform1f(prog.uFogOn, 1);

        // décor
        glUniform1i(prog.uMode, 0); glUniform1f(prog.uSpec, .08f); setM(I4()); world.draw();
        glUniform1i(prog.uMode, 2); hud.draw();

        // revolver et main libre
        glUniform1i(prog.uMode, 0);
        if (handValid[gunHand]) {
            glUniform1f(prog.uSpec, .9f);
            setM(gunDrawM); gun.draw();
            setM(drumDrawM); drum.draw();
        }
        int other = 1 - gunHand;
        if (handValid[other]) { glUniform1f(prog.uSpec, .2f); setM(poseM(handP[other], handQ[other])); ball.draw(); }

        // transparents : verre (du plus loin au plus proche)
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); glDepthMask(GL_FALSE);
        std::vector<int> order(bottles.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return len(bottles[a].p - eye) > len(bottles[b].p - eye); });
        glUniform1f(prog.uSpec, 1.6f);
        for (int i : order) {
            const Bottle& b = bottles[i];
            setM(T(b.p) * RY(b.ry) * S(b.sc));
            setTint(glassCol[b.col]);
            if (b.alive) { glUniform1i(prog.uMode, 1); bottle.draw(); }
            else { glUniform1i(prog.uMode, 0); stub.draw(); }
        }
        setTint(c4(1, 1, 1));
        glUniform1i(prog.uMode, 0); glUniform1f(prog.uSpec, 1.2f); setM(I4()); shards.draw();
        glUniform1i(prog.uMode, 3); fxSoft.draw();
        glUniform1i(prog.uMode, 2); pops.draw();
        glBlendFunc(GL_SRC_ALPHA, GL_ONE);
        glUniform1i(prog.uMode, 3); fxAdd.draw();
        glUniform1i(prog.uMode, 2); lines.draw(GL_LINES);
        glDepthMask(GL_TRUE); glDisable(GL_BLEND);
        glBindVertexArray(0);
    }

    void initGL() {
        initFont();
        prog = makeProg();
        buildWorld();
        buildSky();
        buildProps();
        buildHud();
    }
};

// ---------------------------------------------------------------------
//  OpenXR + EGL
// ---------------------------------------------------------------------
struct SwapEye {
    XrSwapchain sc = XR_NULL_HANDLE;
    int w = 0, h = 0;
    std::vector<XrSwapchainImageOpenGLESKHR> imgs;
    std::vector<GLuint> fbos, depths;
};

struct App {
    android_app* app = nullptr;
    bool resumed = false;
    XrInstance inst = XR_NULL_HANDLE;
    XrSystemId sys = XR_NULL_SYSTEM_ID;
    XrSession session = XR_NULL_HANDLE;
    XrSpace local = XR_NULL_HANDLE, stage = XR_NULL_HANDLE;
    XrSessionState state = XR_SESSION_STATE_UNKNOWN;
    bool running = false, exitReq = false;
    EGLDisplay dpy = EGL_NO_DISPLAY;
    EGLConfig cfg = nullptr;
    EGLContext ctx = EGL_NO_CONTEXT;
    EGLSurface surf = EGL_NO_SURFACE;
    SwapEye eyes[2];
    XrActionSet actSet = XR_NULL_HANDLE;
    XrAction aPose = XR_NULL_HANDLE, aTrig = XR_NULL_HANDLE, aSqz = XR_NULL_HANDLE, aBtn = XR_NULL_HANDLE, aHap = XR_NULL_HANDLE;
    XrPath hands[2] = {XR_NULL_PATH, XR_NULL_PATH};
    XrSpace handSpace[2] = {XR_NULL_HANDLE, XR_NULL_HANDLE};
    float floorOff = 1.6f;
    PFNGLFRAMEBUFFERTEXTURE2DMULTISAMPLEEXTPROC fbtMS = nullptr;
    PFNGLRENDERBUFFERSTORAGEMULTISAMPLEEXTPROC rbMS = nullptr;
    Game game;
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();

    XrPath path(const char* s) { XrPath p = XR_NULL_PATH; xrStringToPath(inst, s, &p); return p; }

    bool initXR() {
        PFN_xrInitializeLoaderKHR initLoader = nullptr;
        xrGetInstanceProcAddr(XR_NULL_HANDLE, "xrInitializeLoaderKHR", (PFN_xrVoidFunction*)&initLoader);
        if (initLoader) {
            XrLoaderInitInfoAndroidKHR li{XR_TYPE_LOADER_INIT_INFO_ANDROID_KHR};
            li.applicationVM = app->activity->vm;
            li.applicationContext = app->activity->clazz;
            initLoader((const XrLoaderInitInfoBaseHeaderKHR*)&li);
        }
        const char* exts[] = {XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME, XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME};
        XrInstanceCreateInfoAndroidKHR ia{XR_TYPE_INSTANCE_CREATE_INFO_ANDROID_KHR};
        ia.applicationVM = app->activity->vm;
        ia.applicationActivity = app->activity->clazz;
        XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
        ci.next = &ia;
        ci.enabledExtensionCount = 2;
        ci.enabledExtensionNames = exts;
        strncpy(ci.applicationInfo.applicationName, "StandDeTirVR", XR_MAX_APPLICATION_NAME_SIZE - 1);
        ci.applicationInfo.applicationVersion = 1;
        strncpy(ci.applicationInfo.engineName, "StandDeTir", XR_MAX_ENGINE_NAME_SIZE - 1);
        ci.applicationInfo.engineVersion = 1;
        ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;
        if (XR_FAILED(xrCreateInstance(&ci, &inst))) { LOG("xrCreateInstance a échoué"); return false; }
        XrSystemGetInfo sg{XR_TYPE_SYSTEM_GET_INFO};
        sg.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
        if (XR_FAILED(xrGetSystem(inst, &sg, &sys))) { LOG("Pas de casque"); return false; }
        return true;
    }

    bool initEGL() {
        dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        eglInitialize(dpy, nullptr, nullptr);
        const EGLint attr[] = {EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
                               EGL_DEPTH_SIZE, 0, EGL_STENCIL_SIZE, 0, EGL_SAMPLES, 0,
                               EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR, EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_NONE};
        EGLint n = 0;
        if (!eglChooseConfig(dpy, attr, &cfg, 1, &n) || n < 1) { LOG("eglChooseConfig"); return false; }
        const EGLint ca[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
        ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ca);
        const EGLint sa[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
        surf = eglCreatePbufferSurface(dpy, cfg, sa);
        if (!eglMakeCurrent(dpy, surf, surf, ctx)) { LOG("eglMakeCurrent"); return false; }
        const char* ext = (const char*)glGetString(GL_EXTENSIONS);
        if (ext && strstr(ext, "GL_EXT_multisampled_render_to_texture")) {
            fbtMS = (PFNGLFRAMEBUFFERTEXTURE2DMULTISAMPLEEXTPROC)eglGetProcAddress("glFramebufferTexture2DMultisampleEXT");
            rbMS = (PFNGLRENDERBUFFERSTORAGEMULTISAMPLEEXTPROC)eglGetProcAddress("glRenderbufferStorageMultisampleEXT");
        }
        return true;
    }

    bool initSession() {
        PFN_xrGetOpenGLESGraphicsRequirementsKHR req = nullptr;
        xrGetInstanceProcAddr(inst, "xrGetOpenGLESGraphicsRequirementsKHR", (PFN_xrVoidFunction*)&req);
        XrGraphicsRequirementsOpenGLESKHR gr{XR_TYPE_GRAPHICS_REQUIREMENTS_OPENGL_ES_KHR};
        if (req) req(inst, sys, &gr);
        XrGraphicsBindingOpenGLESAndroidKHR gb{XR_TYPE_GRAPHICS_BINDING_OPENGL_ES_ANDROID_KHR};
        gb.display = dpy; gb.config = cfg; gb.context = ctx;
        XrSessionCreateInfo sci{XR_TYPE_SESSION_CREATE_INFO};
        sci.next = &gb;
        sci.systemId = sys;
        if (XR_FAILED(xrCreateSession(inst, &sci, &session))) { LOG("xrCreateSession"); return false; }

        XrReferenceSpaceCreateInfo rc{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
        rc.poseInReferenceSpace.orientation.w = 1;
        rc.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
        XRCHK(xrCreateReferenceSpace(session, &rc, &local));
        rc.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_STAGE;
        if (XR_FAILED(xrCreateReferenceSpace(session, &rc, &stage))) stage = XR_NULL_HANDLE;

        // swapchains (sRGB de préférence)
        uint32_t nf = 0;
        xrEnumerateSwapchainFormats(session, 0, &nf, nullptr);
        std::vector<int64_t> fmts(nf);
        xrEnumerateSwapchainFormats(session, nf, &nf, fmts.data());
        int64_t fmt = GL_SRGB8_ALPHA8;
        if (std::find(fmts.begin(), fmts.end(), (int64_t)GL_SRGB8_ALPHA8) == fmts.end()) {
            fmt = nf ? fmts[0] : GL_RGBA8;
            game.gammaOut = true;
        }
        uint32_t nv = 0;
        xrEnumerateViewConfigurationViews(inst, sys, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &nv, nullptr);
        std::vector<XrViewConfigurationView> vcv(nv, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
        xrEnumerateViewConfigurationViews(inst, sys, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, nv, &nv, vcv.data());
        if (nv < 2) { LOG("Vues : %u", nv); return false; }
        int samples = fbtMS && rbMS ? 4 : 1;
        for (int e = 0; e < 2; e++) {
            SwapEye& E = eyes[e];
            E.w = (int)vcv[e].recommendedImageRectWidth;
            E.h = (int)vcv[e].recommendedImageRectHeight;
            XrSwapchainCreateInfo sc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
            sc.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
            sc.format = fmt; sc.sampleCount = 1; sc.width = E.w; sc.height = E.h;
            sc.faceCount = 1; sc.arraySize = 1; sc.mipCount = 1;
            if (XR_FAILED(xrCreateSwapchain(session, &sc, &E.sc))) { LOG("xrCreateSwapchain"); return false; }
            uint32_t ni = 0;
            xrEnumerateSwapchainImages(E.sc, 0, &ni, nullptr);
            E.imgs.assign(ni, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
            xrEnumerateSwapchainImages(E.sc, ni, &ni, (XrSwapchainImageBaseHeader*)E.imgs.data());
            E.fbos.resize(ni); E.depths.resize(ni);
            glGenFramebuffers((GLsizei)ni, E.fbos.data());
            glGenRenderbuffers((GLsizei)ni, E.depths.data());
            for (uint32_t i = 0; i < ni; i++) {
                glBindRenderbuffer(GL_RENDERBUFFER, E.depths[i]);
                if (samples > 1) rbMS(GL_RENDERBUFFER, samples, GL_DEPTH_COMPONENT24, E.w, E.h);
                else glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, E.w, E.h);
                glBindFramebuffer(GL_FRAMEBUFFER, E.fbos[i]);
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, E.depths[i]);
                if (samples > 1) fbtMS(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, E.imgs[i].image, 0, samples);
                else glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, E.imgs[i].image, 0);
                if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) LOG("FBO incomplet");
            }
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
        }
        return true;
    }

    void initActions() {
        hands[0] = path("/user/hand/left");
        hands[1] = path("/user/hand/right");
        XrActionSetCreateInfo as{XR_TYPE_ACTION_SET_CREATE_INFO};
        strcpy(as.actionSetName, "jeu");
        strcpy(as.localizedActionSetName, "Jeu");
        XRCHK(xrCreateActionSet(inst, &as, &actSet));
        auto mk = [&](XrAction& a, XrActionType t, const char* n, const char* ln) {
            XrActionCreateInfo ci{XR_TYPE_ACTION_CREATE_INFO};
            ci.actionType = t;
            strcpy(ci.actionName, n);
            strcpy(ci.localizedActionName, ln);
            ci.countSubactionPaths = 2;
            ci.subactionPaths = hands;
            XRCHK(xrCreateAction(actSet, &ci, &a));
        };
        mk(aPose, XR_ACTION_TYPE_POSE_INPUT, "visee", "Visee");
        mk(aTrig, XR_ACTION_TYPE_FLOAT_INPUT, "gachette", "Gachette");
        mk(aSqz, XR_ACTION_TYPE_FLOAT_INPUT, "poignee", "Poignee");
        mk(aBtn, XR_ACTION_TYPE_BOOLEAN_INPUT, "laser", "Laser");
        mk(aHap, XR_ACTION_TYPE_VIBRATION_OUTPUT, "vibration", "Vibration");

        std::vector<XrActionSuggestedBinding> b = {
            {aPose, path("/user/hand/left/input/aim/pose")}, {aPose, path("/user/hand/right/input/aim/pose")},
            {aTrig, path("/user/hand/left/input/trigger/value")}, {aTrig, path("/user/hand/right/input/trigger/value")},
            {aSqz, path("/user/hand/left/input/squeeze/value")}, {aSqz, path("/user/hand/right/input/squeeze/value")},
            {aBtn, path("/user/hand/left/input/x/click")}, {aBtn, path("/user/hand/right/input/a/click")},
            {aHap, path("/user/hand/left/output/haptic")}, {aHap, path("/user/hand/right/output/haptic")},
        };
        XrInteractionProfileSuggestedBinding sb{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
        sb.interactionProfile = path("/interaction_profiles/oculus/touch_controller");
        sb.suggestedBindings = b.data();
        sb.countSuggestedBindings = (uint32_t)b.size();
        XRCHK(xrSuggestInteractionProfileBindings(inst, &sb));
        // mains nues : pincer = tirer
        std::vector<XrActionSuggestedBinding> s = {
            {aPose, path("/user/hand/left/input/aim/pose")}, {aPose, path("/user/hand/right/input/aim/pose")},
            {aTrig, path("/user/hand/left/input/select/click")}, {aTrig, path("/user/hand/right/input/select/click")},
            {aHap, path("/user/hand/left/output/haptic")}, {aHap, path("/user/hand/right/output/haptic")},
        };
        sb.interactionProfile = path("/interaction_profiles/khr/simple_controller");
        sb.suggestedBindings = s.data();
        sb.countSuggestedBindings = (uint32_t)s.size();
        XRCHK(xrSuggestInteractionProfileBindings(inst, &sb));

        XrSessionActionSetsAttachInfo at{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
        at.countActionSets = 1;
        at.actionSets = &actSet;
        XRCHK(xrAttachSessionActionSets(session, &at));
        for (int h = 0; h < 2; h++) {
            XrActionSpaceCreateInfo sc{XR_TYPE_ACTION_SPACE_CREATE_INFO};
            sc.action = aPose;
            sc.subactionPath = hands[h];
            sc.poseInActionSpace.orientation.w = 1;
            XRCHK(xrCreateActionSpace(session, &sc, &handSpace[h]));
        }
    }

    void pollEvents() {
        XrEventDataBuffer ev{XR_TYPE_EVENT_DATA_BUFFER};
        while (xrPollEvent(inst, &ev) == XR_SUCCESS) {
            if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
                auto* e = (XrEventDataSessionStateChanged*)&ev;
                state = e->state;
                LOG("Etat session : %d", (int)state);
                if (state == XR_SESSION_STATE_READY) {
                    XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                    bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    XRCHK(xrBeginSession(session, &bi));
                    running = true;
                } else if (state == XR_SESSION_STATE_STOPPING) {
                    XRCHK(xrEndSession(session));
                    running = false;
                } else if (state == XR_SESSION_STATE_EXITING || state == XR_SESSION_STATE_LOSS_PENDING) {
                    running = false;
                    exitReq = true;
                }
            } else if (ev.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
                exitReq = true;
            }
            ev = XrEventDataBuffer{XR_TYPE_EVENT_DATA_BUFFER};
        }
    }

    void readInput(XrTime t) {
        bool focused = state == XR_SESSION_STATE_FOCUSED;
        if (focused) {
            XrActiveActionSet aas{actSet, XR_NULL_PATH};
            XrActionsSyncInfo si{XR_TYPE_ACTIONS_SYNC_INFO};
            si.countActiveActionSets = 1;
            si.activeActionSets = &aas;
            xrSyncActions(session, &si);
        }
        for (int h = 0; h < 2; h++) {
            XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
            game.handValid[h] = false;
            if (XR_SUCCEEDED(xrLocateSpace(handSpace[h], local, t, &loc)) &&
                (loc.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) &&
                (loc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT)) {
                game.handValid[h] = true;
                game.handP[h] = v3(loc.pose.position.x, loc.pose.position.y + floorOff, loc.pose.position.z);
                Q q; q.x = loc.pose.orientation.x; q.y = loc.pose.orientation.y; q.z = loc.pose.orientation.z; q.w = loc.pose.orientation.w;
                game.handQ[h] = q;
            }
            if (!focused) continue;
            XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
            gi.subactionPath = hands[h];
            XrActionStateFloat tf{XR_TYPE_ACTION_STATE_FLOAT}, sf{XR_TYPE_ACTION_STATE_FLOAT};
            XrActionStateBoolean bs{XR_TYPE_ACTION_STATE_BOOLEAN};
            gi.action = aTrig; xrGetActionStateFloat(session, &gi, &tf);
            gi.action = aSqz; xrGetActionStateFloat(session, &gi, &sf);
            gi.action = aBtn; xrGetActionStateBoolean(session, &gi, &bs);
            game.input(h, tf.isActive ? tf.currentState : 0.f, sf.isActive ? sf.currentState : 0.f, bs.isActive && bs.currentState);
        }
    }

    void sendHaptics() {
        for (int h = 0; h < 2; h++) {
            auto& q = game.hapticReq[h];
            if (q.size() >= 2 && state == XR_SESSION_STATE_FOCUSED) {
                float amp = 0, ms = 0;
                for (size_t i = 0; i + 1 < q.size(); i += 2) { amp = std::max(amp, q[i]); ms = std::max(ms, q[i + 1]); }
                XrHapticVibration vib{XR_TYPE_HAPTIC_VIBRATION};
                vib.amplitude = amp;
                vib.duration = (XrDuration)(ms * 1000000.0f);
                vib.frequency = XR_FREQUENCY_UNSPECIFIED;
                XrHapticActionInfo hi{XR_TYPE_HAPTIC_ACTION_INFO};
                hi.action = aHap;
                hi.subactionPath = hands[h];
                xrApplyHapticFeedback(session, &hi, (const XrHapticBaseHeader*)&vib);
            }
            q.clear();
        }
    }

    void frame() {
        XrFrameWaitInfo fw{XR_TYPE_FRAME_WAIT_INFO};
        XrFrameState fs{XR_TYPE_FRAME_STATE};
        if (XR_FAILED(xrWaitFrame(session, &fw, &fs))) return;
        XrFrameBeginInfo fb{XR_TYPE_FRAME_BEGIN_INFO};
        xrBeginFrame(session, &fb);

        auto t = std::chrono::steady_clock::now();
        float dt = std::min(.05f, std::chrono::duration<float>(t - last).count());
        last = t;

        // hauteur du sol (espace STAGE) dans l'espace LOCAL
        if (stage != XR_NULL_HANDLE) {
            XrSpaceLocation sl{XR_TYPE_SPACE_LOCATION};
            if (XR_SUCCEEDED(xrLocateSpace(stage, local, fs.predictedDisplayTime, &sl)) &&
                (sl.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT))
                floorOff = -sl.pose.position.y;
        }

        std::vector<XrCompositionLayerProjectionView> pv(2, {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW});
        XrCompositionLayerProjection layer{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
        const XrCompositionLayerBaseHeader* layers[1];
        uint32_t layerCount = 0;

        XrView views[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
        XrViewState vs{XR_TYPE_VIEW_STATE};
        XrViewLocateInfo vl{XR_TYPE_VIEW_LOCATE_INFO};
        vl.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        vl.displayTime = fs.predictedDisplayTime;
        vl.space = local;
        uint32_t nv = 0;
        bool viewsOk = XR_SUCCEEDED(xrLocateViews(session, &vl, &vs, 2, &nv, views)) &&
                       (vs.viewStateFlags & XR_VIEW_STATE_POSITION_VALID_BIT) &&
                       (vs.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT);

        if (viewsOk) {
            const XrPosef& p0 = views[0].pose;
            const XrPosef& p1 = views[1].pose;
            Q hq; hq.x = p0.orientation.x; hq.y = p0.orientation.y; hq.z = p0.orientation.z; hq.w = p0.orientation.w;
            game.headP = v3((p0.position.x + p1.position.x) / 2, (p0.position.y + p1.position.y) / 2 + floorOff, (p0.position.z + p1.position.z) / 2);
            game.headR = qrot(hq, v3(1, 0, 0));
            game.headU = qrot(hq, v3(0, 1, 0));
        }
        readInput(fs.predictedDisplayTime);
        game.update(dt);
        sendHaptics();

        if (fs.shouldRender && viewsOk) {
            game.buildDynamic();
            for (int e = 0; e < 2; e++) {
                SwapEye& E = eyes[e];
                uint32_t idx = 0;
                XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
                xrAcquireSwapchainImage(E.sc, &ai, &idx);
                XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
                wi.timeout = XR_INFINITE_DURATION;
                xrWaitSwapchainImage(E.sc, &wi);
                glBindFramebuffer(GL_FRAMEBUFFER, E.fbos[idx]);
                glViewport(0, 0, E.w, E.h);
                const XrPosef& vp = views[e].pose;
                Q q; q.x = vp.orientation.x; q.y = vp.orientation.y; q.z = vp.orientation.z; q.w = vp.orientation.w;
                V3 eye = v3(vp.position.x, vp.position.y + floorOff, vp.position.z);
                M4 view = invRigid(poseM(eye, q));
                const XrFovf& f = views[e].fov;
                M4 proj = projFov(f.angleLeft, f.angleRight, f.angleUp, f.angleDown, .05f, 800.f);
                game.render(proj * view, eye);
                const GLenum inv = GL_DEPTH_ATTACHMENT;
                glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &inv);
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
                XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
                xrReleaseSwapchainImage(E.sc, &ri);
                pv[e].pose = views[e].pose;
                pv[e].fov = views[e].fov;
                pv[e].subImage.swapchain = E.sc;
                pv[e].subImage.imageRect.offset.x = 0;
                pv[e].subImage.imageRect.offset.y = 0;
                pv[e].subImage.imageRect.extent.width = E.w;
                pv[e].subImage.imageRect.extent.height = E.h;
                pv[e].subImage.imageArrayIndex = 0;
            }
            layer.space = local;
            layer.viewCount = 2;
            layer.views = pv.data();
            layers[0] = (const XrCompositionLayerBaseHeader*)&layer;
            layerCount = 1;
        }
        XrFrameEndInfo fe{XR_TYPE_FRAME_END_INFO};
        fe.displayTime = fs.predictedDisplayTime;
        fe.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
        fe.layerCount = layerCount;
        fe.layers = layers;
        xrEndFrame(session, &fe);
    }

    void shutdown() {
        game.audio.stop();
        for (SwapEye& E : eyes) if (E.sc != XR_NULL_HANDLE) xrDestroySwapchain(E.sc);
        if (session != XR_NULL_HANDLE) xrDestroySession(session);
        if (inst != XR_NULL_HANDLE) xrDestroyInstance(inst);
        if (dpy != EGL_NO_DISPLAY) {
            eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
            if (ctx != EGL_NO_CONTEXT) eglDestroyContext(dpy, ctx);
            eglTerminate(dpy);
        }
    }
};

static void onCmd(android_app* a, int32_t cmd) {
    App* s = (App*)a->userData;
    if (cmd == APP_CMD_RESUME) s->resumed = true;
    else if (cmd == APP_CMD_PAUSE) s->resumed = false;
}

void android_main(android_app* a) {
    App* s = new App();
    s->app = a;
    a->userData = s;
    a->onAppCmd = onCmd;
    s->game.savePath = std::string(a->activity->internalDataPath ? a->activity->internalDataPath : ".") + "/record.txt";

    bool ok = s->initXR() && s->initEGL() && s->initSession();
    if (ok) {
        s->initActions();
        s->game.loadBest();
        s->game.initGL();
        s->game.audio.start();
    } else {
        LOG("Initialisation impossible");
    }

    if (!ok) ANativeActivity_finish(a->activity);

    while (!a->destroyRequested) {
        for (;;) {
            int events = 0;
            android_poll_source* src = nullptr;
            int timeout = (!ok || (!s->resumed && !s->running)) ? 250 : 0;
            int id = ALooper_pollOnce(timeout, nullptr, &events, (void**)&src);
            if (id < 0) break;
            if (src) src->process(a, src);
            if (a->destroyRequested) break;
            timeout = 0;
        }
        if (!ok || a->destroyRequested) continue;
        s->pollEvents();
        if (s->exitReq) { ANativeActivity_finish(a->activity); s->exitReq = false; s->running = false; }
        if (s->running) s->frame();
    }
    s->shutdown();
    delete s;
}
