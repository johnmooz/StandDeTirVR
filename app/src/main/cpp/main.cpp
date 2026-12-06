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
#include "net.h"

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
    Mesh world, sky, bottle, stub, gun, drum, ball, hud, shards, fxSoft, fxAdd, pops, lines, ui, avHead, avBody;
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
    float reloadT = 0, recoil = 0, drumAng = 0, drumTarget = 0, flashT = 0, lastHud = 0;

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
    std::string savePath, namePath;
    std::vector<float> hapticReq[2];  // demandes de vibration : amplitude, durée(ms)
    bool prevMenu[2] = {false, false};

    // menu (pointé au laser)
    enum Screen { SCR_MAIN, SCR_WAIT, SCR_KEYPAD, SCR_KEYBOARD };
    struct Btn { float x, y, w, h; std::string label; int id; bool on; };
    enum { B_SOLO = 1, B_CREATE, B_JOIN, B_RANDOM, B_EDIT, B_RESUME, B_QUIT, B_START, B_CANCEL, B_DEL, B_OK, B_BACK, B_SPACE,
           B_DIGIT = 100, B_LETTER = 200 };
    bool menuOpen = true, everPlayed = false;
    Screen screen = SCR_MAIN;
    std::vector<Btn> btns;
    int hover = 0;
    std::string myName, nameEntry, codeEntry, menuMsg;
    V3 worldOff;  // décalage du joueur dans le stand (duel : un à gauche, un à droite)

    // duel
    Net net;
    bool multi = false, isHost = false, peerKnown = false, started = false, stateDirty = false;
    std::string myId, peerId, peerName, code;
    int round = 0;
    int sc[2] = {0, 0}, hi[2] = {0, 0};  // 0 = hôte, 1 = invité
    double peerLast = 0, lastHello = 0, lastPose = 0, lastState = 0;
    V3 pHead, pGun, pHeadT, pGunT;
    Q pHeadQ, pGunQ, pHeadQT, pGunQT;
    bool pGunValid = false, pPoseKnown = false;
    struct Tracer { V3 a, b; float t; };
    std::vector<Tracer> tracers;
    float peerFlashT = 0;
    std::mt19937 nrng{(unsigned)std::chrono::steady_clock::now().time_since_epoch().count()};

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
        // avatar de l'autre joueur (tête regardant vers -Z)
        MB ah;
        addSphere(ah, S3(.09f, .11f, .1f), 1, 12, 8, hexc(0xd9a37a));
        addSphere(ah, T(-.032f, .015f, -.088f), .012f, 6, 4, hexc(0x1a1008));
        addSphere(ah, T(.032f, .015f, -.088f), .012f, 6, 4, hexc(0x1a1008));
        addBox(ah, T(0, -.045f, -.07f), v3(.05f, .012f, .02f), hexc(0x6a2a1a));
        addCyl(ah, T(0, .075f, 0), .19f, .19f, .015f, 16, hexc(0x5a3a22));
        addCyl(ah, T(0, .13f, 0), .085f, .1f, .11f, 12, hexc(0x4a2e1a));
        addCyl(ah, T(0, .09f, 0), .102f, .102f, .02f, 12, hexc(0x2a1608), false);
        addCyl(ah, T(0, -.13f, 0), .045f, .05f, .08f, 8, hexc(0xc89068));
        avHead.upload(ah, false);
        MB ab;
        addBox(ab, T(0, 0, 0), v3(.34f, .5f, .19f), c4(1, 1, 1));
        addBox(ab, T(0, -.42f, 0), v3(.34f, .34f, .19f), hexc(0x4a5a7a));
        avBody.upload(ab, false);
    }

    // -------------------------------------------------------------
    //  Tableau des scores
    // -------------------------------------------------------------
    double elapsed() const { return finished ? endT - startT : (startT > 0 ? now - startT : 0); }
    std::string hostName() const { return isHost ? myName : (peerKnown ? peerName : std::string("?")); }
    std::string guestName() const { return isHost ? (peerKnown ? peerName : std::string("...")) : myName; }
    int me() const { return isHost ? 0 : 1; }
    void buildHud() {
        MB h;
        M4 B = T(HUD_POS) * RY(hudRy) * T(0, 1.75f, .004f);
        C4 gold = hexc(0xffd27a), cream = hexc(0xf3e3c7), white = c4(1, 1, 1);
        char buf[64];
        const int N = 5;
        std::string labels[N], vals[N];
        C4 lc[N] = {cream, cream, cream, cream, cream};
        int bottlesLeft = 0;
        for (const Bottle& b : bottles) bottlesLeft += b.alive ? 0 : 1;
        if (!multi) {
            addText(h, B, "STAND DE TIR", .017f, gold, 1, 0, .5f);
            labels[0] = "SCORE"; vals[0] = std::to_string(finished ? total : score);
            labels[1] = "BOUTEILLES"; snprintf(buf, sizeof buf, "%d/%d", hitsN, (int)bottles.size()); vals[1] = buf;
            labels[2] = "PR^CISION";
            labels[3] = "TEMPS";
            labels[4] = "RECORD"; vals[4] = best ? std::to_string(best) : "-";
        } else {
            addText(h, B, "DUEL", .017f, gold, 1, 0, .5f);
            labels[0] = hostName(); vals[0] = std::to_string(sc[0]);
            labels[1] = guestName(); vals[1] = std::to_string(sc[1]);
            lc[me()] = gold;
            labels[2] = "PR^CISION";
            labels[3] = "TEMPS";
            labels[4] = "BOUTEILLES"; snprintf(buf, sizeof buf, "%d/%d", bottlesLeft, (int)bottles.size()); vals[4] = buf;
        }
        if (shots) { snprintf(buf, sizeof buf, "%d%%", (int)std::lround(100.0 * std::min(shots, multi ? hi[me()] : hitsN) / shots)); vals[2] = buf; } else vals[2] = "-";
        snprintf(buf, sizeof buf, "%.1f S", elapsed()); vals[3] = buf;
        for (int i = 0; i < N; i++) {
            float y = .3f - i * .11f;
            addText(h, B, labels[i].c_str(), .011f, lc[i], 0, -.66f, y);
            addText(h, B, vals[i].c_str(), .012f, white, 2, .66f, y);
        }
        addText(h, B, "BARILLET", .011f, cream, 0, -.66f, -.27f);
        for (int i = 0; i < MAG; i++) {
            float x = .66f - .04f - (MAG - 1 - i) * .075f;
            C4 c = (i < ammo && !reloading) ? hexc(0xe2b043) : hexc(0x2a1a0c);
            addRect(h, B, x - .02f, -.29f, .04f, .04f, c);
        }
        std::string m1, m2;
        if (multi && finished) {
            if (sc[0] == sc[1]) m1 = "^GALIT^ !";
            else m1 = "GAGNANT : " + (sc[0] > sc[1] ? hostName() : guestName());
            m2 = "TIRE SUR LA CIBLE REJOUER";
        } else if (multi && !peerKnown) { m1 = "AUTRE JOUEUR ABSENT"; m2 = "CODE " + code; }
        else if (finished) { m1 = "TERMIN^ ! BONUS +" + std::to_string(bonus); m2 = "TIRE SUR LA CIBLE REJOUER"; }
        else if (reloading) m1 = "RECHARGEMENT...";
        else if (ammo == 0) { m1 = "BARILLET VIDE !"; m2 = "POIGN^E OU CANON VERS LE SOL"; }
        else if (!multi && startT == 0) { m1 = "TIRE SUR UNE BOUTEILLE"; m2 = "POUR LANCER LE CHRONO"; }
        else m2 = "BOUTON B OU Y : MENU";
        addText(h, B, m1.c_str(), .0105f, gold, 1, 0, -.42f);
        addText(h, B, m2.c_str(), .0078f, cream, 1, 0, -.53f);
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
        if (!finished) { shots++; if (startT == 0 && !multi) startT = now; }
        drumTarget += PI / 3; recoil = 1; flashT = .05f;
        V3 o = muzzle(), d = aimDir();
        audio.play(audio.shot, 1, panOf(o) * .5f);
        haptic(1, 80);
        float t; int idx;
        int kind = cast(o, d, 250, t, idx);
        V3 end = o + d * t;
        tracers.push_back({o, end, .06f});
        puff(o, c4(.6f, .6f, .6f), 3, .04f, .25f, false);
        if (multi) {
            char m[160];
            snprintf(m, sizeof m, "S|%s|%.3f|%.3f|%.3f|%.3f|%.3f|%.3f", myId.c_str(), o.x, o.y, o.z, end.x, end.y, end.z);
            net.send(m);
        }
        if (kind == 2) hitBottle(idx, d);
        else if (kind == 3) {
            puff(end, c4(1, 1, 1), 6, .08f, 1, false);
            if (!multi) resetGame();
            else if (isHost) startRound();
            else net.send("R|" + myId);
            return;
        } else if (kind == 1) {
            puff(end, hexc(0xc89a66), 6, .08f + t * .006f, .8f, false);
            if (R01() < .35f) audio.play(audio.ricochet, 1 / (1 + t / 15), panOf(end), t / 343.f);
        }
        hudDirty = true;
    }

    int points(int i) const { return 10 + (int)std::lround(bottles[i].dist * 2); }

    // Le joueur local touche une bouteille
    void hitBottle(int i, V3 dir) {
        spawnBreak(i, dir);
        int pts = points(i);
        V3 pos = bottles[i].p + v3(0, .15f, 0);
        if (!multi) {
            if (finished) return;
            hitsN++; score += pts;
            popups.push_back({pos, "+" + std::to_string(pts), 0, .25f + bottles[i].dist * .035f});
            bool all = true;
            for (const Bottle& x : bottles) if (x.alive) all = false;
            if (all) finish();
            return;
        }
        if (finished) return;
        popups.push_back({pos, "+" + std::to_string(pts), 0, .25f + bottles[i].dist * .035f});
        if (isHost) { sc[0] += pts; hi[0]++; checkDuelEnd(); stateDirty = true; }
        else {
            char m[120];
            snprintf(m, sizeof m, "B|%s|%d|%.3f|%.3f|%.3f|%d", myId.c_str(), i, dir.x, dir.y, dir.z, round);
            net.send(m);
        }
    }

    // Effets visuels et sonores d'une bouteille qui éclate
    void spawnBreak(int i, V3 dir) {
        Bottle& b = bottles[i];
        if (!b.alive) return;
        b.alive = false;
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
        hudDirty = true;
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
        sc[0] = sc[1] = hi[0] = hi[1] = 0;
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
        f = fopen(namePath.c_str(), "r");
        char buf[64] = {0};
        if (f) { if (fgets(buf, sizeof buf, f)) { myName = buf; while (!myName.empty() && (myName.back() == '\n' || myName.back() == '\r')) myName.pop_back(); } fclose(f); }
        if (myName.empty()) { myName = randomName(); saveName(); }
    }
    void saveBest() {
        FILE* f = fopen(savePath.c_str(), "w");
        if (f) { fprintf(f, "%d\n", best); fclose(f); }
    }
    void saveName() {
        FILE* f = fopen(namePath.c_str(), "w");
        if (f) { fprintf(f, "%s\n", myName.c_str()); fclose(f); }
    }
    std::string randomName() {
        static const char* A[] = {"JESSE", "CALAMITY", "BUFFALO", "DOC", "WILD", "BLACK", "BIG", "SILVER",
                                  "DUSTY", "RUSTY", "JOHNNY", "SNAKE", "RED", "SHERIFF", "KID", "PECOS"};
        static const char* Bn[] = {"BILL", "JANE", "JOE", "HANK", "JACK", "SAM", "BART", "COLE",
                                   "WYATT", "ROSE", "DAISY", "CODY", "JIM", "MAGGIE", "NED", "TEX"};
        std::uniform_int_distribution<int> d(0, 15);
        std::string n;
        do { n = std::string(A[d(nrng)]) + " " + Bn[d(nrng)]; } while (n.size() > 14);
        return n;
    }

    // -------------------------------------------------------------
    //  Duel : réseau
    // -------------------------------------------------------------
    void startNet(bool host, const std::string& c) {
        multi = true; isHost = host; code = c;
        peerKnown = false; pPoseKnown = false; started = false; round = 0;
        char id[16];
        snprintf(id, sizeof id, "%08x", (unsigned)nrng());
        myId = id;
        net.start("standdetirvr/v1/" + code, "sdt-" + myId);
        worldOff = v3(host ? -.7f : .7f, 0, 0);
        resetGame();
        lastHello = -10;
        hudDirty = true;
    }
    void leaveNet() {
        if (multi) net.send("Q|" + myId);
        net.stop();
        multi = false; peerKnown = false; started = false;
        worldOff = v3(0, 0, 0);
        resetGame();
    }
    void startRound() {  // hôte
        round++;
        started = true;
        resetGame();
        startT = now;
        menuOpen = false; everPlayed = true;
        stateDirty = true;
        sendState();
    }
    void checkDuelEnd() {  // hôte
        for (const Bottle& b : bottles) if (b.alive) return;
        finished = true; endT = now;
        audio.play(audio.win, 1, 0);
        hudDirty = true;
    }
    void sendState() {
        std::string alive;
        for (const Bottle& b : bottles) alive += b.alive ? '1' : '0';
        char m[200];
        snprintf(m, sizeof m, "T|%s|%d|%d|%d|%s|%d|%d|%d|%d", myId.c_str(), round, started ? 1 : 0, finished ? 1 : 0,
                 alive.c_str(), sc[0], sc[1], hi[0], hi[1]);
        net.send(m);
        lastState = now;
        stateDirty = false;
    }
    static std::vector<std::string> split(const std::string& s) {
        std::vector<std::string> f;
        size_t a = 0;
        for (;;) {
            size_t b = s.find('|', a);
            f.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
            if (b == std::string::npos) break;
            a = b + 1;
        }
        return f;
    }
    static float F(const std::vector<std::string>& f, size_t i) { return i < f.size() ? (float)atof(f[i].c_str()) : 0.f; }
    static int Iv(const std::vector<std::string>& f, size_t i) { return i < f.size() ? atoi(f[i].c_str()) : 0; }

    void handle(const std::string& msg) {
        std::vector<std::string> f = split(msg);
        if (f.size() < 2 || f[1] == myId || f[0].empty()) return;
        char t = f[0][0];
        if (t == 'H') {
            if (f.size() < 4) return;
            bool okRole = (isHost && f[3] == "g") || (!isHost && f[3] == "h");
            if (!okRole) return;
            if (peerKnown && f[1] != peerId) return;
            if (!peerKnown) {
                peerKnown = true; peerId = f[1];
                audio.play(audio.win, .6f, 0);
                if (isHost) stateDirty = true;
                lastHello = -10;
            }
            peerName = f[2].substr(0, 14);
            peerLast = now;
            hudDirty = true;
            return;
        }
        if (!peerKnown || f[1] != peerId) return;
        peerLast = now;
        if (t == 'P' && f.size() >= 17) {
            pHeadT = v3(F(f, 2), F(f, 3), F(f, 4));
            pHeadQT.x = F(f, 5); pHeadQT.y = F(f, 6); pHeadQT.z = F(f, 7); pHeadQT.w = F(f, 8);
            pGunValid = Iv(f, 9) != 0;
            pGunT = v3(F(f, 10), F(f, 11), F(f, 12));
            pGunQT.x = F(f, 13); pGunQT.y = F(f, 14); pGunQT.z = F(f, 15); pGunQT.w = F(f, 16);
            if (!pPoseKnown) { pHead = pHeadT; pHeadQ = pHeadQT; pGun = pGunT; pGunQ = pGunQT; pPoseKnown = true; }
        } else if (t == 'S' && f.size() >= 8) {
            V3 a = v3(F(f, 2), F(f, 3), F(f, 4)), b = v3(F(f, 5), F(f, 6), F(f, 7));
            tracers.push_back({a, b, .06f});
            peerFlashT = .05f;
            float d = len(a - headP);
            audio.play(audio.shot, 1 / (1 + d / 3), panOf(a), d / 343.f);
            puff(a, c4(.6f, .6f, .6f), 3, .04f, .25f, false);
        } else if (t == 'B' && isHost && f.size() >= 7) {
            int i = Iv(f, 2);
            if (Iv(f, 6) != round || i < 0 || i >= (int)bottles.size() || !bottles[i].alive || finished) return;
            spawnBreak(i, v3(F(f, 3), F(f, 4), F(f, 5)));
            sc[1] += points(i); hi[1]++;
            checkDuelEnd();
            stateDirty = true;
        } else if (t == 'T' && !isHost && f.size() >= 10) {
            int r = Iv(f, 2);
            bool st = Iv(f, 3) != 0, fin = Iv(f, 4) != 0;
            const std::string& alive = f[5];
            if (r != round) {  // nouvelle manche
                round = r;
                resetGame();
                startT = now;
            }
            if (st && !started) { started = true; menuOpen = false; everPlayed = true; if (startT == 0) startT = now; }
            started = st;
            for (size_t i = 0; i < bottles.size() && i < alive.size(); i++)
                if (alive[i] == '0' && bottles[i].alive) spawnBreak((int)i, v3(0, 0, -1));
            sc[0] = Iv(f, 6); sc[1] = Iv(f, 7); hi[0] = Iv(f, 8); hi[1] = Iv(f, 9);
            if (fin && !finished) { finished = true; endT = now; audio.play(audio.win, 1, 0); }
            hudDirty = true;
        } else if (t == 'R' && isHost) {
            startRound();
        } else if (t == 'Q') {
            peerKnown = false; pPoseKnown = false;
            if (!isHost) started = false;
            hudDirty = true;
        }
    }

    void netUpdate(float dt) {
        if (!multi) return;
        std::string m;
        while (net.recv(m)) handle(m);
        if (peerKnown && now - peerLast > 8) { peerKnown = false; pPoseKnown = false; hudDirty = true; }
        if (now - lastHello > (peerKnown ? 3.0 : 1.0)) {
            net.send("H|" + myId + "|" + myName + "|" + (isHost ? "h" : "g") + "|" + std::to_string(round));
            lastHello = now;
        }
        if (now - lastPose > 1.0 / 15 && net.state() == 2) {
            Q hq = handValid[gunHand] ? handQ[gunHand] : Q();
            V3 gp = handValid[gunHand] ? handP[gunHand] : v3(0, 0, 0);
            Q headQ;  // reconstruite depuis les axes de la tête
            {
                V3 r = headR, u = headU, b = cross(r, u);
                float tr = r.x + u.y + b.z;
                if (tr > 0) { float s2 = std::sqrt(tr + 1) * 2; headQ.w = .25f * s2; headQ.x = (u.z - b.y) / s2; headQ.y = (b.x - r.z) / s2; headQ.z = (r.y - u.x) / s2; }
                else if (r.x > u.y && r.x > b.z) { float s2 = std::sqrt(1 + r.x - u.y - b.z) * 2; headQ.w = (u.z - b.y) / s2; headQ.x = .25f * s2; headQ.y = (u.x + r.y) / s2; headQ.z = (b.x + r.z) / s2; }
                else if (u.y > b.z) { float s2 = std::sqrt(1 + u.y - r.x - b.z) * 2; headQ.w = (b.x - r.z) / s2; headQ.x = (u.x + r.y) / s2; headQ.y = .25f * s2; headQ.z = (b.y + u.z) / s2; }
                else { float s2 = std::sqrt(1 + b.z - r.x - u.y) * 2; headQ.w = (r.y - u.x) / s2; headQ.x = (b.x + r.z) / s2; headQ.y = (b.y + u.z) / s2; headQ.z = .25f * s2; }
            }
            char buf[300];
            snprintf(buf, sizeof buf, "P|%s|%.3f|%.3f|%.3f|%.3f|%.3f|%.3f|%.3f|%d|%.3f|%.3f|%.3f|%.3f|%.3f|%.3f|%.3f", myId.c_str(),
                     headP.x, headP.y, headP.z, headQ.x, headQ.y, headQ.z, headQ.w, handValid[gunHand] ? 1 : 0,
                     gp.x, gp.y, gp.z, hq.x, hq.y, hq.z, hq.w);
            net.send(buf);
            lastPose = now;
        }
        if (isHost && (stateDirty || now - lastState > 1.0)) sendState();
        // avatar adouci
        if (pPoseKnown) {
            float k = std::min(1.f, dt * 15);
            pHead = lerp(pHead, pHeadT, k); pGun = lerp(pGun, pGunT, k);
            auto nl = [k](Q a, Q b) {
                float d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                float s = d < 0 ? -1.f : 1.f;
                Q r; r.x = a.x + (b.x * s - a.x) * k; r.y = a.y + (b.y * s - a.y) * k; r.z = a.z + (b.z * s - a.z) * k; r.w = a.w + (b.w * s - a.w) * k;
                float l = std::sqrt(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);
                if (l < 1e-6f) return b;
                r.x /= l; r.y /= l; r.z /= l; r.w /= l;
                return r;
            };
            pHeadQ = nl(pHeadQ, pHeadQT); pGunQ = nl(pGunQ, pGunQT);
        }
        peerFlashT -= dt;
    }

    // -------------------------------------------------------------
    //  Menu
    // -------------------------------------------------------------
    M4 uiM() const { return T(worldOff.x, 1.55f, -1.55f); }
    void addBtn(float x, float y, float w, float h, const std::string& l, int id, bool on = true) { btns.push_back({x, y, w, h, l, id, on}); }
    void layoutUI() {
        btns.clear();
        if (screen == SCR_MAIN) {
            addBtn(-.55f, .1f, .5f, .09f, "NOM AU HASARD", B_RANDOM);
            addBtn(.05f, .1f, .5f, .09f, "CHANGER LE NOM", B_EDIT);
            if (multi) {
                addBtn(-.45f, -.08f, .9f, .1f, "REPRENDRE", B_RESUME, started);
                addBtn(-.45f, -.22f, .9f, .1f, "QUITTER LE DUEL", B_QUIT);
            } else {
                addBtn(-.45f, -.06f, .9f, .1f, "JOUER SEUL", B_SOLO);
                addBtn(-.45f, -.19f, .9f, .1f, "CR^ER UN DUEL", B_CREATE);
                addBtn(-.45f, -.32f, .9f, .1f, "REJOINDRE UN DUEL", B_JOIN);
                if (everPlayed) addBtn(-.45f, -.45f, .9f, .08f, "REPRENDRE", B_RESUME);
            }
        } else if (screen == SCR_WAIT) {
            if (isHost) addBtn(-.45f, -.3f, .9f, .1f, "COMMENCER", B_START, peerKnown);
            addBtn(-.45f, -.44f, .9f, .08f, "ANNULER", B_CANCEL);
        } else if (screen == SCR_KEYPAD) {
            const char* k[12] = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "EFFACER", "0", "OK"};
            for (int i = 0; i < 12; i++) {
                float x = -.36f + (i % 3) * .25f, y = .1f - (i / 3) * .14f;
                int id = i == 9 ? B_DEL : (i == 11 ? B_OK : B_DIGIT + (i == 10 ? 0 : i + 1));
                addBtn(x, y, .22f, .12f, k[i], id, i != 11 || codeEntry.size() == 6);
            }
            addBtn(-.45f, -.46f, .9f, .07f, "RETOUR", B_BACK);
        } else {
            for (int i = 0; i < 26; i++) {
                float x = -.6f + (i % 7) * .172f, y = .2f - (i / 7) * .12f;
                addBtn(x, y, .15f, .1f, std::string(1, (char)('A' + i)), B_LETTER + i);
            }
            addBtn(-.6f + 5 * .172f, .2f - 3 * .12f, .322f, .1f, "ESPACE", B_SPACE);
            addBtn(-.6f, -.32f, .55f, .1f, "EFFACER", B_DEL);
            addBtn(.05f, -.32f, .55f, .1f, "OK", B_OK, !nameEntry.empty());
            addBtn(-.45f, -.46f, .9f, .07f, "RETOUR", B_BACK);
        }
    }
    void buildUI(MB& u) {
        layoutUI();
        M4 M = uiM();
        C4 gold = hexc(0xffd27a), cream = hexc(0xf3e3c7);
        addRect(u, M * T(0, 0, -.01f), -.68f, -.53f, 1.36f, 1.06f, hexc(0x24150a));
        addRect(u, M * T(0, 0, -.005f), -.65f, -.5f, 1.3f, 1.0f, hexc(0x4c3018));
        auto txt = [&](const std::string& s, float px, C4 c, float y, int al = 1, float x = 0) { addText(u, M, s.c_str(), px, c, al, x, y); };
        const char* st[4] = {"", "CONNEXION AU SERVEUR...", "CONNECT^", "PAS DE CONNEXION INTERNET"};
        if (screen == SCR_MAIN) {
            txt("STAND DE TIR", .016f, gold, .4f);
            txt("NOM : " + myName, .011f, cream, .25f);
            if (!menuMsg.empty()) txt(menuMsg, .0075f, hexc(0xff9a7a), -.47f);
        } else if (screen == SCR_WAIT) {
            txt(isHost ? "TON DUEL" : "REJOINDRE UN DUEL", .014f, gold, .4f);
            txt("CODE", .009f, cream, .27f);
            std::string c = code.size() == 6 ? code.substr(0, 3) + " " + code.substr(3) : code;
            txt(c, .025f, c4(1, 1, 1), .15f);
            int ns = net.state();
            std::string s1, s2;
            if (ns != 2) s1 = st[ns];
            else if (!peerKnown) s1 = isHost ? "DONNE CE CODE A TON AMI" : "RECHERCHE DE LA PARTIE...";
            else s1 = (isHost ? "ADVERSAIRE : " : "PARTIE DE ") + peerName;
            if (ns == 2 && !peerKnown && isHost) s2 = "EN ATTENTE DE L'AUTRE JOUEUR...";
            if (ns == 2 && peerKnown && !isHost) s2 = "EN ATTENTE DU LANCEMENT...";
            txt(s1, .0095f, cream, 0);
            txt(s2, .008f, cream, -.12f);
        } else if (screen == SCR_KEYPAD) {
            txt("CODE DU DUEL", .012f, gold, .4f);
            std::string d;
            for (int i = 0; i < 6; i++) d += i < (int)codeEntry.size() ? codeEntry[i] : '-';
            txt(d, .022f, c4(1, 1, 1), .27f);
        } else {
            txt("TON NOM", .012f, gold, .42f);
            txt(nameEntry + (nameEntry.size() < 14 ? "-" : ""), .015f, c4(1, 1, 1), .32f);
        }
        for (const Btn& b : btns) {
            C4 bg = !b.on ? hexc(0x3a2412) : (hover == b.id ? hexc(0xe2b043) : hexc(0x7a4a26));
            C4 fg = !b.on ? hexc(0x6e5a48) : (hover == b.id ? hexc(0x2a1608) : cream);
            addRect(u, M, b.x, b.y - b.h / 2, b.w, b.h, bg);
            float px = std::min(.0105f, b.h * .1f);
            if (textWidth(b.label.c_str(), px) > b.w * .9f) px = b.w * .9f / (b.label.size() * 6);
            addText(u, M * T(0, 0, .002f), b.label.c_str(), px, fg, 1, b.x + b.w / 2, b.y);
        }
    }
    // Rayon de visée -> bouton survolé ; renvoie la distance au panneau
    float uiRay(int& id) {
        id = 0;
        if (!handValid[gunHand]) return -1;
        V3 o = muzzle(), d = aimDir();
        M4 M = uiM();
        float pz = M.m[14];
        if (d.z > -1e-4f) return -1;
        float t = (pz - o.z) / d.z;
        if (t <= 0) return -1;
        V3 p = o + d * t;
        float lx = p.x - M.m[12], ly = p.y - M.m[13];
        if (std::fabs(lx) > .68f || std::fabs(ly) > .53f) return -1;
        layoutUI();
        for (const Btn& b : btns)
            if (b.on && lx >= b.x && lx <= b.x + b.w && ly >= b.y - b.h / 2 && ly <= b.y + b.h / 2) id = b.id;
        return t;
    }
    void click(int id) {
        if (!id) return;
        audio.play(audio.clickHigh, 1, 0);
        haptic(.25f, 15);
        menuMsg.clear();
        if (screen == SCR_MAIN) {
            if (id == B_RANDOM) { myName = randomName(); saveName(); }
            else if (id == B_EDIT) { nameEntry = myName; screen = SCR_KEYBOARD; }
            else if (id == B_SOLO) { resetGame(); menuOpen = false; everPlayed = true; }
            else if (id == B_CREATE) {
                char c[8];
                snprintf(c, sizeof c, "%06u", 100000u + (unsigned)(nrng() % 900000u));
                startNet(true, c);
                screen = SCR_WAIT;
            } else if (id == B_JOIN) { codeEntry.clear(); screen = SCR_KEYPAD; }
            else if (id == B_RESUME) menuOpen = false;
            else if (id == B_QUIT) { leaveNet(); }
        } else if (screen == SCR_WAIT) {
            if (id == B_START && isHost && peerKnown) { startRound(); screen = SCR_MAIN; }
            else if (id == B_CANCEL) { leaveNet(); screen = SCR_MAIN; }
        } else if (screen == SCR_KEYPAD) {
            if (id >= B_DIGIT && id < B_DIGIT + 10) { if (codeEntry.size() < 6) codeEntry += (char)('0' + id - B_DIGIT); }
            else if (id == B_DEL) { if (!codeEntry.empty()) codeEntry.pop_back(); }
            else if (id == B_OK && codeEntry.size() == 6) { startNet(false, codeEntry); screen = SCR_WAIT; }
            else if (id == B_BACK) screen = SCR_MAIN;
        } else {
            if (id >= B_LETTER && id < B_LETTER + 26) { if (nameEntry.size() < 14) nameEntry += (char)('A' + id - B_LETTER); }
            else if (id == B_SPACE) { if (!nameEntry.empty() && nameEntry.size() < 14 && nameEntry.back() != ' ') nameEntry += ' '; }
            else if (id == B_DEL) { if (!nameEntry.empty()) nameEntry.pop_back(); }
            else if (id == B_OK) {
                while (!nameEntry.empty() && nameEntry.back() == ' ') nameEntry.pop_back();
                if (!nameEntry.empty()) { myName = nameEntry; saveName(); }
                screen = SCR_MAIN;
            } else if (id == B_BACK) screen = SCR_MAIN;
        }
        if (multi) lastHello = -10;  // renvoie le nom tout de suite
        hudDirty = true;
    }
    void toggleMenu() {
        if (menuOpen) {
            // on ne ferme que si une partie peut reprendre
            if (screen == SCR_MAIN && (!multi || started) && everPlayed) menuOpen = false;
            else if (screen == SCR_KEYPAD || screen == SCR_KEYBOARD) screen = SCR_MAIN;
        } else {
            menuOpen = true;
            screen = SCR_MAIN;
        }
        audio.play(audio.clickHigh, 1, 0);
    }

    // -------------------------------------------------------------
    //  Entrées (appelé à chaque image avec l'état des manettes)
    // -------------------------------------------------------------
    void input(int h, float trig, float sqz, bool btn, bool menuBtn) {
        if (trig > .6f && prevTrig[h] <= .6f) {
            if (menuOpen) {
                if (handValid[h]) gunHand = h;
                int id;
                uiRay(id);
                click(id);
            } else if (h != gunHand && handValid[h]) { gunHand = h; audio.play(audio.click, 1, panOf(handP[h])); }
            else fire();
        }
        if (!menuOpen && h == gunHand && sqz > .6f && prevSqz[h] <= .6f) reload();
        if (h == gunHand && btn && !prevBtn[h]) { laserOn = !laserOn; audio.play(audio.clickHigh, 1, 0); }
        if (menuBtn && !prevMenu[h]) toggleMenu();
        prevTrig[h] = trig; prevSqz[h] = sqz; prevBtn[h] = btn; prevMenu[h] = menuBtn;
    }

    void update(float dt) {
        now += dt;
        if (!menuOpen && handValid[gunHand] && aimDir().y < -.82f && ammo < MAG && !reloading) reload();
        recoil = std::max(0.f, recoil - dt * 7);
        if (reloading) {
            reloadT -= dt;
            if (reloadT <= 0) { reloading = false; ammo = MAG; hudDirty = true; }
        }
        drumAng += (drumTarget - drumAng) * std::min(1.f, dt * 25);
        flashT -= dt;
        for (size_t i = 0; i < tracers.size();) { tracers[i].t -= dt; if (tracers[i].t <= 0) { tracers[i] = tracers.back(); tracers.pop_back(); } else i++; }
        netUpdate(dt);
        if (menuOpen) { int id; uiRay(id); hover = id; }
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
        if (peerFlashT > 0 && pPoseKnown && pGunValid) bb(add, xform(poseM(pGun, pGunQ), v3(0, .015f, -.23f)), .04f, c4(1, .75f, .4f, 1));
        laserHit = false;
        float uiT = -1;
        if (menuOpen) { int id; uiT = uiRay(id); }
        if ((laserOn || menuOpen) && handValid[gunHand]) {
            float t; int idx;
            V3 o = muzzle(), d = aimDir();
            int kind = cast(o, d, 80, t, idx);
            if (uiT > 0 && uiT < t) { t = uiT; kind = 1; }
            laserEnd = o + d * t;
            laserHit = kind != 0;
            ln.vert(o, v3(0, 0, 0), c4(1, .08f, .03f, .45f));
            ln.vert(laserEnd, v3(0, 0, 0), c4(1, .08f, .03f, .45f));
            if (laserHit) bb(add, laserEnd - d * .01f, .012f + t * .004f, c4(1, .15f, .08f, 1));
        }
        for (const Tracer& tr : tracers) {
            float a = tr.t / .06f * .9f;
            ln.vert(tr.a, v3(0, 0, 0), c4(1, .85f, .55f, a));
            ln.vert(tr.b, v3(0, 0, 0), c4(1, .85f, .55f, a));
        }
        // nom au-dessus de l'autre joueur
        if (multi && peerKnown && pPoseKnown) {
            V3 back = cross(headR, headU);
            M4 M = basisM(headR, headU, back, pHead + v3(0, .3f, 0));
            addText(pp, M, peerName.c_str(), .009f, hexc(0xffd27a), 1, 0, 0);
        }
        MB um;
        if (menuOpen) buildUI(um);
        ui.upload(um, true);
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
        glUniform1i(prog.uMode, 2); hud.draw(); ui.draw();

        // revolver et main libre
        glUniform1i(prog.uMode, 0);
        if (handValid[gunHand]) {
            glUniform1f(prog.uSpec, .9f);
            setM(gunDrawM); gun.draw();
            setM(drumDrawM); drum.draw();
        }
        int other = 1 - gunHand;
        if (handValid[other]) { glUniform1f(prog.uSpec, .2f); setM(poseM(handP[other], handQ[other])); ball.draw(); }
        // l'autre joueur : chapeau, tête, buste et revolver
        if (multi && peerKnown && pPoseKnown) {
            glUniform1f(prog.uSpec, .15f);
            setM(poseM(pHead, pHeadQ)); avHead.draw();
            V3 fw = qrot(pHeadQ, v3(0, 0, -1));
            float yaw = std::atan2(-fw.x, -fw.z);
            setTint(isHost ? hexc(0xb03a2e) : hexc(0x2e5fa8));
            setM(T(pHead + v3(0, -.42f, 0)) * RY(yaw)); avBody.draw();
            setTint(c4(1, 1, 1));
            if (pGunValid) { glUniform1f(prog.uSpec, .9f); setM(poseM(pGun, pGunQ)); gun.draw(); setM(poseM(pGun, pGunQ) * T(0, .012f, -.012f)); drum.draw(); }
        }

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
    XrAction aPose = XR_NULL_HANDLE, aTrig = XR_NULL_HANDLE, aSqz = XR_NULL_HANDLE, aBtn = XR_NULL_HANDLE, aMenu = XR_NULL_HANDLE, aHap = XR_NULL_HANDLE;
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
        mk(aMenu, XR_ACTION_TYPE_BOOLEAN_INPUT, "menu", "Menu");
        mk(aHap, XR_ACTION_TYPE_VIBRATION_OUTPUT, "vibration", "Vibration");

        std::vector<XrActionSuggestedBinding> b = {
            {aPose, path("/user/hand/left/input/aim/pose")}, {aPose, path("/user/hand/right/input/aim/pose")},
            {aTrig, path("/user/hand/left/input/trigger/value")}, {aTrig, path("/user/hand/right/input/trigger/value")},
            {aSqz, path("/user/hand/left/input/squeeze/value")}, {aSqz, path("/user/hand/right/input/squeeze/value")},
            {aBtn, path("/user/hand/left/input/x/click")}, {aBtn, path("/user/hand/right/input/a/click")},
            {aMenu, path("/user/hand/left/input/y/click")}, {aMenu, path("/user/hand/right/input/b/click")},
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
                game.handP[h] = v3(loc.pose.position.x + game.worldOff.x, loc.pose.position.y + floorOff, loc.pose.position.z);
                Q q; q.x = loc.pose.orientation.x; q.y = loc.pose.orientation.y; q.z = loc.pose.orientation.z; q.w = loc.pose.orientation.w;
                game.handQ[h] = q;
            }
            if (!focused) continue;
            XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
            gi.subactionPath = hands[h];
            XrActionStateFloat tf{XR_TYPE_ACTION_STATE_FLOAT}, sf{XR_TYPE_ACTION_STATE_FLOAT};
            XrActionStateBoolean bs{XR_TYPE_ACTION_STATE_BOOLEAN}, ms{XR_TYPE_ACTION_STATE_BOOLEAN};
            gi.action = aTrig; xrGetActionStateFloat(session, &gi, &tf);
            gi.action = aSqz; xrGetActionStateFloat(session, &gi, &sf);
            gi.action = aBtn; xrGetActionStateBoolean(session, &gi, &bs);
            gi.action = aMenu; xrGetActionStateBoolean(session, &gi, &ms);
            game.input(h, tf.isActive ? tf.currentState : 0.f, sf.isActive ? sf.currentState : 0.f, bs.isActive && bs.currentState,
                       ms.isActive && ms.currentState);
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
            game.headP = v3((p0.position.x + p1.position.x) / 2 + game.worldOff.x, (p0.position.y + p1.position.y) / 2 + floorOff, (p0.position.z + p1.position.z) / 2);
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
                V3 eye = v3(vp.position.x + game.worldOff.x, vp.position.y + floorOff, vp.position.z);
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
        game.leaveNet();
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
    std::string dir = a->activity->internalDataPath ? a->activity->internalDataPath : ".";
    s->game.savePath = dir + "/record.txt";
    s->game.namePath = dir + "/nom.txt";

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
