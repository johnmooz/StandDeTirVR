// Sons synthétisés + petit mixeur stéréo AAudio (aucun fichier audio nécessaire)
#pragma once
#include <aaudio/AAudio.h>
#include <vector>
#include <mutex>
#include <random>
#include <cmath>
#include <algorithm>

struct Snd { std::vector<float> d; };

struct Synth {
    float sr = 48000;
    std::mt19937 rng{1234};
    float rnd() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }
    void ensure(Snd& s, float t) { size_t n = (size_t)(t * sr) + 1; if (s.d.size() < n) s.d.resize(n, 0.f); }
    // type : 0 passe-bas, 1 passe-haut, 2 passe-bande
    void noise(Snd& s, float t0, float f0, float f1, float vol, float dec, int type) {
        ensure(s, t0 + dec);
        int a = (int)(t0 * sr), n = (int)(dec * sr);
        float lp1 = 0, lp2 = 0;
        for (int i = 0; i < n; i++) {
            float t = i / sr, k = t / dec;
            float f = f1 > 0 ? f0 * std::pow(f1 / f0, std::min(1.f, k)) : f0;
            float env = vol * std::pow(0.0008f / vol, k);
            float x = rnd();
            float c1 = 1 - std::exp(-6.2831853f * f / sr);
            float c2 = 1 - std::exp(-6.2831853f * (f * 0.5f) / sr);
            lp1 += c1 * (x - lp1);
            lp2 += c2 * (x - lp2);
            float y = type == 0 ? lp1 : (type == 1 ? x - lp1 : (lp1 - lp2) * 2.f);
            s.d[a + i] += y * env;
        }
    }
    // forme : 0 sinus, 1 carré, 2 triangle
    void tone(Snd& s, float t0, int wave, float f0, float f1, float vol, float dec) {
        ensure(s, t0 + dec);
        int a = (int)(t0 * sr), n = (int)(dec * sr);
        float ph = 0;
        for (int i = 0; i < n; i++) {
            float t = i / sr, k = t / dec;
            float f = f1 > 0 ? f0 * std::pow(f1 / f0, k) : f0;
            ph += f / sr; ph -= std::floor(ph);
            float w = wave == 0 ? std::sin(ph * 6.2831853f) : (wave == 1 ? (ph < .5f ? 1.f : -1.f) : (4.f * std::fabs(ph - .5f) - 1.f));
            s.d[a + i] += w * vol * std::pow(0.0008f / vol, k);
        }
    }
    float u01() { return std::uniform_real_distribution<float>(0.f, 1.f)(rng); }
};

struct Voice { const Snd* s; size_t pos; int delay; float gl, gr; };

struct Mixer {
    AAudioStream* stream = nullptr;
    std::mutex mu;
    std::vector<Voice> voices;
    float windPh = 0, windLp = 0, windT = 0;
    std::mt19937 rng{99};
    float sr = 48000;
    Snd shot, glass[3], click, clickLow, clickHigh, reload, ricochet, win;

    void build() {
        Synth y; y.sr = sr;
        y.noise(shot, 0, 7000, 250, 1.f, .4f, 0); y.tone(shot, 0, 0, 160, 38, 1.f, .22f);
        y.noise(shot, .55f, 900, 200, .12f, .9f, 0); y.noise(shot, 1.15f, 600, 150, .05f, .9f, 0);
        for (int g = 0; g < 3; g++) {
            Snd& s = glass[g];
            y.noise(s, 0, 2500, 0, .75f, .18f, 1); y.noise(s, 0, 5200, 0, .5f, .08f, 2);
            for (int i = 0; i < 10; i++) y.tone(s, y.u01() * .3f, 0, 2200 + y.u01() * 5200, 0, .12f, .08f + y.u01() * .25f);
            for (int i = 0; i < 5; i++) y.tone(s, .4f + y.u01() * .5f, 0, 3000 + y.u01() * 4000, 0, .05f, .06f + y.u01() * .1f);
        }
        y.tone(click, 0, 1, 1800, 900, .15f, .03f); y.noise(click, 0, 3000, 0, .15f, .03f, 1);
        y.tone(clickLow, 0, 1, 900, 450, .15f, .03f); y.noise(clickLow, 0, 3000, 0, .12f, .03f, 1);
        y.tone(clickHigh, 0, 1, 2400, 1200, .08f, .03f);
        for (int i = 0; i < 6; i++) y.tone(reload, .05f + i * .1f, 1, 2600 + y.u01() * 300, 1300, .05f, .025f);
        y.tone(reload, .8f, 1, 1200, 500, .2f, .04f);
        y.tone(ricochet, 0, 0, 2800, 700, .08f, .35f);
        const float notes[4] = {523, 659, 784, 1047};
        for (int i = 0; i < 4; i++) y.tone(win, .2f + i * .13f, 2, notes[i], 0, .25f, .4f);
    }

    // pan : -1 gauche … +1 droite ; delay en secondes (vitesse du son)
    void play(const Snd& s, float vol = 1, float pan = 0, float delay = 0) {
        if (!stream) return;
        pan = std::max(-1.f, std::min(1.f, pan));
        Voice v{&s, 0, (int)(delay * sr), vol * std::sqrt(.5f * (1 - pan)), vol * std::sqrt(.5f * (1 + pan))};
        std::lock_guard<std::mutex> lk(mu);
        if (voices.size() < 40) voices.push_back(v);
    }

    void mix(float* out, int n) {
        std::lock_guard<std::mutex> lk(mu);
        std::uniform_real_distribution<float> U(-1.f, 1.f);
        for (int i = 0; i < n; i++) {
            windT += 1.f / sr;
            float c = 1 - std::exp(-6.2831853f * 380.f / sr);
            windLp += c * (U(rng) - windLp);
            float w = windLp * .5f * (1.f + .7f * std::sin(6.2831853f * .08f * windT));
            float L = w, R = w;
            for (Voice& v : voices) {
                if (v.delay > 0) { v.delay--; continue; }
                if (v.pos < v.s->d.size()) { float x = v.s->d[v.pos++]; L += x * v.gl; R += x * v.gr; }
            }
            out[i * 2] = std::tanh(L);
            out[i * 2 + 1] = std::tanh(R);
        }
        for (size_t k = 0; k < voices.size();) {
            if (voices[k].delay <= 0 && voices[k].pos >= voices[k].s->d.size()) { voices[k] = voices.back(); voices.pop_back(); }
            else k++;
        }
    }

    static aaudio_data_callback_result_t cb(AAudioStream*, void* user, void* data, int32_t n) {
        ((Mixer*)user)->mix((float*)data, n);
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }

    void start() {
        AAudioStreamBuilder* b = nullptr;
        if (AAudio_createStreamBuilder(&b) != AAUDIO_OK) return;
        AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_FLOAT);
        AAudioStreamBuilder_setChannelCount(b, 2);
        AAudioStreamBuilder_setSampleRate(b, 48000);
        AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
        AAudioStreamBuilder_setDataCallback(b, &Mixer::cb, this);
        AAudioStream* s = nullptr;
        aaudio_result_t r = AAudioStreamBuilder_openStream(b, &s);
        AAudioStreamBuilder_delete(b);
        if (r != AAUDIO_OK || !s) return;
        sr = (float)AAudioStream_getSampleRate(s);
        if (sr < 8000) sr = 48000;
        build();
        stream = s;
        AAudioStream_requestStart(stream);
    }
    void stop() {
        if (!stream) return;
        AAudioStream_requestStop(stream);
        AAudioStream_close(stream);
        stream = nullptr;
    }
};
