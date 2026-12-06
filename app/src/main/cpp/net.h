// Réseau sans abonnement : petit client MQTT 3.1.1 vers des serveurs publics gratuits.
// Les deux joueurs s'abonnent au même « salon » (le code à 6 chiffres) et s'échangent
// des messages texte. Tout tourne dans un fil séparé pour ne jamais bloquer l'image.
#pragma once
#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

struct NetShared {
    std::atomic<bool> run{true};
    std::atomic<int> state{1};  // 0 arrêté, 1 connexion, 2 connecté, 3 échec
    std::mutex mu;
    std::deque<std::string> in, out;
    std::string topic, clientId;
    std::vector<std::string> hosts;
    int port = 1883;
};

class Net {
public:
    // Serveurs MQTT publics et gratuits, essayés dans l'ordre
    std::vector<std::string> hosts = {"broker.hivemq.com", "broker.emqx.io", "test.mosquitto.org"};
    int port = 1883;

    void start(const std::string& topic, const std::string& clientId) {
        stop();
        sh = std::make_shared<NetShared>();
        sh->topic = topic;
        sh->clientId = clientId;
        sh->hosts = hosts;
        sh->port = port;
        std::shared_ptr<NetShared> s = sh;
        std::thread([s] { loop(s); }).detach();
    }
    // Ne bloque jamais : le fil se termine tout seul après avoir envoyé les derniers messages
    void stop() {
        if (sh) sh->run = false;
        sh.reset();
    }
    int state() const { return sh ? sh->state.load() : 0; }
    void send(const std::string& m) {
        if (!sh) return;
        std::lock_guard<std::mutex> lk(sh->mu);
        if (sh->out.size() < 300) sh->out.push_back(m);
    }
    bool recv(std::string& m) {
        if (!sh) return false;
        std::lock_guard<std::mutex> lk(sh->mu);
        if (sh->in.empty()) return false;
        m = std::move(sh->in.front());
        sh->in.pop_front();
        return true;
    }

private:
    std::shared_ptr<NetShared> sh;

    static void putStr(std::vector<uint8_t>& b, const std::string& s) {
        b.push_back((uint8_t)(s.size() >> 8));
        b.push_back((uint8_t)(s.size() & 255));
        b.insert(b.end(), s.begin(), s.end());
    }
    static std::vector<uint8_t> packet(uint8_t hdr, const std::vector<uint8_t>& body) {
        std::vector<uint8_t> p;
        p.push_back(hdr);
        size_t n = body.size();
        do {
            uint8_t d = n % 128;
            n /= 128;
            if (n) d |= 128;
            p.push_back(d);
        } while (n);
        p.insert(p.end(), body.begin(), body.end());
        return p;
    }
    static bool sendAll(int fd, const std::vector<uint8_t>& p) {
        size_t off = 0;
        while (off < p.size()) {
            ssize_t r = ::send(fd, p.data() + off, p.size() - off, MSG_NOSIGNAL);
            if (r <= 0) return false;
            off += (size_t)r;
        }
        return true;
    }
    static int connectTcp(const std::string& host, int port, int ms) {
        addrinfo hints;
        std::memset(&hints, 0, sizeof hints);
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        std::string ps = std::to_string(port);
        if (getaddrinfo(host.c_str(), ps.c_str(), &hints, &res) != 0 || !res) return -1;
        int fd = -1;
        for (addrinfo* a = res; a; a = a->ai_next) {
            fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
            if (fd < 0) continue;
            int fl = fcntl(fd, F_GETFL, 0);
            fcntl(fd, F_SETFL, fl | O_NONBLOCK);
            int r = ::connect(fd, a->ai_addr, a->ai_addrlen);
            bool ok = r == 0;
            if (!ok && errno == EINPROGRESS) {
                pollfd pf{fd, POLLOUT, 0};
                if (poll(&pf, 1, ms) > 0) {
                    int err = 0;
                    socklen_t l = sizeof err;
                    getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &l);
                    ok = err == 0;
                }
            }
            if (ok) { fcntl(fd, F_SETFL, fl); break; }
            close(fd);
            fd = -1;
        }
        freeaddrinfo(res);
        return fd;
    }
    static bool readExact(int fd, uint8_t* b, size_t n, int ms) {
        size_t got = 0;
        while (got < n) {
            pollfd pf{fd, POLLIN, 0};
            if (poll(&pf, 1, ms) <= 0) return false;
            ssize_t r = ::recv(fd, b + got, n - got, 0);
            if (r <= 0) return false;
            got += (size_t)r;
        }
        return true;
    }
    static bool handshake(int fd, const NetShared& s) {
        std::vector<uint8_t> b;
        putStr(b, "MQTT");
        b.push_back(4);     // MQTT 3.1.1
        b.push_back(0x02);  // session propre
        b.push_back(0); b.push_back(60);  // keepalive 60 s
        putStr(b, s.clientId);
        if (!sendAll(fd, packet(0x10, b))) return false;
        uint8_t ack[4];
        if (!readExact(fd, ack, 4, 5000)) return false;
        if (ack[0] != 0x20 || ack[3] != 0) return false;
        std::vector<uint8_t> sb;
        sb.push_back(0); sb.push_back(1);  // identifiant de paquet
        putStr(sb, s.topic);
        sb.push_back(0);  // QoS 0
        return sendAll(fd, packet(0x82, sb));
    }
    static void session(int fd, NetShared& s) {
        using clk = std::chrono::steady_clock;
        std::vector<uint8_t> buf;
        auto lastPing = clk::now(), lastRx = clk::now();
        for (;;) {
            // envoi des messages en attente
            std::deque<std::string> outq;
            {
                std::lock_guard<std::mutex> lk(s.mu);
                outq.swap(s.out);
            }
            for (const std::string& m : outq) {
                std::vector<uint8_t> b;
                putStr(b, s.topic);
                b.insert(b.end(), m.begin(), m.end());
                if (!sendAll(fd, packet(0x30, b))) return;
            }
            if (!s.run) {
                sendAll(fd, {0xE0, 0x00});
                return;
            }
            if (clk::now() - lastPing > std::chrono::seconds(20)) {
                if (!sendAll(fd, {0xC0, 0x00})) return;
                lastPing = clk::now();
            }
            if (clk::now() - lastRx > std::chrono::seconds(75)) return;
            pollfd pf{fd, POLLIN, 0};
            int pr = poll(&pf, 1, 25);
            if (pr < 0) return;
            if (pr == 0) continue;
            uint8_t tmp[4096];
            ssize_t r = ::recv(fd, tmp, sizeof tmp, 0);
            if (r <= 0) return;
            lastRx = clk::now();
            buf.insert(buf.end(), tmp, tmp + r);
            // découpe des paquets complets
            for (;;) {
                if (buf.size() < 2) break;
                size_t len = 0, mul = 1, i = 1;
                bool complete = false;
                while (i < buf.size() && i <= 4) {
                    len += (buf[i] & 127) * mul;
                    mul *= 128;
                    if (!(buf[i] & 128)) { complete = true; break; }
                    i++;
                }
                if (!complete) break;
                size_t hdr = i + 1;
                if (buf.size() < hdr + len) break;
                uint8_t type = buf[0] >> 4, qos = (buf[0] >> 1) & 3;
                if (type == 3 && len >= 2) {
                    const uint8_t* p = buf.data() + hdr;
                    size_t tl = ((size_t)p[0] << 8) | p[1];
                    size_t off = 2 + tl + (qos ? 2 : 0);
                    if (off <= len) {
                        std::string msg((const char*)p + off, len - off);
                        std::lock_guard<std::mutex> lk(s.mu);
                        if (s.in.size() < 500) s.in.push_back(std::move(msg));
                    }
                }
                buf.erase(buf.begin(), buf.begin() + (long)(hdr + len));
            }
        }
    }
    static void loop(std::shared_ptr<NetShared> s) {
        while (s->run) {
            bool any = false;
            for (const std::string& h : s->hosts) {
                if (!s->run) break;
                s->state = 1;
                int fd = connectTcp(h, s->port, 4000);
                if (fd < 0) continue;
                if (handshake(fd, *s)) {
                    any = true;
                    s->state = 2;
                    session(fd, *s);
                }
                close(fd);
                if (any) break;
            }
            if (!s->run) break;
            if (!any) {
                s->state = 3;
                for (int i = 0; i < 30 && s->run; i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
        s->state = 0;
    }
};
