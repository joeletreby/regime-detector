// A two-state hidden Markov model that tells calm markets from stressed ones, day by day.
#include "rng.hpp"
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

struct Model { double mean[2], sd[2], stay[2], start; }; // state 0 calm, 1 stressed; start = chance of beginning stressed

static double density(double x, double m, double s) {
    const double z = (x - m) / s;
    return std::exp(-0.5 * z * z) / (s * 2.5066282746310002);
}

// Runs the filter. out[t] is the chance of stress on day t using returns up to day t only.
static double filter(const Model& m, const std::vector<double>& r, std::vector<double>& out) {
    double p = m.start, loglik = 0;
    out.resize(r.size());
    for (std::size_t t = 0; t < r.size(); ++t) {
        const double before = t ? p * m.stay[1] + (1 - p) * (1 - m.stay[0]) : p;
        const double a = before * density(r[t], m.mean[1], m.sd[1]), b = (1 - before) * density(r[t], m.mean[0], m.sd[0]);
        const double total = std::max(a + b, 1e-300);
        loglik += std::log(total);
        out[t] = p = a / total;
    }
    return loglik;
}

// Baum-Welch: guess the states, refit, repeat until the fit stops improving.
static Model fit(const std::vector<double>& r, int max_steps, double* loglik = nullptr) {
    const std::size_t n = r.size();
    double mean = 0, var = 0;
    for (double x : r) mean += x / double(n);
    for (double x : r) var += (x - mean) * (x - mean) / double(n);
    const double sd = std::sqrt(var);
    Model m{{mean, mean}, {0.6 * sd, 1.8 * sd}, {0.98, 0.95}, 0.2};
    std::vector<double> p, after(n);
    double last = -1e300;
    for (int step = 0; step < max_steps; ++step) {
        const double ll = filter(m, r, p);
        if (loglik) *loglik = ll;
        if (ll - last < 1e-7) break;
        last = ll;
        // Backward pass: the chance of each state given the whole history, and of each change of state.
        double stayed[2] = {0, 0}, from[2] = {0, 0}, w[2] = {0, 0}, wx[2] = {0, 0}, wxx[2] = {0, 0};
        after[n - 1] = p[n - 1];
        for (std::size_t t = n - 1; t-- > 0;) {
            const double go1 = p[t] * m.stay[1] + (1 - p[t]) * (1 - m.stay[0]), go0 = 1 - go1;
            const double both1 = p[t] * m.stay[1] * after[t + 1] / go1;            // stressed both days
            const double one_zero = p[t] * (1 - m.stay[1]) * (1 - after[t + 1]) / go0; // stressed, then calm
            const double both0 = (1 - p[t]) * m.stay[0] * (1 - after[t + 1]) / go0;
            after[t] = both1 + one_zero;
            stayed[1] += both1; stayed[0] += both0;
            from[1] += after[t]; from[0] += 1 - after[t];
        }
        for (std::size_t t = 0; t < n; ++t) for (int s = 0; s < 2; ++s) {
            const double g = s ? after[t] : 1 - after[t];
            w[s] += g; wx[s] += g * r[t]; wxx[s] += g * r[t] * r[t];
        }
        for (int s = 0; s < 2; ++s) {
            m.mean[s] = wx[s] / w[s];
            m.sd[s] = std::sqrt(std::max(wxx[s] / w[s] - m.mean[s] * m.mean[s], 1e-10));
            m.stay[s] = stayed[s] / from[s];
        }
        m.start = after[0];
    }
    if (m.sd[0] > m.sd[1]) { std::swap(m.mean[0], m.mean[1]); std::swap(m.sd[0], m.sd[1]); std::swap(m.stay[0], m.stay[1]); m.start = 1 - m.start; }
    return m;
}

// A simulated market. With fat_tails, calm days have occasional shocks that mean nothing.
static void market(Rng& g, int days, double stress_vol, bool fat_tails, std::vector<double>& r, std::vector<int>& state) {
    r.resize(days); state.resize(days);
    int s = 0;
    for (int t = 0; t < days; ++t) {
        if (g.uniform() < (s ? 0.04 : 0.01)) s = !s;
        double z = g.normal();
        if (fat_tails) { // a t distribution with 3 degrees of freedom, scaled to the same volatility
            double q = 0;
            for (int k = 0; k < 3; ++k) { const double e = g.normal(); q += e * e; }
            z /= std::sqrt(q);
        }
        r[t] = (s ? -0.001 : 0.0006) + (s ? stress_vol : 0.01) * z;
        state[t] = s;
    }
}

struct Score { double accuracy = 0, caught = 0, false_alarm = 0, delay = 0; };

static Score grade(const std::vector<bool>& call, const std::vector<int>& state, std::size_t from) {
    double right = 0, hit = 0, bad = 0, calm = 0, wait = 0;
    int spells = 0;
    for (std::size_t t = from; t < state.size(); ++t) {
        right += call[t] == bool(state[t]);
        if (state[t]) hit += call[t]; else { ++calm; bad += call[t]; }
        if (state[t] && !state[t - 1]) { // a new spell of stress: how many days until the first call?
            std::size_t u = t;
            while (u < state.size() && state[u] && !call[u]) ++u;
            wait += double(u - t);
            ++spells;
        }
    }
    const double n = double(state.size() - from), stressed = n - calm;
    // Balanced accuracy: calling everything calm scores one half.
    const double caught = stressed ? hit / stressed : 1, alarm = calm ? bad / calm : 0;
    return {(caught + 1 - alarm) / 2, caught, alarm, spells ? wait / spells : 0};
}

// The usual rule of thumb: stressed when recent volatility is above a level chosen on the training years.
static std::vector<bool> rolling_rule(const std::vector<double>& r, const std::vector<int>& state, int window, std::size_t train) {
    std::vector<double> v(r.size(), 0);
    for (std::size_t t = 0; t < r.size(); ++t) {
        double s = 0; int n = 0;
        for (std::size_t u = t + 1 >= std::size_t(window) ? t + 1 - window : 0; u <= t; ++u) { s += r[u] * r[u]; ++n; }
        v[t] = std::sqrt(s / n);
    }
    // It even gets to see the true states in training, which the model does not.
    double best = -1, cut = 0;
    std::vector<bool> call(r.size());
    const std::vector<int> known(state.begin(), state.begin() + long(train));
    for (int k = 1; k <= 60; ++k) {
        const double c = 0.0005 * k + 0.005;
        for (std::size_t t = 0; t < train; ++t) call[t] = v[t] > c;
        const double a = grade(call, known, 1).accuracy;
        if (a > best) { best = a; cut = c; }
    }
    for (std::size_t t = 0; t < r.size(); ++t) call[t] = v[t] > cut;
    return call;
}

static void table(std::FILE* f, int markets) {
    std::fprintf(f, "tails,stress_vol,method,accuracy,caught,false_alarm,delay\n");
    const int train = 2000, days = 3000;
    for (bool fat : {false, true})
        for (double vol : {0.015, 0.02, 0.025, 0.03, 0.04}) {
            Score s[3];
            for (int k = 0; k < markets; ++k) {
                Rng g(1 + std::uint64_t(k));
                std::vector<double> r, p; std::vector<int> state;
                market(g, days, vol, fat, r, state);
                const Model m = fit({r.begin(), r.begin() + train}, 200);
                filter(m, r, p);
                std::vector<bool> calls[3] = {std::vector<bool>(days), rolling_rule(r, state, 20, train), rolling_rule(r, state, 5, train)};
                for (int t = 0; t < days; ++t) calls[0][t] = p[t] > 0.5;
                for (int j = 0; j < 3; ++j) {
                    const Score x = grade(calls[j], state, train);
                    s[j].accuracy += x.accuracy / markets; s[j].caught += x.caught / markets;
                    s[j].false_alarm += x.false_alarm / markets; s[j].delay += x.delay / markets;
                }
            }
            const char* names[] = {"HMM", "20-day volatility", "5-day volatility"};
            for (int j = 0; j < 3; ++j) std::fprintf(f, "%s,%.3f,%s,%.4f,%.4f,%.4f,%.4f\n", fat ? "fat" : "normal", vol, names[j], s[j].accuracy, s[j].caught, s[j].false_alarm, s[j].delay);
        }
}
static void example(std::FILE* f, int) {
    std::fprintf(f, "day,return,stressed,probability\n");
    Rng g(4);
    std::vector<double> r, p; std::vector<int> state;
    market(g, 3000, 0.03, false, r, state);
    filter(fit({r.begin(), r.begin() + 2000}, 200), r, p);
    for (int t = 2000; t < 3000; ++t) std::fprintf(f, "%d,%.5f,%d,%.4f\n", t - 2000, r[t], state[t], p[t]);
}

static int test() {
    int bad = 0;
    auto check = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok " : "BAD", what); bad += !ok; };
    Rng g(3);
    std::vector<double> r, p, q; std::vector<int> state;
    market(g, 40000, 0.03, false, r, state);
    const Model m = fit(r, 500);
    check(std::abs(m.sd[0] - 0.01) < 0.0005 && std::abs(m.sd[1] - 0.03) < 0.0015, "recovers the true volatility of both states");
    check(std::abs(m.stay[0] - 0.99) < 0.004 && std::abs(m.stay[1] - 0.96) < 0.012, "recovers how long each state lasts");
    double a = 0, b = 0;
    const std::vector<double> s(r.begin(), r.begin() + 3000);
    fit(s, 2, &a); fit(s, 20, &b);
    check(b > a, "every refit improves the likelihood");
    auto changed = s;
    for (std::size_t t = 2000; t < changed.size(); ++t) changed[t] *= 5;
    filter(m, s, p); filter(m, changed, q);
    check(std::equal(p.begin(), p.begin() + 2000, q.begin()), "today's call never uses tomorrow's return");
    return bad;
}

int main(int argc, char** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "test") return test();
    if (cmd == "check") return table(stdout, 3), 0;
    if (cmd == "run" && argc > 2) {
        for (const char* name : {"/scores.csv", "/example.csv"}) {
            std::FILE* f = std::fopen((std::string(argv[2]) + name).c_str(), "w");
            if (!f) return std::puts("cannot write results"), 1;
            (name[1] == 's' ? table : example)(f, 300);
            std::fclose(f);
        }
        return 0;
    }
    return std::puts("usage: test | check | run DIR"), 1;
}
