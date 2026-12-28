//! A two-state hidden Markov model that tells calm markets from stressed ones, day by day.
mod rng;
use rng::Rng;

/// State 0 is calm and 1 is stressed. `start` is the chance of beginning stressed.
struct Model {
    mean: [f64; 2],
    sd: [f64; 2],
    stay: [f64; 2],
    start: f64,
}

fn density(x: f64, m: f64, s: f64) -> f64 {
    let z = (x - m) / s;
    (-0.5 * z * z).exp() / (s * 2.5066282746310002)
}

/// The chance of stress each day, using returns up to that day only, and the log-likelihood.
fn filter(m: &Model, r: &[f64]) -> (Vec<f64>, f64) {
    let (mut p, mut loglik) = (m.start, 0.0);
    let step = |(t, &x): (usize, &f64)| {
        let before = if t > 0 { p * m.stay[1] + (1.0 - p) * (1.0 - m.stay[0]) } else { p };
        let a = before * density(x, m.mean[1], m.sd[1]);
        let b = (1.0 - before) * density(x, m.mean[0], m.sd[0]);
        let total = (a + b).max(1e-300);
        loglik += total.ln();
        p = a / total;
        p
    };
    let out = r.iter().enumerate().map(step).collect();
    (out, loglik)
}

/// Baum-Welch: guess the states, refit, repeat until the fit stops improving.
fn fit(r: &[f64], max_steps: usize) -> Model {
    let n = r.len();
    let (mut mean, mut var) = (0.0, 0.0);
    r.iter().for_each(|x| mean += x / n as f64);
    r.iter().for_each(|x| var += (x - mean) * (x - mean) / n as f64);
    let sd = f64::sqrt(var);
    let mut m = Model { mean: [mean; 2], sd: [0.6 * sd, 1.8 * sd], stay: [0.98, 0.95], start: 0.2 };
    let mut last = -1e300;
    let mut after = vec![0.0; n];
    for _ in 0..max_steps {
        let (p, ll) = filter(&m, r);
        if ll - last < 1e-7 {
            break;
        }
        last = ll;
        // Backward pass: the chance of each state given the whole history, and of each change of state.
        let (mut stayed, mut from) = ([0.0; 2], [0.0; 2]);
        after[n - 1] = p[n - 1];
        for t in (0..n - 1).rev() {
            let go1 = p[t] * m.stay[1] + (1.0 - p[t]) * (1.0 - m.stay[0]);
            let go0 = 1.0 - go1;
            let both1 = p[t] * m.stay[1] * after[t + 1] / go1; // stressed both days
            let one_zero = p[t] * (1.0 - m.stay[1]) * (1.0 - after[t + 1]) / go0; // stressed, then calm
            let both0 = (1.0 - p[t]) * m.stay[0] * (1.0 - after[t + 1]) / go0;
            after[t] = both1 + one_zero;
            stayed[1] += both1;
            stayed[0] += both0;
            from[1] += after[t];
            from[0] += 1.0 - after[t];
        }
        let (mut w, mut wx, mut wxx) = ([0.0; 2], [0.0; 2], [0.0; 2]);
        for (x, a) in r.iter().zip(&after) {
            for (s, g) in [1.0 - a, *a].into_iter().enumerate() {
                w[s] += g;
                wx[s] += g * x;
                wxx[s] += g * x * x;
            }
        }
        for s in 0..2 {
            m.mean[s] = wx[s] / w[s];
            m.sd[s] = (wxx[s] / w[s] - m.mean[s] * m.mean[s]).max(1e-10).sqrt();
            m.stay[s] = stayed[s] / from[s];
        }
        m.start = after[0];
    }
    if m.sd[0] > m.sd[1] {
        m.mean.swap(0, 1);
        m.sd.swap(0, 1);
        m.stay.swap(0, 1);
        m.start = 1.0 - m.start;
    }
    m
}

/// A simulated market. With fat tails, calm days have occasional shocks that mean nothing.
fn market(g: &mut Rng, days: usize, stress_vol: f64, fat_tails: bool) -> (Vec<f64>, Vec<bool>) {
    let mut s = false;
    let day = |_| {
        if g.uniform() < if s { 0.04 } else { 0.01 } {
            s = !s;
        }
        let mut z = g.normal();
        if fat_tails {
            // A t distribution with 3 degrees of freedom, scaled to the same volatility.
            let mut q = 0.0;
            for _ in 0..3 {
                let e = g.normal();
                q += e * e;
            }
            z /= f64::sqrt(q);
        }
        (if s { -0.001 } else { 0.0006 } + if s { stress_vol } else { 0.01 } * z, s)
    };
    (0..days).map(day).unzip()
}

/// Balanced accuracy, share of stress caught, false alarm rate, and days until a new spell is called.
fn grade(call: &[bool], state: &[bool], from: usize) -> [f64; 4] {
    let (mut hit, mut bad, mut calm, mut wait, mut spells) = (0.0, 0.0, 0.0, 0.0, 0);
    for t in from..state.len() {
        if state[t] {
            hit += call[t] as u8 as f64;
        } else {
            calm += 1.0;
            bad += call[t] as u8 as f64;
        }
        if state[t] && !state[t - 1] {
            wait += (t..state.len()).take_while(|&u| state[u] && !call[u]).count() as f64;
            spells += 1;
        }
    }
    let stressed = (state.len() - from) as f64 - calm;
    let caught = if stressed > 0.0 { hit / stressed } else { 1.0 };
    let alarm = if calm > 0.0 { bad / calm } else { 0.0 };
    // Calling everything calm scores one half.
    [(caught + 1.0 - alarm) / 2.0, caught, alarm, if spells > 0 { wait / spells as f64 } else { 0.0 }]
}

/// The usual rule of thumb: stressed when recent volatility is above a level chosen on the training years.
/// It even gets to see the true states in training, which the model does not.
fn rolling_rule(r: &[f64], state: &[bool], window: usize, train: usize) -> Vec<bool> {
    let vol = |t: usize| {
        let past = &r[(t + 1).saturating_sub(window)..=t];
        let mut s = 0.0;
        past.iter().for_each(|x| s += x * x);
        (s / past.len() as f64).sqrt()
    };
    let v: Vec<f64> = (0..r.len()).map(vol).collect();
    let (mut best, mut cut) = (-1.0, 0.0);
    for k in 1..=60 {
        let c = 0.0005 * k as f64 + 0.005;
        let call: Vec<bool> = v[..train].iter().map(|&x| x > c).collect();
        let a = grade(&call, &state[..train], 1)[0];
        if a > best {
            (best, cut) = (a, c);
        }
    }
    v.iter().map(|&x| x > cut).collect()
}

fn table(markets: usize) {
    println!("tails,stress_vol,method,accuracy,caught,false_alarm,delay");
    let (train, days) = (2000, 3000);
    for fat in [false, true] {
        for vol in [0.015, 0.02, 0.025, 0.03, 0.04] {
            let mut s = [[0.0; 4]; 3];
            for k in 0..markets {
                let (r, state) = market(&mut Rng::new(1 + k as u64), days, vol, fat);
                let hmm = filter(&fit(&r[..train], 200), &r).0.iter().map(|&p| p > 0.5).collect();
                let calls = [hmm, rolling_rule(&r, &state, 20, train), rolling_rule(&r, &state, 5, train)];
                for (total, call) in s.iter_mut().zip(&calls) {
                    for (a, b) in total.iter_mut().zip(grade(call, &state, train)) {
                        *a += b / markets as f64;
                    }
                }
            }
            for (name, x) in ["HMM", "20-day volatility", "5-day volatility"].iter().zip(&s) {
                println!("{},{vol:.3},{name},{:.4},{:.4},{:.4},{:.4}", if fat { "fat" } else { "normal" }, x[0], x[1], x[2], x[3]);
            }
        }
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("check") => table(3),
        Some("run") => table(300),
        _ => eprintln!("usage: check | run"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_both_states() {
        let (r, _) = market(&mut Rng::new(3), 40_000, 0.03, false);
        let m = fit(&r, 500);
        assert!((m.sd[0] - 0.01).abs() < 0.0005 && (m.sd[1] - 0.03).abs() < 0.0015);
        assert!((m.stay[0] - 0.99).abs() < 0.004 && (m.stay[1] - 0.96).abs() < 0.012);
    }

    #[test]
    fn never_looks_ahead() {
        let (mut r, _) = market(&mut Rng::new(5), 1000, 0.03, false);
        let m = fit(&r, 100);
        let before = filter(&m, &r).0;
        r[600..].iter_mut().for_each(|x| *x *= 5.0);
        assert_eq!(before[..600], filter(&m, &r).0[..600]);
    }
}
