# regime-detector

Can a model tell calm markets from stressed ones as it happens? Yes, until returns have fat tails. Then a one-line rule beats it.

![Accuracy by method](results/scores.png)

![Example](results/example.png)

## Results

300 simulated markets per case, scored on 1,000 days the model had not seen. Calm days move 1%, stressed days 3%. Balanced accuracy, where guessing scores 50%:

| Method | Normal returns | Fat-tailed returns |
| --- | --- | --- |
| Hidden Markov model | 91.7% | 72.9% |
| 5-day volatility rule | 91.2% | 83.5% |
| 20-day volatility rule | 87.1% | 81.1% |

- **On the data it was designed for, the model does best**, with a false alarm on 2.5% of calm days against 6.1% for the 5-day rule.
- **With fat tails it misses half of the stress.** It mistakes rare calm-day shocks for the stressed state, and learns the wrong thing.
- **Real returns have fat tails**, so the second column matters more.

## How it works

The model assumes two hidden states, each with its own average and volatility. It learns them from 2,000 days without being told which days were stressed (the Baum-Welch algorithm). After that it updates its probability daily, using past returns only. The volatility rules get an advantage: their threshold is chosen using the true states.

## Run it

Needs a C++20 compiler and Rust. Python is only for the charts.

```
make test
pip install -r requirements.txt
make results     # rebuilds the tables and charts
```

`cpp/` and `rust/` hold the same program. `make test` checks each one, then checks that both print exactly the same numbers.

## Limits

- All markets are simulated, because real ones never tell you the true state.
- The fat-tailed case is harsh: a t distribution with 3 degrees of freedom.
- A model with fat-tailed states would close much of the gap. That is the natural next step.
- This says nothing about making money from regimes.

## References

- Hamilton, J. (1989), "A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle", *Econometrica*.

Built with Claude as a coding assistant.
