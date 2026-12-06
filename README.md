# Markov Weather Risk

Stochastic modelling of daily rainfall and path-dependent pricing of
rainfall-index insurance.

## Data

- Source: Met Office Hadley Centre, HadUKP.
- Region: Central England (CEP).
- Period: January 1931 – December 2025.
- Frequency: Daily.
- Observations: 34,699.
- Measurement: Regional precipitation (mm).

[HadUKP dataset](https://www.metoffice.gov.uk/hadobs/hadukp/data/download.html)

## Model

Daily precipitation is classified into three states:

```math
X_t =
\begin{cases}
0, & R_t < 1 \\
1, & 1 \leq R_t < 10 \\
2, & R_t \geq 10
\end{cases}
```

For an insurance policy paying a fixed amount $A$ following at least
$r$ consecutive wet days within an insured period of $n$ days, the
pure premium is

```math
\Pi(n,r)=A\mathbb{P}(E_{n,r})
```

## Methodology

- Maximum-likelihood transition matrix estimation.
- Stationary distribution analysis.
- Statistical testing of the Markov property.
- Seasonal and historical calibration.
- Monte Carlo probability estimation.
- Exact valuation using augmented Markov chains.
- Independent-model comparison.
- Premium sensitivity analysis.


## Academic Context

MA4404/MA7404 — Markov Processes, University of Leicester, 2026.
