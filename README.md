# Maps, flows and chaos

**Author:** Nirbhik Gupta, IISER Mohali (BS-MS Physics)

**Supervisor:** Dr. Sudeshna Sinha, IISER Mohali

**Dates:** summer research internship 2025; repository expanded 2026

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

## Abstract

We study chaos in deterministic systems, starting from discrete-time maps (tent, shift and logistic) and continuing to continuous-time flows (one-dimensional flows, their bifurcations, and the Lorenz and Rössler attractors). Every figure and number in this report is produced by code in this repository. For the maps we compute the bifurcation diagram, the Lyapunov exponent, the natural invariant density and the Feigenbaum ratio $\delta_n$, which reaches $4.669199$ at $n=8$. We show numerically that the doubling and tent maps at slope exactly $2$ collapse to $0$ in floating point after about $53$ iterations, and explain why. For flows we check the order of the Euler, midpoint and Runge-Kutta 4 integrators, draw the normal forms of the one-dimensional bifurcations including hysteresis, and compute Lyapunov spectra of the Lorenz and Rössler systems. We then show that a different map, $r\sin(\pi x)$, has the same Feigenbaum constants; that two coupled logistic maps at $r=4$ synchronise exactly for $\tfrac14<\epsilon<\tfrac34$; and that a small parameter kick (OGY) or a cap on the orbit can stabilise an unstable orbit. Literature values are quoted only for comparison, and are labelled as such.

## Contents

1. [Introduction](#1-introduction)
2. [Piecewise-linear maps](#2-piecewise-linear-maps)
3. [The logistic map](#3-the-logistic-map)
4. [One-dimensional flows](#4-one-dimensional-flows)
5. [Bifurcations of flows](#5-bifurcations-of-flows)
6. [Chaos in flows](#6-chaos-in-flows)
7. [Two-dimensional maps](#7-two-dimensional-maps)
8. [Universality and exact results](#8-universality-and-exact-results)
9. [Coupled maps and synchronisation](#9-coupled-maps-and-synchronisation)
10. [Controlling chaos](#10-controlling-chaos)
11. [Hamiltonian chaos, planar flows and the complex plane](#11-hamiltonian-chaos-planar-flows-and-the-complex-plane)
12. [Measuring and predicting chaos](#12-measuring-and-predicting-chaos)
13. [Randomness and chaos](#13-randomness-and-chaos)
14. [Discussion](#14-discussion)
15. [Reproducing the results](#15-reproducing-the-results)
16. [Repository structure](#16-repository-structure)
17. [References](#17-references)
18. [Glossary](#18-glossary)
19. [Acknowledgements](#19-acknowledgements)

## 1. Introduction

First, what chaos is and which systems can show it.

Chaos is random-looking, unpredictable behaviour that occurs in a deterministic system. The three-body problem is the standard example. A *dynamical system* is a system that evolves in time according to a fixed rule. There are two kinds.

A *map* evolves in discrete time steps,
$$x_{n+1}=F(x_n), \tag{1}$$
so the future is obtained by iterating the function $F$ again and again: $x_n=F(F(\cdots F(x_0)))$.

A *flow* evolves continuously in time,
$$\frac{dx}{dt}=F(x). \tag{2}$$
Given an initial point we can in principle solve Eq. (2) and obtain the trajectory (also called the orbit). Here $x$ is a vector with $N$ components, and $N$ is the dimension of the system.

Whether chaos is possible depends on $N$.

- For a flow defined by $N$ first-order autonomous differential equations, chaos needs $N\ge3$. We state this here and return to it in Section 6.
- For a map that is invertible (the inverse $F^{-1}$ exists and is unique), chaos needs $N\ge2$. Section 7 shows two examples.
- For a map that is not invertible, chaos is possible already at $N=1$. The logistic map $x_{n+1}=r x_n(1-x_n)$ is the standard example, because $F(x)=F(1-x)$ and so each value has two preimages.

One-dimensional maps are therefore the simplest laboratory for chaos, and we start there. The order of the report follows the course IDC402 (IISER Mohali, 2022 lectures), which we followed for the topic sequence; the lecture content itself is not redistributed here. All numerical results come with the script that produced them (Section 15).

The main tools are:

- the *fixed point* $x^\ast$ of a map, defined by $F(x^\ast)=x^\ast$, and its stability;
- the *Lyapunov exponent*, which measures how fast two nearby orbits separate;
- the *bifurcation diagram*, which shows the long-time behaviour as a parameter is varied.

## 2. Piecewise-linear maps

The simplest maps, where the dynamics is just a stretch followed by a fold. The tent and shift maps are chaotic with Lyapunov exponent $\ln2$, and on a computer both get destroyed after about $53$ iterations.

### 2.1 The tent map

The tent map is
$$x_{n+1}=1-\mu\left|x_n-\tfrac12\right|, \tag{3}$$
with slope parameter $\mu$. We use $\mu=2$ and $\mu=1.99$.

**Orbits stay in $[0,1]$.** Let $x_n\in[0,1]$, so $\left|x_n-\tfrac12\right|\in\left[0,\tfrac12\right]$ (the distance from the midpoint of the interval is at most $\tfrac12$). Then $\mu\left|x_n-\tfrac12\right|\in\left[0,\tfrac\mu2\right]$ and so $x_{n+1}\in\left[1-\tfrac\mu2,\,1\right]$. For $0<\mu\le2$ we have $1-\tfrac\mu2\ge0$, so $x_{n+1}\in[0,1]$ again.

![Tent map graph](figures/maps/tent_graph.png)

*Figure 1. The tent map, Eq. (3) with $\mu=2$, on a grid of 500 points. The map stretches $[0,\tfrac12]$ onto $[0,1]$ and folds $[\tfrac12,1]$ back onto $[0,1]$. Script: `experiments/01_tent_map.py`.*

**Stretching and folding.** On the left branch, $x<\tfrac12$, Eq. (3) reads $x_{n+1}=1-\mu\left(\tfrac12-x_n\right)=\left(1-\tfrac\mu2\right)+\mu x_n$, a stretch by the factor $\mu$. On the right branch, $x>\tfrac12$, it reads $x_{n+1}=1-\mu\left(x_n-\tfrac12\right)=\left(1+\tfrac\mu2\right)-\mu x_n$, a stretch by $\mu$ combined with a reflection. The reflection is the fold.

**Non-invertibility.** For $\mu=2$, solve $y=1-2\left|x-\tfrac12\right|$ for $x$. Then $\left|x-\tfrac12\right|=\tfrac{1-y}{2}$, so $x=\tfrac12\pm\tfrac{1-y}{2}$. Both values lie in $[0,1]$ for every $y\in[0,1]$, so each $y$ has two preimages and no inverse exists.

**Sensitivity to initial conditions.** Take two starting points $x_0$ and $x_0+\delta_0$. As long as both stay on the same branch, the difference is multiplied by $\mu$ at every step, because each branch is a straight line of slope of magnitude $\mu$:
$$\delta_n=\mu^n\delta_0. \tag{4}$$
For $\mu=2$ the error doubles at every step. An initial error of $10^{-16}$ reaches order $1$ after about $\log_2 10^{16}\approx53$ steps.

**Lyapunov exponent.** The Lyapunov exponent of a one-dimensional map is
$$\lambda=\lim_{N\to\infty}\frac1N\sum_{n=0}^{N-1}\ln\left|F'(x_n)\right|. \tag{5}$$
For the tent map $\left|F'(x)\right|=\mu$ at every $x\neq\tfrac12$, so every term of the sum equals $\ln\mu$:
$$\lambda=\frac1N\cdot N\ln\mu=\ln\mu. \tag{6}$$
For $\mu=2$ this is $\ln2\approx0.693$, and for $\mu=1.99$ it is $\ln1.99\approx0.688$. Both are positive, so both maps are chaotic. Section 3.7 computes the exponent of the logistic map numerically from Eq. (5), and the test suite checks Eq. (6) for $\mu=1.99$ with the same routine.

### 2.2 The shift (doubling) map

The shift map is
$$x_{n+1}=a\,x_n \bmod 1, \tag{7}$$
with $a=2$ (the doubling map) and $a=1.99$ as a control.

![Shift map graph](figures/maps/shift_graph.png)

*Figure 2. The shift map, Eq. (7) with $a=2$. The two branches are drawn separately, so there is no vertical segment at $x=\tfrac12$ (the original script joined all points with one line and drew a false segment). Script: `experiments/02_shift_map_precision.py`.*

**Circle picture.** Identifying $0$ with $1$ turns $[0,1)$ into a circle. Then Eq. (7) with $a=2$ wraps the circle twice around itself.

**Bernoulli shift.** Write $x_0$ in binary, $x_0=0.b_1b_2b_3\ldots=\sum_{k\ge1}b_k2^{-k}$. Multiplying by $2$ moves every digit one place to the left, $2x_0=b_1.b_2b_3\ldots$, and taking the fractional part removes the integer digit $b_1$:
$$2x_0\bmod1=0.b_2b_3b_4\ldots$$
So the map discards the first binary digit at every step. The $n$-th iterate depends on the digits $b_{n+1},b_{n+2},\dots$ of the initial point, which is why a chaotic orbit needs infinitely many digits of $x_0$.

**Periodic points.** A point of period $P$ is a solution of $F^P(x)=x$. We count them for $a=2$.

1. The $P$-th iterate is $F^P(x)=2^Px \bmod 1=2^Px-k$ for an integer $k=\lfloor2^Px\rfloor$ (applying Eq. (7) $P$ times).
2. Set $F^P(x)=x$: $2^Px-k=x$.
3. Collect the terms in $x$: $\left(2^P-1\right)x=k$.
4. Divide: $x=\dfrac{k}{2^P-1}$.
5. We need $x\in[0,1)$, so $k=0,1,\dots,2^P-2$.
6. That gives $2^P-1$ points. Conversely each such $x$ satisfies $2^Px=k+x$, so $2^Px\bmod1=x$, and the list is complete.

For $P=1$ the only point is $x=0$ (the fixed point; $x=1$ is the same point on the circle). The notes quote $2^P$ points, and $2^P-2$ for prime $P$ after removing the fixed points $0$ and $1$. Those counts treat $x=1$ as a second fixed point, which it is if the right-hand branch $2x-1$ is allowed to reach $x=1$ on the closed interval $[0,1]$. With that convention there are $2^P$ points in total. On the circle ($0\equiv1$, our count) there are $2^P-1$, and removing the one fixed point leaves $2^P-2$ for prime $P$. The two counts agree on the number of points of exact period $P$ and differ only in whether $x=1$ is counted as a separate point.

To count distinct orbits, remove the points of lower period. Points of exact period $P$ number $N_P=\sum_{d\mid P}\mu_{\rm M}(P/d)\left(2^d-1\right)$ (Möbius inversion of $\sum_{d\mid P}N_d=2^P-1$), and the number of distinct orbits is $N_P/P$. For prime $P$ this is $\left(2^P-2\right)/P$.

| $P$ | $2^P-1$ | exact period $P$ | distinct orbits |
|---|---|---|---|
| 1 | 1 | 1 | 1 |
| 2 | 3 | 2 | 1 |
| 3 | 7 | 6 | 2 |
| 4 | 15 | 12 | 3 |
| 5 | 31 | 30 | 6 |
| 6 | 63 | 54 | 9 |

The first two columns are checked by brute force with exact rational arithmetic in `tests/test_periodic_points.py`. The orbit counts for prime $P$ are checked there as well; the composite rows $P=4,6$ follow from the same Möbius formula and have not been separately brute-forced.

### 2.3 A numerical artefact: collapse in floating point

What a computer does with the orbit of Eq. (7) at $a=2$: every orbit reaches exactly $0$ after at most about $53$ steps, although the exact orbit never does for an irrational start.

**Mechanism.** A float64 number has a $53$-bit significand. The seed produced by `numpy.random.Generator.random` has the form $x_0=k/2^{53}$ with an integer $0\le k<2^{53}$ (we checked $k/2^{53}=x_0$ exactly for each seed used). Write $k=2^tm$ with $m$ odd, so $t$ is the number of trailing zero bits of $k$.

1. Multiplying a float by $2$ is exact, and so is subtracting $1$ from a number in $[1,2)$. Hence the float orbit is the exact orbit: $x_n=\left(2^nk\bmod2^{53}\right)/2^{53}$.
2. $2^nk=2^{n+t}m$, and $m$ is odd, so $2^nk\equiv0\pmod{2^{53}}$ exactly when $n+t\ge53$.
3. The first such $n$ is $n=53-t$, and then $x_n=0$ exactly. Zero maps to zero, so the orbit stays there.

So the collapse iteration is $53-t$. For $t=0$ (odd $k$, half of all seeds) it is exactly $53$. This is the Bernoulli shift of Section 2.2 as a *numerical* fact: a float64 start holds only $53$ binary digits, a chaotic orbit needs infinitely many, and after $53$ shifts none are left.

![Float64 versus exact orbit](figures/precision/shift_float_vs_exact.png)

*Figure 3. Error of the float64 orbit of the doubling map against the exact orbit computed with `fractions.Fraction`, for $x_0=\tfrac13$ (not representable in binary). The float start differs from $\tfrac13$ by about $10^{-17}$, and the error grows like $2^{n-55}$ (dashed) until it saturates at order one near $n\approx54$. Script: `experiments/02_shift_map_precision.py`.*

For the $500$ seeds drawn with `numpy.random.default_rng(1).random(500)` the collapse iteration equals $53-t$ in every case (this is asserted in `tests/test_maps.py`). The collapse happened at iterations $39$ to $53$; $237$ of the $500$ collapsed at exactly $53$, $131$ at $52$ and $67$ at $51$, close to the expected fractions $\tfrac12,\tfrac14,\tfrac18$ for $t=0,1,2$.

![Collapse iteration histogram](figures/precision/shift_collapse_iteration_hist.png)

*Figure 4. Iteration at which the float64 doubling map first equals $0$, for $500$ seeds from `default_rng(1).random(500)`. With slope $1.99$ none of the $500$ orbits reached $0$ in $300$ iterations (the control). Script: `experiments/02_shift_map_precision.py`.*

**The original seeds.** The original scripts also seeded from `os.urandom(8)` divided by $2^{64}-1$. A $64$-bit integer is rounded to float64, but a float below $\tfrac12$ keeps finer bits than $k/2^{53}$ (its significand sits at a smaller power of two). The collapse iteration is then minus the exponent of the lowest set bit, which can exceed $53$. With $500$ seeds of this form drawn from `default_rng(1)` the collapse came at iterations $40$ to $61$, and $34\%$ came after $53$ (Figure 5). So the statement "$53$ every time" holds for the $k/2^{53}$ seeds (and so for Python's `random.random()`), but not exactly for the `os.urandom` seeds. The lowest-bit rule is asserted in `tests/test_maps.py`. A comment in the original tent script attributes the collapse to "error at 65th bit"; the relevant count is the $53$-bit significand (the notes also mention the $64$-bit CPU), together with the position of the lowest set bit.

![Collapse for 64-bit seeds](figures/precision/shift_collapse_urandom_style_hist.png)

*Figure 5. As Figure 4, for seeds $u/(2^{64}-1)$ with $u$ a uniform $64$-bit integer (a seeded stand-in for `os.urandom`). The dotted line marks $n=53$. Script: `experiments/02_shift_map_precision.py`.*

**The tent map.** The tent map at $\mu=2$ collapses as well, one iteration later than the doubling map in all $500$ seeds (range $40$ to $54$), and the control $\mu=1.99$ never reached $0$ (Figure 6). The reason for the one-step delay: for $\mu=2$ the tent orbit is the doubling orbit with some points reflected, $x\to1-x$. When the doubling orbit reaches $0$ it passed through $\tfrac12$ one step earlier, and $\mathrm{tent}\left(\tfrac12\right)=1$, $\mathrm{tent}(1)=0$. This is why the two orbits differ by exactly one step; we checked the offset on all $500$ seeds (`tests/test_maps.py`) and did not prove it for general seeds.

![Tent collapse histogram](figures/precision/tent_collapse_iteration_hist.png)

*Figure 6. As Figure 4, for the tent map at $\mu=2$ (collapse) and at $\mu=1.99$ (no collapse, count in the title). Script: `experiments/02_shift_map_precision.py`.*

For the single seed $x_0=0.5118216247002567$ (`default_rng(1).random()`) the tent orbit with $\mu=2$ reaches $0$ at $n=52$, and with $\mu=1.99$ it stays chaotic (Figures 7 and 8).

![Tent map time series, mu = 2](figures/maps/tent_timeseries_mu2.png)

*Figure 7. Tent map, $\mu=2$, $x_0=0.5118216247002567$, $100$ iterations. The orbit is chaotic and then falls to exactly $0$ at $n=52$. Script: `experiments/01_tent_map.py`.*

![Tent map time series, mu = 1.99](figures/maps/tent_timeseries_mu1p99.png)

*Figure 8. Same seed with $\mu=1.99$. No collapse. Script: `experiments/01_tent_map.py`.*

At $\mu=1.99$ the multiplication is no longer an exact shift of the binary digits, and numerically the orbit does not reach $0$ (none of $500$ seeds did within $300$ iterations). We have not derived why. Eq. (6) still gives $\lambda=\ln1.99>0$, so the system is chaotic. The conclusion is that finite precision does not just add small errors to a chaotic orbit: at slope exactly $2$ it replaces the orbit by a different one that ends at a fixed point. This is also the cleanest numerical demonstration of sensitive dependence: an exact start gives an exact orbit, an approximate start does not.

A thing I noticed: this works the other way round too. Start the tent map at exactly $x_0=\tfrac12$ and it goes $\tfrac12\to1\to0\to0\to\cdots$, so a perfectly nice-looking seed is dead after two steps (checked with `tent`, $\mu=2$). The seeds that last longest are the ones whose lowest set bit sits in the very last place (odd $k$ in $k/2^{53}$), not the "simple" ones with many trailing zeros, which die early.

### 2.4 Stability of fixed points and periodic orbits

When does a fixed point attract nearby orbits? It is decided by $\left|F'(x^\ast)\right|$.

Let $x^\ast$ be a fixed point, $F(x^\ast)=x^\ast$, and let $x_n=x^\ast+\delta_n$ with $\delta_n$ small.

1. Substitute into Eq. (1): $x^\ast+\delta_{n+1}=F(x^\ast+\delta_n)$.
2. Taylor-expand the right-hand side about $x^\ast$: $F(x^\ast+\delta_n)=F(x^\ast)+F'(x^\ast)\delta_n+\tfrac12F''(x^\ast)\delta_n^2+\cdots$.
3. Use $F(x^\ast)=x^\ast$ to cancel $x^\ast$ on both sides: $\delta_{n+1}=F'(x^\ast)\delta_n+\tfrac12F''(x^\ast)\delta_n^2+\cdots$.
4. Drop the terms of order $\delta_n^2$ and higher (small compared with $\delta_n$):
$$\delta_{n+1}=F'(x^\ast)\,\delta_n. \tag{8}$$
5. Apply Eq. (8) $n$ times: $\delta_n=\left[F'(x^\ast)\right]^n\delta_0$.

There are three cases.

- $\left|F'(x^\ast)\right|<1$: $\delta_n\to0$, the fixed point is *stable*.
- $\left|F'(x^\ast)\right|>1$: $\left|\delta_n\right|$ grows, the fixed point is *unstable*.
- $\left|F'(x^\ast)\right|=1$: Eq. (8) does not decide, and the $\delta_n^2$ terms matter. This is the marginal case, where bifurcations occur.

**Periodic orbits.** A period-$p$ orbit $\{x_0,\dots,x_{p-1}\}$ consists of fixed points of $F^p$. By the chain rule, applying $F$ at each point of the orbit,
$$\left(F^p\right)'(x_0)=\prod_{i=0}^{p-1}F'(x_i)\equiv\lambda_p. \tag{9}$$
The orbit is stable if $\left|\lambda_p\right|<1$ and unstable if $\left|\lambda_p\right|>1$. If $\lambda_p=0$ the orbit is *superstable*: the deviation is multiplied by $0$ to first order, and convergence is faster than geometric. For a map with a maximum (the logistic map), this happens exactly when the orbit contains the critical point $x=\tfrac12$, where $F'=0$.

For the doubling map, $\left|F'\right|=2$ everywhere, so every periodic orbit has $\left|\lambda_p\right|=2^p>1$ and all of them are unstable. Yet there are infinitely many of them (Section 2.2): the points $k/\left(2^P-1\right)$ have spacing $1/\left(2^P-1\right)$, which goes to $0$ as $P\to\infty$, so periodic points come arbitrarily close to every $x\in[0,1)$.

This section established Eq. (8) and Eq. (9), which we use for the logistic map next.

## 3. The logistic map

How a simple non-invertible map goes from a stable fixed point to chaos as one parameter increases. We get a cascade of period doublings, periodic windows inside the chaotic region, and a Lyapunov exponent that tracks all of it.

### 3.1 Definition and graph

The logistic map was introduced as a model of population growth, with $x_n\in[0,1]$ the population as a fraction of its maximum:
$$x_{n+1}=F_r(x_n)=r\,x_n\left(1-x_n\right), \qquad 0\le r\le4. \tag{10}$$
The factor $r x_n$ is growth, and the factor $\left(1-x_n\right)$ is the limit from crowding.

**The interval $[0,1]$ is invariant.** $F_r$ is a downward parabola with $F_r(0)=F_r(1)=0$ and maximum $F_r\left(\tfrac12\right)=\tfrac r4$ at $x=\tfrac12$. For $r\le4$ the maximum is at most $1$, so $F_r$ maps $[0,1]$ into itself.

![Logistic map graph](figures/maps/logistic_graph.png)

*Figure 9. The map $F_r(x)=rx(1-x)$ for $r=0,1,2,3,4$, each drawn separately, with the line $x_{n+1}=x_n$ (dotted). The original figure joined the curves into one polyline and was labelled "time evolution". Script: `experiments/03_logistic_map.py`.*

### 3.2 Fixed points and the transcritical bifurcation

Where the fixed points are, and for which $r$ they are stable.

1. Fixed points satisfy $x=rx(1-x)$.
2. Bring everything to one side and factor: $x\left[1-r(1-x)\right]=0$.
3. The first factor gives $x^\ast=0$. The second gives $1-r+rx=0$, so $x^\ast=1-\dfrac1r$ (for $r\neq0$).
4. The derivative is $F_r'(x)=r-2rx$.
5. At $x^\ast=0$: $F_r'(0)=r$.
6. At $x^\ast=1-\tfrac1r$: $F_r'\left(1-\tfrac1r\right)=r-2r\left(1-\tfrac1r\right)=r-2r+2=2-r$.

By the stability criterion of Section 2.4:

- $x^\ast=0$ is stable for $\left|r\right|<1$, that is $0\le r<1$, and unstable for $r>1$.
- $x^\ast=1-\tfrac1r$ is stable for $\left|2-r\right|<1$, that is $1<r<3$.

The two fixed points coincide at $r=1$, where $1-\tfrac1r=0$. For $r<1$ the nonzero fixed point lies at a negative $x$ (outside the interval) and is unstable. For $r>1$ the origin is unstable and the nonzero fixed point is stable. They exchange stability as they pass through each other: this is a *transcritical bifurcation*.

To see that it has the normal form of Section 5.2, put $r=1+\varepsilon$ with $\varepsilon$ small. Then
$$x_{n+1}-x_n=(1+\varepsilon)x_n(1-x_n)-x_n=\varepsilon x_n-(1+\varepsilon)x_n^2\approx\varepsilon x_n-x_n^2,$$
where the last step drops $\varepsilon x_n^2$ (a smaller term than $x_n^2$). This is the discrete-time version of $\dot x=\varepsilon x-x^2$.

At $r=3$ the multiplier of the nonzero fixed point is $F_r'(x^\ast)=2-3=-1$, the marginal case of Section 2.4. A new kind of bifurcation occurs there.

A couple of things I observed about how fast the fixed point is reached:

- At $r=2$ the multiplier is $F_2'(x^\ast)=0$ (superstable), and the convergence is not just fast, it squares the error each step. Put $x_n=\tfrac12+e_n$ and use $x^\ast=\tfrac12$:
$$F_2\left(\tfrac12+e_n\right)=2\left(\tfrac12+e_n\right)\left(\tfrac12-e_n\right)=2\left(\tfrac14-e_n^2\right)=\tfrac12-2e_n^2,$$
so $e_{n+1}=-2e_n^2$. Starting from $x_0=0.3$ the errors are $0.08,\ 1.3\times10^{-2},\ 3.3\times10^{-4},\ 2.1\times10^{-7},\ 9.2\times10^{-14}$, which follow this rule (computed with `logistic`). The number of correct digits roughly doubles every step.
- Away from $r=2$ the error only shrinks by $\left|2-r\right|$ per step, and this gets slow near $r=3$. The number of iterations needed to get within $10^{-6}$ of $x^\ast$ from $x_0=0.3$ is $17$ at $r=2.5$, $102$ at $r=2.9$, $1006$ at $r=2.99$ and $9213$ at $r=2.999$. Each extra $9$ costs about ten times more iterations. This is the discrete version of the slow approach we will see for flows near a pitchfork (critical slowing down, Section 5.3). It also means a time series just below $r=3$ can look unsettled for a long time without being chaotic.

### 3.3 Period doubling and the period-2 orbit

What replaces the fixed point when $F_r'(x^\ast)$ passes through $-1$: a stable orbit of period $2$. Derived in full below.

**The second iterate.** A period-2 point satisfies $F^2(x)=x$ and $F(x)\ne x$.

1. $F(x)=rx(1-x)$, so $F^2(x)=r\,F(x)\left[1-F(x)\right]=r\cdot rx(1-x)\cdot\left[1-rx(1-x)\right]$.
2. Expand. $r^2x(1-x)=r^2x-r^2x^2$ and $1-rx(1-x)=1-rx+rx^2$. Multiplying:
$$F^2(x)=-r^3x^4+2r^3x^3-\left(r^3+r^2\right)x^2+r^2x.$$
3. Subtract $x$:
$$F^2(x)-x=-r^3x^4+2r^3x^3-\left(r^3+r^2\right)x^2+\left(r^2-1\right)x.$$
4. This is a quartic with the factor $x$ (there is no constant term). The fixed points $x^\ast=0$ and $x^\ast=1-\tfrac1r$ are also roots of $F^2(x)=x$ (a fixed point is a period-2 point trivially). The second one corresponds to the factor $rx-(r-1)$, which equals $r\left(x-1+\tfrac1r\right)$.
5. Divide the quartic by $x$:
$$C(x)=-r^3x^3+2r^3x^2-\left(r^3+r^2\right)x+\left(r^2-1\right).$$
6. Divide $C(x)$ by $D(x)=rx-(r-1)$ by long division.
   - $-r^3x^3\div rx=-r^2x^2$. Multiply back: $-r^2x^2\cdot D=-r^3x^3+r^2(r-1)x^2$. Subtract from $C$: the $x^2$ coefficient becomes $2r^3-r^3+r^2=r^3+r^2$, leaving $\left(r^3+r^2\right)x^2-\left(r^3+r^2\right)x+\left(r^2-1\right)$.
   - $\left(r^3+r^2\right)x^2\div rx=\left(r^2+r\right)x$. Multiply back: $\left(r^2+r\right)x\cdot D=\left(r^3+r^2\right)x^2-\left(r^3-r\right)x$, using $\left(r^2+r\right)(r-1)=r^3-r$. Subtract: the $x$ coefficient becomes $-\left(r^3+r^2\right)+\left(r^3-r\right)=-r^2-r$, leaving $-r(r+1)x+\left(r^2-1\right)$.
   - $-r(r+1)x\div rx=-(r+1)$. Multiply back: $-(r+1)\cdot D=-r(r+1)x+(r+1)(r-1)=-r(r+1)x+\left(r^2-1\right)$. Subtract: remainder $0$.
7. The quotient is $-r^2x^2+r(r+1)x-(r+1)$. So
$$F^2(x)-x=-x\left[rx-(r-1)\right]\left[r^2x^2-r(r+1)x+(r+1)\right]. \tag{11}$$
We checked Eq. (11) with sympy (`tests/test_periodic_points.py`).

**The period-2 points** are the roots of the quadratic factor,
$$r^2x^2-r(r+1)x+(r+1)=0. \tag{12}$$

8. The quadratic formula with $a=r^2$, $b=-r(r+1)$, $c=r+1$ gives $x=\dfrac{r(r+1)\pm\sqrt{D}}{2r^2}$ with discriminant $D=r^2(r+1)^2-4r^2(r+1)$.
9. Factor: $D=r^2(r+1)\left[(r+1)-4\right]=r^2(r+1)(r-3)$.
10. Take $\sqrt D=r\sqrt{(r+1)(r-3)}$ (for $r>0$) and divide numerator and denominator by $r$:
$$x_\pm=\frac{(r+1)\pm\sqrt{(r+1)(r-3)}}{2r}. \tag{13}$$

The roots are real only if $(r+1)(r-3)\ge0$, so for $r>0$ only if $r\ge3$. At $r=3$ the two roots merge, $x_\pm=\tfrac{4}{6}=\tfrac23$, which is the fixed point $1-\tfrac13$: the orbit is born out of the fixed point at the moment the fixed point has multiplier $-1$.

**Stability of the period-2 orbit.** By Eq. (9), $\lambda_2=F'(x_+)F'(x_-)$.

11. $F'(x)=r(1-2x)$, so $\lambda_2=r^2(1-2x_+)(1-2x_-)$.
12. Expand the product: $(1-2x_+)(1-2x_-)=1-2(x_++x_-)+4x_+x_-$.
13. From Eq. (13), $x_++x_-=\dfrac{2(r+1)}{2r}=\dfrac{r+1}{r}$.
14. From Eq. (13), $x_+x_-=\dfrac{(r+1)^2-(r+1)(r-3)}{4r^2}=\dfrac{(r+1)\left[(r+1)-(r-3)\right]}{4r^2}=\dfrac{4(r+1)}{4r^2}=\dfrac{r+1}{r^2}$.
15. Substitute: $\lambda_2=r^2\left[1-\dfrac{2(r+1)}{r}+\dfrac{4(r+1)}{r^2}\right]=r^2-2r(r+1)+4(r+1)$.
16. Expand: $\lambda_2=r^2-2r^2-2r+4r+4$, so
$$\lambda_2=-r^2+2r+4. \tag{14}$$

17. $\lambda_2=1$: $-r^2+2r+4=1\Rightarrow r^2-2r-3=0\Rightarrow(r-3)(r+1)=0$, so $r=3$ (the root $r=-1$ is outside the range).
18. $\lambda_2=-1$: $-r^2+2r+4=-1\Rightarrow r^2-2r-5=0\Rightarrow r=1\pm\sqrt6$, and we keep $r=1+\sqrt6\approx3.4495$.
19. $\left|\lambda_2\right|<1$ means $-1<\lambda_2<1$. The inequality $\lambda_2<1$ is $r^2-2r-3>0$, that is $(r-3)(r+1)>0$, so $r>3$ for $r>0$. The inequality $\lambda_2>-1$ is $r^2-2r-5<0$, that is $1-\sqrt6<r<1+\sqrt6$. Together,
$$\left|\lambda_2\right|<1\iff3<r<1+\sqrt6. \tag{15}$$

We checked Eq. (13), Eq. (14) and the end points of Eq. (15) with sympy and numerically (`tests/test_stability_lyapunov.py`, `tests/test_maps.py`). At $r=1+\sqrt6$ the period-2 orbit has multiplier $-1$ in turn, and it doubles to period $4$. The same thing repeats at smaller and smaller intervals: the *period-doubling cascade*.

![n-th iterates at r = 3](figures/maps/logistic_iterates_r3.png)

*Figure 10. The iterates $F^n(x)$ for $n=1,2,4,8$ at $r=3$, with the line $y=x$ (dotted). The curve $F^2$ touches the diagonal at $x=\tfrac23$ with slope $F'(x^\ast)^2=1$, the marginal fixed point of Section 3.2. The value of $n$ in the original figure `Figure_3.png` was typed at a prompt and is not recorded. Script: `experiments/03_logistic_map.py`.*

**Cobweb diagrams.** A cobweb draws the orbit on the graph of the map: from $(x_n,0)$ go vertically to the curve at $(x_n,x_{n+1})$, then horizontally to the diagonal at $(x_{n+1},x_{n+1})$, and repeat.

![Cobweb diagrams of the logistic map](figures/maps/cobweb_logistic_grid.png)

*Figure 11. Cobwebs of the logistic map from $x_0=0.2$ (60 steps). $r=2.8$: the orbit spirals into the fixed point $1-\tfrac1r=0.643$. $r=3.2$: it settles on a rectangle, the period-2 orbit of Eq. (13). $r=3.5$: a period-4 cycle. $r=3.9$: no repetition. Script: `experiments/06_cobweb_and_windows.py`.*

![Cobweb diagrams of the tent map](figures/maps/cobweb_tent.png)

*Figure 12. Cobwebs of the tent map from $x_0=0.2$ (40 steps), for $\mu=1.5$ and $\mu=2$. Script: `experiments/06_cobweb_and_windows.py`.*

### 3.4 Time series at $r=3.5$

For $r=3.5$ the orbit from $x_0=0.456$ settles after a transient onto a cycle of period $4$. The four values on the cycle are $0.3828$, $0.5009$, $0.8269$ and $0.8750$ (rounded). The script asserts that the tail of the orbit repeats with period $4$ to $10^{-9}$.

![Time series at r = 3.5](figures/maps/logistic_timeseries_r3p5.png)

*Figure 13. Logistic map at $r=3.5$, $x_0=0.456$, $100$ iterations. After a short transient the orbit cycles through four values. Script: `experiments/03_logistic_map.py`.*

The notes describe this series as hopping $x_0\to x_1\to x_2\to x_0$, which would be period $3$. The saved figure and the numbers above show period $4$, so we corrected the text. The period-4 cycle exists for $r$ above the second doubling at $1+\sqrt6\approx3.4495$ (Eq. (15)), and its superstable value is $R_2=3.4986$ (table in Section 3.5), so $r=3.5$ lies slightly above $R_2$; the numerical orbit confirms that the cycle is stable there.

### 3.5 The bifurcation diagram, Feigenbaum's constants

The bifurcation diagram plots the long-time values of $x_n$ against $r$. For each $r$ we iterate $x_0=\tfrac12$ for $2000$ steps and discard them (the transient), then plot the next $1000$ values. The code iterates a single NumPy array of $10^4$ values of $r$, so the whole diagram takes a few seconds; the original script iterated one value of $r$ at a time in Python.

**Why the transient is removed.** Figure 14 draws instead the first $60$ iterates for each $r$, joined across $r$ (same construction as the original `web.png`, Figure 15). The curves fan out and only gradually settle on the attractor; keeping them hides the structure.

![Logistic iterates with transients](figures/bifurcation/logistic_with_transients.png)

*Figure 14. The first $60$ iterates from $x_0=\tfrac12$ for $r\in[2.7,4]$, with iterates of equal $n$ joined across $r$. Script: `experiments/04_bifurcation_diagram.py`.*

![Original web.png](figures/bifurcation/web_original.png)

*Figure 15. The original figure (`figures/bifurcation/web_original.png`) from the first draft of the project, for comparison with Figure 14. Its script is not in the repository.*

![Bifurcation diagram, full range](figures/bifurcation/logistic_full.png)

*Figure 16. Bifurcation diagram of Eq. (10) for $r\in[0,4]$: $10^4$ values of $r$, $2000$ transient iterations discarded, $1000$ plotted. Script: `experiments/04_bifurcation_diagram.py`.*

![Bifurcation diagram, 2.7 to 4](figures/bifurcation/logistic_2p7_4.png)

*Figure 17. The same for $r\in[2.7,4]$. The fixed point loses stability at $r=3$, the period-2 orbit at $r=1+\sqrt6\approx3.449$, and so on. Script: `experiments/04_bifurcation_diagram.py`.*

![Zoom on the onset of chaos](figures/bifurcation/logistic_zoom_chaos_onset.png)

*Figure 18. Zoom on $r\in[3.4,3.7]$. Script: `experiments/04_bifurcation_diagram.py`.*

**Super-stable orbits.** A $2^n$-cycle is superstable at the value $R_n$ of $r$ where it contains the critical point $x=\tfrac12$ (there $F'=0$, so $\lambda=0$ by Eq. (9)). The condition is $F_r^{2^n}\left(\tfrac12\right)=\tfrac12$. For $n=0$ this gives $R_0=2$, since $F_2\left(\tfrac12\right)=\tfrac12$. For $n=1$: $F_r\left(\tfrac12\right)=\tfrac r4$ and $F_r\left(\tfrac r4\right)=\tfrac12$ give $r^3-4r^2+8=0$, which factors as $(r-2)\left(r^2-2r-4\right)=0$, so $R_1=1+\sqrt5\approx3.2361$. For larger $n$ we solve the equation numerically with a bracketed root finder (SciPy's `brentq`), starting the bracket from a guess extrapolated with the ratio $4.67$. The guess only places the search window; the roots themselves are computed.

The Feigenbaum ratio is
$$\delta_n=\frac{R_n-R_{n-1}}{R_{n+1}-R_n}\ \xrightarrow{\,n\to\infty\,}\ \delta. \tag{16}$$

| $n$ | $R_n$ | $\delta_n$ | $\delta_n-4.669201609$ |
|---|---|---|---|
| 0 | 2.0000000000 | | |
| 1 | 3.2360679775 | 4.708943 | $+3.97\times10^{-2}$ |
| 2 | 3.4985616993 | 4.680771 | $+1.16\times10^{-2}$ |
| 3 | 3.5546408628 | 4.662960 | $-6.24\times10^{-3}$ |
| 4 | 3.5666673799 | 4.668404 | $-7.98\times10^{-4}$ |
| 5 | 3.5692435316 | 4.668954 | $-2.48\times10^{-4}$ |
| 6 | 3.5697952937 | 4.669157 | $-4.44\times10^{-5}$ |
| 7 | 3.5699134654 | 4.669191 | $-1.06\times10^{-5}$ |
| 8 | 3.5699387742 | 4.669199 | $-2.14\times10^{-6}$ |
| 9 | 3.5699441946 | | |

![Feigenbaum table](figures/bifurcation/feigenbaum_table.png)

*Figure 19. The same table as a figure. The last column compares with the literature value $\delta=4.669201609\ldots$ (Feigenbaum 1978), which is not an input to the calculation. Script: `experiments/05_feigenbaum.py`; values in `docs/feigenbaum_values.csv`.*

The ratios converge to the literature value, with the difference shrinking at each step from $n=3$ on. For the accumulation point we extrapolate our own $R_7$, $R_8$, $R_9$ with Aitken's $\Delta^2$ formula and find $r_\infty\approx3.5699457$, in agreement with the literature value $3.5699456\ldots$ (`tests/test_periodic_points.py`).

The second Feigenbaum constant $\alpha$, the scaling of the width of the prongs, is computed in Section 8.1: we find $\alpha_7=-2.50291$, against the literature value $-2.502907875\ldots$. The notes quote $-2.50280\ldots$, which differs from this in the fourth decimal place.

### 3.6 Windows, the period-3 window and intermittency

Inside the chaotic region the diagram has white bands, the periodic windows. We detect the period of the attractor for $5000$ values of $r\in[3.5,4]$ as the smallest $p\le64$ for which $\left|x_{n+p}-x_n\right|<10^{-9}$ over a window of $128$ iterates, after discarding $2\times10^4$ iterates.

![Period of the attractor against r](figures/bifurcation/period_staircase.png)

*Figure 20. Period of the attractor against $r$ (blank where it exceeds $64$ or the orbit is chaotic). The widest window of each period $3,5,6,7$ is listed in `docs/period_windows.csv`. Script: `experiments/15_periodic_windows.py`.*

**The period-3 window.** Odd-period windows are born not by period doubling but by a *tangent* (saddle-node) bifurcation: a pair of period-3 points appears out of nowhere. The onset is where two of the roots of $F^3(x)=x$ coincide. $F^3(x)-x$ is a polynomial of degree $8$ in $x$; dividing out the factor $x\left[rx-(r-1)\right]$ of the fixed points leaves a degree-$6$ polynomial $Q(x)$, which we cannot factor by hand. Its discriminant with respect to $x$ vanishes where two roots coincide. Computer algebra (sympy, `tests/test_periodic_points.py`) gives
$$\mathrm{disc}_x\,Q=r^{30}\left(r^2-5r+7\right)^2\left(r^2-2r-7\right)^3\left(r^2+r+1\right)^2.$$
The factors $r^2-5r+7$ and $r^2+r+1$ have no real roots, so for $r>0$ the discriminant vanishes only at $r^2-2r-7=0$, that is
$$r_c=1+\sqrt8\approx3.8284. \tag{17}$$
The factorisation step was done by the computer, not by hand. Numerically, the first value of $r$ on our grid (step $10^{-4}$) at which the attractor has period $3$ is $r=3.828466$, which is $3.9\times10^{-5}$ above $1+\sqrt8=3.828427$. The widest windows found on the grid are in the table below (also `docs/period_windows.csv`). The period-3 window ends where its own period-doubling cascade $3\to6\to12\to\cdots$ begins (Figures 21, 22).

| period | widest window, $r$ from | to |
|---|---|---|
| 3 | 3.82847 | 3.84147 |
| 5 | 3.73825 | 3.74105 |
| 6 | 3.84157 | 3.84757 |
| 7 | 3.70174 | 3.70214 |

The end points are the first and last grid points at which the detected period equals the stated one, so they are accurate to the grid step $10^{-4}$ only. The period-6 window listed here is the first doubling of the period-3 window, as expected.

![Zoom on the period-3 window](figures/bifurcation/logistic_zoom_period3.png)

*Figure 21. Zoom on $r\in[3.8,3.9]$. Script: `experiments/04_bifurcation_diagram.py`.*

![The period-3 cascade](figures/bifurcation/period3_cascade.png)

*Figure 22. The period-3 window and its period-doubling cascade, with $r_c=1+\sqrt8$ marked (dotted). Script: `experiments/15_periodic_windows.py`.*

**Intermittency.** Just below $r_c$ there is no stable period-3 orbit, but $F^3$ passes close to the diagonal, so an orbit lingers near the ghost of the 3-cycle ("laminar" phases) before a burst of irregular motion. We take $y_k=x_{3k}$ and call a step laminar when $\left|y_{k+1}-y_k\right|<0.02$. For a tangent bifurcation the mean laminar length is expected to scale as $\varepsilon^{-1/2}$ with $\varepsilon=r_c-r$ (literature result).

![Intermittent time series](figures/bifurcation/intermittency_series.png)

*Figure 23. Logistic map at $r=r_c-10^{-3}$. Stretches near a 3-cycle alternate with bursts. Script: `experiments/15_periodic_windows.py`.*

![Scaling of laminar length](figures/bifurcation/intermittency_scaling.png)

*Figure 24. Mean laminar length against $\varepsilon=r_c-r$ on log-log axes, with a fitted power law and the line $\varepsilon^{-1/2}$ (dotted). The fit over $10^{-5}\le\varepsilon\le10^{-2.5}$ gives mean length $\propto\varepsilon^{-0.480}$, close to but not exactly the expected $-0.5$; the laminar threshold $0.02$ is our choice and the fit range is finite, so we do not claim more than agreement to about $4\%$. Script: `experiments/15_periodic_windows.py`.*

### 3.7 Lyapunov exponent and invariant density

One number to measure chaos: the Lyapunov exponent of Eq. (5), computed along the orbit for each $r$ after $1000$ discarded iterates, is

- negative while the attractor is a stable cycle (nearby orbits converge),
- zero at the bifurcation points (the marginal case $\left|\lambda_p\right|=1$ has $\ln1=0$),
- positive in the chaotic regions.

For $r=4$ we find $\lambda=0.6932$ using $2\times10^5$ iterates, against $\ln2=0.6931$.

![Lyapunov exponent of the logistic map](figures/bifurcation/lyapunov_logistic.png)

*Figure 25. Lyapunov exponent $\lambda(r)$ of the logistic map for $r\in[2.5,4]$ (4000 values of $r$, $2\times10^4$ iterates each, after 1000 discarded). The dotted line is $\ln 2$. Script: `experiments/07_lyapunov_maps.py`.*

![Bifurcation diagram with Lyapunov exponent](figures/bifurcation/bifurcation_with_lyapunov.png)

*Figure 26. Bifurcation diagram with $\lambda(r)$ below on the same $r$ axis. $\lambda<0$ in the periodic windows, $\lambda=0$ at each doubling, and the sharp dips below zero inside the chaotic region mark the windows. Script: `experiments/07_lyapunov_maps.py`.*

**Natural invariant density.** The long-time histogram of an orbit, normalised to area $1$, approximates the density $\rho(x)$ with which the orbit visits each part of the interval.

![Invariant densities](figures/bifurcation/invariant_density.png)

*Figure 27. Histograms of a long orbit ($10^6$ points, seed 1). Left: tent map, $\mu=1.99$ (the case $\mu=2$ cannot be shown because of the collapse of Section 2.3); the density is nearly uniform apart from a dip near $x=0$, since the orbit lives in $\left[1-\tfrac\mu2,1\right]=[0.005,1]$. Middle: logistic map at $r=4$ against the exact density $\rho(x)=1/\left(\pi\sqrt{x(1-x)}\right)$ (black). Right: logistic map at $r=3.8$, a spiky density with no simple formula. Script: `experiments/07_lyapunov_maps.py`.*

The density at $r=4$ is derived in Section 8.2 from the conjugacy with the tent map; the agreement in the middle panel is a numerical check of that result. So we have the cascade, its universal ratio and the role of $\lambda$. Next we move from maps to flows, and Section 6 comes back to the same tools (fixed points, Lyapunov exponents, bifurcation diagrams).

### 3.8 Which periods exist: Sharkovskii and Li-Yorke

Which cycle lengths must a map have once it has one of a given length? Sharkovskii's theorem answers this. We quote it without proof. Order the positive integers as
$$3\triangleright5\triangleright7\triangleright\cdots\triangleright2\cdot3\triangleright2\cdot5\triangleright\cdots\triangleright2^2\cdot3\triangleright2^2\cdot5\triangleright\cdots\triangleright2^3\triangleright2^2\triangleright2\triangleright1. \tag{18}$$
If a continuous map of an interval has a periodic orbit of period $p$, it has orbits of every period $q$ with $p\triangleright q$. Period $3$ comes first in the ordering, so period three implies cycles of every period (the Li-Yorke statement "period three implies chaos").

We test this numerically on the logistic map. For $r=3.2,\,3.5,\,3.74,\,3.84$ (inside the period-2, period-4, period-5 and period-3 windows of Section 3.6) we count the points of exact period $p$ for $p=1,\dots,10$. The roots of $F_r^p(x)=x$ on $[0,1]$ are counted as sign changes of $F_r^p(x)-x$ on a grid of $2\times10^6$ points, and the points of exact period $p$ follow by Möbius inversion, $N_{\rm exact}(p)=\sum_{d\mid p}\mu(p/d)N(d)$. A tangent root would be missed, so the values of $r$ were chosen away from bifurcations. Every count of exact-period points is divisible by $p$, as it must be for a union of $p$-cycles.

| $r$ | attractor | $p=1$ | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.2 | period 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3.5 | period 4 | 2 | 2 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3.74 | period 5 | 2 | 2 | 0 | 4 | 10 | 12 | 14 | 24 | 36 | 60 |
| 3.84 | period 3 | 2 | 2 | 6 | 4 | 10 | 12 | 28 | 40 | 72 | 110 |

![Periods present](figures/bifurcation/sharkovskii_table.png)

*Figure 28. The same counts as a figure (green: periods present, red: none). Script: `experiments/33_sharkovskii.py`.*

The table agrees with the theorem. In the period-3 window every period from $1$ to $10$ occurs. In the period-5 window, period $3$ is absent but periods $5,6,7,8,9,10$ and $4,2,1$ are present, which is what $5\triangleright q$ allows (every $q$ except $3$). With a period-4 attractor only $4,2,1$ occur, and with a period-2 attractor only $2,1$. We checked these four values of $r$ only, and up to period $10$.

For the Li-Yorke statement about pairs of points, we follow two orbits at $r=3.9$ from $x_0=0.2$ and $y_0=0.7$ for $2\times10^6$ steps. The smallest separation after $1000$ steps is $3.2\times10^{-9}$ and the largest is $0.88$. This illustrates that two orbits can come arbitrarily close and also separate again; a finite run cannot prove the statement about limits. This section established that the windows of the bifurcation diagram carry a definite set of periods, which the ordering (Eq. (19)) predicts.

## 4. One-dimensional flows

What a flow on a line can do. It can only move monotonically towards a fixed point or off to infinity, so there is no chaos and no oscillation in one dimension.

### 4.1 Fixed points and linear stability

Consider $\dot x=f(x)$ with $x(t)$ a real number. The right-hand side $f(x)$ is a vector field on the line: at each point it gives the velocity. A *fixed point* $x^\ast$ has $f(x^\ast)=0$.

Let $\eta(t)=x(t)-x^\ast$ be a small deviation.

1. $\dot\eta=\dot x$, since $x^\ast$ is constant.
2. $\dot x=f(x^\ast+\eta)$.
3. Expand about $x^\ast$: $f(x^\ast+\eta)=f(x^\ast)+f'(x^\ast)\,\eta+\mathcal O(\eta^2)$.
4. Use $f(x^\ast)=0$ and drop the $\mathcal O(\eta^2)$ term:
$$\dot\eta=f'(x^\ast)\,\eta. \tag{19}$$
5. Eq. (20) is linear with solution $\eta(t)=\eta_0\,e^{f'(x^\ast)\,t}$.

If $f'(x^\ast)<0$ the deviation decays and $x^\ast$ is *stable*; if $f'(x^\ast)>0$ it grows and $x^\ast$ is *unstable*. If $f'(x^\ast)=0$ the linear term vanishes and the $\mathcal O(\eta^2)$ terms decide: this is where bifurcations occur (Section 5). The time $1/\left|f'(x^\ast)\right|$ is the time scale of the relaxation.

### 4.2 Logistic growth

The growth equation
$$\dot N=rN\left(1-\frac NK\right) \tag{20}$$
has growth rate $r$ and carrying capacity $K$. Its fixed points are $N^\ast=0$ and $N^\ast=K$, with $f'(N)=r-\dfrac{2rN}{K}$, so $f'(0)=r$ and $f'(K)=-r$. For $r>0$ the point $N^\ast=K$ is stable and $N^\ast=0$ is unstable; for $r<0$ the roles are exchanged.

![Growth rate](figures/flows/logistic_growth_rate.png)

*Figure 29. The growth rate $\dot N=2N(1-N/10)$ against $N$ (this is the parameter set $r=2$, $K=10$ of the original `logistic.py`). Script: `experiments/08_flows_1d_stability.py`.*

![Phase line](figures/flows/phase_line.png)

*Figure 30. Phase lines of Eq. (21) with $K=5$, for $r=+1$ and $r=-1$. Arrows show the direction of motion; filled dots are stable and open dots unstable fixed points. Script: `experiments/08_flows_1d_stability.py`.*

**Closed-form solution.** Eq. (21) is separable.

1. Separate variables: $\dfrac{dN}{N\left(1-N/K\right)}=r\,dt$.
2. Partial fractions: $\dfrac{1}{N\left(1-N/K\right)}=\dfrac1N+\dfrac{1/K}{1-N/K}$. (Check: the right-hand side is $\dfrac{\left(1-N/K\right)+N/K}{N\left(1-N/K\right)}=\dfrac{1}{N\left(1-N/K\right)}$.)
3. Integrate: $\ln\left|N\right|-\ln\left|1-\dfrac NK\right|=rt+C$, since $\displaystyle\int\dfrac{1/K}{1-N/K}\,dN=-\ln\left|1-N/K\right|$.
4. Exponentiate: $\dfrac{N}{1-N/K}=A\,e^{rt}$ with $A=\dfrac{N_0}{1-N_0/K}$ from $N(0)=N_0$ (for $N_0\neq K$).
5. Solve for $N$: $N=Ae^{rt}\left(1-\dfrac NK\right)\Rightarrow N\left(1+\dfrac{Ae^{rt}}{K}\right)=Ae^{rt}\Rightarrow N=\dfrac{K}{1+\dfrac KA\,e^{-rt}}$.
6. Evaluate $\dfrac KA=\dfrac{K\left(1-N_0/K\right)}{N_0}=\dfrac{K}{N_0}-1$:
$$N(t)=\frac{K}{1+\left(\dfrac{K}{N_0}-1\right)e^{-rt}}. \tag{21}$$

**Finite-time blow-up.** For $r<0$ write $r=-\left|r\right|$, so $e^{-rt}=e^{\left|r\right|t}$. If $N_0>K$ then $\dfrac K{N_0}-1=-\dfrac{N_0-K}{N_0}<0$, and the denominator of Eq. (22) vanishes when
$$e^{\left|r\right|t_*}=\frac{N_0}{N_0-K}\quad\Longrightarrow\quad t_*=\frac1{\left|r\right|}\ln\frac{N_0}{N_0-K}. \tag{22}$$
At $t_*$ the solution diverges. This is the opposite of the intuition from the exponential decay near a stable point: here the point $N^\ast=K$ is unstable, and the further orbits are pushed away with growing speed. For $K=5$, $r=-1$, $N_0=7.5$ and $N_0=10$ we get $t_*=\ln3=1.10$ and $t_*=\ln2=0.69$. We checked Eq. (23) with sympy (`tests/test_flows_numerics.py`).

![Trajectories of the logistic equation](figures/flows/logistic_trajectories.png)

*Figure 31. Solutions of Eq. (21), $K=5$, for $N_0\in\{0.1,2.5,5,7.5,10\}$. Left: $r=+1$, all start points other than $0$ approach $N=K$. Right: $r=-1$, orbits below $K$ decay to $0$, the orbit at $N_0=K$ stays, and those above $K$ blow up in finite time $t_*$ of Eq. (23); the integration is stopped at $N=10^3$ by a terminal event. For $r=+1$ the numerical solution agrees with Eq. (22) to better than $10^{-8}$ (asserted in the script). Script: `experiments/08_flows_1d_stability.py`.*

### 4.3 Existence, uniqueness and the absence of oscillations

The standard theorem (Strogatz, Ch. 2) says that if $f$ and $f'$ are continuous on an open interval, the initial value problem $\dot x=f(x)$, $x(0)=x_0$ has a unique solution for small times. We quote it without proof.

Two consequences follow. A trajectory cannot cross a fixed point, because the fixed point is itself a solution and two solutions cannot share a point. So a trajectory is confined to an interval between fixed points (or runs off to infinity), and on that interval $f$ has constant sign, so $x(t)$ is monotonic. A monotonic function cannot oscillate, so *there are no oscillations in one-dimensional flows*, and a fortiori no chaos.

### 4.4 Overdamped motion and the potential

A particle of mass $m$ in a force field $F=-dV/dx$ with friction coefficient $b$ obeys $m\ddot x+b\dot x=-V'(x)$. When friction dominates, the inertial term is negligible and
$$\dot x=-\frac1b\,V'(x). \tag{23}$$
Setting $b=1$ gives a flow in which $x$ always moves downhill in $V$, since $\dot V=V'(x)\dot x=-V'(x)^2\le0$.

The flow $\dot x=x-x^3$ comes from $V(x)=-\tfrac12x^2+\tfrac14x^4$, the double well. Its fixed points solve $x\left(1-x^2\right)=0$, so $x^\ast=0,\pm1$. With $f'(x)=1-3x^2$ we get $f'(0)=1>0$ (unstable, the maximum of $V$) and $f'(\pm1)=-2<0$ (stable, the two minima with $V(\pm1)=-\tfrac12+\tfrac14=-\tfrac14$). The system is *bistable*: the sign of the initial $x$ decides which well is reached.

![Double-well potential](figures/flows/double_well.png)

*Figure 32. The potential $V(x)=-\tfrac12x^2+\tfrac14x^4$ of $\dot x=x-x^3$ with its minima at $x=\pm1$ marked. Script: `experiments/09_potentials_and_bifurcations_1d.py`.*

### 4.5 Numerical integration

Most flows have no closed form, so we integrate numerically. We wrote three fixed-step methods ourselves, for $\dot y=f(t,y)$ with step $h$:

- *Euler*: $y_{n+1}=y_n+h\,f(t_n,y_n)$. This is the first two terms of the Taylor series $y(t+h)=y+hy'+\tfrac12h^2y''+\cdots$, so the error of one step is $\mathcal O(h^2)$ and the error after a fixed time $T$, accumulated over $T/h$ steps, is $\mathcal O(h)$: order $1$.
- *Midpoint*: $y_{n+1}=y_n+h\,f\!\left(t_n+\tfrac h2,\ y_n+\tfrac h2f(t_n,y_n)\right)$, order $2$.
- *Runge-Kutta 4*: $y_{n+1}=y_n+\tfrac h6\left(k_1+2k_2+2k_3+k_4\right)$ with $k_1=f(t_n,y_n)$, $k_2=f\!\left(t_n+\tfrac h2,y_n+\tfrac h2k_1\right)$, $k_3=f\!\left(t_n+\tfrac h2,y_n+\tfrac h2k_2\right)$, $k_4=f(t_n+h,y_n+hk_3)$, order $4$.

We state the orders of the midpoint and RK4 methods as the standard results (see Sundnes, in the references) and measure them. We integrate Eq. (21) with $r=1$, $K=5$, $N_0=0.5$ to $T=2$ with $h=T/2^k$ for $k=2,\dots,10$, and compare with Eq. (22).

![Convergence of numerical methods](figures/flows/convergence_orders.png)

*Figure 33. Global error at $t=2$ against step size on log-log axes. The fitted slopes are $0.99$ (Euler), $1.97$ (midpoint) and $3.97$ (RK4), as expected for orders $1$, $2$, $4$. The test requires the RK4 slope to lie between $3.8$ and $4.2$. Script: `experiments/10_numerical_methods.py`.*

For the chaotic systems of Section 6 we use SciPy's `solve_ivp` with the `DOP853` method and tolerances $r_{\rm tol}=10^{-10}$, $a_{\rm tol}=10^{-12}$ instead of the default ones ($10^{-3}$, $10^{-6}$), which are too loose when small errors grow exponentially. So $f'(x^\ast)$ controls linear stability, and the integrators work. Next, what happens when $f'(x^\ast)=0$.

### 4.6 The RC circuit

A capacitor $C$ charged through a resistor $R$ from a constant voltage $V_0$ obeys $R\dot Q+Q/C=V_0$, that is
$$\dot Q=\frac{1}{R}\left(V_0-\frac QC\right). \tag{24}$$
This is a one-dimensional flow with a single fixed point $Q^\ast=CV_0$. The derivative of the right-hand side is $f'(Q)=-\dfrac1{RC}<0$ everywhere, so $Q^\ast$ is stable, and by Eq. (20) the deviation $\eta=Q-Q^\ast$ obeys $\dot\eta=-\eta/(RC)$. Hence $Q(t)=CV_0+\left(Q_0-CV_0\right)e^{-t/RC}$ and the relaxation time is $RC$. (Unlike the logistic equation, Eq. (27) is linear, so Eq. (20) is exact and not only a local approximation.) For $R=2$, $C=0.5$, $V_0=3$ and three starting charges the numerical solution agrees with this formula to better than $10^{-8}$ (asserted in the script).

![RC circuit](figures/flows/rc_circuit.png)

*Figure 34. Charge on a capacitor against time for $Q_0=0,\,1.5,\,4.5$, $R=2$, $C=0.5$, $V_0=3$. All curves approach $Q^\ast=CV_0=1.5$ (dotted) with time constant $RC=1$. Script: `experiments/32_rc_and_laser.py`.*

## 5. Bifurcations of flows

How the fixed points of $\dot x=f(x,r)$ appear, disappear and exchange stability as the parameter $r$ varies. Each bifurcation has a simplest example, its *normal form*. In the figures, solid lines are stable and dashed lines are unstable fixed points.

### 5.1 Saddle-node

The normal form is $\dot x=r+x^2$. For $r<0$ the fixed points are $x^\ast=\pm\sqrt{-r}$. With $f'(x)=2x$, $x^\ast=-\sqrt{-r}$ is stable and $x^\ast=+\sqrt{-r}$ is unstable. At $r=0$ they collide at $x=0$ and for $r>0$ there are none.

![Saddle-node bifurcation](figures/flows/saddle_node.png)

*Figure 35. Fixed points of $\dot x=r+x^2$ against $r$. Script: `experiments/09_potentials_and_bifurcations_1d.py`.*

**Why this is the generic form.** Take $\dot x=r-x-e^{-x}$.

1. Fixed points satisfy $r=x+e^{-x}$.
2. The curve $r(x)=x+e^{-x}$ has a minimum where $\dfrac{d}{dx}\left(x+e^{-x}\right)=1-e^{-x}=0$, that is $x=0$, with $r_c=0+e^0=1$. For $r<r_c$ there is no fixed point.
3. Expand $e^{-x}=1-x+\dfrac{x^2}{2}-\cdots$ near $x=0$: $\dot x=r-x-1+x-\dfrac{x^2}2+\mathcal O(x^3)$.
4. The terms in $x$ cancel: $\dot x=(r-1)-\dfrac{x^2}{2}+\mathcal O(x^3)$.
5. Rescale $x=2u$ and $r-1=2r'$: $2\dot u=2r'-\dfrac{4u^2}{2}=2r'-2u^2$, so $\dot u=r'-u^2$.

This is the normal form with the opposite sign convention ($\dot u=r'-u^2$ has fixed points for $r'>0$). The substitution $y=-x$ turns $\dot x=r+x^2$ into $\dot y=-r-y^2$, so the two forms are the same bifurcation with $r'=-r$. We checked step 5 with sympy (`tests/test_lorenz_theory.py`).

### 5.2 Transcritical

The normal form is $\dot x=rx-x^2$. Its fixed points are $x^\ast=0$ and $x^\ast=r$, and $f'(x)=r-2x$ gives $f'(0)=r$ and $f'(r)=-r$. The fixed points pass through each other at $r=0$ and exchange stability, as the logistic map did at $r=1$ in Section 3.2.

![Transcritical bifurcation](figures/flows/transcritical.png)

*Figure 36. Fixed points of $\dot x=rx-x^2$ against $r$. Script: `experiments/09_potentials_and_bifurcations_1d.py`.*

The laser threshold is the standard physical example of a transcritical bifurcation. We use the textbook photon-number model; we do not know whether it is the form used in lecture 18 of the course. Let $N$ be the number of photons and $n=N_0-\alpha N$ the number of excited atoms, where $N_0$ is the pump (the number of excited atoms with no lasing) and each emitted photon removes one excited atom. Stimulated emission with gain $G$ and loss $k$ give $\dot N=GnN-kN$, so
$$\dot N=\left(GN_0-k\right)N-\alpha GN^2. \tag{25}$$
With $r=GN_0-k$ and $a=\alpha G$, Eq. (28) is $\dot N=rN-aN^2$; the rescaling $u=aN$ gives $\dot u=ru-u^2$, the transcritical normal form. The fixed points are $N^\ast=0$ and $N^\ast=r/a=\dfrac{GN_0-k}{\alpha G}$, and they exchange stability at $r=0$, that is at the threshold pump $N_0^c=k/G$. Below threshold the laser is off ($N^\ast=0$ is stable); above it a steady photon number $N^\ast>0$ is stable. At threshold the decay of $N$ is algebraic, as for the pitchfork at $r=0$ (critical slowing down).

![Laser threshold](figures/flows/laser_threshold.png)

*Figure 37. Left: $N(t)$ for Eq. (28) with $G=2$, $k=1$, $\alpha=0.5$ (threshold $N_0^c=0.5$) and pump $N_0=0.3,\,0.5,\,0.8,\,1.5$, $N(0)=0.2$. Right: the fixed points $N^\ast$ against the pump (solid stable, dashed unstable). The test checks that $N$ settles at $0$ for $N_0=0.3$ and at $\left(GN_0-k\right)/(\alpha G)=2$ for $N_0=1.5$ to $10^{-6}$. Script: `experiments/32_rc_and_laser.py`.*

### 5.3 Supercritical pitchfork

The normal form is $\dot x=rx-x^3$, which has the symmetry $x\to-x$. The fixed points are $x^\ast=0$ and, for $r>0$, $x^\ast=\pm\sqrt r$. With $f'(x)=r-3x^2$: $f'(0)=r$, and $f'(\pm\sqrt r)=r-3r=-2r$. So the origin is stable for $r<0$; for $r>0$ it is unstable and two new stable branches appear.

![Supercritical pitchfork](figures/flows/pitchfork_super.png)

*Figure 38. Fixed points of $\dot x=rx-x^3$ against $r$. Script: `experiments/09_potentials_and_bifurcations_1d.py`.*

**Critical slowing down.** At $r=0$ the equation is $\dot x=-x^3$. Separate variables: $\dfrac{dx}{x^3}=-dt\Rightarrow-\dfrac{1}{2x^2}=-t+C$, so $\dfrac1{x^2}=\dfrac1{x_0^2}+2t$ and $x(t)=\dfrac{x_0}{\sqrt{1+2x_0^2t}}\sim t^{-1/2}$. The decay is algebraic and not exponential: the relaxation time $1/\left|f'\right|$ diverges as $r\to0$.

**A magnet model.** The equation $\dot x=-x+\beta\tanh x$ has the pitchfork structure. Using $\tanh x=x-\dfrac{x^3}{3}+\cdots$,
$$\dot x=(\beta-1)x-\frac\beta3x^3+\mathcal O(x^5),$$
and the rescaling $x=\sqrt{3/\beta}\,u$ turns it into $\dot u=(\beta-1)u-u^3+\mathcal O(u^5)$, the normal form with $r=\beta-1$. The bifurcation is at $\beta=1$. We have not simulated this model.

### 5.4 Subcritical pitchfork, hysteresis

In $\dot x=rx+x^3$ the cubic term pushes away from the origin, so the branches $\pm\sqrt{-r}$ ($r<0$) are unstable and nothing stable is left for $r>0$. Adding a stabilising $-x^5$ gives
$$\dot x=rx+x^3-x^5. \tag{26}$$

1. Fixed points: $x\left(r+x^2-x^4\right)=0$, so $x^\ast=0$ or $x^4-x^2-r=0$.
2. Treat the second equation as a quadratic in $x^2$: $x^2=\dfrac{1\pm\sqrt{1+4r}}{2}$. These are real only for $r\ge-\tfrac14$.
3. For the stability of the non-zero branches, $f'(x)=r+3x^2-5x^4$. On a fixed point $r=x^4-x^2$, so $f'=x^4-x^2+3x^2-5x^4=2x^2-4x^4=2x^2\left(1-2x^2\right)$.
4. The branch with the plus sign has $x^2>\tfrac12$, so $f'<0$ and it is stable. The branch with the minus sign has $x^2<\tfrac12$, so $f'>0$ and it is unstable. The two meet at $x^2=\tfrac12$.
5. The saddle-node value: solve $f(x)/x=0$ and $f'(x)=0$ together, that is $r+x^2-x^4=0$ and $r+3x^2-5x^4=0$. Subtract the first from the second: $2x^2-4x^4=0$, so $x^2\left(1-2x^2\right)=0$ and $x^2=\tfrac12$ (we need $x\neq0$). Then $r_s=x^4-x^2=\tfrac14-\tfrac12=-\tfrac14$.
6. The origin has $f'(0)=r$: stable for $r<0$.

So for $-\tfrac14<r<0$ there are three stable coexisting states of different kinds: the origin and the two large-amplitude branches. Which one is reached depends on the initial condition. Sweeping $r$ slowly up and then down produces *hysteresis*: the system follows the origin up to $r=0$, jumps to the large branch, and on the way back stays on that branch until $r_s=-\tfrac14$ before falling back to the origin.

![Hysteresis](figures/flows/pitchfork_sub_hysteresis.png)

*Figure 39. Fixed points of Eq. (29) (black, solid stable and dashed unstable) with a numerical sweep: $r$ from $-0.5$ to $0.5$ (blue) and back (orange), $120$ steps each, relaxing for $t=200$ at each $r$ with a small positive kick of $10^{-4}$ in $x$ before each relaxation. The kick is positive, so the upward jump always lands on the upper branch. Every swept state lies on an analytic branch (asserted in the script). The upward jump appears near $r=0.021$ and not at $r=0$: near the bifurcation the origin is only weakly unstable, so the escape takes longer than the relaxation time we allow; this delay is a property of the sweep and not of the equation. The downward jump appears near $r=-0.256$ on a grid of step $0.0084$, consistent with $r_s=-\tfrac14$. Script: `experiments/09_potentials_and_bifurcations_1d.py`.*

This is local versus global stability: near the origin the linearisation $\dot\eta=r\eta$ is enough, but the large-amplitude state cannot be seen from it at all. So one parameter is enough to create, destroy and swap fixed points. For the same ideas to give chaos we need three variables.

## 6. Chaos in flows

How continuous-time systems become chaotic. By Section 4.3 there is no chaos in one dimension, and for planar autonomous flows a bounded trajectory cannot be chaotic either (the Poincaré-Bendixson theorem, quoted here without proof and not demonstrated). So the smallest chaotic autonomous flow has $N=3$. The two standard examples are the Lorenz and Rössler systems.

### 6.1 The Lorenz system

$$\dot x=\sigma(y-x),\qquad\dot y=x(\rho-z)-y,\qquad\dot z=xy-\beta z. \tag{27}$$
We use $\sigma=10$, $\beta=\tfrac83$ and $\rho=28$ unless said otherwise.

**Fixed points.** Set the right-hand sides to $0$.

1. $\sigma(y-x)=0\Rightarrow y=x$.
2. $x(\rho-z)-y=0$ with $y=x$ gives $x\left(\rho-z-1\right)=0$.
3. $xy-\beta z=0$ with $y=x$ gives $x^2=\beta z$.
4. If $x=0$: then $y=0$ and $z=0$. This is the origin.
5. If $x\ne0$: $z=\rho-1$, and then $x^2=\beta(\rho-1)$, which is real for $\rho>1$. So
$$C_\pm=\left(\pm\sqrt{\beta(\rho-1)},\ \pm\sqrt{\beta(\rho-1)},\ \rho-1\right). \tag{28}$$

**Linearisation.** The Jacobian is
$$J=\begin{pmatrix}-\sigma&\sigma&0\\\rho-z&-1&-x\\y&x&-\beta\end{pmatrix}.$$
At the origin, $J$ has the eigenvalue $-\beta$ and the two roots of $\lambda^2+(\sigma+1)\lambda+\sigma(1-\rho)=0$; for $\rho>1$ one of them is positive, so the origin is unstable.

At $C_\pm$ we have $\rho-z^\ast=1$ and $y^\ast=x^\ast$ with $x^{*2}=\beta(\rho-1)$, so
$$\lambda I-J=\begin{pmatrix}\lambda+\sigma&-\sigma&0\\-1&\lambda+1&x^\ast\\-x^\ast&-x^\ast&\lambda+\beta\end{pmatrix}.$$

6. Expand the determinant along the first row: $(\lambda+\sigma)\left[(\lambda+1)(\lambda+\beta)+x^{*2}\right]-\sigma\left[(\lambda+\beta)-x^{*2}\right]$. (The second term is $-a_{12}M_{12}$ with $a_{12}=-\sigma$ and $M_{12}=-(\lambda+\beta)+x^{*2}$.)
7. Multiply out: $\lambda^3+(\sigma+\beta+1)\lambda^2+\left[\beta+\sigma(\beta+1)+x^{*2}-\sigma\right]\lambda+2\sigma x^{*2}$.
8. Simplify the coefficient of $\lambda$ to $\beta+\sigma\beta+x^{*2}$ and insert $x^{*2}=\beta(\rho-1)$:
$$\lambda^3+(\sigma+\beta+1)\lambda^2+\beta(\sigma+\rho)\lambda+2\sigma\beta(\rho-1)=0. \tag{29}$$

We checked Eq. (32) with sympy (`tests/test_lorenz_theory.py`).

**Hopf value.** Write Eq. (32) as $\lambda^3+a\lambda^2+b\lambda+c=0$ with $a=\sigma+\beta+1$, $b=\beta(\sigma+\rho)$, $c=2\sigma\beta(\rho-1)$. A pair of purely imaginary roots $\lambda=\pm i\omega$ requires
$$-i\omega^3-a\omega^2+ib\omega+c=0.$$
The real part gives $c=a\omega^2$ and the imaginary part gives $\omega^2=b$. Together: $c=ab$.

9. $ab=c$: $(\sigma+\beta+1)\,\beta(\sigma+\rho)=2\sigma\beta(\rho-1)$.
10. Divide by $\beta$: $(\sigma+\beta+1)(\sigma+\rho)=2\sigma(\rho-1)$.
11. Multiply out: $\sigma(\sigma+\beta+1)+(\sigma+\beta+1)\rho=2\sigma\rho-2\sigma$.
12. Collect the terms in $\rho$ on one side: $\rho\left(\sigma+\beta+1-2\sigma\right)=-2\sigma-\sigma(\sigma+\beta+1)$, that is $\rho(\beta+1-\sigma)=-\sigma(\sigma+\beta+3)$.
13. Solve:
$$\rho_H=\frac{\sigma(\sigma+\beta+3)}{\sigma-\beta-1}. \tag{30}$$

For $\sigma=10$, $\beta=\tfrac83$ this gives $\rho_H=24.7368\ldots$. For $\rho<\rho_H$ the Routh-Hurwitz condition for a cubic with positive coefficients, $ab>c$, holds, because $ab-c=\beta\left[\sigma(\sigma+\beta+3)-\rho(\sigma-\beta-1)\right]>0$ when $\sigma>\beta+1$ and $\rho<\rho_H$; the points $C_\pm$ are then stable. For $\rho>\rho_H$ they are unstable, and for $\rho=28$ nothing stable is left. At $\rho_H$ the eigenvalues are $-(\sigma+\beta+1)$ and $\pm i\sqrt{\beta(\sigma+\rho_H)}$, which we also confirm numerically (`tests/test_lorenz_theory.py`).

**Volume contraction.** The divergence of the vector field is $\partial_x\left[\sigma(y-x)\right]+\partial_y\left[x(\rho-z)-y\right]+\partial_z\left[xy-\beta z\right]=-\sigma-1-\beta$. So volumes in phase space shrink as $e^{-(\sigma+1+\beta)t}$, with $\sigma+1+\beta=13.667$, and the attractor has zero volume. It is bounded in the figures below (the test requires $\left|x\right|,\left|y\right|,\left|z\right|<100$ on $[0,50]$).

![Lorenz attractor](figures/flows/lorenz_3d.png)

*Figure 40. The Lorenz attractor, $\sigma=10$, $\beta=\tfrac83$, $\rho=28$, $\mathbf x_0=(1,1,1)$, $t\in[0,50]$, integrated with DOP853. The view angle is fixed (elevation $25^\circ$, azimuth $-60^\circ$). Script: `experiments/11_lorenz.py`.*

![Lorenz projections](figures/flows/lorenz_projections.png)

*Figure 41. The same trajectory projected on the $(x,y)$, $(x,z)$ and $(y,z)$ planes. Script: `experiments/11_lorenz.py`.*

**Sensitive dependence.** We start two trajectories a distance $\delta_0=10^{-10}$ apart, in a random direction, from each of $24$ points on the attractor, and plot the mean of $\ln\left\|\delta\mathbf x(t)\right\|$. If the separation grows as $e^{\lambda_1t}$, the plot is a straight line with slope $\lambda_1$, until the separation saturates at the size of the attractor. We fit the part where the mean lies between $\ln10^{-8}$ and $\ln10^{-1}$. The slope is $0.902$, which is $0.4\%$ from the literature value $\lambda_1\approx0.9056$ (quoted for comparison only). The script asserts agreement within $15\%$.

![Divergence of nearby Lorenz trajectories](figures/flows/lorenz_divergence.png)

*Figure 42. $\ln\left\|\delta\mathbf x(t)\right\|$ for $24$ pairs started $10^{-10}$ apart (grey), their mean (blue), and the linear fit (dashed) with slope $0.902$. The curves saturate at about $\ln$ of the attractor size. Script: `experiments/11_lorenz.py`.*

**The $z$-maximum map.** Plot each successive local maximum of $z(t)$ against the previous one. The points fall on a thin curve with a sharp peak, so the flow contains an almost one-dimensional, non-invertible map of the same type as the tent map: each maximum nearly determines the next. This is the link between flows and maps that this report is built around. The maxima come from one trajectory of length $2000$ time units after discarding the first $20$, and we have not measured the slope of the map or the thickness of the curve.

![z-maximum map](figures/flows/lorenz_zmax_map.png)

*Figure 43. Successive maxima $z_{n+1}$ against $z_n$ of the Lorenz system. Script: `experiments/11_lorenz.py`.*

**Bifurcations in $\rho$.** We scan $\rho$ from $0.5$ to $200$ in $1000$ steps. For each $\rho$ we integrate Eq. (30) from $(1,1,1)$ with fourth-order Runge-Kutta ($dt=0.005$, vectorised over $\rho$), discard $t<120$ and plot the local maxima of $z(t)$ up to $t=240$. A fixed point shows no maxima (or a decaying sequence), a periodic orbit a few, and chaotic motion a band.

![Lorenz bifurcation diagram in rho](figures/flows/lorenz_rho_bifurcation.png)

*Figure 44. Local maxima of $z(t)$ against $\rho$ for the Lorenz system, $\sigma=10$, $\beta=\tfrac83$. Orange: the fixed-point height $z^\ast=\rho-1$ of $C_\pm$, solid where $C_\pm$ are stable ($\rho<\rho_H=24.74$, Eq. (33)) and dashed where they are unstable. Script: `experiments/31_lorenz_rho.py`.*

For $\rho<1$ the orbit goes to the origin, and for $1<\rho<\rho_H$ it can approach $C_+$ or $C_-$ (the test checks the end points: an orbit started at $(1,1,1)$ ends on $C_-$ or $C_+$ at $\rho=20$, with $z=19$ to $10^{-5}$). Maxima of $z$ nevertheless remain after $t=120$ for values of $\rho$ down to $17.67$, because the orbit either spirals slowly into $C_\pm$ or follows a long chaotic transient; we did not separate these cases. For $\rho$ above about $25$ the maxima fill bands (chaos), and several ranges show only a few thin curves, that is periodic orbits; the widest, read off the figure, lies roughly between $\rho=145$ and $\rho=165$. These $\rho$ values are read off the figure and are approximate. The coexistence of stable fixed points and chaos for $\rho$ just below $\rho_H$ is not resolved by this single-start scan.

### 6.2 The Rössler system

$$\dot x=-y-z,\qquad\dot y=x+ay,\qquad\dot z=b+z(x-c). \tag{31}$$
We use $a=b=0.2$ and $c=5.7$ for the attractor.

![Rössler attractor](figures/flows/rossler_3d.png)

*Figure 45. The Rössler attractor, $a=b=0.2$, $c=5.7$, $\mathbf x_0=(1,1,1)$, $t\in[50,500]$ (the first $50$ time units, containing the initial transient that appears in the original figure, are dropped). Script: `experiments/12_rossler.py`.*

**Bifurcation diagram in $c$.** The original script was not a bifurcation diagram: the loop over $c$ overwrote the solution on each pass and only the last one was drawn. We integrate for each $c$ from $\mathbf x_0=(1,1,1)$ to $t=500$, discard $t<200$, and plot the local maxima of $x(t)$ against $c$. A single-loop periodic orbit shows one value, and period doubling shows as splitting.

![Rössler bifurcation diagram](figures/flows/rossler_bifurcation.png)

*Figure 46. Local maxima of $x(t)$ against $c$, $1000$ values of $c\in[1,8]$, $a=b=0.2$. The dotted line marks $c=5.7$. Reading the figure: one value of the maximum for small $c$ (a limit cycle), a first splitting at about $c\approx2.8$, a second near $c\approx3.8$, chaotic bands from about $c\approx4.2$, and periodic windows near $c\approx5.2$ to $5.5$, near $c\approx6.7$ and above $c\approx7.8$. The marked value $c=5.7$ lies in a chaotic band. The $c$ values are read off the figure and are approximate. Script: `experiments/12_rossler.py`.*

### 6.3 Lyapunov spectra and dimension

For a flow in $N$ dimensions there are $N$ Lyapunov exponents. We compute them with the Benettin method: the state and a matrix $Q$ of tangent vectors obey $\dot Q=J(\mathbf x)Q$; every $0.5$ time units we re-orthonormalise, $Q\to Q'$ with $\Phi=Q'R$ (QR decomposition), and accumulate $\ln R_{ii}$. Then $\lambda_i=\dfrac1T\sum\ln R_{ii}$. We discard $50$ (Lorenz) or $200$ (Rössler) time units and use $T=2000$.

| System | $\lambda_1$ (ours) | $\lambda_2$ (ours) | $\lambda_3$ (ours) | $\sum\lambda_i$ | $\lambda_1$ (literature) |
|---|---|---|---|---|---|
| Lorenz | $+0.9095$ | $-0.0008$ | $-14.5754$ | $-13.666667$ | $0.9056$ |
| Rössler | $+0.0768$ | $+0.0001$ | $-5.3970$ | $-5.3201$ | $0.0714$ |

![Lyapunov spectra](figures/flows/lyapunov_spectrum_table.png)

*Figure 47. The same table as a figure. Script: `experiments/13_lyapunov_flows.py`.*

For the Lorenz system the sum of the exponents must equal the divergence, $-(\sigma+1+\beta)=-13.666667$. We find $-13.666667$ (the two agree to $5\times10^{-9}$, asserted to $10^{-3}$ in the script). The exponent $\lambda_2\approx0$ is expected for a flow (the direction along the trajectory neither grows nor shrinks). Our $\lambda_1$ is $0.4\%$ above the literature value for Lorenz and $7.6\%$ above it for Rössler. We do not know the source of the larger Rössler discrepancy: it may be the finite averaging time, the single starting point, or the literature value having been computed with different parameters or a different method. We report both numbers and do not adjust ours.

The Kaplan-Yorke dimension $D_{\rm KY}=2+\dfrac{\lambda_1+\lambda_2}{\left|\lambda_3\right|}$ is $2.0623$ for Lorenz (literature $\approx2.06$) and $2.0142$ for Rössler. For Rössler the divergence is state dependent, so there is no simple sum rule to check against.

So a three-dimensional flow can reduce to a one-dimensional map and still be chaotic, with $\lambda_1>0$. Next, the same stretch and fold in invertible two-dimensional maps.

## 7. Two-dimensional maps

Does chaos need non-invertibility? An invertible map needs $N\ge2$ (Section 1). We study two examples.

### 7.1 The Hénon map

$$x_{n+1}=1-ax_n^2+y_n,\qquad y_{n+1}=bx_n,\qquad a=1.4,\ b=0.3. \tag{32}$$
It is invertible for $b\ne0$: $x_n=y_{n+1}/b$ and then $y_n=x_{n+1}-1+ax_n^2$. The Jacobian is
$$J=\begin{pmatrix}-2ax&1\\b&0\end{pmatrix},\qquad\det J=(-2ax)(0)-(1)(b)=-b.$$
The area element is multiplied by $\left|\det J\right|=b$ at every step, whatever the point, so the exponents obey $\lambda_1+\lambda_2=\ln b$ exactly: the product of the $n$ Jacobians has determinant $(-b)^n$, and the sum of the exponents is $\dfrac1n\ln\left|(-b)^n\right|=\ln b$.

We compute both exponents by QR iteration of the Jacobian along an orbit of $10^6$ points. We find $\lambda_1=0.4193$ and $\lambda_2=-1.6233$, with $\lambda_1+\lambda_2=-1.203973=\ln0.3$ (asserted to $10^{-3}$ in the script). We do not compare $\lambda_1$ with a literature value here.

![Hénon attractor](figures/maps2d/henon_attractor.png)

*Figure 48. The Hénon attractor, $a=1.4$, $b=0.3$, $4\times10^5$ points after $1000$ discarded. Script: `experiments/21_henon.py`.*

![Zooms on the Hénon attractor](figures/maps2d/henon_zooms.png)

*Figure 49. Successive zooms on the Hénon attractor; the thin lines remain as the scale is reduced, as in a Cantor-set cross section. Script: `experiments/21_henon.py`.*

![Hénon bifurcation diagram](figures/maps2d/henon_bifurcation.png)

*Figure 50. The $x$ values of the Hénon attractor against $a\in[1,1.5]$ at $b=0.3$, $4000$ values of $a$, $1000$ transient and $300$ plotted iterates. Orbits that escape to infinity are not drawn. Script: `experiments/21_henon.py`.*

### 7.2 Arnold's cat map

$$\begin{pmatrix}x_{n+1}\\y_{n+1}\end{pmatrix}=\begin{pmatrix}2&1\\1&1\end{pmatrix}\begin{pmatrix}x_n\\y_n\end{pmatrix}\bmod1. \tag{33}$$
The matrix has $\det=2\cdot1-1\cdot1=1$, so the map preserves area. Its eigenvalues solve $\lambda^2-3\lambda+1=0$ (trace $3$, determinant $1$), so $\lambda_\pm=\dfrac{3\pm\sqrt5}{2}$. The Lyapunov exponent is $\ln\dfrac{3+\sqrt5}{2}=0.9624$. The map stretches by $\lambda_+>1$ along one direction and contracts by $\lambda_-=1/\lambda_+$ along another; the $\bmod1$ folds the result back onto the torus.

On an $N\times N$ grid of pixels, $(x,y)\to(2x+y,\ x+y)\bmod N$ is a bijection (the matrix has determinant $1$, so it is invertible modulo $N$). A bijection of a finite set returns to the identity after a finite number of steps, the period $\Pi(N)$.

![Cat map scrambling](figures/maps2d/cat_scramble_sequence.png)

*Figure 51. A synthetic $101\times101$ pattern (a ring and a cross, generated in code) under the cat map, shown at $n=0,1,2,3,5,10$, half the period, and the full period $\Pi(101)=25$, when the original pattern returns exactly (asserted). Script: `experiments/22_cat_map.py`.*

For $N=2,\dots,200$ we find $\Pi(N)\le3N$ in every case (asserted), and the maximum of $\Pi(N)/N$ over this range is $3.00$. We computed $\Pi(N)$ as the smallest $\Pi$ with $A^{\Pi}\equiv I\pmod N$. For $N=7,12,101$ this agrees with the return time of the pixel permutation (`tests/test_maps2d.py`).

![Cat map period](figures/maps2d/cat_period_vs_N.png)

*Figure 52. The period $\Pi(N)$ of the cat map on an $N\times N$ grid, and the line $3N$. Script: `experiments/22_cat_map.py`.*

So an invertible map can be chaotic at $N=2$, with the same stretching and folding.

## 8. Universality and exact results

Do the constants of the logistic map belong to that formula or to a whole class of maps? And can a chaotic orbit be written in closed form? A different map gives the same Feigenbaum constants, and the logistic map at $r=4$ is exactly solvable.

### 8.1 A second unimodal map: $r\sin(\pi x)$

The sine map is
$$x_{n+1}=r\sin(\pi x_n),\qquad0<r\le1. \tag{34}$$
Like the logistic map it maps $[0,1]$ into itself, has a single maximum at $x=\tfrac12$ (where the value is $r$), and is non-invertible.

![Sine map bifurcation diagram](figures/bifurcation/sine_map_diagram.png)

*Figure 53. Bifurcation diagram of Eq. (37): $4000$ values of $r\in[0,1]$, $2000$ transient iterations discarded, $500$ plotted. The cascade of period doublings and the periodic windows have the same shape as in Figure 16. Script: `experiments/14_universality_sine_map.py`.*

We repeat the calculation of Section 3.5 for this map. The super-stable parameters $R_n$ solve $F_r^{2^n}\left(\tfrac12\right)=\tfrac12$. For $n=0$ the condition is $r\sin\tfrac\pi2=r=\tfrac12$, so $R_0=0.5$ exactly. For $n\ge1$ we find the roots numerically, as before, and take $\delta_n=\dfrac{R_n-R_{n-1}}{R_{n+1}-R_n}$.

For the second constant we use the width of the prongs. At $R_n$ the point of the $2^n$-cycle closest to $x=\tfrac12$ is $F^{2^{n-1}}\left(\tfrac12\right)$. Let $d_n=F_{R_n}^{2^{n-1}}\left(\tfrac12\right)-\tfrac12$ (signed), and $\alpha_n=d_n/d_{n+1}$. The accumulation point $r_\infty$ is estimated from $R_7$, $R_8$, $R_9$ with Aitken's $\Delta^2$ formula.

| $n$ | $R_n$ (sine) | $\delta_n$ (sine) | $\alpha_n$ (sine) | $\alpha_n$ (logistic) |
|---|---|---|---|---|
| 1 | 0.777733766 | 4.045742 | $-2.590697$ | $-2.654745$ |
| 2 | 0.846382172 | 4.555853 | $-2.521384$ | $-2.531838$ |
| 3 | 0.861450351 | 4.645182 | $-2.506683$ | $-2.508718$ |
| 4 | 0.864694181 | 4.664075 | $-2.503703$ | $-2.504113$ |
| 5 | 0.865389673 | 4.668106 | $-2.503075$ | $-2.503161$ |
| 6 | 0.865538662 | 4.668967 | $-2.502943$ | $-2.502961$ |
| 7 | 0.865570572 | 4.669151 | $-2.502915$ | $-2.502919$ |
| 8 | 0.865577406 | 4.669191 | $-2.502910$ | $-2.502910$ |

(The values for both maps, with more digits, are in `docs/universality_values.csv`.) For the sine map we find $r_\infty=0.8655793$, and for the logistic map $r_\infty=3.5699457$ (we did not hard-code any literature value for either).

![Universality comparison](figures/bifurcation/universality_comparison.png)

*Figure 54. Left: $\delta_n$ for the logistic and sine maps against $n$; the dotted line is the literature value $4.669201609$. Right: $\alpha_n=d_n/d_{n+1}$ for both maps; the dotted line is the literature value $-2.502907875$. Both sequences end at the same limits for the two maps although the formulas are different. Script: `experiments/14_universality_sine_map.py`.*

At $n=8$ we find $\delta_8=4.669199$ (logistic) and $4.669191$ (sine), and $\alpha_7=-2.50291$ for both. The literature values are $\delta=4.669201609\ldots$ and $\alpha=-2.502907875\ldots$ (quoted for comparison). The numbers agree for both constants although the two maps have different formulas.

**Why.** The explanation is the renormalisation idea (Feigenbaum 1978): the $2^n$-fold iterate of a unimodal map near its maximum, rescaled by $\alpha^n$, converges to a universal function, and $\delta$ is the leading eigenvalue of the doubling operator acting on it. Any map with a quadratic maximum falls in the same class. We do not derive this here.

**The Schwarzian derivative.** For a map $f$ the Schwarzian derivative is
$$Sf=\frac{f'''}{f'}-\frac32\left(\frac{f''}{f'}\right)^2. \tag{35}$$
For the logistic map $f=rx(1-x)$: $f'=r(1-2x)$, $f''=-2r$, $f'''=0$. So $\dfrac{f'''}{f'}=0$ and $\dfrac{f''}{f'}=\dfrac{-2}{1-2x}$, giving
$$Sf=0-\frac32\cdot\frac{4}{(1-2x)^2}=-\frac{6}{(1-2x)^2}<0.$$
For the sine map $f=r\sin\pi x$: $f'=r\pi\cos\pi x$, $f''=-r\pi^2\sin\pi x$, $f'''=-r\pi^3\cos\pi x$. So $\dfrac{f'''}{f'}=-\pi^2$ and $\dfrac{f''}{f'}=-\pi\tan\pi x$, giving
$$Sf=-\pi^2-\frac32\pi^2\tan^2\pi x=-\pi^2\left[1+\tfrac32\tan^2\pi x\right]<0.$$
Both are negative wherever $f'\ne0$, which we also confirmed with sympy (`tests/test_stability_lyapunov.py`). The significance, quoted from the literature and not proved here, is Singer's theorem (D. Singer, *SIAM J. Appl. Math.* **35**, 260 (1978)): a map with $Sf<0$ and $n$ critical points has at most $n+2$ attracting periodic orbits. For a unimodal map ($n=1$) at most three attracting cycles can coexist, which is consistent with the one attractor at a time seen in the bifurcation diagrams, and rules out the coexistence of many stable cycles.

### 8.2 The logistic map at $r=4$ in closed form

Does the chaotic orbit at $r=4$ have a formula? It does.

1. Write $x_0=\sin^2\theta_0$.
2. Then $F_4(x_0)=4\sin^2\theta_0\left(1-\sin^2\theta_0\right)=4\sin^2\theta_0\cos^2\theta_0$, using $1-\sin^2\theta=\cos^2\theta$.
3. $4\sin^2\theta_0\cos^2\theta_0=\left(2\sin\theta_0\cos\theta_0\right)^2=\sin^2(2\theta_0)$, using the double-angle formula $\sin2\theta=2\sin\theta\cos\theta$.
4. So $x_1=\sin^2(2\theta_0)$, and repeating the step $n$ times,
$$x_n=\sin^2\left(2^n\theta_0\right). \tag{36}$$

The angle doubles at every step, which is the doubling map of Section 2.2 and explains why $\lambda=\ln2$ at $r=4$.

**Comparison with floating point.** We choose $\theta_0$ from a seeded random number ($\texttt{default\_rng(1)}$) and compute the orbit three ways: Eq. (39) in `mpmath` with $220$ digits, direct iteration of $x\to4x(1-x)$ in `mpmath` with $220$ digits, and direct iteration in float64. The two high-precision orbits agree to $5.5\times10^{-207}$ for $n\le100$ (the script asserts $10^{-150}$; we used $220$ digits and not $200$ so that the growth by $2^{100}$ still leaves more than $150$ digits). The float64 orbit leaves the exact orbit exponentially and first differs from it by more than $0.1$ at $n=55$.

![Exact versus float orbit at r = 4](figures/maps/logistic_r4_exact_vs_float.png)

*Figure 55. Deviation of the float64 and of the $220$-digit iteration from the closed form Eq. (39) at $r=4$, with the line $2^{n-53}$ (dashed). The float64 deviation grows like $2^n$ and reaches order one at $n\approx55$; the high-precision iteration stays far below. This is the collapse of Section 2.3 seen from the logistic side. Script: `experiments/16_conjugacy_exact_r4.py`.*

**Conjugacy with the tent map.** Let $h(y)=\sin^2\left(\tfrac\pi2y\right)$, which maps $[0,1]$ onto $[0,1]$.

5. For $y\le\tfrac12$ the tent map gives $T(y)=2y$, so $h(T(y))=\sin^2(\pi y)$.
6. By Eq. (39) with $\theta=\tfrac\pi2y$: $F_4(h(y))=\sin^2\left(2\cdot\tfrac\pi2y\right)=\sin^2(\pi y)$. So $h(T(y))=F_4(h(y))$ for $y\le\tfrac12$.
7. For $y>\tfrac12$: $T(y)=2-2y$, so $h(T(y))=\sin^2\left(\tfrac\pi2(2-2y)\right)=\sin^2(\pi-\pi y)=\sin^2(\pi y)$, because $\sin(\pi-a)=\sin a$. Again $h(T(y))=F_4(h(y))$.

Hence $h\circ T=F_4\circ h$: the tent map with $\mu=2$ and the logistic map with $r=4$ are conjugate. Orbits correspond point by point, $x_n=h(y_n)$, and in particular both have $\lambda=\ln2$. Numerically, $\max_y\left|h(T(y))-F_4(h(y))\right|=7.8\times10^{-16}$ on a grid of $2001$ points.

![Conjugacy between tent and logistic maps](figures/maps/conjugacy_tent_logistic.png)

*Figure 56. Left: the conjugacy $h(y)=\sin^2(\pi y/2)$. Right: $40$ steps of a logistic orbit at $r=4$ (open circles) and of $h(y_n)$ with $y_n$ the tent-map orbit (dots) from corresponding starting points; the two coincide. Script: `experiments/16_conjugacy_exact_r4.py`.*

**The invariant density.** The tent map at $\mu=2$ has the uniform density $\rho_y=1$ on $[0,1]$ (quoted, and the histogram at $\mu=1.99$ in Figure 27 is nearly flat). Under $x=h(y)$ the density transforms with the Jacobian, $\rho_x=\rho_y\left|\dfrac{dy}{dx}\right|$. Now $\dfrac{dx}{dy}=\pi\sin\tfrac{\pi y}2\cos\tfrac{\pi y}2=\pi\sqrt{x(1-x)}$, since $\sin^2\tfrac{\pi y}2=x$ and $\cos^2\tfrac{\pi y}2=1-x$. Therefore
$$\rho(x)=\frac{1}{\pi\sqrt{x(1-x)}},$$
the density that we compared with the histogram in Figure 27. This section established that the structure of the chaotic orbit at $r=4$ is that of the doubling map; the next two chapters use the Lyapunov exponent $\ln2$ and the stability multiplier $f'$ to study several maps at once.

One more thing I noticed, which ties back to Section 2.3. The logistic map at $r=4$ has the fixed point $x^\ast=\tfrac34$, and $F_4'\left(\tfrac34\right)=4-8\cdot\tfrac34=-2$, so it is unstable with $\left|\lambda\right|=2$. In float64 the number $0.75$ is exact and $4\cdot0.75\cdot0.25=0.75$ is exact, so an orbit started at exactly $0.75$ stays there for ever ($60$ iterations checked). Shift the start by $10^{-12}$ and the distance from $0.75$ is $1.1\times10^{-3}$ after $30$ steps, which is $10^{-12}\cdot2^{30}$, and of order $1$ after about $40$ to $50$ steps. So the error doubles each step, as the multiplier says, and an exact start gives an exact orbit while an approximate start does not.

### 8.3 Escape for $r>4$ and the Cantor set

What happens to the logistic map when $r>4$. Then $F_r\left(\tfrac12\right)=\tfrac r4>1$, and points near $x=\tfrac12$ are mapped outside $[0,1]$.

**Once outside, always outside.** If $x>1$ then $1-x<0$ and $F_r(x)=rx(1-x)<0$. If $x<0$ then $1-x>1$, so $r(1-x)>r>1$, and $F_r(x)=x\cdot r(1-x)<x$ because $x<0$ and the factor exceeds $1$. So an orbit that is negative keeps decreasing, $x_{n+1}<x_n<0$, and goes to $-\infty$.

**The first gap.** $F_r(x)>1$ where $rx(1-x)>1$, that is for $x$ between the two roots of $rx^2-rx+1=0$, $x_\mp=\tfrac12\left(1\mp\sqrt{1-4/r}\right)$. For $r=4.5$ this is the gap $\left(\tfrac13,\tfrac23\right)$. The points that survive one step are two intervals, and each of them is mapped by $F_r$ onto $[0,1]$, so each loses a gap in the next step. After $n$ steps the survivors are $2^n$ intervals (we construct them exactly with the inverse branches $x_{L,R}(y)=\tfrac12\left(1\mp\sqrt{1-4y/r}\right)$), and the set that never escapes is a Cantor set.

![Iterates for r = 4.5](figures/maps/escape_iterates_r4p5.png)

*Figure 57. The iterates $F^n(x)$ for $n=1,2,3$ at $r=4.5$ with the line $y=1$ (dotted): the humps rise above $1$, which is where orbits leave the interval. This is the graph of iterates beyond $r=4$ mentioned in the notes. Script: `experiments/28_escape_cantor.py`.*

![Cantor construction](figures/maps/cantor_levels.png)

*Figure 58. The points of $[0,1]$ that stay in $[0,1]$ for $k=0,\dots,5$ steps at $r=4.5$ (exact intervals). Script: `experiments/28_escape_cantor.py`.*

**Survival fraction.** We take $4\times10^6$ equally spaced starting points in $[0,1]$ and record the fraction still inside after $n$ steps, for $n\le18$.

![Survival fraction](figures/maps/survival_fraction.png)

*Figure 59. Fraction of starting points still in $[0,1]$ after $n$ steps for $r=4.1,\,4.5,\,5$ (log scale). The lines are least-squares fits of $\ln(\text{fraction})$ against $n$, over the steps for which at least $200$ grid points survive. Script: `experiments/28_escape_cantor.py`.*

The decay is exponential: the fitted rates are $0.1355$, $0.3615$ and $0.5635$ per step for $r=4.1$, $4.5$ and $5$, with $R^2=1.00000$, $0.99999$ and $0.99967$ (the script asserts $R^2>0.99$). The rate grows with $r$, as the gap grows. We estimate the box-counting dimension of the survivors from the exact level-$18$ intervals with boxes of width $2^{-2}$ to $2^{-8}$: $0.832$, $0.642$ and $0.519$ for $r=4.1$, $4.5$, $5$. These are approximate (finite range of scales, finite level) and they decrease as $r$ increases and the set thins out.

**Uniform expansion.** The slope $\left|F_r'(x)\right|=r\left|1-2x\right|$ is smallest on the survivors at the edge of the first gap, where $F_r(x)=1$. There $x=\tfrac12\left(1\mp\sqrt{1-4/r}\right)$ and $\left|F_r'\right|=r\sqrt{1-4/r}=\sqrt{r^2-4r}$. This exceeds $1$ when $r^2-4r-1>0$, that is for $r>2+\sqrt5\approx4.236$. Numerically the smallest $\left|F_r'\right|$ over the endpoints of the level-$18$ intervals is $0.640$, $1.500$ and $2.236$ for $r=4.1$, $4.5$, $5$, equal to $\sqrt{r^2-4r}$ ($0.640$, $1.500$, $\sqrt5=2.236$). So for $r=4.5$ and $5$ the map is uniformly expanding on the survivors, and for $r=4.1$ it is not.

## 9. Coupled maps and synchronisation

When identical chaotic systems, coupled to each other, lock into the same motion. The tool is the Lyapunov exponent of Section 3.7, now measured transversely to the synchronised state.

### 9.1 Two coupled logistic maps

Take $f(x)=rx(1-x)$ and
$$x_{n+1}=(1-\epsilon)f(x_n)+\epsilon f(y_n),\qquad y_{n+1}=(1-\epsilon)f(y_n)+\epsilon f(x_n). \tag{37}$$
If $x_n=y_n$ then $x_{n+1}=y_{n+1}=f(x_n)$: the synchronised state is invariant. Is it stable? Let $\delta_n=x_n-y_n$.

1. Subtract the two equations: $\delta_{n+1}=(1-\epsilon)\left[f(x_n)-f(y_n)\right]-\epsilon\left[f(x_n)-f(y_n)\right]$.
2. Combine: $\delta_{n+1}=(1-2\epsilon)\left[f(x_n)-f(y_n)\right]$.
3. For small $\delta_n$, $f(x_n)-f(y_n)\approx f'(x_n)\,\delta_n$ (a Taylor expansion about $x_n$).
4. So
$$\delta_{n+1}=(1-2\epsilon)\,f'(x_n)\,\delta_n. \tag{38}$$

Along the synchronised orbit, Eq. (41) gives the growth rate of $\delta_n$,
$$\lambda_\perp=\lim_{N\to\infty}\frac1N\sum_{n=0}^{N-1}\ln\left|(1-2\epsilon)f'(x_n)\right|=\ln\left|1-2\epsilon\right|+\lambda, \tag{39}$$
where $\lambda$ is the Lyapunov exponent of a single map, Eq. (5). The synchronised state is stable when $\lambda_\perp<0$. For $r=4$ we have $\lambda=\ln2$, so

5. $\ln2+\ln\left|1-2\epsilon\right|<0\iff\left|1-2\epsilon\right|<\tfrac12$.
6. $-\tfrac12<1-2\epsilon<\tfrac12\iff\tfrac14<\epsilon<\tfrac34$.

We test this prediction in three ways. We start the two maps at $x_0=0.3$, $y_0=0.30001$ and plot $\left|x_n-y_n\right|$ (Figure 60). We compute the full $2\times2$ Lyapunov spectrum with the QR method along the synchronised orbit, using the Jacobian of Eq. (40), and compare the second exponent with Eq. (42) (Figure 61). And we scan $\epsilon$ over $400$ values and record the mean of $\left|x-y\right|$ over the last $1000$ of $6000$ steps (Figure 62).

![Synchronisation time series](figures/coupled/sync_timeseries.png)

*Figure 60. $\left|x_n-y_n\right|$ for two coupled logistic maps at $r=4$ for $\epsilon=0.1,0.3,0.5,0.8$ (the plot floor is $10^{-17}$). For $\epsilon=0.3$ and $0.5$ the difference decays to the rounding level, for $\epsilon=0.1$ and $0.8$ it does not. Script: `experiments/17_two_coupled_maps.py`.*

![Transverse Lyapunov exponent](figures/coupled/transverse_lyapunov.png)

*Figure 61. The transverse exponent $\lambda_\perp(\epsilon)$ of Eq. (42) (line) and the second exponent from the QR method on the $2\times2$ Jacobian (dots, $40{,}000$ steps at about $50$ values of $\epsilon$). The dotted vertical lines are $\epsilon=\tfrac14$ and $\tfrac34$, where $\lambda_\perp=0$. Script: `experiments/17_two_coupled_maps.py`.*

![Synchronisation against coupling](figures/coupled/sync_vs_epsilon.png)

*Figure 62. The mean separation $\langle\left|x-y\right|\rangle$ against $\epsilon$ at $r=4$ (400 values). It drops to the rounding level for $\epsilon$ between the dotted lines $\tfrac14$ and $\tfrac34$. Script: `experiments/17_two_coupled_maps.py`.*

The numerical synchronisation window on the grid of $400$ values is $0.251\le\epsilon\le0.749$, against the predicted open interval $(0.25,0.75)$; there is no value of $\epsilon$ on the grid where the numerics and the prediction disagree. We counted a pair as synchronised when the mean separation fell below $10^{-8}$. We have not studied the riddling and bubbling that can occur near the edge of the window.

### 9.2 A lattice of coupled maps

We now put $N=128$ maps on a ring with nearest-neighbour coupling,
$$x^{(i)}_{n+1}=(1-\epsilon)f\left(x^{(i)}_n\right)+\frac\epsilon2\left[f\left(x^{(i-1)}_n\right)+f\left(x^{(i+1)}_n\right)\right], \tag{40}$$
with $x^{(0)}\equiv x^{(N)}$, and compare with global (mean-field) coupling,
$$x^{(i)}_{n+1}=(1-\epsilon)f\left(x^{(i)}_n\right)+\frac\epsilon N\sum_{j=1}^Nf\left(x^{(j)}_n\right). \tag{41}$$
We measure synchronisation by $\sigma^2=\left\langle\left(x^{(i)}-\bar x\right)^2\right\rangle_{i,n}$, where $\bar x$ is the mean over the lattice at the same time, averaged over $500$ steps after $3000$ discarded steps.

**Global coupling.** Perturb the synchronised state $x^{(i)}=x$ by $\delta_i$ with $\sum_i\delta_i=0$ (the perturbations that change the differences).

1. Linearise Eq. (44): $\delta_i'=(1-\epsilon)f'(x)\delta_i+\dfrac\epsilon Nf'(x)\sum_j\delta_j$.
2. The sum vanishes by assumption: $\delta_i'=(1-\epsilon)f'(x)\,\delta_i$.
3. The transverse exponent is $\lambda_\perp=\lambda+\ln(1-\epsilon)$.
4. $\lambda_\perp<0\iff\epsilon>1-e^{-\lambda}$, which for $r=4$ ($\lambda=\ln2$) is $\epsilon>1-\tfrac12=\tfrac12$.

**Ring.** Take a perturbation of the form $\delta_j=\delta\,e^{ikj}$ with $k=2\pi m/N$, $m=1,\dots,N-1$.

5. Linearise Eq. (43): $\delta_j'=f'(x)\left[(1-\epsilon)\delta_j+\dfrac\epsilon2\left(\delta_{j-1}+\delta_{j+1}\right)\right]$.
6. Insert the mode: $\delta_{j\pm1}=e^{\pm ik}\delta_j$, so $\delta_{j-1}+\delta_{j+1}=2\cos k\,\delta_j$.
7. The multiplier of the mode is
$$\left[1-\epsilon\left(1-\cos k\right)\right]f'(x). \tag{42}$$
8. Synchronisation is stable if $\lambda+\ln\left|1-\epsilon(1-\cos k)\right|<0$ for every $k=2\pi m/N$, $m\ne0$. At $r=4$: $\left|1-\epsilon(1-\cos k)\right|<\tfrac12$ for all such $k$.

For a large ring the smallest $k=2\pi/N$ has $1-\cos k\approx k^2/2$, which for $N=128$ is $1.2\times10^{-3}$. Then $1-\epsilon(1-\cos k)\ge0.9988$ for every $\epsilon\in[0,1]$, which is larger than $\tfrac12$: the long-wavelength modes are barely damped by the coupling. So the prediction is that a large ring does not synchronise globally, for any $\epsilon$. For a small ring the prediction is different: for $N=4$ the allowed $k$ are $\tfrac\pi2,\pi,\tfrac{3\pi}2$ with $1-\cos k=1,2,1$, so the multipliers are $1-\epsilon$ and $1-2\epsilon$, and the condition $\left|1-\epsilon\right|<\tfrac12$ and $\left|1-2\epsilon\right|<\tfrac12$ gives $\tfrac12<\epsilon<\tfrac34$. We checked both statements by simulation (`tests/test_coupled.py`).

![Space-time diagrams of the ring](figures/coupled/cml_spacetime_grid.png)

*Figure 63. Space-time diagrams of the ring Eq. (43) with $N=128$, random start (seed 1), $r=3.8$ (top) and $r=4$ (bottom), $\epsilon=0.05,0.2,0.4,0.6$ (left to right). Site $i$ runs horizontally, time $n$ downwards (100 steps after 3000 discarded), grey scale is $x$ from $0$ (white) to $1$ (black). At $r=3.8$ the lattice becomes more regular with larger $\epsilon$ and for $\epsilon=0.6$ shows an alternating pattern from site to site; at $r=4$ irregular domains remain for all four values. We did not analyse these patterns further. Script: `experiments/18_coupled_map_lattice.py`.*

![Synchronisation measure against coupling](figures/coupled/cml_sigma_vs_eps.png)

*Figure 64. $\sigma^2$ against $\epsilon$ for the global and the ring lattice at $r=3.8$ and $r=4$, $N=128$, $101$ values of $\epsilon$ (values below $10^{-34}$ are plotted at that floor). The dotted line is $\epsilon=\tfrac12$. Script: `experiments/18_coupled_map_lattice.py`.*

The simulations agree with the predictions. For global coupling at $r=4$ we find $\sigma^2\ge1.8\times10^{-3}$ for all $\epsilon<0.45$ on the grid, and $\sigma^2\le1.6\times10^{-32}$ (synchronised to rounding level) for all $\epsilon>0.55$. For the ring at $r=4$, $\sigma^2$ stays at or above $0.043$ for every $\epsilon>0$ on the grid. The two thresholds in the script are asserted. This chapter gave a quantitative synchronisation criterion in terms of $\lambda$; the next uses the multiplier $f'$ in the opposite direction, to stabilise an unstable orbit.

## 10. Controlling chaos

Can a small, well-chosen push turn chaotic motion into a stable periodic one? We use the logistic map and two schemes.

### 10.1 OGY-type parametric control

The unstable fixed point of the logistic map is $x^\ast=1-\tfrac1{r_0}$ with multiplier $F'(x^\ast)=2-r_0$ (Section 3.2). At $r_0=3.9$ we have $x^\ast=0.7436$ and $F'(x^\ast)=-1.9$, so the point is unstable and repels. Idea: wait until the chaotic orbit comes near $x^\ast$, and then change the parameter slightly, $r_n=r_0+\delta r_n$, so that the next iterate lands on $x^\ast$.

1. Linearise $x_{n+1}=F(x_n,r_n)$ about $(x^\ast,r_0)$: $x_{n+1}-x^\ast\approx\dfrac{\partial F}{\partial x}\left(x_n-x^\ast\right)+\dfrac{\partial F}{\partial r}\,\delta r_n$.
2. The partial derivatives at $(x^\ast,r_0)$ are $\dfrac{\partial F}{\partial x}=r_0(1-2x^\ast)=2-r_0$ and $\dfrac{\partial F}{\partial r}=x^\ast(1-x^\ast)$.
3. Demand $x_{n+1}-x^\ast=0$: $(2-r_0)\left(x_n-x^\ast\right)+x^\ast(1-x^\ast)\,\delta r_n=0$.
4. Solve for $\delta r_n$:
$$\delta r_n=-\frac{2-r_0}{x^\ast(1-x^\ast)}\left(x_n-x^\ast\right). \tag{43}$$
At $r_0=3.9$ the coefficient is $+9.97$.

The rule is applied only when $\left|x_n-x^\ast\right|<\eta$ (the linearisation is only valid close to $x^\ast$), and $\left|\delta r_n\right|$ is clipped at $\delta r_{\max}$. We use $\eta=0.02$ and $\delta r_{\max}=0.1$ and start $1000$ orbits from uniformly random $x_0$ (seed 1). By Eq. (46) the unclipped $\delta r$ at $\left|x_n-x^\ast\right|=\eta$ would be $0.199$, so the clip is active near the edge of the window; it is the largest error that can be corrected in one step that is limited, by about $0.1\times x^\ast(1-x^\ast)/\left|2-r_0\right|\approx0.010$.

All $1000$ orbits are captured within $5000$ steps. The capture time (the first step after which the orbit stays within $10^{-8}$ of $x^\ast$) has mean $75.3$, median $52$ and maximum $600$ steps. After capture $\left|x_n-x^\ast\right|<10^{-8}$ for every orbit, and the applied $\left|\delta r\right|$ never exceeds $\delta r_{\max}=0.1$ (both asserted in the script). After capture the error shrinks quadratically, as expected: the linear term of the error vanishes by construction and what is left is the second-order term from the curvature of $F$ (`tests/test_control.py`).

![OGY control time series](figures/control/ogy_timeseries.png)

*Figure 65. OGY control of the logistic map, $r_0=3.9$, $\eta=0.02$, $\delta r_{\max}=0.1$, for a start with the median capture time. Top: $x_n$ (the dotted line is $x^\ast$, the dashed vertical line marks capture). Bottom: the parameter change $\delta r_n$, zero until the orbit enters the window. Script: `experiments/19_control_ogy.py`.*

![OGY capture times](figures/control/ogy_capture_time_hist.png)

*Figure 66. Left: histogram of the capture times of the $1000$ orbits. Right: mean capture time against $\eta$ (log-log) with the line $\propto1/\eta$ (dotted). Script: `experiments/19_control_ogy.py`.*

**Scaling with the window.** The probability per step that the chaotic orbit enters a window of width $2\eta$ around $x^\ast$ is proportional to $\eta$, so the mean waiting time is expected to be proportional to $1/\eta$ (a heuristic argument). Numerically the mean capture time is $149.6$ for $\eta=0.01$ and $75.3$ for $\eta=0.02$, a ratio $1.99$. For $\eta=0.04$ the mean is $70.9$, no better than at $\eta=0.02$: once the window is wider than the range in which the clipped control can correct the error, widening it does not help. We state this as an observation; we did not study it further.

### 10.2 Threshold (limiter) control

A different scheme caps the orbit at a threshold $C$:
$$x_{n+1}=\min\left\{f(x_n),\,C\right\},\qquad r=4. \tag{44}$$
This is the simplest form of threshold (limiter) control, in which the dynamical range is limited by a threshold. The idea is described by Corron, Pethel and Hopper, *Phys. Rev. Lett.* **84**, 3835–3838 (2000), and its experimental realisation by thresholding by Murali and Sinha, *Phys. Rev. E* **68**, 016210 (2003). We cite them for the idea and make no comparison with their results.

**Why $C<\tfrac34$ gives a fixed point.** The point $x=C$ is a fixed point of Eq. (47) if $f(C)\ge C$, because then $\min\{f(C),C\}=C$.

1. $f(C)>C\iff4C(1-C)>C$.
2. Divide by $C>0$: $4(1-C)>1$.
3. Solve: $C<\tfrac34$ $(=1-\tfrac1r$ at $r=4)$.

For $C<\tfrac34$ the cap is hit again at every step, and near $x=C$ the map is flat (the output is the constant $C$), so the multiplier is $0$: the fixed point is superstable in the sense of Section 2.4. We checked that on a grid of $1500$ values of $C\in[0.01,0.99]$ every threshold with $C<0.745$ ends on the fixed point $x=C$ (spread over the last $200$ iterates below $10^{-12}$), and that $f(C)>C$ holds exactly for $C<\tfrac34$ on this grid.

![Threshold control bifurcation diagram](figures/control/threshold_bifurcation.png)

*Figure 67. Long-time values of $x$ against the threshold $C$ at $r=4$ ($1500$ values of $C$, $1000$ iterates discarded, $200$ plotted, $x_0=0.3$). The orange line is the fixed point $x=C$ for $C<\tfrac34$ (dotted vertical line). Just above $\tfrac34$ the orbit takes two values; it spreads out over a wide range of $x$ for $C$ above about $0.9$. Script: `experiments/20_control_threshold.py`.*

![Threshold control time series](figures/control/threshold_timeseries.png)

*Figure 68. Orbits of Eq. (47) with $x_0=0.3$ for $C=0.7$ (fixed point at $0.7$), $C=0.85$ and $C=1$ (no cap, the chaotic logistic map). Script: `experiments/20_control_threshold.py`.*

We did not prove that every orbit reaches the fixed point for $C<\tfrac34$, only checked it on the grid above for one starting point. The diagram also shows that control by a cap works only for $C<\tfrac34$ and, in the range just above it, replaces chaos by a period-2 orbit. The optional delayed-feedback scheme of the plan is not implemented.

## 11. Hamiltonian chaos, planar flows and the complex plane

How the earlier pictures connect to other settings: the complex plane, area-preserving maps, planar flows and a driven oscillator.

### 11.1 The Mandelbrot connection

The map $z_{n+1}=z_n^2+c$ is conjugate to the logistic map. Substitute $z=r\left(\tfrac12-x\right)$, that is $x=\tfrac12-\dfrac zr$.

1. $x(1-x)=\left(\tfrac12-\dfrac zr\right)\left(\tfrac12+\dfrac zr\right)=\tfrac14-\dfrac{z^2}{r^2}$.
2. $x_{n+1}=rx_n(1-x_n)=r\left(\tfrac14-\dfrac{z_n^2}{r^2}\right)=\dfrac r4-\dfrac{z_n^2}{r}$.
3. $z_{n+1}=r\left(\tfrac12-x_{n+1}\right)=\dfrac r2-r\left(\dfrac r4-\dfrac{z_n^2}{r}\right)=\dfrac r2-\dfrac{r^2}4+z_n^2$.
4. So $z_{n+1}=z_n^2+c$ with
$$c=\frac r2-\frac{r^2}{4}. \tag{45}$$

We confirmed these steps with sympy and checked numerically that a logistic orbit maps point by point onto an orbit of $z\to z^2+c$ (`tests/test_complexmaps.py`). The special values of $r$ of Chapter 3 map to:

| $r$ | meaning | $c(r)$ |
|---|---|---|
| $1$ | transcritical bifurcation | $\tfrac14$ |
| $3$ | first period doubling | $-\tfrac34$ |
| $1+\sqrt6$ | second period doubling | $-\tfrac54$ |
| $1+\sqrt8$ | onset of the period-3 window | $-\tfrac74$ |
| $4$ | full chaos | $-2$ |
| $3.5699457$ | accumulation point (ours, Section 3.5) | $-1.4012$ |

For instance $r=1+\sqrt8$: $c=\dfrac{1+\sqrt8}{2}-\dfrac{(1+\sqrt8)^2}{4}=\dfrac{2+2\sqrt8-9-2\sqrt8}{4}=-\dfrac74$, using $(1+\sqrt8)^2=9+2\sqrt8$. The first five values are asserted in the tests and printed by the script.

We compute the escape time of $z_0=0$ under $z\to z^2+c$ for every $c$ on a $1600\times1000$ grid (vectorised, at most $600$ iterations, escape when $|z|>2$); the points that never escape form the Mandelbrot set. Below it, on the same horizontal axis, we plot the bifurcation diagram of the logistic map in the coordinates $(c,z)$, with $z=r\left(\tfrac12-x\right)$ and $c$ from Eq. (45).

![Mandelbrot set and bifurcation diagram](figures/complex/mandelbrot_with_bifurcation.png)

*Figure 69. Top: escape time (log scale, black is inside the set) of $z\to z^2+c$ for $c$ near the real axis. Bottom: attractor of the logistic map in the coordinates $z=r(\tfrac12-x)$ against $c=\tfrac r2-\tfrac{r^2}{4}$, $r\in[1,4]$, $12{,}000$ values, $3000$ transient and $400$ plotted iterations. The vertical dotted lines mark the five values of the table. The cardioid of the Mandelbrot set ends at $c=\tfrac14$, where the single fixed-point branch begins; the period-2 disc spans $-\tfrac54<c<-\tfrac34$, the range of the period-2 branch; and the small copy of the set on the real axis near $c=-\tfrac74$ lies at the period-3 window. Script: `experiments/29_mandelbrot_connection.py`.*

So the period-doubling bulbs along the real axis of the Mandelbrot set are the period-doubling cascade of Section 3.3, read in different coordinates.

### 11.2 The standard map

The dissipative maps above contract area. The Chirikov standard map is a Hamiltonian system,
$$p_{n+1}=p_n+K\sin\theta_n,\qquad\theta_{n+1}=\theta_n+p_{n+1}\pmod{2\pi}. \tag{46}$$
Its Jacobian follows from $\partial p'/\partial\theta=K\cos\theta$, $\partial p'/\partial p=1$, $\partial\theta'/\partial\theta=1+K\cos\theta$, $\partial\theta'/\partial p=1$:
$$J=\begin{pmatrix}1+K\cos\theta&1\\K\cos\theta&1\end{pmatrix},\qquad\det J=(1+K\cos\theta)\cdot1-1\cdot K\cos\theta=1.$$
The map preserves area at every point, so there are no attractors, and the two Lyapunov exponents sum to zero. This is the contrast with the Hénon map of Section 7.1, where $\det J=-b$. The tests check $\det J=1$ to $10^{-14}$ at several points and the sum of the exponents to $10^{-8}$.

![Phase portraits of the standard map](figures/maps2d/standard_map_portraits.png)

*Figure 70. Phase portraits of Eq. (46), $K=0.5,\,0.9716,\,1.5,\,2.5,\,6$ (left to right). Each panel shows $400$ orbits of $1000$ iterations started on a $20\times20$ grid of $(\theta,p)$. For $K=0.5$ the orbits lie on smooth invariant curves with a chain of islands; for larger $K$ a chaotic sea (scattered points) grows and the islands shrink, and at $K=6$ almost all of the square is chaotic. Script: `experiments/23_standard_map.py`.*

**The last invariant curve.** For small $K$ most orbits lie on invariant curves that confine $p$ (this is the content of the KAM theorem, which we state qualitatively and do not prove). The last such curve to break is the one with the golden-mean rotation number, and its critical value is quoted in the literature as $K_c\approx0.9716$. We test this: we start an orbit at $\theta=0$, $p=2\pi\cdot\tfrac{\sqrt5-1}2$ and record the largest $\left|p-p_0\right|$. While the curve exists the orbit stays confined (the largest excursion stays below about $2$ for $K\le0.99$ in our runs), and after it breaks the orbit eventually leaves. The smallest $K$ on a grid of step $0.0005$ at which the excursion exceeds $3$ is $0.9925$ for $2\times10^5$ iterations and $0.9815$ for $2\times10^6$. This is an upper-bound estimate that decreases towards the literature value as the run is lengthened (a broken curve leaks slowly), consistent with $K_c=0.9716$, but we have not made it converge; we do not claim to have measured $K_c$.

**Lyapunov exponent.** We compute $\lambda_1$ with a tangent vector (and $\lambda_2=-\lambda_1$), averaged over $6$ random starting points for each of $400$ values of $K\in[0.05,10]$ ($2\times10^4$ iterations each).

![Lyapunov exponent of the standard map](figures/maps2d/standard_map_lyapunov.png)

*Figure 71. Mean largest Lyapunov exponent of the standard map against $K$ (average over $6$ random starts, which mixes regular and chaotic orbits for small $K$), and the large-$K$ approximation $\ln(K/2)$ (dashed). Script: `experiments/23_standard_map.py`.*

For large $K$ the exponent approaches $\ln(K/2)$, an approximate result that we do not derive: at $K=6$ we find $\lambda_1=1.13$ against $\ln3=1.10$, and at $K=10$, $1.618$ against $\ln5=1.609$.

### 11.3 The Hopf bifurcation and the Van der Pol oscillator

**Hopf normal form.** In polar coordinates $\dot r=\mu r-r^3$, $\dot\theta=\omega$. The radial equation is the supercritical pitchfork of Section 5.3, whose fixed points are $r=0$ and (for $\mu>0$) $r=\sqrt\mu$. With $f'(r)=\mu-3r^2$ we get $f'(0)=\mu$ and $f'(\sqrt\mu)=-2\mu$: for $\mu<0$ the origin is stable, for $\mu>0$ it is unstable and a stable circle of radius $\sqrt\mu$ appears, traversed at angular speed $\omega$. This is the *Hopf bifurcation*. We integrate the equivalent Cartesian system and confirm that orbits end on a circle of radius $\sqrt\mu$ to $10^{-6}$ for $\mu=0.25,0.5,1$ and decay to the origin for $\mu=-0.5$ (`tests/test_planar_hamiltonian.py`).

![Hopf portraits](figures/flows/hopf_portraits.png)

*Figure 72. Phase portraits of the Hopf normal form with $\omega=1$ for $\mu=-0.5,\,0,\,0.5$; ten starting points each. For $\mu=0.5$ the dashed circle is $r=\sqrt\mu$. Script: `experiments/25_hopf_van_der_pol.py`.*

**Van der Pol oscillator.** $\ddot x-\mu\left(1-x^2\right)\dot x+x=0$ has negative damping for $\left|x\right|<1$ and positive damping for $\left|x\right|>1$. For small $\mu$ the limit cycle is nearly a circle of amplitude $2$ (quoted); at $\mu=0.1$ we find a maximum $\left|x\right|$ of $2.0001$, $0.01\%$ from $2$ (the script asserts $2\%$).

![Van der Pol limit cycle](figures/flows/vdp_limit_cycle.png)

*Figure 73. Van der Pol oscillator at $\mu=0.1$: orbits started inside and outside approach the same limit cycle (black, late-time orbit). Script: `experiments/25_hopf_van_der_pol.py`.*

For large $\mu$ the motion consists of slow drifts and fast jumps (relaxation oscillations), and the period is quoted as $T\approx(3-2\ln2)\,\mu$ at leading order.

![Van der Pol relaxation oscillations](figures/flows/vdp_relaxation.png)

*Figure 74. Van der Pol oscillator at $\mu=10$: $x(t)$ (left) and the phase plane (right). Script: `experiments/25_hopf_van_der_pol.py`.*

We measured the period from the upward zero crossings. A check of agreement within $10\%$ at $\mu=10$ **fails**: we find $T=19.08$ against $(3-2\ln2)\mu=16.14$, which is $18.2\%$ above. The discrepancy decreases as $\mu$ grows: $7.5\%$ at $\mu=20$, $3.0\%$ at $\mu=40$ and $1.2\%$ at $\mu=80$, so the formula is the correct large-$\mu$ limit and $\mu=10$ is not yet large enough. We do not know the form of the correction. The test asserts this convergence (`tests/test_planar_hamiltonian.py`).

**Poincaré-Bendixson.** For a bounded autonomous flow in the plane, trajectories can approach a fixed point or a closed orbit but cannot be chaotic (the Poincaré-Bendixson theorem, quoted without proof). This is why Section 6 needs three dimensions.

### 11.4 The driven double well

Add a periodic force to the double well of Section 4.4,
$$\ddot x+\delta\dot x-x+x^3=\gamma\cos\omega t. \tag{47}$$
With $\gamma=0$ and no driving this is a damped particle in the potential $V=-\tfrac12x^2+\tfrac14x^4$ of Figure 32. If friction dominates, so that $\left|\ddot x\right|\ll\delta\left|\dot x\right|$, the inertial term can be dropped and Eq. (47) with $\gamma=0$ becomes $\delta\dot x=x-x^3$, the overdamped flow of Eq. (26) with friction coefficient $b=\delta$.

**Energy.** Let $E=\tfrac12\dot x^2+V(x)$. For $\gamma=0$,

1. $\dot E=\dot x\ddot x+V'(x)\dot x$.
2. Substitute $\ddot x=-\delta\dot x-V'(x)$ (Eq. (47) with $\gamma=0$, since $V'=-x+x^3$): $\dot E=\dot x\left(-\delta\dot x-V'\right)+V'\dot x$.
3. The terms in $V'$ cancel: $\dot E=-\delta\dot x^2\le0$.

We verify it numerically through the integrated form $E(0)-E(T)=\delta\int_0^T\dot x^2\,dt$ for $T=60$, $\delta=0.3$: the two sides are $0.37002499$ and $0.37002500$ (the script asserts agreement to $10^{-6}$).

**Why chaos is possible.** Equation (44) is a two-dimensional system that depends explicitly on time. Introducing $\phi=\omega t$ turns it into the autonomous three-dimensional system $\dot x=v$, $\dot v=-\delta v+x-x^3+\gamma\cos\phi$, $\dot\phi=\omega$, which has $N=3$, in line with the requirement of Section 1.

We fix $\delta=0.3$, $\omega=1.2$ and scan $\gamma\in[0.2,0.6]$ over $400$ values. For each $\gamma$ we integrate $300$ driving periods with a fourth-order Runge-Kutta scheme ($400$ steps per period), discard the first $100$, and record $x$ at the stroboscopic times $t=2\pi k/\omega$ (the Poincaré section of the non-autonomous system).

![Duffing bifurcation diagram](figures/flows/duffing_bifurcation.png)

*Figure 75. Stroboscopic values of $x$ against $\gamma$ for Eq. (47), $\delta=0.3$, $\omega=1.2$, $x_0=1$, $\dot x_0=0$. Reading the figure: one value (period-one response) for small $\gamma$, a period doubling at about $\gamma\approx0.265$ and another at about $0.287$, bands of many values from about $\gamma\approx0.30$, periodic windows at about $0.343$ to $0.378$ and $0.505$ to $0.54$. These $\gamma$ values are read off the figure and are approximate. Script: `experiments/24_duffing.py`.*

We flag a value of $\gamma$ as aperiodic if its $200$ stroboscopic samples take more than $16$ distinct values (rounded to $10^{-5}$). This flags $251$ of the $400$ values and the widest flagged range is $0.411\le\gamma\le0.477$. The criterion cannot tell chaos from a very long transient, and we have not computed a Lyapunov exponent for this system. We take the stroboscopic section at the centre of the widest range, $\gamma=0.4436$.

![Duffing trajectories](figures/flows/duffing_trajectory.png)

*Figure 76. $x(t)$ for $\gamma=0$ (damped, the orbit settles in one well) and $\gamma=0.4436$ (driven, irregular motion between the wells), $x_0=0.1$, $\dot x_0=0.5$. Script: `experiments/24_duffing.py`.*

![Stroboscopic Poincaré section](figures/flows/duffing_poincare.png)

*Figure 77. Stroboscopic Poincaré section of Eq. (47) at $\gamma=0.4436$: $8000$ points $(x,\dot x)$ at the times $t=2\pi k/\omega$. The points lie on a folded set made of several close, nearly parallel strands. A folded set with this layered structure is what a strange attractor looks like; we did not measure its dimension. Script: `experiments/24_duffing.py`.*

The same ingredients showed up in four settings: stretching and folding with $\lambda>0$, area preservation without attractors, the Hopf mechanism for oscillation, and chaos in a driven system that is three-dimensional in disguise.

## 12. Measuring and predicting chaos

What can be learned about a chaotic system when only one signal is recorded, and how far ahead it can be predicted. The tools are those of Chapters 3 and 6 (Lyapunov exponents, attractors), now estimated from data.

### 12.1 Analysis of a single time series

We record only $x(t)$ of the Lorenz system ($\sigma=10$, $\beta=\tfrac83$, $\rho=28$) at spacing $\Delta t=0.01$ for $2000$ time units after a transient ($2\times10^5$ samples). As a periodic comparison we use $x(t)$ of the Rössler system at $c=2.5$, a limit cycle (Figure 46).

**Autocorrelation and spectrum.** For a periodic signal the autocorrelation oscillates without decay and the power spectrum is a set of sharp lines; for a chaotic signal the autocorrelation decays and the spectrum is broadband.

![Autocorrelation and spectrum](figures/data/autocorr_spectrum.png)

*Figure 78. Left: autocorrelation of $x(t)$ for Lorenz (blue, decays to near zero within about $2$ time units) and for the periodic Rössler signal (orange, oscillates). Right: power spectra (periodogram with a Hann window); the Lorenz spectrum is broadband and the Rössler spectrum consists of lines at a fundamental and its harmonics. Script: `experiments/26_time_series_analysis.py`.*

**Delay embedding.** From the scalar series we build vectors $\mathbf y_i=\left(x_i,\,x_{i+\tau},\,x_{i+2\tau}\right)$ (delay coordinates; the theorem that justifies this is Takens' theorem, which we quote without proof). The delay $\tau$ is chosen at the first minimum of the average mutual information $I(\tau)=\sum p_{ab}\ln\dfrac{p_{ab}}{p_ap_b}$ between $x_i$ and $x_{i+\tau}$, estimated from a $32\times32$ histogram (Fraser and Swinney, *Phys. Rev. A* **33**, 1134 (1986)). We smooth $I(\tau)$ over $5$ lags before looking for the minimum, because histogram noise creates small spurious minima. For Lorenz we find $\tau=17$ samples ($0.17$ time units).

![Delay reconstruction](figures/data/lorenz_embedding.png)

*Figure 79. Left: the true Lorenz attractor $(x,y,z)$. Right: the attractor reconstructed from $x(t)$ alone with delays $\tau=0.17$ and $2\tau$ (first $6000$ samples of each). The reconstruction has the same two-lobed structure. Script: `experiments/26_time_series_analysis.py`.*

**Embedding dimension.** The false-nearest-neighbour method (Kennel, Brown and Abarbanel, *Phys. Rev. A* **45**, 3403 (1992)) increases the dimension $d$ until the nearest neighbours of a point no longer separate when a coordinate is added. A neighbour is false if the extra coordinate separates the pair by more than $15$ times their distance, or if their distance in dimension $d+1$ exceeds $2$ times the data scale (the standard deviation of $x$). We use $5000$ reference points and skip neighbours within $\tau$ samples in time.

![False nearest neighbours](figures/data/fnn_vs_dimension.png)

*Figure 80. Percentage of false nearest neighbours against embedding dimension for Lorenz $x(t)$: $100\%$ for $d=1$, $8.2\%$ for $d=2$ and $0$ for every $d$ from $3$ to $7$. Script: `experiments/26_time_series_analysis.py`.*

**Correlation dimension.** The correlation sum $C(\ell)=\dfrac{2}{M(M-1)}\#\left\{i<j:\left\|\mathbf y_i-\mathbf y_j\right\|<\ell\right\}$ scales as $C\propto\ell^{D_2}$ for small $\ell$ (Grassberger and Procaccia, *Phys. Rev. Lett.* **50**, 346 (1983)). We take every $20$th embedded point ($10^4$ points, to avoid pairs that are close only in time) and fit the slope of $\ln C$ against $\ln\ell$ over $0.015$ to $0.07$ of the data scale, the range where the local slope is flat (the range was chosen by inspecting Figure 81). We find $D_2=2.084$ for Lorenz, to be compared with the literature value $\approx2.05$, a difference of $0.034$ (the script asserts $0.15$). For the Hénon attractor of Section 7.1 we find $D_2=1.211$ (fit range $0.004$ to $0.03$), against the literature value of about $1.2$. These values depend on the chosen scaling range.

![Correlation dimension](figures/data/correlation_dimension.png)

*Figure 81. Left: correlation sums of the Lorenz (reconstructed) and Hénon attractors. Right: local slope of $\ln C$ against $\ln\ell$ for Lorenz, with the fit range shaded and the literature value $2.05$ (dotted). Script: `experiments/26_time_series_analysis.py`.*

**Largest Lyapunov exponent from data.** Following Rosenstein, Collins and De Luca (*Physica D* **65**, 117 (1993)) we find for each of $3000$ reference points its nearest neighbour in the embedded space (at least $200$ samples away in time) and follow the pair: the mean of $\ln\left\|\mathbf y_{i+k}-\mathbf y_{j+k}\right\|$ against $k\,\Delta t$ rises linearly with slope $\lambda_1$ until the separation saturates.

![Divergence of neighbouring points](figures/data/rosenstein_divergence.png)

*Figure 82. Mean log-separation of nearest-neighbour pairs against time for Lorenz $x(t)$, with the linear fit over $0.3\le t\le2.5$ (slope $0.933$). Script: `experiments/26_time_series_analysis.py`.*

The slope over $0.3\le t\le2.5$ is $0.933$, which is $2.6\%$ from our Benettin value $0.9095$ (Section 6.3). The result depends on the fit window: over $0.2$ to $2.0$ the slope is $1.036$ and over $0.5$ to $3.0$ it is $0.867$. We fixed the window $0.3$ to $2.5$ in advance after looking at the curve, so the agreement should be read as agreement within about $5$ to $14\%$, not as a precise measurement. The script asserts $20\%$.

**The 0-1 test.** For a scalar series $\phi_j$ and a frequency $c$ define the translation variables $p_c(n)=\sum_{j=1}^n\phi_j\cos jc$ and $q_c(n)=\sum_{j=1}^n\phi_j\sin jc$. Their mean square displacement $M_c(n)=\left\langle\left[p_c(j+n)-p_c(j)\right]^2+\left[q_c(j+n)-q_c(j)\right]^2\right\rangle_j$ grows linearly in $n$ for chaotic data and stays bounded for regular data. We follow the algorithm of Gottwald and Melbourne (original test: *Proc. R. Soc. Lond. A* **460**, 603–611 (2004); implementation: *SIAM J. Appl. Dyn. Syst.* **8**(1), 129–145 (2009)): for $n\le N/10$ the oscillation-corrected $D_c(n)=M_c(n)-\left(\bar\phi\right)^2\dfrac{1-\cos nc}{1-\cos c}$; $K_c$ is the linear correlation coefficient between $n$ and $D_c(n)$; $100$ values of $c$ are drawn uniformly from $(\pi/5,4\pi/5)$; and $K$ is the median of $K_c$. $K\approx0$ indicates regular and $K\approx1$ chaotic dynamics. We read this algorithm from the authors' 2009 paper; we did not compare our code with their reference implementation.

For logistic-map series of $N=2000$ points after $3000$ discarded iterates we find $K=-0.005$ at $r=3.5$ (periodic) and $K=0.998$ at $r=3.9$ (chaotic). On a grid of $200$ values of $r\in[3.5,4]$, "$K>0.5$" agrees with "$\lambda>0$" (Section 3.7) at $95.5\%$ of the values; we did not examine the disagreements, which are expected near the edges of periodic windows where chaos is weak.

![0-1 test](figures/data/zero_one_test.png)

*Figure 83. The $K$ statistic of the 0-1 test against $r$ for logistic series of $2000$ points (dots) and the indicator of a positive Lyapunov exponent (grey). Script: `experiments/26_time_series_analysis.py`.*

### 12.2 The predictability horizon

If two nearby states separate as $\delta(t)\approx\delta_0e^{\lambda_1t}$, the time to reach a separation $f\Delta$, where $\Delta$ is the size of the attractor, is $\delta_0e^{\lambda_1T}=f\Delta$, that is
$$T_{\rm pred}\approx\frac1{\lambda_1}\ln\frac{f\Delta}{\delta_0}. \tag{48}$$
We test this with ensembles of $1000$ Lorenz trajectories started uniformly in a ball of radius $\delta_0$ about a point on the attractor, for $\delta_0=10^{-3},10^{-6},10^{-9},10^{-12}$. The trajectories are integrated together with fourth-order Runge-Kutta ($dt=0.005$). The spread is the RMS distance of the members from the ensemble mean; $\Delta=14.76$ is the RMS distance of the attractor points from their mean, and we take $f=\tfrac12$.

![Ensemble spread](figures/flows/ensemble_spread.png)

*Figure 84. RMS spread of the four Lorenz ensembles against time (log scale); the dotted line is $f\Delta=7.38$. Script: `experiments/27_predictability_horizon.py`.*

The times at which the spread reaches $7.38$ are $T_{\rm pred}=12.1,\,19.0,\,26.6,\,32.8$ for $\delta_0=10^{-3},\dots,10^{-12}$. A straight-line fit of $T_{\rm pred}$ against $\ln(1/\delta_0)$ has slope $1.009$, against $1/\lambda_1=1.100$ for our Benettin value $0.9095$; the two differ by $8.2\%$ (the script asserts $20\%$). The point for $\delta_0=10^{-3}$ lies below the line, because that ensemble leaves the linear regime early.

![Predictability horizon](figures/flows/predictability_vs_log_error.png)

*Figure 85. $T_{\rm pred}$ against $\ln(1/\delta_0)$ with the fitted line (dashed) and the line of slope $1/\lambda_1$ (dotted). Script: `experiments/27_predictability_horizon.py`.*

The consequence is that reducing the initial error by a factor of $10^6$ extends the horizon by only $\ln\left(10^6\right)/\lambda_1=15.2$ time units according to Eq. (48), and by $13.9$ according to our fit; the factor $\ln\left(10^6\right)=13.8$ is the number of e-foldings of the separation that a factor $10^6$ in $\delta_0$ allows. Better measurements buy a fixed, small, extra time, not a qualitative improvement. The chapter showed that the exponent that appears in Chapter 6 can be recovered from a single recorded signal and that it also limits prediction.

## 13. Randomness and chaos

How the bits produced by a chaotic map compare with random bits. **This is an educational comparison. Chaotic maps iterated in floating point are not a secure random number generator, and passing the simple tests below says nothing about security.**

The first scripts of the project seeded the maps from `os.urandom` and `random.random()`; here we use the maps themselves. From an orbit of a map we form the bit $b_n=1$ if $x_n>\tfrac12$ and $0$ otherwise. We implemented five simple tests ourselves (SciPy is used only for the normal and $\chi^2$ tail probabilities):

- the *frequency (monobit) test*: $z=\left|\sum_n(2b_n-1)\right|/\sqrt n$ and $p=\mathrm{erfc}\left(z/\sqrt2\right)$;
- the *runs test*: the number of runs of equal bits against its mean $1+2n_0n_1/n$ and variance under independence;
- the *serial correlation* between $b_i$ and $b_{i+k}$ for $k=1,\dots,10$, with $z=r\sqrt{n-k}$ (we report the smallest $p$ and its lag);
- the *$\chi^2$ test* of the frequencies of the $256$ values of non-overlapping $8$-bit blocks ($255$ degrees of freedom).

A stream is flagged if any $p<10^{-3}$. We compare $10^6$ bits from the logistic map at $r=4$ (float64, seed $1$), the tent map at $\mu=2$ and $\mu=1.99$ (same seed), Python's `random.Random(1)`, and `os.urandom` as the reference stream.

![Test results](figures/rng/test_results_table.png)

*Figure 86. $p$-values of the tests for $10^6$ bits from each stream (green: $p\ge10^{-3}$, red: $p<10^{-3}$). The `os.urandom` row changes at every run; the others are deterministic. Script: `experiments/30_chaotic_bits.py`.*

| stream | monobit | runs | serial (smallest, lag) | $\chi^2$ (8-bit blocks) | result |
|---|---|---|---|---|---|
| logistic $r=4$ | 0.672 | 0.416 | 0.0975 (5) | 0.181 | all pass |
| tent $\mu=2$ | 0 | 0 | 1 (constant) | 0 | fails |
| tent $\mu=1.99$ | $1.4\times10^{-180}$ | $3.5\times10^{-126}$ | $3.4\times10^{-126}$ (1) | 0 | fails |
| `random.Random(1)` | 0.9 | 0.415 | 0.288 (5) | 0.0605 | all pass |
| `os.urandom` (one run) | 0.799 | 0.505 | 0.104 (4) | 0.859 | all pass |

![Serial correlation of the streams](figures/rng/autocorrelation.png)

*Figure 87. Serial correlation of each bit stream at lags $1$ to $50$; the grey band is $\pm3.3/\sqrt n$. Constant streams are not drawn. Script: `experiments/30_chaotic_bits.py`.*

**Failure modes.**

- The tent map at $\mu=2$ collapses to $0$ in floating point (Section 2.3). For this seed the collapse happens within the $1000$ discarded iterations, so all $10^6$ bits are zero.
- The tent map at $\mu=1.99$ does not collapse and is chaotic ($\lambda=\ln1.99>0$), yet its bit stream fails all four tests. Its orbit lives in $\left[1-\tfrac\mu2,1\right]$ with a non-uniform density (Figure 27), so the bit $x_n>\tfrac12$ is biased and correlated with the previous bit. Chaos does not guarantee unbiased bits.
- Finite precision forces eventual periodicity: a deterministic map on a finite set of numbers must eventually repeat. For the logistic map at $r=4$ in float32 from $x_0=0.3$ we find a pre-period of $224$ and a period of $4344$ iterations (Brent's cycle detection). We did not measure the period in float64, where it is much longer.

The logistic stream at $r=4$ passes these simple tests for $10^6$ bits. This is consistent with the symmetry of its invariant density (Section 8.2) but is no evidence that the stream is unpredictable: its entire future is determined by one $53$-bit number $x_0$.

## 14. Discussion

All the systems studied here are chaotic for the same reason: nearby states are stretched apart exponentially (positive Lyapunov exponent) while the state space is bounded, so the dynamics must fold. The tent map does it with a straight line and a reflection, the logistic map with a parabola, the Hénon and cat maps in two dimensions, and the Lorenz flow produces a map of tent type when only the maxima of $z$ are recorded (Figure 43).

**Limits of the numerics.** Finite precision is not a small correction. For the doubling and tent maps at slope $2$ it replaces the chaotic orbit by one that falls to a fixed point after about $53$ iterations (Section 2.3). For chaotic flows, tolerances matter, and the Lyapunov exponents are finite-time estimates. Our Rössler $\lambda_1$ differs from the quoted value by $7.6\%$ and we do not know why.

**What remains.** Not done in this report: the box-counting dimension of the Hénon attractor, delayed-feedback control, a comparison of our coupled-map and control results with the literature, a second, independent check of our 0-1 test implementation against the authors' code, and a treatment of the coexistence of fixed points and chaos in the Lorenz system below $\rho_H$. No result for them is claimed here.

## 15. Reproducing the results

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
python -m chaos.cli figures --all      # regenerate every report figure
python -m chaos.cli figures --all --quick   # coarser grids, for a fast check (about 2 minutes)
python -m chaos.cli figures --only 04_bifurcation_diagram
```

The quick build writes its coarse results to the same paths as the full build, so it overwrites the committed figures in `figures/` and the tables in `docs/`. Restore them with `git checkout -- figures docs` before committing.

The Rössler scan caches its raw data in `cache/` (git-ignored), so later runs of that script are fast. On the development laptop (Windows, Python 3.11.9) the quick build of all scripts takes about $2$ minutes in a freshly created environment, with every script under $60$ s. The full build of all $33$ scripts took $528$ s with the Rössler data already cached. The first full run also computes the $1000$ Rössler integrations (the $120$-value quick scan alone takes $48$ s), so a first full build takes longer. All random numbers use `numpy.random.default_rng` with the seed stated in the caption, so a rebuild reproduces the committed figures exactly, with one exception: the `os.urandom` row of the tables in Section 13 changes at every run.

| Figures | Script |
|---|---|
| 1, 7, 8 | `experiments/01_tent_map.py` |
| 2, 3, 4, 5, 6 | `experiments/02_shift_map_precision.py` |
| 9, 10, 13 | `experiments/03_logistic_map.py` |
| 14, 16, 17, 18, 21 | `experiments/04_bifurcation_diagram.py` |
| 19 | `experiments/05_feigenbaum.py` |
| 11, 12 | `experiments/06_cobweb_and_windows.py` |
| 25, 26, 27 | `experiments/07_lyapunov_maps.py` |
| 29, 30, 31 | `experiments/08_flows_1d_stability.py` |
| 32, 35, 36, 38, 39 | `experiments/09_potentials_and_bifurcations_1d.py` |
| 33 | `experiments/10_numerical_methods.py` |
| 40, 41, 42, 43 | `experiments/11_lorenz.py` |
| 45, 46 | `experiments/12_rossler.py` |
| 47 | `experiments/13_lyapunov_flows.py` |
| 53, 54 | `experiments/14_universality_sine_map.py` |
| 20, 22, 23, 24 | `experiments/15_periodic_windows.py` |
| 55, 56 | `experiments/16_conjugacy_exact_r4.py` |
| 60, 61, 62 | `experiments/17_two_coupled_maps.py` |
| 63, 64 | `experiments/18_coupled_map_lattice.py` |
| 65, 66 | `experiments/19_control_ogy.py` |
| 67, 68 | `experiments/20_control_threshold.py` |
| 48, 49, 50 | `experiments/21_henon.py` |
| 51, 52 | `experiments/22_cat_map.py` |
| 70, 71 | `experiments/23_standard_map.py` |
| 75, 76, 77 | `experiments/24_duffing.py` |
| 72, 73, 74 | `experiments/25_hopf_van_der_pol.py` |
| 78, 79, 80, 81, 82, 83 | `experiments/26_time_series_analysis.py` |
| 84, 85 | `experiments/27_predictability_horizon.py` |
| 57, 58, 59 | `experiments/28_escape_cantor.py` |
| 69 | `experiments/29_mandelbrot_connection.py` |
| 86, 87 | `experiments/30_chaotic_bits.py` |
| 44 | `experiments/31_lorenz_rho.py` |
| 34, 37 | `experiments/32_rc_and_laser.py` |
| 28 | `experiments/33_sharkovskii.py` |
| 15 | original figure from the first draft (`figures/bifurcation/web_original.png`) |

## 16. Repository structure

```
chaos-dynamics/
├── README.md             this report
├── pyproject.toml
├── src/chaos/            maps, flows, bifurcation, stability, lyapunov, numerics,
│                         precision, intermittency, maps2d, coupled, control, hamiltonian, complexmaps, escape, delay, dimension,
│                         diagnostics, rng, lorenz_scan, plotting, cli
├── experiments/          one script per report section, writes to figures/
├── figures/              generated PNGs used in this report
├── docs/                 data tables written by the experiments
├── tests/                pytest
└── .github/workflows/    CI
```

## 17. References

- S. H. Strogatz, *Nonlinear Dynamics and Chaos: With Applications to Physics, Biology, Chemistry, and Engineering*.
- R. M. May, "Simple mathematical models with very complicated dynamics", *Nature* **261**, 459–467 (1976).
- M. J. Feigenbaum, "Quantitative universality for a class of nonlinear transformations", *J. Stat. Phys.* **19**, 25–52 (1978).
- E. N. Lorenz, "Deterministic nonperiodic flow", *J. Atmos. Sci.* **20**, 130–141 (1963).
- O. E. Rössler, "An equation for continuous chaos", *Phys. Lett. A* **57**, 397–398 (1976).
- E. Ott, *Chaos in Dynamical Systems*, 2nd ed., Cambridge University Press (2002).
- D. Singer, "Stable orbits and bifurcation of maps of the interval", *SIAM J. Appl. Math.* **35**, 260–267 (1978).
- A. M. Fraser and H. L. Swinney, "Independent coordinates for strange attractors from mutual information", *Phys. Rev. A* **33**, 1134 (1986).
- M. B. Kennel, R. Brown and H. D. I. Abarbanel, "Determining embedding dimension for phase-space reconstruction using a geometrical construction", *Phys. Rev. A* **45**, 3403 (1992).
- P. Grassberger and I. Procaccia, "Characterization of strange attractors", *Phys. Rev. Lett.* **50**, 346 (1983).
- M. T. Rosenstein, J. J. Collins and C. J. De Luca, "A practical method for calculating largest Lyapunov exponents from small data sets", *Physica D* **65**, 117 (1993).
- G. A. Gottwald and I. Melbourne, "A new test for chaos in deterministic systems", *Proc. R. Soc. Lond. A* **460**, 603–611 (2004); and "On the implementation of the 0-1 test for chaos", *SIAM J. Appl. Dyn. Syst.* **8**(1), 129–145 (2009).
- N. J. Corron, S. D. Pethel and B. A. Hopper, "Controlling chaos with simple limiters", *Phys. Rev. Lett.* **84**, 3835–3838 (2000).
- K. Murali and S. Sinha, "Experimental realization of chaos control by thresholding", *Phys. Rev. E* **68**, 016210 (2003).
- J. Sundnes, *Solving Ordinary Differential Equations in Python*, https://sundnes.github.io/solving_odes_in_python/ode_book.pdf
- IDC402 lecture series (2022), IISER Mohali.

## 18. Glossary

- **Orbit, trajectory:** the sequence of states (map) or the curve in phase space (flow) from one initial condition.
- **Fixed point:** a state that does not change, $F(x^\ast)=x^\ast$ or $f(x^\ast)=0$.
- **Periodic orbit, period-$p$ cycle:** an orbit that returns to its start after $p$ steps and not before.
- **Attractor:** a set that nearby orbits approach as time goes on.
- **Basin of attraction:** the set of initial conditions that approach a given attractor.
- **Transient:** the initial part of an orbit before it has settled onto the attractor.
- **Stability coefficient (multiplier):** $\lambda_p=\prod F'(x_i)$ over a cycle; the cycle is stable if $\left|\lambda_p\right|<1$.
- **Superstable:** a cycle with multiplier $0$, which contains a point where $F'=0$.
- **Bifurcation:** a qualitative change in the dynamics as a parameter is varied.
- **Transcritical bifurcation:** two fixed points pass through each other and exchange stability.
- **Saddle-node (tangent) bifurcation:** a pair of fixed points (or cycles) is created or destroyed.
- **Pitchfork bifurcation:** one fixed point becomes three (supercritical) or three become one (subcritical), with a symmetry $x\to-x$.
- **Period-doubling bifurcation:** a cycle of period $p$ is replaced by a cycle of period $2p$.
- **Hopf bifurcation:** a fixed point loses stability to a pair of complex eigenvalues crossing the imaginary axis, giving oscillations.
- **Normal form:** the simplest equation that shows a given bifurcation.
- **Hysteresis:** the state depends on the direction in which a parameter was varied.
- **Intermittency:** long, nearly regular (laminar) phases interrupted by bursts of irregular motion.
- **Poincaré section:** the points where a trajectory crosses a fixed surface; it turns a flow into a map.
- **Lyapunov exponent:** the average exponential rate at which nearby orbits separate.
- **Strange attractor:** an attractor on which the motion is chaotic.
- **Invariant density:** the long-time distribution of an orbit over the state space.
- **Conjugacy:** a change of variable that turns one map into another with the same dynamics.
- **Stretching and folding:** the mechanism that creates chaos in a bounded space.
- **Sensitive dependence on initial conditions:** nearby starting points separate exponentially fast.
- **Universality:** quantities such as the Feigenbaum ratios take the same values for a whole class of maps, not only for one formula.
- **Schwarzian derivative:** $Sf=f'''/f'-\tfrac32\left(f''/f'\right)^2$; a negative value is the condition used to limit a map to one stable cycle per critical point.
- **Sharkovskii ordering:** the ordering of the integers that says which cycle lengths a map must have once it has one of a given length.
- **Synchronisation:** coupled systems following the same trajectory; stable when the transverse Lyapunov exponent is negative.
- **Cantor set:** here, the set of starting points of the logistic map with $r>4$ that never leave $[0,1]$.
- **Area-preserving (Hamiltonian) map:** a map with Jacobian determinant $1$, which therefore has no attractors.
- **Delay embedding:** reconstructing a state space from one recorded signal using delayed copies of it.
- **Correlation dimension:** the exponent $D_2$ in $C(\ell)\propto\ell^{D_2}$ of the correlation sum of an attractor.
- **Predictability horizon:** the time after which an initial error has grown to a fixed fraction of the attractor size.

## 19. Acknowledgements

I thank Dr. Sudeshna Sinha (IISER Mohali) for supervising this project, and the IDC402 course (IISER Mohali, 2022) for the sequence of topics.

To cite: N. Gupta, *chaos-dynamics: maps, flows and chaos*, 2026.

© 2026 Nirbhik Gupta. All rights reserved.
