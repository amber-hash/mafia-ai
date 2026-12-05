# Case study - seed 222

True impostors: [1, 3]
Watching players 1 and 3

| round | alive | joint P(1) | joint P(3) | sum | per-player P(1) | per-player P(3) |
|---|---|---|---|---|---|---|
| 1 | 10 | 0.209 | 0.178 | 0.388 | 0.210 | 0.157 |
| 2 | 8 | 0.312 | 0.168 | 0.480 | 0.286 | 0.186 |
| 3 | 6 | 0.610 | 0.480 | 1.090 | 0.486 | 0.244 |
| 4 | 4 | 0.897 | 0.896 | 1.794 | 0.491 | 0.506 |

Eliminations:
  round 1: player 8 (night) revealed INNOCENT
  round 1: player 2 (vote) revealed INNOCENT
  round 2: player 5 (night) revealed INNOCENT
  round 2: player 10 (vote) revealed INNOCENT
  round 3: player 6 (night) revealed INNOCENT
  round 3: player 4 (vote) revealed INNOCENT
  round 4: player 0 (night) revealed INNOCENT
  round 4: player 9 (vote) revealed INNOCENT

At round 3 the joint agent holds players 1 and 3 at close to 0.5 each, summing to about 1.0: it has concluded that exactly one of them is an impostor without knowing which. The per-player agent reports similar numbers but cannot represent the relationship between them.

When the reveal arrives, the joint agent moves player 1 by +0.287; the per-player agent moves it by +0.005. The same evidence, a +0.283 difference in what each could do with it.
