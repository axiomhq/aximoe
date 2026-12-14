# The inner layers looped

Available since 2026-12-13 as `--loop-inner`; the published model `aximoe-261214` runs its two
inner layers twice (`loop_inner` 2). The model before it, `aximoe-261123`, runs each of its four
layers once.

## What it does

With `loop_inner` 2 the layers between the first and the last run twice in sequence with the
same weights: a pass runs the layers 1 2 3 2 3 4, six layer passes on four layers' weights, and
no parameter is added. `Student.stack` gives this order to every pass: the full pass in
training, and the cached pass and one-position steps of a rollout. Each place in the stack keeps
the keys and values of its own run. The count is part of `model.json` (`loop_inner`), so the
forecaster and the MCP server run a looped model as it was trained.

The loop is trained in after the main training. The trained model is loaded with
`--loop-inner 2` and trains 10 % more steps, 58,750 after 587,500, under its own training's
flags and optimiser: a new warm-up of 200 steps, the cosine decay to zero, the optimiser's state
started afresh. With the store and flags of the README's training command:

```bash
AXIMOE_PATCH=16 AXIMOE_SHIFT_TEACHER=$PWD/$S/shift16-313m \
python python/aximoe/train.py --store $S/teacher-313m \
    --load data/models/<trained run>/seed1 --loop-inner 2 --steps 58750 --save-every 25000 \
    --fast-pass on --spill-limit 1000000 \
    <the other flags of the trained run> \
    --save data/models/<trained run>-looped/seed1
```

`--fast-pass on` runs the rollout's one-position steps through the leaner pass, which follows the
stack; `--spill-limit 1000000` lets the compiler's autotuner time every kernel shape. With both a
looped model trains at 19.76 steps a second on an RTX 2080 Ti, batch 64, half precision (16.73 at
the default limit).

## Why after the main training and not from the start

The case in prose:
[How To Train Your Model: Loopy loop](https://blog.licenser.net/2026/12/how-to-train-your-model-loopy-loop/).

A looped training step costs about 1.5 plain ones. Trained from the start, the loop pays that in
every step; trained in afterwards, in the last tenth. Measured on BOOMLET with the channel tag
picked, paired per configuration, all against one plain run (Muon at scale 0.4, 587,500 steps,
rotary positions, seed 1, half precision, an RTX 2080 Ti):

| run (reference: plain, 587,500 steps)          | BOOMLET MASE (95 % paired interval) | BOOMLET CRPS (95 % paired interval) |        training time |
|:-----------------------------------------------|------------------------------------:|------------------------------------:|---------------------:|
| plain, 587,500 steps (reference)               |                              1.0000 |                              1.0000 |           6 h 16 min |
| plain, 58,750 steps more                       |           0.9989 (0.9962 to 1.0012) |           0.9990 (0.9968 to 1.0010) |  6 h 56 min (1.11 ×) |
| looped from the start, 587,500 steps           |           0.9976 (0.9955 to 0.9999) |           0.9961 (0.9939 to 0.9981) | 10 h 50 min (1.73 ×) |
| looped in 58,750 steps more (`--loop-inner 2`) |           0.9932 (0.9892 to 0.9965) |           0.9940 (0.9910 to 0.9967) |  7 h 08 min (1.14 ×) |

The run looped from the start trained without the leaner pass, at 15.1 steps a second; at the
19.76 steps a second the leaner pass gives a looped model now, it would take about 8 h 16 min,
1.32 times the plain run.

Trained in afterwards, the loop gains more for less: MASE 0.68 % lower against 0.24 % from the
start, at 1.14 times the plain run's training. The steps alone do not give the gain: 58,750 more
plain steps stay level with the start. Trained from the start, the looped run trailed its plain
twin at 100,000 and 300,000 steps (MASE +0.41 % and +0.10 %) and took its lead in the second half
of the training. A model that is already trained takes the loop in 52 minutes on an RTX 2080 Ti.

On a second seed (seed 0), the loop trained in afterwards against the same model trained the same
58,750 steps more without it: MASE 0.9977 (0.9956 to 0.9998), CRPS 0.9977 (0.9960 to 0.9995).

Forecasting costs the same in both cases, six layer passes in place of four: BOOMLET's forecasts
take 10 min 25 s against 7 min 40 s, 1.36 times (RTX 2080 Ti, 3 workers).

## Limits

- One seed of the run looped from the start; two of the loop trained in afterwards, 0.57 and
  0.23 % lower MASE than their plain continuations.
- The plain continuation matches steps, not compute: about 88,000 plain steps cost what 58,750
  looped ones do. Its 58,750 steps stay level with the start.
- The count is fixed by the training. The model trained in at two, run three or four times
  without more training, forecasts worse on held-out tiles: pinball 3.6 to 6.0 % higher at three,
  8.8 to 17.2 % at four. Trained in at four, half precision overflows at step 245; in single
  precision that run scored BOOMLET CRPS 0.9983 against the run trained in at two in half
  precision.
- GIFT-Eval Web was not scored for the loop trained in afterwards; the run looped from the start
  scored CRPS 2.77 % lower there than its plain twin (0.9549 to 0.9896).
