# weighted-random-sampler

Two classic random-sampling techniques built entirely from scratch:
the alias method (Vose's algorithm) for O(1)-per-draw weighted
sampling from a fixed set, and reservoir sampling for picking a
uniform random sample from a stream of unknown or unbounded length.

## Decisions worth knowing

- **The alias method scales every weight so the average scaled
  weight is exactly 1** before splitting items into "below average"
  and "above average" buckets. This is what makes the whole
  algorithm work: an item heavier than average donates exactly
  enough of its excess to fully cover what a lighter-than-average
  item's slot was still missing, and repeating this process is
  guaranteed to eventually give every one of the n table slots
  exactly one unit of total probability mass.
- **Reservoir sampling (Algorithm R) replaces a random reservoir
  slot with probability `k / (i + 1)` for the `(i+1)`-th item
  seen**, not some simpler-looking but wrong probability like
  `k / n` (which isn't even computable without already knowing the
  stream's full length `n`). This specific probability is exactly
  what keeps every earlier item's chance of still being in the
  reservoir correctly shrinking as more items arrive - verified
  statistically in the tests, since reservoir sampling's correctness
  isn't something that can be checked on a single run.
- **Both techniques are tested statistically, not just for valid
  output shape.** A sampler that always returned a plausible-
  looking item or a reservoir of the right size could still be
  completely wrong about the actual probabilities - so the tests
  run tens of thousands of trials and check observed frequencies
  against expected ones within a generous but meaningful tolerance.

## Usage

```python
from weighted_random_sampler import AliasMethod, reservoir_sample

loot = AliasMethod(["common", "rare", "legendary"], [70, 25, 5])
loot.sample()  # "common" about 70% of the time

reservoir_sample(log_stream, k=20)  # 20 uniformly random lines, stream length unknown
```

## Tests

`pytest` (14 tests) plus an end-to-end demo: simulating 200,000 game
loot drops and confirming every item's observed rate lands within
0.5 percentage points of its target, sampling 20 lines from a
50,000-line log stream, and a fairness check confirming the early
and late halves of a stream are selected at comparably fair rates
over 10,000 trials.

- `test_sampled_frequencies_approximate_the_given_weights` and
  `test_every_item_is_selected_with_roughly_equal_frequency_over_many_trials`
  are the core statistical correctness checks - the only way to
  meaningfully verify either algorithm, since their whole point is
  a probability distribution that no single draw can confirm or
  refute on its own.

## Known limitations

- `AliasMethod` is built once from a fixed weight list at
  construction; there is no way to add, remove, or reweight an item
  in an existing instance without building a new one.
- `reservoir_sample` requires knowing `k` in advance and raises if
  the stream turns out to have fewer than `k` items - there is no
  "sample up to k, or fewer if the stream runs out early" mode.
