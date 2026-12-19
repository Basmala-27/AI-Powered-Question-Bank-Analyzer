"""Simulated usage frequency (how many times a question was used in an exam).

None of the datasets we use has this column, so add_usage_frequency makes one up with a fixed seed.
If the data already has a usage column it is left alone.

How it is made:
- counts are heavy tailed (most questions used a few times, a few used a lot)
- every topic gets a random popularity factor
- about 20% of the questions are never used
- it does not depend on difficulty, bloom level or the text, so it can't leak into the classifiers

The patterns in this column come from the simulation, they are not real findings.
"""
import numpy as np
import pandas as pd

FREQUENCY_WORDS = ("frequency", "freq", "times_used", "usage", "used")


def has_usage_column(df):
    for col in df.columns:
        name = str(col).lower()
        if any(word in name for word in FREQUENCY_WORDS) and pd.api.types.is_numeric_dtype(df[col]):
            return True
    return False


def simulate_usage(n, groups=None, mean_use=4.0, never_used=0.08, dispersion=2.0, topic_spread=0.5,
                   max_use=40, seed=42):
    """n simulated usage counts."""
    rng = np.random.default_rng(seed)

    factor = np.ones(n)
    if groups is not None:
        names = sorted(pd.Series(groups).astype(str).unique())          # sorted: same result on every run
        weights = np.exp(rng.normal(0, topic_spread, len(names)))
        weights = weights / weights.mean()
        factor = pd.Series(groups).astype(str).map(dict(zip(names, weights))).to_numpy()

    noise = rng.gamma(shape=dispersion, scale=1 / dispersion, size=n)    # gamma-Poisson = negative binomial
    usage = rng.poisson(mean_use * factor * noise)
    usage[rng.random(n) < never_used] = 0
    return np.minimum(usage, max_use).astype("int64")


def add_usage_frequency(df, group_col=None, column="usage_frequency", seed=42, **kwargs):
    """Adds usage_frequency and usage_source if there is no usage column. Returns (df, added)."""
    if column in df.columns or has_usage_column(df):
        return df, False
    out = df.copy()
    groups = out[group_col] if group_col in out.columns else None
    out[column] = simulate_usage(len(out), groups, seed=seed, **kwargs)
    out["usage_source"] = "simulated"
    return out, True
