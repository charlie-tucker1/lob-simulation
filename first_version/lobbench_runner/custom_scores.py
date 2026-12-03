# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Two project score functions (directive §9.5), never inside the clone: message_type_mix and returns.
Score functions take (messages_df, book_df) and return one value per row (as eval.spread does)."""
import numpy as np

RETURNS_LAG = 100  # messages; fixed at G1 (default)


def message_type_mix(m, b):
    return m["event_type"].to_numpy().astype(float)


def returns(m, b, lag=RETURNS_LAG, tick=100):
    mid = (b.iloc[:, 0].to_numpy().astype(float) + b.iloc[:, 2].to_numpy().astype(float)) / 2.0
    if len(mid) <= lag:
        return np.zeros(0)
    return (mid[lag:] - mid[:-lag]) / tick


CONFIG = {
    "message_type_mix": {"fn": message_type_mix, "discrete": True},
    # "discrete": True added 2026-12-01 on Charlie's decision ("Fix returns now", open decision 11): 46 % of test-day values are
    # exactly 0, so the pooled interquartile range is 0 and the Freedman-Diaconis rule fell back to one bin (docs/STATUS.md 2026-11-24 12:36)
    "returns": {"fn": returns, "discrete": True},
}
