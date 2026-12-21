"""The plotting layer. Reads out/tables/ and writes out/figures/. Nothing else.

No module here opens a logits file, builds a detector, or computes a metric.
If a figure needs a number that is not in a table, the answer is a new metrics
script, not a computation here -- that rule is the whole point of the split.
"""
