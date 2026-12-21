"""Shared machinery for the metrics stage.

The metrics scripts (detection, accuracy, behaviour, confusion) are thin: a
row-producing function plus its registration. Everything reusable lives here.
Keeping it here means the scripts do not each re-implement the loader, the CLI
and the writer.
"""
