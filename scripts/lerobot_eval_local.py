"""Run lerobot's own `lerobot-eval`, with LIBERO pointed at ~/vla-atlas-data.

This is the calibration path: the stock evaluator, stock tasks, stock initial
states. Arguments are passed through to lerobot-eval unchanged.
"""
import atlas.paths as P

P.point_libero_at_assets()
from lerobot.scripts.lerobot_eval import main  # noqa: E402

main()
