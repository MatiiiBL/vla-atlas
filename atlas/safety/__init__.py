"""A minimal end-effector safety shield (CBF-QP) and the camera geometry it depends on.

geometry.py  depth + segmentation -> world points -> obstacle sphere/ellipsoid; perturbed extrinsics
cbf.py       end-effector position CBF-QP filter (closed form for one constraint, Hildreth for several)
shield.py    wraps a LIBERO OSC delta action (normalized, 7-D) with the CBF filter

numpy only; nothing here imports MuJoCo, robosuite or lerobot.
"""
