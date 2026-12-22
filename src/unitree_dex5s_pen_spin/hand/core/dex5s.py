DEX5S_JOINT_ORDER = (
    *(f"right_thumb_{j}_joint" for j in ("pitch", "roll", "yaw1", "yaw2", "yaw3")),
    *(
        f"right_{f}_finger_{j}_joint"
        for f in ("index", "middle", "ring")
        for j in ("roll1", "yaw", "roll2", "roll3")
    ),
    *(f"right_little_finger_{j}_joint" for j in ("pitch", "roll1", "yaw", "roll2", "roll3")),
)
