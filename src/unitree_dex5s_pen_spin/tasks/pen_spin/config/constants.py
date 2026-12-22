"""Geometry and indexing shared by the tracking clips and the simulated hand."""

from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER

TRACKING_MUJOCO_IMPRATIO = 2.0
TRACKING_NCONMAX = 192
TRACKING_NJMAX = 4096
FIXED_WRIST_POSE_W = (
    0.0,
    0.0,
    0.09455411270433244,
    -0.06162841443029779,
    -0.06162841443029779,
    0.7044160165996668,
    0.704416036605835,
)
TRACKING_CLIP_WRIST_TO_PALM_QUAT = (0.5, -0.5, 0.5, 0.5)
TRACKING_PALM_BODY_NAME = "right_palm_link"
TRACKING_JOINT_NAMES = DEX5S_JOINT_ORDER
DEX5S_LINKS = (
    TRACKING_PALM_BODY_NAME,
    *(joint.removesuffix("_joint") + "_link" for joint in DEX5S_JOINT_ORDER),
)
TRACKING_SELF_COLLISION_GROUPS = tuple(
    (link,) for link in DEX5S_LINKS if "_yaw" in link or link.endswith(("roll2_link", "roll3_link"))
)

# Palm-frame reference coordinates in metres, in the order expected by the clips.
_LANDMARKS = (
    ("palm", "right_palm", (0.0, 0.0, 0.0)),
    (
        "right_thumb_roll",
        "right_thumb_roll",
        (0.019625050910058457, 0.025198293088272327, 0.0),
    ),
    (
        "right_thumb_yaw2",
        "right_thumb_yaw2",
        (0.04403006875393589, 0.054163224265722475, 0.00127502),
    ),
    (
        "right_thumb_yaw3",
        "right_thumb_yaw3",
        (0.04890542703979138, 0.08046824071856926, 0.00287732),
    ),
    (
        "right_thumb_tip",
        "right_thumb_yaw3",
        (0.05378616493079764, 0.10680228285398205, 0.0041275999999999995),
    ),
    (
        "right_index_finger_roll1",
        "right_index_finger_roll1",
        (0.02784144247472791, 0.07765679019360981, -5.00025592935667e-05),
    ),
    (
        "right_index_finger_roll2",
        "right_index_finger_roll2",
        (0.03236961638426668, 0.12137521469684384, 0.0015499974407064332),
    ),
    (
        "right_index_finger_roll3",
        "right_index_finger_roll3",
        (0.035602176884073806, 0.14798029978626026, 0.0015499974407064332),
    ),
    (
        "right_index_finger_tip",
        "right_index_finger_roll3",
        (0.03889661575949673, 0.17459846411996482, 0.0015499974407064332),
    ),
    (
        "right_middle_finger_roll1",
        "right_middle_finger_roll1",
        (0.008425218397907904, 0.09031961691170125, -5.0005e-05),
    ),
    (
        "right_middle_finger_roll2",
        "right_middle_finger_roll2",
        (0.008742307336120091, 0.1342707764842128, 0.0015499943155430898),
    ),
    (
        "right_middle_finger_roll3",
        "right_middle_finger_roll3",
        (0.00940999353037157, 0.16106320442842878, 0.0015499943155430898),
    ),
    (
        "right_middle_finger_tip",
        "right_middle_finger_roll3",
        (0.010138019628917994, 0.18787458219981226, 0.0015499943155430898),
    ),
    (
        "right_ring_finger_roll1",
        "right_ring_finger_roll1",
        (-0.011852938554582592, 0.08183232576937677, -5.0005e-05),
    ),
    (
        "right_ring_finger_roll2",
        "right_ring_finger_roll2",
        (-0.01574983662873982, 0.1256115349728771, 0.00154999431353118),
    ),
    (
        "right_ring_finger_roll3",
        "right_ring_finger_roll3",
        (-0.017653161837463086, 0.15234461098649438, 0.00154999431353118),
    ),
    (
        "right_ring_finger_tip",
        "right_ring_finger_roll3",
        (-0.019498241192603544, 0.17910233290322777, 0.00154999431353118),
    ),
    (
        "right_little_finger_roll1",
        "right_little_finger_roll1",
        (-0.03122228046493309, 0.06761012967762431, -6.039294757685178e-05),
    ),
    (
        "right_little_finger_roll2",
        "right_little_finger_roll2",
        (-0.04055810460417757, 0.11055989615029889, 0.0015354721340683469),
    ),
    (
        "right_little_finger_roll3",
        "right_little_finger_roll3",
        (-0.04578529522668472, 0.13684594656699556, 0.0015298430263162735),
    ),
    (
        "right_little_finger_tip",
        "right_little_finger_roll3",
        (-0.05095777417673178, 0.16316372440788401, 0.0015242726618468294),
    ),
)
REFERENCE_SITES = {
    f"{point}_reference_site": (f"{body}_link", list(position)) for point, body, position in _LANDMARKS
}
TRACKING_LINK_SITE_NAMES = tuple(REFERENCE_SITES)
TRACKING_FINGERTIP_BODY_NAMES = tuple(
    body for name, (body, _) in REFERENCE_SITES.items() if name.endswith("_tip_reference_site")
)
