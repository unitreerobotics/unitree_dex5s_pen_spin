"""Pure-NumPy forward kinematics for the production Dex5s right hand.

Every number in the joint table and the site offsets is transcribed from the
pinned production USD asset (``USD_SHA256``) and the tracking reference sites in
``tasks.pen_spin.config.constants``.  The training asset import normalizes the
USD quaternions and composes the parent/joint frames in single precision before
solving kinematics in double precision; ``_training_frames`` repeats that
single-precision composition so ``reference_tips`` reproduces the tracked
reference signature bit for bit.
"""

from __future__ import annotations

import numpy as np

from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER

USD_SHA256 = "c1f1ad036fc641be49c5e4161d3d2f82ed47853f2d1d2cdcab68e98804571a92"

JOINT_NAMES = DEX5S_JOINT_ORDER

# (name, parent link, child link, axis, J0 position, J0 quaternion wxyz,
#  J1 position, J1 quaternion wxyz, USD lower/upper limits in degrees)
JOINT_TABLE = (
    (
        "right_thumb_pitch_joint",
        "right_palm_link",
        "right_thumb_pitch_link",
        "X",
        (0.02120186947286129, 0.035076603293418884, 0.0),
        (0.7688419222831726, 0.0, 0.0, 0.6394389271736145),
        (0.0, 0.0, 0.0),
        (0.7071067690849304, 0.0, 0.0, 0.7071067690849304),
        (-89.95437622070312, 0.0),
    ),
    (
        "right_thumb_roll_joint",
        "right_thumb_pitch_link",
        "right_thumb_roll_link",
        "X",
        (-0.00800000037997961, -0.009999999776482582, 0.0),
        (7.65227100778521e-17, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (-89.95437622070312, 7.448451519012451),
    ),
    (
        "right_thumb_yaw1_joint",
        "right_thumb_roll_link",
        "right_thumb_yaw1_link",
        "X",
        (0.03044999949634075, 0.0024158998858183622, -0.007884399965405464),
        (0.7071067690849304, 1.295622009710484e-17, 0.7071067690849304, -8.667625283526701e-18),
        (0.0, 0.0, 0.0),
        (0.7071067690849304, 0.0, 0.7071067690849304, 0.0),
        (-10.026761054992676, 89.95437622070312),
    ),
    (
        "right_thumb_yaw2_joint",
        "right_thumb_yaw1_link",
        "right_thumb_yaw2_link",
        "X",
        (-0.001982100075110793, 0.030904000625014305, 0.0016697000246495008),
        (0.7071067690849304, 1.295622009710484e-17, 0.7071067690849304, -8.667625283526701e-18),
        (0.0, 0.0, 0.0),
        (0.7071067690849304, 0.0, 0.7071067690849304, 0.0),
        (-92.81916046142578, 4.010704517364502),
    ),
    (
        "right_thumb_yaw3_joint",
        "right_thumb_yaw2_link",
        "right_thumb_yaw3_link",
        "X",
        (0.0, 0.026753000915050507, 0.001602299977093935),
        (0.7071067690849304, 1.295622009710484e-17, 0.7071067690849304, -8.667625283526701e-18),
        (0.0, 0.0, 0.0),
        (0.7071067690849304, 0.0, 0.7071067690849304, 0.0),
        (-92.81916046142578, 4.010704517364502),
    ),
    (
        "right_index_finger_roll1_joint",
        "right_palm_link",
        "right_index_finger_roll1_link",
        "X",
        (0.03658487647771835, 0.07666060328483582, -5.000255987397395e-05),
        (0.9983916878700256, 0.0, 0.0, -0.056692786514759064),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (-2.8647890090942383, 97.97578430175781),
    ),
    (
        "right_index_finger_yaw_joint",
        "right_index_finger_roll1_link",
        "right_index_finger_yaw_link",
        "X",
        (-0.00800000037997961, 0.017149999737739563, -0.0076500000432133675),
        (0.7071067690849304, -1.749708886748971e-18, 0.7071067690849304, -1.749708886748971e-18),
        (0.0, 0.0, 0.0),
        (0.7071067690849304, 0.0, 0.7071067690849304, 0.0),
        (-20.05352210998535, 20.05352210998535),
    ),
    (
        "right_index_finger_roll2_joint",
        "right_index_finger_yaw_link",
        "right_index_finger_roll2_link",
        "X",
        (-0.00795000046491623, 0.02680000104010105, 0.009249999187886715),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (-92.81916046142578, 4.010704517364502),
    ),
    (
        "right_index_finger_roll3_joint",
        "right_index_finger_roll2_link",
        "right_index_finger_roll3_link",
        "X",
        (0.00019999999494757503, 0.026799999177455902, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (-92.81916046142578, 4.010704517364502),
    ),
    (
        "right_middle_finger_roll1_joint",
        "right_palm_link",
        "right_middle_finger_roll1_link",
        "X",
        (0.016423987224698067, 0.09018000960350037, -5.0004557124339044e-05),
        (0.9999619126319885, 0.0, 0.0, -0.008726535364985466),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (-2.8647890090942383, 97.97578430175781),
    ),
    (
        "right_middle_finger_yaw_joint",
        "right_middle_finger_roll1_link",
        "right_middle_finger_yaw_link",
        "X",
        (-0.00800000037997961, 0.017149999737739563, -0.007650000508874655),
        (0.7071067690849304, 2.4908176342530995e-19, 0.7071067690849304, -9.7755294892843e-19),
        (0.0, 0.0, 0.0),
        (0.7071067690849304, 0.0, 0.7071067690849304, 0.0),
        (-20.05352210998535, 20.05352210998535),
    ),
    (
        "right_middle_finger_roll2_joint",
        "right_middle_finger_yaw_link",
        "right_middle_finger_roll2_link",
        "X",
        (-0.00795000046491623, 0.02680000104010105, 0.009249999187886715),
        (6.20997043672468e-17, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (-92.81916046142578, 4.010704517364502),
    ),
    (
        "right_middle_finger_roll3_joint",
        "right_middle_finger_roll2_link",
        "right_middle_finger_roll3_link",
        "X",
        (0.00019999999494757503, 0.026799999177455902, 0.0),
        (6.20997043672468e-17, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (-92.81916046142578, 4.010704517364502),
    ),
    (
        "right_ring_finger_roll1_joint",
        "right_palm_link",
        "right_ring_finger_roll1_link",
        "X",
        (-0.0038776069413870573, 0.08246026933193207, -5.0004604418063536e-05),
        (0.9992290139198303, 0.0, 0.0, 0.03925981745123863),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (-2.8647890090942383, 97.97578430175781),
    ),
    (
        "right_ring_finger_yaw_joint",
        "right_ring_finger_roll1_link",
        "right_ring_finger_yaw_link",
        "X",
        (-0.00800000037997961, 0.017149999737739563, -0.007650000508874655),
        (0.7071067690849304, 3.152813121912643e-19, 0.7071067690849304, 3.4101074963508976e-18),
        (0.0, 0.0, 0.0),
        (0.7071067690849304, 0.0, 0.7071067690849304, 0.0),
        (-20.05352210998535, 20.05352210998535),
    ),
    (
        "right_ring_finger_roll2_joint",
        "right_ring_finger_yaw_link",
        "right_ring_finger_roll2_link",
        "X",
        (-0.00795000046491623, 0.02680000104010105, 0.009249999187886715),
        (5.90439668355779e-17, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (-92.81916046142578, 4.010704517364502),
    ),
    (
        "right_ring_finger_roll3_joint",
        "right_ring_finger_roll2_link",
        "right_ring_finger_roll3_link",
        "X",
        (0.00019999999494757503, 0.026799999177455902, 0.0),
        (5.90439668355779e-17, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (-92.81916046142578, 4.010704517364502),
    ),
    (
        "right_little_finger_pitch_joint",
        "right_palm_link",
        "right_little_finger_pitch_link",
        "X",
        (-0.018184131011366844, 0.04287366941571236, 0.0044999984093010426),
        (0.6961653232574463, 0.22877396643161774, -0.2519678473472595, -0.6320827007293701),
        (0.0, 0.0, 0.0),
        (0.7071067690849304, 0.0, 0.0, -0.7071067690849304),
        (-24.63718605041504, 0.0),
    ),
    (
        "right_little_finger_roll1_joint",
        "right_little_finger_pitch_link",
        "right_little_finger_roll1_link",
        "X",
        (-0.004341800231486559, 0.026899000629782677, -0.0001679499982856214),
        (-0.050453923642635345, 0.3359048366546631, -0.0507981963455677, 0.9391708374023438),
        (0.0, 0.0, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (-97.97578430175781, 2.8647890090942383),
    ),
    (
        "right_little_finger_yaw_joint",
        "right_little_finger_roll1_link",
        "right_little_finger_yaw_link",
        "X",
        (-0.00800000037997961, 0.0171512383967638, -0.0076472219079732895),
        (0.7071067690849304, 4.1303092538727485e-18, 0.7071067690849304, 0.00011453481420176104),
        (0.0, 0.0, 0.0),
        (0.7071067690849304, 0.0, 0.7071067690849304, 0.00011453481420176104),
        (-20.05352210998535, 20.05352210998535),
    ),
    (
        "right_little_finger_roll2_joint",
        "right_little_finger_yaw_link",
        "right_little_finger_roll2_link",
        "X",
        (-0.00795000046491623, 0.02679850161075592, 0.009254341013729572),
        (7.732488998357133e-17, 1.4351210104049674e-19, 6.3609861948933215e-21, 1.0),
        (0.0, 0.0, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (-92.81916046142578, 4.010704517364502),
    ),
    (
        "right_little_finger_roll3_joint",
        "right_little_finger_roll2_link",
        "right_little_finger_roll3_link",
        "X",
        (0.00019999999494757503, 0.026799999177455902, 0.0),
        (7.732488998357133e-17, 1.4351210104049674e-19, 6.3609861948933215e-21, 1.0),
        (0.0, 0.0, 0.0),
        (6.123234262925839e-17, 0.0, 0.0, 1.0),
        (-92.81916046142578, 4.010704517364502),
    ),
)

if tuple(row[0] for row in JOINT_TABLE) != JOINT_NAMES:
    raise ValueError("Joint table must be ordered by DEX5S_JOINT_ORDER")

_AXIS_VECTORS = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}

JOINT_PARENTS = tuple(row[1] for row in JOINT_TABLE)
JOINT_CHILDREN = tuple(row[2] for row in JOINT_TABLE)
JOINT_AXES = np.array([_AXIS_VECTORS[row[3]] for row in JOINT_TABLE], dtype=np.float64)
J0_POSITION = np.array([row[4] for row in JOINT_TABLE], dtype=np.float64)
J0_QUAT_WXYZ = np.array([row[5] for row in JOINT_TABLE], dtype=np.float64)
J1_POSITION = np.array([row[6] for row in JOINT_TABLE], dtype=np.float64)
J1_QUAT_WXYZ = np.array([row[7] for row in JOINT_TABLE], dtype=np.float64)
USD_JOINT_LIMITS_RAD = np.deg2rad(np.array([row[8] for row in JOINT_TABLE], dtype=np.float64))

SITE_NAMES = (
    "palm_reference_site",
    "right_thumb_roll_reference_site",
    "right_thumb_yaw2_reference_site",
    "right_thumb_yaw3_reference_site",
    "right_thumb_tip_reference_site",
    "right_index_finger_roll1_reference_site",
    "right_index_finger_roll2_reference_site",
    "right_index_finger_roll3_reference_site",
    "right_index_finger_tip_reference_site",
    "right_middle_finger_roll1_reference_site",
    "right_middle_finger_roll2_reference_site",
    "right_middle_finger_roll3_reference_site",
    "right_middle_finger_tip_reference_site",
    "right_ring_finger_roll1_reference_site",
    "right_ring_finger_roll2_reference_site",
    "right_ring_finger_roll3_reference_site",
    "right_ring_finger_tip_reference_site",
    "right_little_finger_roll1_reference_site",
    "right_little_finger_roll2_reference_site",
    "right_little_finger_roll3_reference_site",
    "right_little_finger_tip_reference_site",
)

SITE_LINKS = (
    "right_palm_link",
    "right_thumb_roll_link",
    "right_thumb_yaw2_link",
    "right_thumb_yaw3_link",
    "right_thumb_yaw3_link",
    "right_index_finger_roll1_link",
    "right_index_finger_roll2_link",
    "right_index_finger_roll3_link",
    "right_index_finger_roll3_link",
    "right_middle_finger_roll1_link",
    "right_middle_finger_roll2_link",
    "right_middle_finger_roll3_link",
    "right_middle_finger_roll3_link",
    "right_ring_finger_roll1_link",
    "right_ring_finger_roll2_link",
    "right_ring_finger_roll3_link",
    "right_ring_finger_roll3_link",
    "right_little_finger_roll1_link",
    "right_little_finger_roll2_link",
    "right_little_finger_roll3_link",
    "right_little_finger_roll3_link",
)

SITE_OFFSETS = np.array(
    (
        (0.0, 0.0, 0.0),
        (0.008249767130917398, -2.4951337155589524e-07, 0.0),
        (-0.0015002257200913696, -0.0003927737591133471, 0.007489719940755963),
        (-0.001500220381885357, -0.0003927746741643997, 0.007489719963662028),
        (-0.0015002150377890254, 0.02638974532583508, 0.008739999963662027),
        (-0.008800001506923727, -1.5172543323723614e-09, 5.804072500392721e-13),
        (0.006699999515762669, -2.2932745547378855e-09, 8.559070596367291e-10),
        (0.0066999996292289, -1.4715394851001068e-09, 8.559070598535695e-10),
        (0.006959999737723613, 0.026819998527408732, 8.559070599862996e-10),
        (-0.007999987059039274, -1.171855383192452e-08, -4.4287566095571303e-10),
        (0.007500000933360497, -1.293330347093731e-08, 1.9365536865073582e-10),
        (0.007499993101168692, -1.2052273614581105e-08, 1.9365536865073585e-10),
        (0.007759985258075771, 0.02681998802375822, 1.9365536867836616e-10),
        (-0.008000014211552765, -2.7045242389817266e-07, -3.9558193646352076e-10),
        (0.007499978908374979, -2.71615569533536e-07, 2.3893718340689685e-10),
        (0.007499974202866932, -2.707578724125276e-07, 2.389371831900564e-10),
        (0.007759969488791111, 0.026819729287826645, 2.3893718304875536e-10),
        (-0.008001115369485222, -6.072273691321145e-07, 2.117232180049697e-06),
        (0.007499159024529196, -3.8167896320236973e-07, 2.826328478635237e-06),
        (0.0074991172540905815, -3.805658670673999e-07, 3.891627417950353e-06),
        (0.007759075446066204, 0.0268196198187132, 4.944973889180774e-06),
    ),
    dtype=np.float64,
)


def _rotation_from_quat_xyzw(quaternion):
    x, y, z, w = quaternion
    return np.array(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _homogeneous(position, quat_wxyz):
    quaternion = np.asarray(quat_wxyz, dtype=np.float64)
    quaternion = quaternion / np.sqrt(np.sum(quaternion * quaternion))
    w, x, y, z = quaternion
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = _rotation_from_quat_xyzw((x, y, z, w))
    matrix[:3, 3] = position
    return matrix


def _rigid_inverse(matrix):
    rotation = matrix[:3, :3].T
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation
    inverse[:3, 3] = -rotation @ matrix[:3, 3]
    return inverse


J0 = np.array([_homogeneous(row[4], row[5]) for row in JOINT_TABLE])
J1_INV = np.array(
    [_rigid_inverse(_homogeneous(row[6], row[7])) for row in JOINT_TABLE]
)


def _quat_wxyz_to_xyzw(values):
    values = np.asarray(values, dtype=np.float32)
    return np.stack(
        (values[..., 1], values[..., 2], values[..., 3], values[..., 0]), axis=-1
    )


def _float32_normalize(quaternions):
    squared = (
        (
            quaternions[..., 0] * quaternions[..., 0]
            + quaternions[..., 1] * quaternions[..., 1]
        )
        + quaternions[..., 2] * quaternions[..., 2]
    ) + quaternions[..., 3] * quaternions[..., 3]
    length = np.sqrt(squared).astype(np.float32)
    return (quaternions / length[..., None]).astype(np.float32)


def _float32_multiply(left, right):
    x = (
        (
            left[..., 3] * right[..., 0]
            + right[..., 3] * left[..., 0]
            + left[..., 1] * right[..., 2]
        )
        - right[..., 1] * left[..., 2]
    ).astype(np.float32)
    y = (
        (
            left[..., 3] * right[..., 1]
            + right[..., 3] * left[..., 1]
            + left[..., 2] * right[..., 0]
        )
        - right[..., 2] * left[..., 0]
    ).astype(np.float32)
    z = (
        (
            left[..., 3] * right[..., 2]
            + right[..., 3] * left[..., 2]
            + left[..., 0] * right[..., 1]
        )
        - right[..., 0] * left[..., 1]
    ).astype(np.float32)
    w = (
        (
            (left[..., 3] * right[..., 3] - left[..., 0] * right[..., 0])
            - left[..., 1] * right[..., 1]
        )
        - left[..., 2] * right[..., 2]
    ).astype(np.float32)
    return np.stack((x, y, z, w), axis=-1)


def _float32_rotate(quaternions, vectors):
    qx, qy, qz, qw = (quaternions[..., index] for index in range(4))
    vx, vy, vz = (vectors[..., index] for index in range(3))
    c = (np.float32(2.0) * qw * qw - np.float32(1.0)).astype(np.float32)
    d = (
        np.float32(2.0) * ((qx * vx + qy * vy) + qz * vz)
    ).astype(np.float32)
    rx = (
        (vx * c + qx * d) + (((qy * vz - qz * vy) * qw) * np.float32(2.0))
    ).astype(np.float32)
    ry = (
        (vy * c + qy * d) + (((qz * vx - qx * vz) * qw) * np.float32(2.0))
    ).astype(np.float32)
    rz = (
        (vz * c + qz * d) + (((qx * vy - qy * vx) * qw) * np.float32(2.0))
    ).astype(np.float32)
    return np.stack((rx, ry, rz), axis=-1)


def _training_frames():
    q0 = _float32_normalize(_quat_wxyz_to_xyzw(J0_QUAT_WXYZ))
    q1 = _float32_normalize(_quat_wxyz_to_xyzw(J1_QUAT_WXYZ))
    inverse_child = np.stack(
        (-q1[..., 0], -q1[..., 1], -q1[..., 2], q1[..., 3]), axis=-1
    ).astype(np.float32)
    p0 = J0_POSITION.astype(np.float32)
    p1 = J1_POSITION.astype(np.float32)
    inverse_position = (-_float32_rotate(inverse_child, p1)).astype(np.float32)
    rest_position = (
        _float32_rotate(q0, inverse_position).astype(np.float32) + p0
    ).astype(np.float32)
    relative = _float32_multiply(q0, inverse_child).astype(np.float64)
    rest_quaternion = relative / np.sqrt(
        np.sum(relative * relative, axis=-1, keepdims=True)
    )
    axis = _float32_rotate(
        q1, np.broadcast_to(
            np.array((1.0, 0.0, 0.0), dtype=np.float32), (len(JOINT_NAMES), 3)
        )
    ).astype(np.float64)
    axis = axis / np.sqrt(np.sum(axis * axis, axis=-1, keepdims=True))
    return (
        rest_position.astype(np.float64),
        rest_quaternion,
        axis,
        p1.astype(np.float64),
    )


_REST_POSITION, _REST_QUATERNION_XYZW, _JOINT_AXIS, _JOINT_POSITION = _training_frames()
_REST_ROTATION = np.array(
    [_rotation_from_quat_xyzw(quaternion) for quaternion in _REST_QUATERNION_XYZW],
    dtype=np.float64,
)

_LINK_NAMES = ("right_palm_link",) + JOINT_CHILDREN
_LINK_INDEX = {name: index for index, name in enumerate(_LINK_NAMES)}
_PARENT_INDEX = tuple(_LINK_INDEX[name] for name in JOINT_PARENTS)
_CHILD_INDEX = tuple(_LINK_INDEX[name] for name in JOINT_CHILDREN)
_SITE_LINK_INDEX = tuple(_LINK_INDEX[name] for name in SITE_LINKS)
_HAS_JOINT_OFFSETS = bool(np.any(_JOINT_POSITION != 0.0))

if len(set(_LINK_NAMES)) != len(_LINK_NAMES):
    raise ValueError("Duplicate link names in the Dex5s joint table")


def reference_tips(q_model_batch):
    """Return palm-frame reference site positions with shape (N, 21, 3) float32."""
    joints = np.asarray(q_model_batch, dtype=np.float64)
    if joints.ndim != 2 or joints.shape[1] != len(JOINT_NAMES):
        raise ValueError(f"Expected joint positions with shape (N, {len(JOINT_NAMES)})")
    if not np.isfinite(joints).all():
        raise ValueError("Joint positions must be finite")

    count = len(joints)
    rotations = np.empty((len(_LINK_NAMES), count, 3, 3), dtype=np.float64)
    positions = np.empty((len(_LINK_NAMES), count, 3), dtype=np.float64)
    rotations[0] = np.eye(3, dtype=np.float64)
    positions[0] = 0.0

    for index in range(len(JOINT_NAMES)):
        parent = _PARENT_INDEX[index]
        child = _CHILD_INDEX[index]
        parent_rotation = rotations[parent]
        rest_rotation = parent_rotation @ _REST_ROTATION[index]
        rest_position = positions[parent] + parent_rotation @ _REST_POSITION[index]
        axis = rest_rotation @ _JOINT_AXIS[index]
        unit_axis = axis / np.sqrt(np.sum(axis * axis, axis=-1, keepdims=True))
        skew = np.zeros((count, 3, 3), dtype=np.float64)
        skew[:, 0, 1] = -unit_axis[:, 2]
        skew[:, 0, 2] = unit_axis[:, 1]
        skew[:, 1, 0] = unit_axis[:, 2]
        skew[:, 1, 2] = -unit_axis[:, 0]
        skew[:, 2, 0] = -unit_axis[:, 1]
        skew[:, 2, 1] = unit_axis[:, 0]
        squared = skew @ skew
        angle = joints[:, index]
        sine = np.sin(angle)[:, None, None]
        cosine = (1.0 - np.cos(angle))[:, None, None]
        local_rotation = np.eye(3, dtype=np.float64) + sine * skew + cosine * squared
        child_rotation = local_rotation @ rest_rotation
        if _HAS_JOINT_OFFSETS:
            anchor = rest_position + rest_rotation @ _JOINT_POSITION[index]
            positions[child] = anchor - child_rotation @ _JOINT_POSITION[index]
        else:
            positions[child] = rest_position
        rotations[child] = child_rotation

    tips = np.empty((count, len(SITE_NAMES), 3), dtype=np.float64)
    for site, link in enumerate(_SITE_LINK_INDEX):
        tips[:, site] = positions[link] + rotations[link] @ SITE_OFFSETS[site]
    return tips.astype(np.float32)
