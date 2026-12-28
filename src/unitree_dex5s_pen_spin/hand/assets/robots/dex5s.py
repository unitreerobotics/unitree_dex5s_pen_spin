"""Dex5s right hand with fitted dynamics."""

from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER

# The silicone palm surface is on local +Z; fingers extend along local +Y.
DEX5S_PALM_NORMAL_LOCAL_AXIS = (0.0, 0.0, 1.0)
DEX5S_DEFAULT_ROOT_POS = (0.0, 0.0, 0.5)

SILICONE_MATERIAL_NAMES = frozenset(("silicone", "siliconeorange"))
FRICTION_MATERIAL_VALUES = {"silicone": 0.8, "skeleton": 0.1}


def classify_friction_material(shape_name: str, bound_material_names=()) -> str:
    """Classify a Dex5s hand collider by shape or bound material."""
    if "silicone" in str(shape_name).lower():
        return "silicone"
    names = {str(name).rsplit("/", 1)[-1].lower() for name in bound_material_names}
    if names & SILICONE_MATERIAL_NAMES:
        return "silicone"
    return "skeleton"


def spawn_dex5s_hand(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Compose the vendor asset as a movable fixed-base Isaac Lab articulation.

    The vendor root API is on the palm, which PhysX treats as a floating
    articulation constrained to the world. Put it on the world fixed joint
    and align that joint's world anchor after placement in each environment.
    All edits are scene overrides; the hash-pinned source is untouched.
    """
    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom, UsdPhysics

    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    stage = prim.GetStage()
    transforms = UsdGeom.XformCache()
    for path in sim_utils.find_matching_prim_paths(prim_path):
        palm = stage.GetPrimAtPath(path + "/Links/right_palm_link")
        joint = stage.GetPrimAtPath(path + "/Joints/root_fixed_joint")
        # The PhysX schemas are codeless without Kit, so move them by name rather than through pxr.PhysxSchema.
        values = {
            a.GetName(): (a.GetTypeName(), a.Get())
            for a in palm.GetAttributes()
            if a.GetName().startswith("physxArticulation:") and a.Get() is not None
        }
        palm.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        palm.RemoveAppliedSchema("PhysxArticulationAPI")
        UsdPhysics.ArticulationRootAPI.Apply(joint)
        joint.AddAppliedSchema("PhysxArticulationAPI")
        for name, (type_name, value) in values.items():
            joint.CreateAttribute(name, type_name).Set(value)
        world = transforms.GetLocalToWorldTransform(palm)
        fixed = UsdPhysics.FixedJoint(joint)
        fixed.GetLocalPos0Attr().Set(Gf.Vec3f(world.ExtractTranslation()))
        fixed.GetLocalRot0Attr().Set(Gf.Quatf(world.ExtractRotationQuat()))
    return prim


def _bind_friction_materials(prim, prim_path):
    """Bind silicone (0.8) and skeleton (0.1) friction materials to the matching colliders.

    PhysX combine modes
    (``physxMaterial:*CombineMode``) are not authored: MuJoCo always uses the
    larger coefficient. The environment compensates when it randomizes friction
    (see the contact randomization event).
    """
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdPhysics, UsdShade

    stage = prim.GetStage()
    for path in sim_utils.find_matching_prim_paths(prim_path):
        # Keep material targets inside the hand's reference scope so USD can
        # remap them when the hand definition is shared across environments.
        materials = {}
        for name, friction in FRICTION_MATERIAL_VALUES.items():
            mat = UsdShade.Material.Define(stage, f"{path}/FrictionMaterials/{name}")
            api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            api.CreateStaticFrictionAttr(friction)
            api.CreateDynamicFrictionAttr(friction)
            api.CreateRestitutionAttr(0.0)
            materials[name] = mat
        for shape in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if not shape.HasAPI(UsdPhysics.CollisionAPI):
                continue
            bound = []
            for relationship in ("material:binding:physics", "material:binding"):
                binding = shape.GetRelationship(relationship)
                if binding and binding.GetTargets():
                    bound.extend(str(target) for target in binding.GetTargets())
            kind = classify_friction_material(str(shape.GetPath()), bound)
            UsdShade.MaterialBindingAPI.Apply(shape).Bind(materials[kind], materialPurpose="physics")
    return prim


def spawn_dex5s_hand_with_friction_materials(prim_path, cfg, translation=None, orientation=None, **kwargs):
    return _bind_friction_materials(
        spawn_dex5s_hand(prim_path, cfg, translation, orientation, **kwargs), prim_path
    )


def get_dex5s_hand_cfg(
    *,
    usd_path,
    prim_path="{ENV_REGEX_NS}/Robot",
    init_pos=DEX5S_DEFAULT_ROOT_POS,
    init_rot=(1.0, 0.0, 0.0, 0.0),
    disable_gravity=True,
    activate_contact_sensors=False,
    dynamics_profile="sysid_v2_no_backlash",
    joint_friction="native",
    friction_transition_speed=0.05,
):
    """Configure the fixed-base Dex5s USD with identified joint dynamics."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.utils import configclass
    from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
    from isaaclab_physx.sim.schemas import (
        PhysxArticulationCfg,
        PhysxCollisionCfg,
        PhysxRigidBodyCfg,
    )

    from unitree_dex5s_pen_spin.hand.sim.backend import (
        ensure_physx_usd_schemas,
        isaac_quat,
    )

    ensure_physx_usd_schemas()
    profile = dynamics_profile
    actuator = ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None)
    joint_friction_name = joint_friction

    # Newton ignores ``physxRigidBody:disableGravity``; MuJoCo's body gravity compensation is its equivalent.
    rigid_props = [sim_utils.UsdPhysicsRigidBodyCfg(), PhysxRigidBodyCfg(disable_gravity=disable_gravity)]
    if disable_gravity:
        rigid_props.append(MujocoRigidBodyCfg(gravcomp=1.0))
    articulation_props = [
        PhysxArticulationCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=4,
        )
    ]
    collision_props = [
        sim_utils.UsdPhysicsCollisionCfg(),
        PhysxCollisionCfg(contact_offset=0.0001, rest_offset=0.0),
    ]
    root_options = {}
    spawn_cfg = sim_utils.UsdFileCfg(
        func=spawn_dex5s_hand_with_friction_materials,
        usd_path=str(usd_path),
        activate_contact_sensors=activate_contact_sensors,
        rigid_props=rigid_props,
        articulation_props=articulation_props,
        collision_props=collision_props,
    )
    root_options["articulation_root_prim_path"] = "/Joints/root_fixed_joint"

    @configclass
    class Dex5sFittedArticulationCfg(ArticulationCfg):
        # Declared fields: Isaac Lab's dataclass-based copy drops dynamic attributes.
        dex5s_dynamics_profile: str = "sysid_v2"
        dex5s_hand_profile: str = "dex5s_production"
        dex5s_joint_friction: str = "native"
        dex5s_friction_transition_speed: float = 0.05
        dex5s_joint_limit_parameters: dict = {}

    cfg = Dex5sFittedArticulationCfg(
        prim_path=prim_path,
        spawn=spawn_cfg,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=init_pos, rot=isaac_quat(init_rot), joint_pos={name: 0.0 for name in DEX5S_JOINT_ORDER}
        ),
        actuators={"joints": actuator},
        soft_joint_pos_limit_factor=1.0,
        **root_options,
    )
    cfg.dex5s_dynamics_profile = profile
    cfg.dex5s_joint_friction = joint_friction_name
    cfg.dex5s_friction_transition_speed = friction_transition_speed

    return cfg
