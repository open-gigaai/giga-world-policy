"""Named source-field mappings used by the Bench2Dex data adapter."""
import re

from world_action_model.transforms.norm_contract94 import DIM, LAYOUT

def feature_names(feature):
    """Accept the three inspected LeRobot encodings without changing ordering."""
    names = feature.get('names')
    if names is None or names == []:
        return []
    if isinstance(names, dict):
        if set(names) != {'motors'}:
            raise ValueError('unsupported named-axis dictionary')
        names = names['motors']
    if isinstance(names, list) and len(names) == 1 and isinstance(names[0], list):
        names = names[0]
    if (not isinstance(names, list) or not all(isinstance(n, str) for n in names)
            or len(names) != feature['shape'][0] or len(set(names)) != len(names)):
        raise ValueError('invalid named vector schema')
    return names

def arm_joint_name(name, side):
    # A wrist pose/quaternion must never be accepted as a joint angle.
    return bool(re.fullmatch(side+r'_(?:shoulder_(?:pitch|roll|yaw)|elbow(?:_(?:pitch|roll|yaw))?|wrist_(?:pitch|roll|yaw))_joint', name)
                or re.fullmatch('k'+side.title()+r'(?:Shoulder(?:Pitch|Roll|Yaw)|Elbow|Wrist(?:Pitch|Roll|Yaw))', name)
                or name in [side+'_'+n for n in ('waist','shoulder','elbow','forearm_roll','wrist_angle','wrist_rotate')])

def make_mapping(info, head_contract=None):
    features = info['features']
    result = {'version': 'canonical94-v1', 'layout': LAYOUT, 'fields': {},
              'hand_order': 'source named order within each side; Wuji numeric IDs use ID-1; not anatomical retargeting',
              'rotation': 'xyzw to column0_xyz,column1_xyz', 'excluded': {}}
    for kind, primary, supplemental in [('state', 'observation.state', 'observation.joint_state'),
                                        ('action', 'action', 'action_joint')]:
        ops, excluded = [], []
        used = set()
        def add(key, src, dst, mode='copy'):
            if set(dst) & used: raise ValueError(f'duplicate {kind} destination {dst}')
            used.update(dst)
            names = feature_names(features[key])
            ops.append(dict(key=key, src=src, dst=dst, mode=mode,
                            names=[names[i] for i in src] if names else []))
        names = feature_names(features[primary])
        if names:
            if len(names) != features[primary]['shape'][0] or len(set(names)) != len(names):
                raise ValueError(f'invalid named schema: {primary}')
            consumed = set()
            overrides = (head_contract or {}).get('named_field_slots', {})
            if overrides:
                if not isinstance(overrides, dict) or set(overrides) != set(names):
                    raise ValueError('explicit named mapping must cover the exact source vector')
                if any(type(slot) is not int or not 0 <= slot < DIM for slot in overrides.values()):
                    raise ValueError('invalid explicit named destination')
                if len(set(overrides.values())) != len(overrides):
                    raise ValueError('duplicate explicit named destination')
                sources = {slot: names.index(name) for name, slot in overrides.items()}
                rotation_groups = {}
                for side in ('left', 'right'):
                    slots = list(range(*LAYOUT[f'{side}_rot6d']))
                    if set(slots) & sources.keys():
                        if not set(slots) <= sources.keys():
                            raise ValueError('explicit rotation mapping requires all six rot6d columns')
                        rotation_groups.update({slot: slots for slot in slots})
                for name, slot in overrides.items():
                    if slot in used:
                        continue
                    slots = rotation_groups.get(slot, [slot])
                    add(primary, [sources[dst] for dst in slots], slots,
                        'rot6d' if slot in rotation_groups else 'copy')
                consumed.update(range(len(names)))
            for side in ('left', 'right'):
                arm, arm_end = LAYOUT[f'{side}_joint']
                pos, rot = LAYOUT[f'{side}_xyz'], LAYOUT[f'{side}_rot6d']
                hand, hand_end = LAYOUT[f'{side}_hand']
                if not overrides:
                    # Explicit aliases used by the inspected v2.1 collections.
                    for prefix in (side+'_wrist_', side+'.tcp.'):
                        xyz = [prefix+c for c in ('x','y','z')]
                        quat = [prefix+c for c in ('qx','qy','qz','qw')]
                        if all(n in names for n in xyz+quat):
                            ix=[names.index(n) for n in xyz]; iq=[names.index(n) for n in quat]
                            add(primary,ix,list(range(*pos)));add(primary,iq,list(range(*rot)),'quat_xyzw')
                            consumed.update(ix+iq)
                    direct = [side+'.eef.position.'+c for c in 'xyz'] + [f'{side}.eef.rotation.column{k}.{c}' for k in (0,1) for c in 'xyz']
                    if all(n in names for n in direct):
                        idx=[names.index(n) for n in direct];add(primary,idx[:3],list(range(*pos)))
                        add(primary,idx[3:],list(range(*rot)),'rot6d');consumed.update(idx)
                    # Wuji flange pose is EEF, never seven arm joint angles.
                    flange = ['arm_'+side+'.flange_'+c for c in ('x','y','z','qx','qy','qz','qw')]
                    if any(n in names for n in flange):
                        if not all(n in names for n in flange):raise ValueError('incomplete flange pose')
                        ids=[names.index(n) for n in flange]
                        add(primary,ids[:3],list(range(*pos)))
                        add(primary,ids[3:],list(range(*rot)),'quat_xyzw');consumed.update(ids)
                    joint=[i for i,n in enumerate(names) if i not in consumed and
                           (n.startswith('arm_'+side+'.') or re.fullmatch(side+r'_arm_(?:q|target_dof)_\d+',n)
                            or arm_joint_name(n, side))]
                    if joint:
                        if len(joint)>arm_end-arm:raise ValueError('more than 7 arm joints')
                        add(primary,joint,list(range(arm,arm+len(joint))));consumed.update(joint)
                    grippers=[i for i,n in enumerate(names) if i not in consumed and n == side+'_gripper']
                    if grippers:
                        add(primary, grippers, [LAYOUT[f'{side}_gripper'][0]]);consumed.update(grippers)
                    hands=[i for i,n in enumerate(names) if n.startswith(('hand_'+side+'.',side+'_hand_',side+'.hand.','k'+side.title()+'Hand'))]
                    if len(hands)>hand_end-hand:raise ValueError('more than 24 hand joints')
                    if hands:
                        dst=[hand+int(names[i].rsplit('.',1)[1])-1 for i in hands] if all(re.fullmatch('hand_'+side+r'\.\d+',names[i]) for i in hands) else list(range(hand,hand+len(hands)))
                        if any(d<hand or d>=hand_end for d in dst):raise ValueError('hand index outside24')
                        add(primary,hands,dst);consumed.update(hands)
                if supplemental in features:
                    ns=feature_names(features[supplemental])
                    joint=[i for i,n in enumerate(ns) if re.fullmatch(side+r'_arm_(?:q|target_dof)_\d+',n)]
                    if joint:
                        if len(joint)!=7:raise ValueError('supplemental arm schema changed')
                        add(supplemental,joint,list(range(arm,arm_end)))
            excluded=[names[i] for i in range(len(names)) if i not in consumed]
            # Explicitly unsupported anatomy, not an arbitrary silent drop.
            if any(not re.fullmatch(r'(left|right)_(hip|knee|ankle).*|waist_.*|head_(yaw|pitch|roll)_joint|active_camera_(yaw|pitch)',n) for n in excluded):
                raise ValueError(f'unmapped named fields: {excluded}')
        else:
            # AgiBot's converted head-camera contract explicitly documents side/order.
            if not head_contract or 'left xyz followed by right xyz' not in head_contract.get('position','') or 'xyzw' not in head_contract.get('orientation',''):
                raise ValueError('unnamed source needs an explicit physical mapping contract')
            prefix='observation.state' if kind=='state' else 'action'
            pk=prefix+'.end.position.head_camera';qk=prefix+'.end.orientation.head_camera'
            if features[pk]['shape']!=[6] or features[qk]['shape']!=[8]:raise ValueError('AgiBot EEF shape changed')
            for s,side in enumerate(('left', 'right')):
                add(pk,list(range(s*3,s*3+3)),list(range(*LAYOUT[f'{side}_xyz'])))
                add(qk,list(range(s*4,s*4+4)),list(range(*LAYOUT[f'{side}_rot6d'])),'quat_xyzw')
            if info.get('robot_type') == 'agibot_g1_dexhand':
                # Same audited mapping/fingerprint as the current norm producer.
                # Runtime source contracts explicitly suppress its yaw-rate slot:
                # canonical94 slot 84 is linear vz in this training project.
                for suffix,width in [('.joint',14),('.effector',12),('.head',2),('.waist',2)]:
                    if features[prefix+suffix]['shape'] != [width]:raise ValueError('AgiBot named subfield shape changed')
                if features[primary]['shape'] not in ([[30],[36]] if kind=='state' else [[32]]):raise ValueError('AgiBot packed shape changed')
                for index,side in enumerate(('left', 'right')):
                    hand = LAYOUT[f'{side}_hand'][0]
                    add(prefix+'.joint',list(range(index*7,index*7+7)),list(range(*LAYOUT[f'{side}_joint'])))
                    add(prefix+'.effector',list(range(index*6,index*6+6)),list(range(hand,hand+6)))
                add(prefix+'.waist',[1],[LAYOUT['torso'][0]])
                if kind=='action':
                    if features['action.robot.velocity']['shape'] != [2]:raise ValueError('AgiBot velocity shape changed')
                    add('action.robot.velocity',[0,1],[LAYOUT['base_velocity'][0],LAYOUT['base_velocity'][1]-1])
                excluded=['head yaw/pitch and waist pitch: no canonical94 slots',
                          'joint.current_value is electrical current; robot.position is pose, not velocity']
            else:
                excluded=['unnamed joint/effector/head/waist/robot.velocity: requires source ordering contract']
        if not ops:raise ValueError('empty mapping')
        result['fields'][kind]=ops; result['excluded'][kind]=excluded
    result['complete']=not any('requires source ordering' in x for v in result['excluded'].values() for x in v)
    return result
