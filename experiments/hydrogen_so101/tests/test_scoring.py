"""Headless contact, footprint and instance scoring checks for the scanned objects."""

import unittest
from collections import Counter

import mujoco

from evaluation import delivered_objects, explicit_kind, held_objects, object_kind, object_names
from simulation import HOME, ROOT


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(ROOT / "scenes" / "clutter.xml"))
        cls.buses = [name for name in object_names(cls.model) if object_kind(name) == "bus"]

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:6] = self.data.ctrl[:] = HOME
        mujoco.mj_forward(self.model, self.data)

    def place_bus(self, index, x, y, z):
        # Test fixtures only. Production motion always uses the actuators.
        body = self.model.body(self.buses[index])
        start = self.model.jnt_qposadr[body.jntadr[0]]
        self.data.qpos[start:start + 3] = [x, y, z]
        mujoco.mj_forward(self.model, self.data)

    def test_request_labels(self):
        for request, kind in [
            ("버스 하나 뽑아줘", "bus"), ("one school bus", "bus"),
            ("범고래", "orca"), ("코뿔소", "rhino"), ("안드로이드", "android"),
            ("두 머리 용 모형", "dragon"), ("버스 말고 다른 물건", None),
            ("버스 또는 코뿔소", None), ("아무거나", None),
        ]:
            with self.subTest(request=request):
                self.assertEqual(explicit_kind(request), kind)

    def test_instances_and_multiple_deliveries(self):
        kinds = Counter(map(object_kind, object_names(self.model)))
        self.assertEqual(kinds, dict(bus=4, android=4, rhino=4, dragon=4, orca=4))
        self.assertEqual(delivered_objects(self.model, self.data), [])
        self.place_bus(0, .18, -.18, .015)
        self.place_bus(1, .22, -.18, .015)
        mujoco.mj_step(self.model, self.data, nstep=400)
        self.assertEqual(delivered_objects(self.model, self.data), self.buses[:2])
        self.data.qvel[self.model.body(self.buses[0]).dofadr[0]] = .07
        self.assertEqual(delivered_objects(self.model, self.data), [self.buses[1]])

    def test_hovering_and_overhanging_meshes_are_excluded(self):
        self.place_bus(0, .20, -.18, .12)
        self.assertEqual(delivered_objects(self.model, self.data), [])
        self.place_bus(0, .20, -.14, .0038)
        self.assertEqual(delivered_objects(self.model, self.data), [])

    def test_extra_object_on_top_of_bus_is_also_counted(self):
        model = mujoco.MjModel.from_xml_string("""
          <mujoco><worldbody>
            <geom name="drop_zone" type="box" size=".06 .047 .002"/>
            <body name="goods_01_bus" pos="0 0 .012"><freejoint/>
              <geom type="box" size=".02 .02 .01"/></body>
            <body name="goods_02_dragon" pos="0 0 .034"><freejoint/>
              <geom type="box" size=".01 .01 .01"/></body>
          </worldbody></mujoco>
        """)
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data, nstep=500)
        self.assertEqual(delivered_objects(model, data), ["goods_01_bus", "goods_02_dragon"])

    def test_lift_needs_both_jaws(self):
        model = mujoco.MjModel.from_xml_string("""
          <mujoco><worldbody>
            <body name="gripper" pos="-.0199 0 .125"><geom type="sphere" size=".01"/></body>
            <body name="moving_jaw_so101_v1" pos=".0199 0 .125"><geom type="sphere" size=".01"/></body>
            <body name="goods_01_bus" pos="0 0 .125"><freejoint/><geom type="sphere" size=".01"/></body>
          </worldbody></mujoco>
        """)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertEqual(held_objects(model, data), ["goods_01_bus"])
        data.qpos[0] = .001
        mujoco.mj_forward(model, data)
        self.assertEqual(held_objects(model, data), [])
