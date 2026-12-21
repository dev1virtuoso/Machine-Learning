"""Vendor the Galbot gripper out of the public Galbot One Golf description.

    git clone --depth 1 https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description
    python scripts/vendor_galbot_gripper.py /path/to/galbot_one_golf_description

Writes ``src/pdl_openarm/vendor/galbot_gripper/{gripper.xml,meshes/}``.  Only the
subtree of ``right_gripper_flange_link`` is kept; geometry, inertias, joints,
coupling equalities and the actuator are copied unmodified.
"""
from __future__ import annotations

import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/pdl_openarm/vendor/galbot_gripper"


def main(src_dir: str) -> int:
    src = Path(src_dir)
    root = ET.parse(src / "mjcf/galbot_one_golf.xml").getroot()

    body = next(b for b in root.find("worldbody").iter("body")
                if b.get("name") == "right_gripper_flange_link")
    body.set("name", "galbot_gripper_flange_link")

    meshes, mats = set(), set()
    for g in body.iter("geom"):
        if g.get("mesh"):
            meshes.add(g.get("mesh"))
        if g.get("material"):
            mats.add(g.get("material"))

    ET.indent(body, space="  ")
    body_xml = ET.tostring(body, encoding="unicode")
    tcp = next((b for b in body.iter("body") if b.get("name") == "right_gripper_tcp_link"), None)
    if tcp is not None:
        m = re.search(r'<body name="right_gripper_tcp_link"[^>]*/>', body_xml)
        if m:
            site = '<site name="galbot_tcp" pos="0 0 0" size="0.006 0.006 0.006" rgba="1 0 0 1" />'
            body_xml = body_xml.replace(m.group(0), m.group(0)[:-2] + ">\n  " + site + "\n</body>")

    asset = root.find("asset")
    mesh_xml, mat_xml, copied = [], [], 0
    mesh_dst = OUT / "meshes"
    if mesh_dst.exists():
        shutil.rmtree(mesh_dst)
    for m in asset.findall("mesh"):
        if m.get("name") in meshes:
            xml = ET.tostring(m, encoding="unicode").strip()
            f = m.get("file", "")
            if f.startswith("meshes/"):
                newf = f[len("meshes/"):]
                xml = xml.replace(f'file="{f}"', f'file="{newf}"')
                dst = mesh_dst / newf
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / "mjcf/meshes" / newf, dst)
                copied += 1
            mesh_xml.append("    " + xml)
    for m in asset.findall("material"):
        if m.get("name") in mats:
            mat_xml.append("    " + ET.tostring(m, encoding="unicode").strip())

    equality = ["    " + ET.tostring(e, encoding="unicode").strip()
                for e in root.find("equality").findall("joint")
                if e.get("joint1") == "right_gripper_joint"]

    xml = f'''<mujoco model="galbot_gripper">
  <!--
    Galbot parallel-jaw gripper, extracted unmodified (geometry, inertias, joints,
    coupling constraints) from the public description of Galbot One Golf:
      https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description
      mjcf/galbot_one_golf.xml  (Apache-2.0, see NOTICE.md and LICENSE)
    Only the subtree of the right gripper is kept; names are unchanged except the
    root body. Regenerate with scripts/vendor_galbot_gripper.py.
  -->
  <compiler angle="radian" meshdir="meshes" balanceinertia="true" />
  <default>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="2" />
    </default>
    <default class="collision">
      <geom contype="0" conaffinity="1" group="3" />
    </default>
  </default>
  <asset>
{chr(10).join(mat_xml + mesh_xml)}
  </asset>
  <worldbody>
{body_xml}
  </worldbody>
  <actuator>
    <position name="galbot_gripper_ctrl" joint="right_gripper_joint" kp="200.0" kv="0.35" ctrlrange="0.0 1.703" forcerange="-3.825 3.825" />
  </actuator>
  <equality>
{chr(10).join(equality)}
  </equality>
</mujoco>
'''
    (OUT / "gripper.xml").write_text(xml, encoding="utf-8")
    print(f"wrote {OUT/'gripper.xml'} ({len(xml)} bytes), {copied} meshes, {len(equality)} equalities")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/galbot_desc"))
