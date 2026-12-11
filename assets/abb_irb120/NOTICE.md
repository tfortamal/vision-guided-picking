# ABB IRB 120 model: source and licence

`meshes/*.stl` (visual meshes) and the arm's link and joint values in
`irb120_gripper.urdf` come from the ROS-Industrial `abb` repository,
package `abb_irb120_support` (model `irb120_3_58`), branch `kinetic-devel`:
https://github.com/ros-industrial/abb

Licensed under the Apache License, Version 2.0:
https://www.apache.org/licenses/LICENSE-2.0

Changes made here: the xacro macro was expanded by hand into a plain URDF,
collision meshes were left out (the simulation is kinematic), the colours were
set to ABB graphite white, and a simple two-finger gripper and a `tcp` link
were added. The gripper is not an ABB product.

ABB and IRB are trademarks of ABB. This project is not affiliated with or
endorsed by ABB.
