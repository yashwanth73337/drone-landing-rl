"""Static tip-over test: the S500-shaped drone rests on one skid at a given tilt, motors off, on a
still flat surface. Prints the final tilt after 4 s. Run from the repo root:
  python -m v8.scripts.tip_angle"""
import numpy as np, pybullet as p
from v7.envs import s500 as S
from v6_drop.envs import lmf2_params as P
c=p.connect(p.DIRECT); p.setGravity(0,0,-9.81); p.setTimeStep(0.01)
g=p.createMultiBody(0,p.createCollisionShape(p.GEOM_BOX,halfExtents=[3,3,.5]),-1,[0,0,-.5])
b=p.loadURDF(S.URDF,[0,0,1],flags=p.URDF_USE_INERTIA_FROM_FILE)
p.changeDynamics(g,-1,lateralFriction=1.0); p.changeDynamics(b,-1,lateralFriction=.5,linearDamping=P.LINEAR_DAMPING,angularDamping=P.ANGULAR_DAMPING)
print('mass',p.getDynamicsInfo(b,-1)[0],'com offset',p.getDynamicsInfo(b,-1)[3])
def run(ax,d):
    q=p.getQuaternionFromEuler([np.radians(d) if ax=='side' else 0,np.radians(d) if ax=='fwd' else 0,0])
    R=np.array(p.getMatrixFromQuaternion(q)).reshape(3,3); z=-S.lowest_z(R,np.zeros(3))
    p.resetBasePositionAndOrientation(b,[0,0,z],q); p.resetBaseVelocity(b,[0,0,0],[0,0,0])
    for _ in range(400): p.stepSimulation()
    R=np.array(p.getMatrixFromQuaternion(p.getBasePositionAndOrientation(b)[1])).reshape(3,3)
    return np.degrees(np.arccos(np.clip(R[2,2],-1,1)))
for ax in('side','fwd'):
    for d in (15,20,22,24,25,26,27,28,29,30,32,35): print(ax,d,round(run(ax,d),1))
