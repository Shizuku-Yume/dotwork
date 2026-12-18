"""Offline pattern acceptance on a synthetic, horizontal-arm cutting form."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from fabric_bake import PREVIEW
from look_098 import build


# Independent synthetic sections, y / radius X / radius Z / centre Z.
SECTIONS=np.array([[.40,.138,.069,-.011],[.75,.157,.071,-.009],
                   [.90,.155,.090,-.020],[.95,.157,.100,-.017],
                   [1.0,.137,.091,-.007],[1.05,.105,.066,.008],
                   [1.10,.087,.069,.017],[1.15,.098,.082,.010],
                   [1.20,.112,.106,.026],[1.225,.121,.115,.028],
                   [1.26,.132,.101,.015],[1.30,.145,.085,-.005],
                   [1.35,.144,.058,-.014],[1.375,.053,.043,-.004],
                   [1.415,.049,.041,-.002]])


def form():
    k=48
    a=np.arange(k)*2*np.pi/k
    p=np.concatenate([np.column_stack((rx*np.sin(a),np.full(k,y),z+rz*np.cos(a)))
                      for y,rx,rz,z in SECTIONS[1:]])
    j=np.arange(k)
    f=np.concatenate([np.vstack((np.column_stack((j,(j+1)%k,j+k)),
                                 np.column_stack(((j+1)%k,(j+1)%k+k,j+k))))+i*k
                      for i in range(len(SECTIONS)-2)])
    # Two leg lasts down to the floor and two arm lasts horizontal at the
    # shoulder. These are fixtures only; build() must not return them.
    for sign in (-1,1):
        leg=np.vstack([np.column_stack((sign*.079+.074*np.sin(a),np.full(k,h),
                                        -.012+.066*np.cos(a))) for h in (0.,.76)])
        arm=np.vstack([np.column_stack((np.full(k,sign*x),1.306+.035*np.sin(a),
                                        -.006+.041*np.cos(a))) for x in (.146,.55)])
        for last in (leg,arm):
            start=len(p)
            p=np.vstack((p,last))
            f=np.vstack((f,f[:2*k]+start))
    return dict(p=p, f=f, n=np.zeros_like(p), uv=np.zeros((len(p),2)),
                j=np.zeros((len(p),4),int), w=np.tile([1,0,0,0],(len(p),1)),
                palette=['Jnt_C_Hip'])


def hits_back(tri,x,y):
    rear=tri[np.max(tri[:,:,2],axis=1)<0]
    a,b,c=rear[:,:,:2].transpose(1,0,2)
    def cross(v,w): return v[:,0]*w[:,1]-v[:,1]*w[:,0]
    ab,bc,ca=b-a,c-b,a-c
    q=np.array([x,y])
    v=np.stack((cross(ab,q-a),cross(bc,q-b),cross(ca,q-c)))
    return np.any(np.all(v>=0,axis=0)|np.all(v<=0,axis=0))


class Qipao(unittest.TestCase):
    def test_five_levels(self):
        body=form()
        for lv,(vmax,fmax) in enumerate(((12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502))):
            with self.subTest(level=lv):
                pieces=build(body,lv)
                self.assertLessEqual(len({(m,c) for _,m,c,_ in pieces}),8)
                v=f=0
                triangles=[]
                for mesh,mat,col,mode in pieces:
                    self.assertIn(mat,PREVIEW)
                    self.assertRegex(col,'^[0-9A-Fa-f]{6}$')
                    self.assertIn(mode,('fit','skirt','dress'))
                    p,n,uv,idx=[mesh[k] for k in ('p','n','uv','f')]
                    self.assertTrue(np.isfinite(p).all())
                    np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=1e-5)
                    self.assertTrue(((uv>=0)&(uv<=1)).all())
                    self.assertTrue(((idx>=0)&(idx<len(p))).all())
                    t=p[idx]; triangles.append(t)
                    self.assertGreater(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1).min(),1e-10)
                    v+=len(p);f+=len(idx)
                print(f'098 L{lv}: {v} vertices, {f} triangles')
                self.assertLessEqual(v,vmax);self.assertLessEqual(f,fmax)
                tri=np.vstack(triangles)
                # Test outer cloth AND lining, including facet interiors, not just control points.
                for q in (tri.reshape(-1,3),tri.mean(axis=1),.5*(tri[:,1]+tri[:,2])):
                    x,y,z=q.T
                    rx,rz,cz=[np.interp(y,SECTIONS[:,0],col) for col in SECTIONS.T[1:]]
                    self.assertGreater(np.min((x/rx)**2+((z-cz)/rz)**2),1.)
                    # Horizontal synthetic arm shafts, including their inboard transition.
                    arm=(abs(x)>.146)&(abs(x)<.48)
                    self.assertTrue(np.all(((y[arm]-1.306)/.035)**2+((z[arm]+.006)/.041)**2>1))
                self.assertFalse(hits_back(tri,0,1.25))
                self.assertFalse(hits_back(tri,.019,1.25))
                self.assertTrue(hits_back(tri,.019,1.345))
                self.assertTrue(hits_back(tri,0,1.145))
                self.assertTrue(hits_back(tri,0,1.359))
                self.assertTrue(hits_back(tri,.074,1.25))
                gores = [g['p'] for g,_,_,mode in pieces if mode=='dress']
                for panel in gores:
                    self.assertLess(panel[:,1].min(), .79)
                    self.assertGreater(panel[:,1].max(), 1.35)
                p=np.vstack(gores)
                self.assertGreater(p[p[:,0]>.13,1].min()-p[p[:,0]<-.13,1].min(),.19)

    def test_lowered_arms_do_not_widen_waist(self):
        body = form()
        lowered = body['p'].copy()
        arms = abs(lowered[:,0]) > .20
        lowered[arms,1] -= .93*(abs(lowered[arms,0])-.15)
        for (original, *_), (changed, *_) in zip(build(body, 2), build(dict(body, p=lowered), 2)):
            np.testing.assert_allclose(original['p'], changed['p'], atol=1e-6)

    def test_dress_follows_form(self):
        small=form()
        wide=dict(small,p=small['p']*[1.26,1,1.18])
        a,b=(build(data,2)[0][0]['p'] for data in (small,wide))
        self.assertGreater(np.max(b[:,0])-np.max(a[:,0]),.018)


if __name__=='__main__':
    unittest.main()
