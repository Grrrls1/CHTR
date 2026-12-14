"""Fast CPU regression checks for the supplement. No reference dataset required."""
from common import *
from ablations import optimize,fixed
from blind import match
import unittest

class Controls(unittest.TestCase):
    def test_r4(self):
        p=np.array([[x,13,6] for x in range(12,40)],np.float32)
        mask=np.zeros((256,256),bool);mask[10:22,8:45]=True
        ps=[p[:1],p]
        ink=r.SoftInk(ps,[mask,mask],mask)
        w=optimize(ink,ps,move=False)
        verify(ps,w,'W')
        self.assertNotEqual(w[1][10,2],p[10,2])
        for k in ('R2','R3','R4'):
            v=optimize(ink,ps,width=k=='R4',mask=k!='R2')
            for x,y in zip(v,ink.solve(k,ps)):np.testing.assert_array_equal(x,y)
            verify(ps,v,k)
        for width in (None,17):
            self.assertEqual(datahash(ps),datahash(fixed(ps,width)))
    def test_audit(self):
        m=np.zeros((12,12),bool);m[1:4,1:8]=1
        n=m.T.copy()
        x,y=np.array([1,2]),np.array([7,2])
        a=[(m,x,y,False),(n,x[::-1],y[::-1],False)]
        b=[a[1],(m,y,x,False)]
        out=match(a,b)
        self.assertEqual((out['matched'],out['order'],out['direction']),(2,0,.5))
        self.assertEqual(match(a,[])['missing'],2)
        self.assertEqual(match(a,[(m,x,y,True)])['uncertain'],1)
        self.assertEqual(match(a,[(m,x,x,False)])['short'],1)
if __name__=='__main__':unittest.main()
