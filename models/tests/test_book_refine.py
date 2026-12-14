import unittest
import numpy as np
import torch
from models.scripts import book_refine as r


class RefineTests(unittest.TestCase):
    def test_constraints(self):
        p = np.array([[x,12,8] for x in range(9,30)],np.float32)
        m = np.zeros((256,256),bool)
        m[11:20,5:33] = True
        opt = r.SoftInk([p],[m],m)
        shift = torch.zeros(len(p),requires_grad=True)
        photo = opt.losses(shift,torch.zeros_like(shift),True)[0]
        grad, = torch.autograd.grad(photo,shift)
        self.assertLess(grad.sum().item(),0)
        with torch.no_grad():
            num = (opt.losses(shift+.01,torch.zeros_like(shift),False)[0]-opt.losses(shift-.01,torch.zeros_like(shift),False)[0])/.02
        self.assertAlmostEqual(num.item(),grad.sum().item(),delta=.005)
        for k,(q,) in r.variants([p],[m],m,r.VAL):
            np.testing.assert_array_equal(q[[0,-1]],p[[0,-1]])
            self.assertLessEqual(abs(q[:,1]-p[:,1]).max(),3.0001)
            if k!='A':
                self.assertGreater(q[:,1].mean(),12)
            if k!='R4':
                np.testing.assert_array_equal(q[:,2],p[:,2])
        self.assertEqual(len(list(r.variants([],[],m,r.VAL))),len(r.VAL))

    def test_ranking(self):
        a = dict(A=[.8,.6,.7,5],R1=[.9,.6,.7,5],G3=[1,1,1,0],AC1=[.9,.8,.697,5])
        self.assertIsNone(r.ranking(a)['selected'])
        a.update(R2=[.83,.61,.7,5],R3=[.81,.62,.7,5],R4=[.9,.8,.7,5.06])
        self.assertEqual(r.ranking(a)['selected'],'R2')

    def test_crossings(self):
        self.assertEqual(r.crossings(np.array([[0,0],[2,2],[0,2],[2,0]])),1)
