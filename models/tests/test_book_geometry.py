import unittest
import numpy as np
from models.scripts.evaluate_book_geometry import section, apply, select


class GeometryTest(unittest.TestCase):
    def test_bar(self):
        m = np.zeros((256,256),bool)
        m[10:21] = True
        p = np.array([[8,12,10],[12,12,10],[16,12,10]],np.float32)
        d,h = section(p,m)
        self.assertEqual(h['accepted'],1)
        np.testing.assert_array_equal(apply([p],[d],0,0)[0],p)
        expected = p.copy()
        expected[1] = [12,14,10.25]
        np.testing.assert_array_equal(apply([p],[d],2,.25)[0],expected)
        crossing = m.copy()
        crossing[:,10:15] = True
        self.assertEqual(section(p,crossing)[1]['outside_canvas'],1)
        self.assertEqual(section(p[:1],m)[1]['short'],1)
        self.assertEqual(apply([],[],2,.25),[])
        m[:10] = True
        self.assertEqual(section(p,m)[1]['outside_canvas'],1)
        self.assertEqual(section(p,m*False)[1]['outside_mask'],1)

    def test_gate(self):
        a = dict(A=[.8,.7,.6,5],B=[.9,.7,.6,5],C=[.81,.71,.597,5])
        self.assertIsNone(select(a))
        a.update(C=[.81,.71,.6,5],D=[.82,.71,.6,5])
        self.assertEqual(select(a),'D')
