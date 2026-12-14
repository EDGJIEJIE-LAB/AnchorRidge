import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import tempfile
import unittest
import numpy as np
import anchor_s2 as ar
from anchor_s2 import AnchorRidgeS2 as Model


def windows(y,d):
    return np.lib.stride_tricks.sliding_window_view(y,d,axis=0)


class Checks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)
        self.y = self.rng.normal(size=(640,3))

    def test_fft_all_windows(self):
        for n,c,d in [(8,1,8),(32,8,7),(33,5,8),(733,1,720),(20,766,13)]:
            x=self.rng.normal(size=(n,c))
            z=windows(x,d).reshape(-1,d)
            np.testing.assert_allclose(ar._gram(x,d),z.T@z/len(z),atol=2e-12)

    def test_all_solutions_match_explicit_windows(self):
        for L,H in [(2,1),(16,15),(31,7),(12,48)]:
            m=Model(L,H).fit(self.y[:400],self.y[400:550])
            sd=self.y[:400].std(0)
            def rows(y):
                z=windows(y/sd,L+H).reshape(-1,L+H)
                z=z-z[:,L-1:L]
                return z[:,:L-1],z[:,L:]
            x,y=rows(self.y[:400])
            a,b=rows(self.y[400-L:550])
            g=x.T@x
            for lam,val in m.report['path']:
                if lam is not None:
                    w=np.linalg.solve(g+lam*np.eye(L-1)*np.trace(g)/(L-1),x.T@y)
                    loss=np.mean((a@w-b)**2)
                else:
                    loss=np.mean(b*b)
                self.assertAlmostEqual(loss,val,places=9)
            f=m.predict(windows(self.y[400-L:550],L+H)[:,:,:L].transpose(0,2,1))
            truth=windows(self.y[400:550],H).transpose(0,2,1)
            self.assertAlmostEqual(np.mean(((f-truth)/sd)**2),m.report['val_mse'],places=10)

    def test_invariance(self):
        m=Model(24,16).fit(self.y[:400],self.y[400:550])
        x=self.y[540:564]
        a=m.predict(x)
        shift=np.array([100.,-12.,9.])
        scale=np.array([.2,7.,4.])
        np.testing.assert_allclose(m.predict(x*scale+shift),a*scale+shift,atol=1e-11)
        np.testing.assert_allclose(m.predict(x[:,::-1]),a[:,:,::-1],atol=1e-11)
        np.testing.assert_allclose(m.predict(np.stack([x,x]))[0],a[0],atol=1e-11)

    def test_constant_minimum(self):
        m=Model(6,2).fit(np.ones(8),np.ones(2))
        self.assertEqual(m.W.size,0)
        np.testing.assert_array_equal(m.predict(np.arange(6.)),np.full((1,2,1),5.))

    def test_period_without_clock(self):
        y=np.tile(np.arange(7.),90)
        m=Model(30,15).fit(y[:400],y[400:500])
        self.assertLess(np.mean((m.predict(y[470:500])[0,:,0]-y[500:515])**2),1e-6)

    def test_checkpoint_and_no_future(self):
        for y in [self.y,np.ones_like(self.y)]:
            m=Model(48,8).fit(y[:400],y[400:500])
            f=m.predict(y[452:500])
            y[500:]+=600
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'model.npz'
                m.save(path)
                b=Model.load(path)
                np.testing.assert_array_equal(b.predict(y[452:500]),f)
                with np.load(path,allow_pickle=False) as z:
                    self.assertEqual(set(z.files),{'W','meta'})

    def test_invalid_atomic_fit(self):
        m=Model(24,12)
        with self.assertRaises(RuntimeError):
            m.predict(self.y[:24])
        m.fit(self.y[:400],self.y[400:500])
        a=m.predict(self.y[:24])
        for invalid in [self.y[:10],self.y[:,0],np.full((40,3),np.nan)]:
            with self.assertRaises(ValueError):
                m.fit(self.y,invalid)
        np.testing.assert_array_equal(a,m.predict(self.y[:24]))
        with self.assertRaises(ValueError):
            m.predict(self.y[:23])

    def test_wide(self):
        y=self.rng.normal(size=(180,862))
        m=Model(24,12).fit(y[:120],y[120:])
        self.assertEqual(m.predict(y[-24:]).shape,(1,12,862))
        self.assertLessEqual(m.report['parameters'],23*12)

    def test_univariate_input_shapes(self):
        y = self.y[:, 0]
        m = Model(36, 12).fit(y[:400], y[400:500])
        window = y[464:500]
        pred = m.predict(window)
        self.assertEqual(pred.shape, (1, 12, 1))
        np.testing.assert_allclose(pred, m.predict(window[:, None]))
        np.testing.assert_allclose(pred, m.predict(window[None, :, None]))

    def test_selection_rule(self):
        m = Model(24, 12).fit(self.y[:400], self.y[400:500])
        path = m.report['path']
        self.assertEqual([r for r, _ in path], [None] + [10.**i for i in range(4,-6,-1)])
        limit = min(loss for _, loss in path) * 1.005 + 1e-12
        selected = next(item for item in path if item[1] <= limit)
        self.assertEqual(selected, (m.report['ridge'], m.report['val_mse']))


if __name__ == '__main__':
    unittest.main()

