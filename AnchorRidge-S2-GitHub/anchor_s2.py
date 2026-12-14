"""AnchorRidge S2. One shared displacement map with scalar ridge regularization."""
import numpy as np


def _series(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or not all(a.shape) or not np.isfinite(a).all():
        raise ValueError("Expected finite [T,C] or [T]")
    return a


def _gram(z, width):
    """Exact pooled Gram of all sliding rows, without materializing them."""
    n = len(z) - width + 1
    if n < 1:
        raise ValueError("Not enough observations")
    # First row via cross-correlation. Shift both lags by one by deleting
    # the first outer product and adding the one entering at the far end.
    size = 1 << (len(z)-1).bit_length()
    freq = np.zeros(size//2+1, complex)
    chunk = max(1, 2**20//size)
    for i in range(0, z.shape[1], chunk):
        x = np.ascontiguousarray(z[:, i:i+chunk].T)
        f = np.fft.rfft(x[:, :n], n=size).conj()
        freq += (f * np.fft.rfft(x, n=size)).sum(0)
    g = np.empty((width, width))
    g[0] = np.fft.irfft(freq, n=size)[:width]
    g[:, 0] = g[0]
    g[1:, 1:] = z[n:] @ z[n:].T - z[:width-1] @ z[:width-1].T
    for i in range(1, width):
        g[i, 1:] += g[i-1, :-1]
    return g / (n*z.shape[1])


def _moments(z,L,H):
    g = _gram(z,L+H)
    g -= g[L-1:L].copy()
    g -= g[:,L-1:L].copy()
    return g[:L-1,:L-1],g[:L-1,L:],max(0.,float(np.trace(g[L:,L:])/H))


class AnchorRidgeS2:
    """fit(train, validation) on adjacent segments. predict returns [batch,H,channels]."""
    def __init__(self,lookback,horizon):
        if type(lookback)!=int or type(horizon)!=int or lookback<2 or horizon<1:
            raise ValueError("Expected integers L>=2 and H>=1")
        self.L,self.H = lookback,horizon

    def fit(self,train,validation):
        t,v = _series(train),_series(validation)
        L,H = self.L,self.H
        if t.shape[1]!=v.shape[1] or len(t)<L+H or len(v)<H:
            raise ValueError("Need matching channels, train >= L+H and validation >= H")
        # Scale for equal channel weighting. The map itself acts in original units.
        sd = t.std(0)
        sd[sd<1e-8] = 1.
        mu = t.mean(0)
        g,b,_ = _moments((t-mu)/sd,L,H)
        gv,bv,base = _moments((np.concatenate((t[-L:],v))-mu)/sd,L,H)
        s,q = np.linalg.eigh(g)
        scale = max(float(s.mean()),1e-14)
        rhs = q.T@b
        def solve(lam):
            return q@(rhs/(np.maximum(s,0.)+lam*scale)[:,None])
        path = [(None,base)]
        for exponent in range(4,-6,-1):
            lam = 10.**exponent
            w = solve(lam)
            mse = base+float(np.sum(w*(gv@w-2*bv)))/H
            if not np.isfinite(mse):
                raise FloatingPointError("Nonfinite validation score")
            path.append((lam,max(0.,mse)))
        # Strongest shrinkage within the original AnchorRidge 0.5% tolerance.
        limit = min(mse for _,mse in path)*1.005+1e-12
        lam,loss = next(pair for pair in path if pair[1]<=limit)
        self.W = solve(lam) if lam is not None else np.empty((0,0))
        self.C = t.shape[1]
        self.report = dict(ridge=lam,parameters=self.W.size,repeat_val=base,val_mse=loss,
                           val_origins=len(v)-H+1,path=path)
        return self

    def predict(self,windows):
        if not hasattr(self,'W'):
            raise RuntimeError("Fit the model first")
        x = np.asarray(windows,dtype=np.float64)
        if x.ndim==1:
            x = x[:,None]
        if x.ndim==2:
            x = x[None]
        if x.ndim!=3 or not len(x) or x.shape[1:]!=(self.L,self.C) or not np.isfinite(x).all():
            raise ValueError("Expected finite [B,L,C], [L,C] or [L]")
        last = x[:,-1:]
        if not self.W.size:
            return np.broadcast_to(last,(len(x),self.H,self.C)).copy()
        rows = (x[:,:-1]-last).transpose(0,2,1).reshape(-1,self.L-1)
        return last+(rows@self.W).reshape(len(x),self.C,self.H).transpose(0,2,1)

    def save(self,path):
        import json
        with open(path,'wb') as f:
            np.savez_compressed(f,W=self.W,meta=json.dumps(['S2',self.L,self.H,self.C,self.report]))

    @classmethod
    def load(cls,path):
        import json
        with np.load(path,allow_pickle=False) as f:
            tag,L,H,C,report = json.loads(str(f['meta']))
            if tag!='S2' or f['W'].shape not in ((0,0),(L-1,H)):
                raise ValueError("Invalid S2 checkpoint")
            m = cls(L,H)
            m.C,m.W,m.report = C,f['W'],report
            return m
