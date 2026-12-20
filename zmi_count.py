"""
Zero- and Max-Inflated count model (ZMI), with a Negative Binomial (ZMINB) or Poisson (ZMIP) count part.
statsmodels has no such model, so it is written here. Nothing to run here; run_models.py imports it.

Why: with the 6:00-22:00 window y runs 0..16 and the data has TWO spikes:
  - lots of 0s   (the product never runs out that day)
  - lots of 16s  (the product is out of stock the whole day)
A ZINB only handles the first. This model handles both.

How it works. Every store x product x day is one of three types:
  1. "safe" day      -> 0 hours for sure                        (probability pi0)
  2. "full-day" day  -> 16 hours for sure                       (probability piM)
  3. "normal" day    -> hours come from a count distribution    (probability piC = 1 - pi0 - piM)
pi0, piM, piC come from a 3-way logistic (multinomial logit) on the inflation features Z.
The count part is a Negative Binomial (mean mu = exp(X b), dispersion alpha) or a Poisson.
Because a day only has 16 hours, the count part is capped ("censored") at 16:
P(count = 16) = P(count >= 16), so it never puts probability above 16.

  P(y = 0)        = pi0 + piC * f(0)
  P(y = 16)       = piM + piC * P(count >= 16)
  P(y = k), 0<k<16 = piC * f(k)

With full=False the full-day type is switched off, which gives an ordinary zero-inflated model
(ZIP / ZINB), still capped at 16. We use this class for ZIP and ZINB too, so all four inflated models
are fitted the same way.

All parameters (both logistic parts, the count coefficients and alpha) are estimated together by
maximum likelihood, with an exact gradient so it fits in a minute or two.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, digamma, logsumexp, expit


class ZeroMaxInflated:
    def __init__(self, y, X, Z, max_y=16, dist="nb", full=True):
        self.y = np.asarray(y, dtype=float)
        self.X = np.asarray(X, dtype=float)
        self.Z = np.asarray(Z, dtype=float)
        self.xnames, self.znames = list(X.columns), list(Z.columns)
        self.M, self.dist, self.full = max_y, dist, full     # full=False -> plain zero-inflated (ZIP / ZINB)
        self.kx, self.kz = self.X.shape[1], self.Z.shape[1]
        self.nz = 2 * self.kz if full else self.kz
        self.k = self.nz + self.kx + (1 if dist == "nb" else 0)
        self.names = ([f"zero_{n}" for n in self.znames] + ([f"full_{n}" for n in self.znames] if full else [])
                      + self.xnames + (["log_alpha"] if dist == "nb" else []))

    # ---------- pieces ----------
    def _split(self, p):
        kz, kx, nz = self.kz, self.kx, self.nz
        g0 = p[:kz]
        gM = p[kz:2 * kz] if self.full else None
        b = p[nz:nz + kx]
        la = p[-1] if self.dist == "nb" else None
        return g0, gM, b, la

    def _count_logpmf(self, mu, la, kk):
        """log f(k) for every row and every k in kk (rows x len(kk)), plus d/dlog(mu) and d/dlog(alpha)."""
        mu = mu[:, None]
        if self.dist == "poisson":
            lf = kk * np.log(mu) - mu - gammaln(kk + 1)
            return lf, kk - mu, None
        r = np.exp(-la)                                  # r = 1/alpha
        lf = (gammaln(kk + r) - gammaln(r) - gammaln(kk + 1)
              + r * np.log(r / (r + mu)) + kk * np.log(mu / (r + mu)))
        dlogmu = r * (kk - mu) / (r + mu)
        dr = digamma(kk + r) - digamma(r) + np.log(r / (r + mu)) + (mu - kk) / (r + mu)
        return lf, dlogmu, -r * dr                       # d/dlog(alpha) = d/dr * (-r)

    def _pieces(self, p, X, Z, y):
        g0, gM, b, la = self._split(p)
        etaM = Z @ gM if self.full else np.full(len(Z), -np.inf)     # no full-day type -> piM = 0
        eta = np.column_stack([Z @ g0, etaM, np.zeros(len(Z))])
        logpi = eta - logsumexp(eta, axis=1, keepdims=True)          # log pi0, log piM, log piC
        mu = np.exp(np.clip(X @ b, -30, 30))
        kk = np.arange(self.M, dtype=float)[None, :]                 # 0..M-1
        lf, dmu, dal = self._count_logpmf(mu, la, kk)
        f = np.exp(lf)
        S = np.clip(1 - f.sum(axis=1), 1e-300, None)                 # P(count >= M)
        return logpi, mu, lf, f, dmu, dal, S

    # ---------- likelihood and gradient ----------
    def loglikeobs(self, p, X=None, Z=None, y=None, grad=False):
        X = self.X if X is None else np.asarray(X, float)
        Z = self.Z if Z is None else np.asarray(Z, float)
        y = self.y if y is None else np.asarray(y, float)
        logpi, mu, lf, f, dmu, dal, S = self._pieces(p, X, Z, y)
        pi = np.exp(logpi)
        n = len(y)
        is0, isM = y == 0, y == self.M
        mid = ~is0 & ~isM
        yi = np.clip(y, 0, self.M - 1).astype(int)
        # count-part probability g of the observed value, and its derivatives
        g = np.where(isM, S, f[np.arange(n), yi])
        g_mu = np.where(isM, -(f * dmu).sum(axis=1), f[np.arange(n), yi] * dmu[np.arange(n), yi])
        a = np.column_stack([is0.astype(float), isM.astype(float), g])     # a_j: P(y | type j)
        L = (pi * a).sum(axis=1)
        L = np.clip(L, 1e-300, None)
        ll = np.log(L)
        if not grad:
            return ll
        # d ll / d eta_j = pi_j (a_j / L - 1)  for the two logistic parts (eta of type C is fixed at 0)
        d_eta = pi[:, :2] * (a[:, :2] / L[:, None] - 1)
        d_logmu = pi[:, 2] * g_mu / L
        G = [Z * d_eta[:, [0]]] + ([Z * d_eta[:, [1]]] if self.full else []) + [X * d_logmu[:, None]]
        if self.dist == "nb":
            g_al = np.where(isM, -(f * dal).sum(axis=1), f[np.arange(n), yi] * dal[np.arange(n), yi])
            G.append((pi[:, 2] * g_al / L)[:, None])
        return ll, np.hstack(G)

    def fit(self, start, maxiter=5000):
        def nll(p):
            ll, G = self.loglikeobs(p, grad=True)
            return -ll.sum(), -G.sum(axis=0)
        res = minimize(nll, start, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        self.params = pd.Series(res.x, index=self.names)
        self.converged = bool(res.success)
        self.message = str(res.message)
        self.llf = -res.fun
        self.nobs = len(self.y)
        self.aic = 2 * self.k - 2 * self.llf
        self.bic = self.k * np.log(self.nobs) - 2 * self.llf
        # standard errors from the numerical derivative of the exact gradient (the Hessian)
        score = lambda p: self.loglikeobs(p, grad=True)[1].sum(axis=0)
        s0, H = score(res.x), np.zeros((self.k, self.k))
        for i in range(self.k):                          # one extra gradient per parameter
            step = 1e-5 * max(1.0, abs(res.x[i]))
            p = res.x.copy()
            p[i] += step
            H[:, i] = (score(p) - s0) / step
        try:
            cov = np.linalg.inv(-(H + H.T) / 2)
            d = np.diag(cov)
            # a non-positive variance means that parameter is poorly pinned down by the data: show NaN
            self.bse = pd.Series(np.where(d > 0, np.sqrt(np.abs(d)), np.nan), index=self.names)
        except np.linalg.LinAlgError:
            self.bse = pd.Series(np.nan, index=self.names)
        return self

    # ---------- predictions ----------
    def predict(self, X, Z):
        """Expected hours, P(0 hours), P(16 hours), and the type probabilities, for new rows."""
        logpi, mu, lf, f, dmu, dal, S = self._pieces(self.params.values, np.asarray(X, float),
                                                       np.asarray(Z, float), None)
        pi = np.exp(logpi)
        kk = np.arange(self.M)
        mean_count = (f * kk).sum(axis=1) + self.M * S
        return pd.DataFrame({"y_hat": pi[:, 1] * self.M + pi[:, 2] * mean_count,
                             "p_zero": pi[:, 0] + pi[:, 2] * f[:, 0],
                             "p_full": pi[:, 1] + pi[:, 2] * S,
                             "pi_safe": pi[:, 0], "pi_fullday": pi[:, 1]})

    def summary(self):
        z = self.params / self.bse
        from scipy.stats import norm
        t = pd.DataFrame({"coef": self.params, "std err": self.bse, "z": z, "P>|z|": 2 * norm.sf(z.abs())})
        kind = "Zero-and-full-day-inflated" if self.full else "Zero-inflated"
        head = (f"{kind} {'Negative Binomial' if self.dist == 'nb' else 'Poisson'}, capped at "
                f"{self.M}\nobs = {self.nobs} | params = {self.k} | log-lik = {self.llf:.1f} | "
                f"AIC = {self.aic:.1f} | BIC = {self.bic:.1f} | converged = {self.converged} ({self.message})\n")
        if self.dist == "nb":
            head += f"alpha = {np.exp(self.params['log_alpha']):.4f}\n"
        return head + t.round(4).to_string()
