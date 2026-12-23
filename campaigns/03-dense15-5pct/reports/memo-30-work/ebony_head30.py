#!/usr/bin/env python3
"""memo-30 lane B (Ebony): how perplexity is defined for a shortlist head (HS), as code. Not wired to a dump; only --selfcheck was run.

A shortlist head reads a cheap screen for every vocabulary row, takes the screen's top M rows as the set S, and computes the
served head's exact rows only on S. The greedy token is the exact argmax over S. For the perplexity gate every token needs a
probability, so the rows outside S get a declared logit, and the gate scores that full distribution:
  screen  a * screen + b                         (a, b fitted on the calibration text; Learning to Screen's definition)
  cap     min(a * screen + b, smallest exact logit in S)   (a row outside S can never outrank a row inside)
  flat    one shared logit, set so that the rows outside S hold a fixed total mass mu (fitted; no screen value is used)
hybrid(exact, screen, M, tgt, tail, a, b, mu) returns per row: -log p(target), target inside S, exact argmax inside S.
Host test E30-3 in ebony-night.md calls this on teacher-forced post-norm states (exact = the dequantised served head, as in
memo-20's tom_t10_planes.py; screen = the plane-s matrix or the int8 sketch). Every number it would print is *host*."""
import sys
import numpy as np


def lse(x): m = x.max(1, keepdims=True); return (m + np.log(np.exp(x - m).sum(1, keepdims=True)))[:, 0]


def hybrid(exact, screen, M, tgt, tail='cap', a=1.0, b=0.0, mu=0.01):
    n, V = exact.shape; ar = np.arange(n)
    S = np.zeros((n, V), bool)
    S[ar[:, None], np.argpartition(-screen, M - 1, axis=1)[:, :M]] = True
    ex = np.where(S, exact, -np.inf)
    if M == V: lg = exact.astype(np.float64)
    elif tail == 'flat':
        lg = np.where(S, exact, (lse(ex) + np.log(mu / (1 - mu)) - np.log(V - M))[:, None])
    else:
        t = a * screen + b
        if tail == 'cap': t = np.minimum(t, np.where(S, exact, np.inf).min(1, keepdims=True))
        lg = np.where(S, exact, t)
    return lse(lg) - lg[ar, tgt], S[ar, tgt], ex.argmax(1) == exact.argmax(1)


def selfcheck():
    rng = np.random.default_rng(0); n, V, M = 64, 500, 32
    exact = rng.standard_normal((n, V)) * 3; tgt = rng.integers(0, V, n); ar = np.arange(n)
    ref = lse(exact) - exact[ar, tgt]
    for tail in ('screen', 'cap', 'flat'):
        assert np.allclose(hybrid(exact, exact, V, tgt, tail)[0], ref)                 # M = V is the stock head
    nll, ins, top = hybrid(exact, exact, M, tgt, 'screen')
    assert np.allclose(nll, ref) and top.all() and ins.mean() < 0.2                    # a perfect screen changes nothing
    nll, ins, top = hybrid(exact, exact, M, tgt, 'cap')
    assert np.allclose(nll, ref)
    nll, ins, top = hybrid(exact, exact, M, tgt, 'flat', mu=0.05)
    assert np.allclose(np.exp(-nll[~ins]), 0.05 / (V - M))                             # every outside row holds mu / (V - M)
    noisy = exact + rng.standard_normal((n, V)) * 6                                    # a bad screen with large over-estimates
    bad, _, _ = hybrid(exact, noisy, M, tgt, 'screen'); cap, _, top = hybrid(exact, noisy, M, tgt, 'cap')
    assert bad.mean() > cap.mean() and np.isfinite(cap).all()                          # the cap bounds the damage (R43's failure)
    print('selfcheck ok: M = V and a perfect screen reproduce the stock loss; flat puts mu outside S; the cap bounds a bad screen '
          '(mean loss %.2f stock, %.2f uncapped, %.2f capped; argmax kept on %.2f)' % (ref.mean(), bad.mean(), cap.mean(), top.mean()))


if __name__ == '__main__':
    selfcheck() if sys.argv[1:] == ['--selfcheck'] else sys.exit(__doc__)
