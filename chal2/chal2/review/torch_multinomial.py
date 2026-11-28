#!/usr/bin/env python3
"""Float64 L-BFGS multinomial logistic regression, matching sklearn's objective.

For three or more classes, sklearn minimises mean cross-entropy plus
||W||^2 / (2*C*n), with an unpenalised intercept. This implementation avoids a
slow reference BLAS on the remote host and can run on a bounded CUDA device.
"""
import numpy as np
import torch
from torch.nn import functional as F


class Multinomial:
    def __init__(self, c_value=.1, max_iter=700, tol=1e-7, device='cuda'):
        self.c_value, self.max_iter, self.tol = c_value, max_iter, tol
        self.device = torch.device(device)

    def fit(self, features, labels, initial=None):
        self.classes_, inverse = np.unique(labels, return_inverse=True)
        if len(self.classes_) < 3:
            raise ValueError('This helper implements the multinomial, not sklearn binary, objective')
        x = torch.as_tensor(features, dtype=torch.float64, device=self.device)
        y = torch.as_tensor(inverse, dtype=torch.int64, device=self.device)
        if initial is None:
            w = torch.zeros((len(self.classes_), x.shape[1]), dtype=x.dtype, device=x.device)
            b = torch.zeros(len(self.classes_), dtype=x.dtype, device=x.device)
        else:
            w = torch.tensor(initial[0], dtype=x.dtype, device=x.device)
            b = torch.tensor(initial[1], dtype=x.dtype, device=x.device)
            if w.shape != (len(self.classes_), x.shape[1]) or b.shape != (len(self.classes_),):
                raise ValueError('Initial logistic parameters have incompatible dimensions')
        self.weight, self.bias = torch.nn.Parameter(w), torch.nn.Parameter(b)
        optimizer = torch.optim.LBFGS([self.weight, self.bias], max_iter=self.max_iter,
            tolerance_grad=self.tol, tolerance_change=1e-12, history_size=20, line_search_fn='strong_wolfe')

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(x@self.weight.T+self.bias, y) + self.weight.square().sum()/(2.*self.c_value*len(y))
            loss.backward()
            return loss

        optimizer.step(closure)
        final = float(closure().detach())
        gradient = max(float(p.grad.abs().max()) for p in [self.weight, self.bias])
        state = optimizer.state[self.weight]
        self.diagnostics = {'iterations': int(state['n_iter']), 'evaluations': int(state['func_evals']),
                            'objective': final, 'maximum_gradient': gradient, 'dtype': 'float64',
                            'device': str(self.device), 'C': self.c_value}
        if not np.isfinite(final) or gradient > 1e-5:
            raise RuntimeError('Logistic fit has not converged: '+str(self.diagnostics))
        self.weight.requires_grad_(False); self.bias.requires_grad_(False)
        self.coef_ = self.weight.detach().cpu().numpy()
        self.intercept_ = self.bias.detach().cpu().numpy()
        self.n_iter_ = np.array([state['n_iter']])
        return self

    @torch.inference_mode()
    def predict_log_proba(self, features):
        x = torch.as_tensor(features, dtype=torch.float64, device=self.device)
        return F.log_softmax(x@self.weight.T+self.bias, dim=1).cpu().numpy()


def verify(device='cuda'):
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(17)
    x = rng.normal(size=(257, 17))
    labels = np.argmax(x@rng.normal(size=(17, 5))+rng.normal(size=(257, 5)), axis=1)
    test = rng.normal(size=(73, 17))
    reference = LogisticRegression(C=.1, tol=1e-10, max_iter=1000).fit(x, labels)
    candidate = Multinomial(tol=1e-9, device=device).fit(x, labels)
    difference = float(np.max(np.abs(reference.predict_log_proba(test)-candidate.predict_log_proba(test))))
    assert difference < 2e-4, difference
    warm = Multinomial(tol=1e-9, device=device).fit(x, labels,
        initial=(candidate.coef_+rng.normal(scale=.01, size=candidate.coef_.shape), candidate.intercept_))
    warm_difference = float(np.max(np.abs(candidate.predict_log_proba(test)-warm.predict_log_proba(test))))
    assert warm_difference < 2e-4, warm_difference
    return {'maximum_log_probability_difference': difference, 'sklearn_iterations': int(reference.n_iter_.max()),
            'warm_start_maximum_log_probability_difference': warm_difference,
            'torch': candidate.diagnostics, 'passed': True}
