###########################################
### FIT OF EXPONENTIALS TO A HISTOGRAM
###########################################
# Model of the counts per unit of x (e.g. ns) in a histogram with edges:
#     dN/dx = sum_k A_k exp(-(x - x_low) / tau_k) + c          (x_low: lower end of the fit range = edges[0])
# with n_components exponentials and (if with_constant) a constant c, e.g. uncorrelated background.
# Binned Poisson likelihood fit: the expected counts are the exact integrals of the model over the bins, so components
# with tau comparable to the bin width and bins with few or no entries are fitted correctly (a chi2 fit with sqrt(N)
# errors would be biased by them). Parameters as logarithms (they stay positive); uncertainties from the curvature of
# the likelihood.
#
#     fit = exponential_fit.fit_exponentials(edges, counts, n_components=2, with_constant=True)
#     fit["tau"], fit["err_tau"], fit["n_pairs"]       # per component, sorted by tau; n_pairs: counts in the fit range
#     fit["constant"], fit["n_constant"]                # c (counts per unit of x) and its counts in the fit range
#     fit["expected"]                                   # (n_components [+ 1], n_bins): expected counts of every component
#     fit["chi2_ndf"]                                   # Pearson chi2 / ndf of the histogram against the fit
# With fixed_tau (list of n_components values) the decay times are fixed and only the amplitudes (and c) are fitted,
# e.g. known lifetimes; err_tau is 0 then.

import numpy as np
import scipy.optimize as scipy_optimize

# -----------------------------------------

### expected counts of every component in the bins [low, high) (relative to the start of the fit range)
# parameters: [log A_1 ... log A_n, log tau_1 ... log tau_n (, log c)]; returns (n_components (+ 1), n_bins)
def component_counts(parameters, low, high, n_components, with_constant):
    amplitudes = np.exp(parameters[:n_components])
    taus = np.exp(parameters[n_components:2 * n_components])
    n_rows = n_components + 1 if with_constant else n_components
    counts = np.zeros((n_rows, len(low)))
    for k in range(n_components):
        counts[k] = amplitudes[k] * taus[k] * (np.exp(-low / taus[k]) - np.exp(-high / taus[k]))
    if with_constant:
        counts[n_components] = np.exp(parameters[2 * n_components]) * (high - low)
    return counts

### negative Poisson log likelihood (without the constant term log n!)
def negative_log_likelihood(parameters, low, high, observed, n_components, with_constant):
    expected = np.sum(component_counts(parameters, low, high, n_components, with_constant), axis=0)
    expected = np.maximum(expected, 1e-300)
    return np.sum(expected - observed * np.log(expected))

### numerical second derivatives of a function at x (central differences, step h per parameter)
def hessian(function, x, h):
    n = len(x)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            x_pp = x.copy(); x_pp[i] += h[i]; x_pp[j] += h[j]
            x_pm = x.copy(); x_pm[i] += h[i]; x_pm[j] -= h[j]
            x_mp = x.copy(); x_mp[i] -= h[i]; x_mp[j] += h[j]
            x_mm = x.copy(); x_mm[i] -= h[i]; x_mm[j] -= h[j]
            matrix[i, j] = (function(x_pp) - function(x_pm) - function(x_mp) + function(x_mm)) / (4 * h[i] * h[j])
            matrix[j, i] = matrix[i, j]
    return matrix

### uncertainties of log tau from the inverse of the Hessian of the likelihood; if it cannot be inverted (e.g. the
# constant went to 0 and its logarithm to -infinity), the Hessian of the exponentials alone (constant fixed) is used
def uncertainties_of_log_tau(function, parameters, n_components):
    n_used = len(parameters)
    while n_used >= 2 * n_components:
        def partial_function(used):
            full = parameters.copy()
            full[:n_used] = used
            return function(full)
        try:
            covariance = np.linalg.inv(hessian(partial_function, parameters[:n_used].copy(), np.full(n_used, 1e-4)))
            variances = np.diag(covariance)[n_components:2 * n_components]
            if np.all(np.isfinite(variances)) and np.all(variances > 0):
                return np.sqrt(variances)
        except np.linalg.LinAlgError:
            pass
        n_used -= 1
    return np.full(n_components, np.nan)

### fit of n_components exponentials (and a constant) to the histogram (edges, counts); see the top of the file
# tau_start: start values of tau (list of n_components), default: log-spaced between 2 bins and 1/5 of the range
# fixed_tau: fixed values of tau (list of n_components), only the amplitudes (and c) are fitted
def fit_exponentials(edges, counts, n_components, with_constant=True, tau_start=None, fixed_tau=None):
    low = edges[:-1] - edges[0]
    high = edges[1:] - edges[0]
    observed = counts.astype(np.float64)
    length = high[-1]
    bin_width = high[0] - low[0]

    # start values
    if with_constant:
        tail = observed[int(0.8 * len(observed)):]
        constant_start = max(np.mean(tail) / bin_width, 1e-6)
    else:
        constant_start = 0.0
    if fixed_tau is not None:
        taus_start = np.asarray(fixed_tau, dtype=np.float64)
    elif tau_start is None:
        taus_start = np.geomspace(2 * bin_width, length / 5, n_components)
    else:
        taus_start = np.asarray(tau_start, dtype=np.float64)
    excess = max(np.sum(observed) - constant_start * length, 1.0)
    amplitudes_start = excess / n_components / taus_start
    start = np.concatenate((np.log(amplitudes_start), np.log(taus_start)))
    if with_constant:
        start = np.concatenate((start, [np.log(constant_start)]))

    def function(parameters):
        return negative_log_likelihood(parameters, low, high, observed, n_components, with_constant)

    if fixed_tau is None:
        free = np.ones(len(start), dtype=bool)
    else:   # the log tau are not fitted
        free = np.ones(len(start), dtype=bool)
        free[n_components:2 * n_components] = False

    def function_of_free(values):
        parameters = start.copy()
        parameters[free] = values
        return function(parameters)

    minimum = scipy_optimize.minimize(function_of_free, start[free], method="Nelder-Mead",
                                      options={"maxiter": 20000 * len(start), "maxfev": 20000 * len(start), "xatol": 1e-6, "fatol": 1e-6})
    minimum = scipy_optimize.minimize(function_of_free, minimum.x, method="L-BFGS-B")   # refine
    parameters = start.copy()
    parameters[free] = minimum.x
    if fixed_tau is None:
        err_log_tau = uncertainties_of_log_tau(function, parameters, n_components)
    else:
        err_log_tau = np.zeros(n_components)

    expected = component_counts(parameters, low, high, n_components, with_constant)
    total = np.sum(expected, axis=0)
    used = total > 0
    chi2 = np.sum((observed[used] - total[used]) ** 2 / total[used])
    taus = np.exp(parameters[n_components:2 * n_components])
    order = np.argsort(taus)

    fit = {}
    fit["tau"] = taus[order]
    fit["err_tau"] = (taus * err_log_tau)[order]
    fit["amplitude"] = np.exp(parameters[:n_components])[order]
    fit["n_pairs"] = np.sum(expected[:n_components], axis=1)[order]
    if with_constant:
        fit["constant"] = np.exp(parameters[2 * n_components])
        fit["n_constant"] = np.sum(expected[n_components])
        fit["expected"] = np.vstack((expected[:n_components][order], expected[n_components]))
    else:
        fit["constant"] = 0.0
        fit["n_constant"] = 0.0
        fit["expected"] = expected[order]
    fit["chi2_ndf"] = chi2 / max(np.count_nonzero(used) - len(parameters), 1)
    fit["ok"] = bool(np.isfinite(minimum.fun))
    return fit
