import numpy as np
from scipy.optimize import minimize, NonlinearConstraint


# ============================================================
# SSVI Gatheral-Jacquier
# y = log(K / F)
# theta(T) = ATM total variance
# ============================================================

def ssvi_w(y, theta, rho, eta, gamma):
    theta = np.asarray(theta)
    phi = eta * theta ** (-gamma)
    z = phi * y + rho

    return 0.5 * theta * (
        1.0
        + rho * phi * y
        + np.sqrt(z * z + 1.0 - rho * rho)
    )


def ssvi_slice_derivatives(y, theta, rho, eta, gamma):
    """
    Analytic derivatives wrt y.
    Returns w, w_y, w_yy.
    """
    phi = eta * theta ** (-gamma)
    z = phi * y + rho
    s = np.sqrt(z * z + 1.0 - rho * rho)

    w = 0.5 * theta * (1.0 + rho * phi * y + s)

    wy = 0.5 * theta * (
        rho * phi + phi * z / s
    )

    wyy = 0.5 * theta * (
        phi * phi * (1.0 - rho * rho) / (s ** 3)
    )

    return w, wy, wyy


def dupire_denominator_y(y, theta, rho, eta, gamma):
    """
    Denominator in Gatheral form using y = log(K/F).
    If your system uses x = log(F/K), then x = -y.
    """
    w, wy, wyy = ssvi_slice_derivatives(y, theta, rho, eta, gamma)

    return (
        1.0
        - y * wy / (2.0 * w)
        + 0.5 * wyy
        + 0.25 * (-0.25 - 1.0 / w + y * y / (w * w)) * wy * wy
    )


# ============================================================
# Parameter transform
# params = [log_theta_0, ..., log_theta_{nt-1}, alpha_rho, log_eta, beta_gamma]
# ============================================================

def unpack_params(params, nt):
    log_theta = params[:nt]
    alpha_rho = params[nt]
    log_eta = params[nt + 1]
    beta_gamma = params[nt + 2]

    theta = np.exp(log_theta)
    rho = np.tanh(alpha_rho)
    eta = np.exp(log_eta)
    gamma = 1.0 / (1.0 + np.exp(-beta_gamma))

    return theta, rho, eta, gamma


def ssvi_surface(params, y, nt):
    theta, rho, eta, gamma = unpack_params(params, nt)

    W = np.zeros((len(y), nt))

    for j in range(nt):
        W[:, j] = ssvi_w(
            y=y,
            theta=theta[j],
            rho=rho,
            eta=eta,
            gamma=gamma,
        )

    return W


# ============================================================
# Objective
# ============================================================

def objective(params, y, w_target, weights=None):
    nt = w_target.shape[1]
    W = ssvi_surface(params, y, nt)

    if weights is None:
        weights = np.ones_like(w_target)

    err = W - w_target
    return np.sum(weights * err * err)


# ============================================================
# Constraints
# ============================================================

def theta_increasing_constraint(params, nt):
    theta, _, _, _ = unpack_params(params, nt)
    return np.diff(theta)


def calendar_constraint(params, y, nt):
    W = ssvi_surface(params, y, nt)
    return np.diff(W, axis=1).ravel()


def butterfly_sufficient_constraint_1(params, nt):
    """
    Gatheral-Jacquier sufficient condition:
        theta * phi(theta) * (1 + |rho|) < 4

    Return positive quantity:
        4 - theta*phi*(1+abs(rho))
    """
    theta, rho, eta, gamma = unpack_params(params, nt)
    phi = eta * theta ** (-gamma)

    return 4.0 - theta * phi * (1.0 + abs(rho))


def butterfly_sufficient_constraint_2(params, nt):
    """
    Gatheral-Jacquier sufficient condition:
        theta * phi(theta)^2 * (1 + |rho|) <= 4

    Return positive quantity:
        4 - theta*phi^2*(1+abs(rho))
    """
    theta, rho, eta, gamma = unpack_params(params, nt)
    phi = eta * theta ** (-gamma)

    return 4.0 - theta * phi * phi * (1.0 + abs(rho))


def dupire_denominator_constraint(params, y_check, nt):
    theta, rho, eta, gamma = unpack_params(params, nt)

    vals = []

    for j in range(nt):
        D = dupire_denominator_y(
            y=y_check,
            theta=theta[j],
            rho=rho,
            eta=eta,
            gamma=gamma,
        )
        vals.append(D)

    return np.concatenate(vals)


# ============================================================
# Calibration
# ============================================================

def fit_ssvi_gatheral_jacquier(
    y,
    w_target,
    weights=None,
    y_check=None,
    eps_calendar=0.0,
    eps_butterfly=1e-10,
    eps_dupire=0.0,
):
    """
    y        : log-moneyness log(K/F), shape (ny,)
    w_target: total variance surface, shape (ny, nt)

    Returns calibrated theta_j, rho, eta, gamma.
    """

    ny, nt = w_target.shape

    if y_check is None:
        y_check = np.linspace(y.min(), y.max(), 5 * len(y))

    # Initial theta from ATM node
    atm_idx = np.argmin(np.abs(y))
    theta0 = np.maximum(w_target[atm_idx, :], 1e-8)

    # Enforce increasing initial theta
    theta0 = np.maximum.accumulate(theta0)

    rho0 = -0.3
    eta0 = 0.5
    gamma0 = 0.5

    x0 = np.r_[
        np.log(theta0),
        np.arctanh(rho0),
        np.log(eta0),
        np.log(gamma0 / (1.0 - gamma0)),
    ]

    constraints = [
        NonlinearConstraint(
            lambda p: theta_increasing_constraint(p, nt),
            eps_calendar,
            np.inf,
        ),
        NonlinearConstraint(
            lambda p: calendar_constraint(p, y_check, nt),
            eps_calendar,
            np.inf,
        ),
        NonlinearConstraint(
            lambda p: butterfly_sufficient_constraint_1(p, nt),
            eps_butterfly,
            np.inf,
        ),
        NonlinearConstraint(
            lambda p: butterfly_sufficient_constraint_2(p, nt),
            eps_butterfly,
            np.inf,
        ),
        NonlinearConstraint(
            lambda p: dupire_denominator_constraint(p, y_check, nt),
            eps_dupire,
            np.inf,
        ),
    ]

    res = minimize(
        lambda p: objective(p, y, w_target, weights),
        x0,
        method="trust-constr",
        constraints=constraints,
        options={
            "verbose": 3,
            "maxiter": 1000,
            "gtol": 1e-9,
            "xtol": 1e-9,
        },
    )

    theta, rho, eta, gamma = unpack_params(res.x, nt)
    w_fit = ssvi_surface(res.x, y, nt)

    return {
        "success": res.success,
        "message": res.message,
        "result": res,
        "theta": theta,
        "rho": rho,
        "eta": eta,
        "gamma": gamma,
        "w_fit": w_fit,
        "y_check": y_check,
        "min_calendar": calendar_constraint(res.x, y_check, nt).min(),
        "min_butterfly_1": butterfly_sufficient_constraint_1(res.x, nt).min(),
        "min_butterfly_2": butterfly_sufficient_constraint_2(res.x, nt).min(),
        "min_dupire_denominator": dupire_denominator_constraint(res.x, y_check, nt).min(),
    }


# ============================================================
# Example
# ============================================================

if __name__ == "__main__":

    ny = 31
    nt = 8

    y = np.linspace(-0.5, 0.5, ny)

    true_theta = np.linspace(0.02, 0.18, nt)
    true_rho = -0.45
    true_eta = 0.7
    true_gamma = 0.45

    w_target = np.zeros((ny, nt))

    for j in range(nt):
        w_target[:, j] = ssvi_w(
            y=y,
            theta=true_theta[j],
            rho=true_rho,
            eta=true_eta,
            gamma=true_gamma,
        )

    rng = np.random.default_rng(123)
    w_target *= 1.0 + 0.005 * rng.normal(size=w_target.shape)
    w_target = np.maximum(w_target, 1e-8)

    fit = fit_ssvi_gatheral_jacquier(
        y=y,
        w_target=w_target,
        eps_calendar=0.0,
        eps_butterfly=1e-10,
        eps_dupire=0.0,
    )

    print("success:", fit["success"])
    print("message:", fit["message"])
    print("rho:", fit["rho"])
    print("eta:", fit["eta"])
    print("gamma:", fit["gamma"])
    print("theta:", fit["theta"])
    print("min calendar:", fit["min_calendar"])
    print("min butterfly 1:", fit["min_butterfly_1"])
    print("min butterfly 2:", fit["min_butterfly_2"])
    print("min Dupire denominator:", fit["min_dupire_denominator"])