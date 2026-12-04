# The learners of the medoutcon comparator of mediation-static (X135; plan X5 5.5).
#
# Each nuisance is fitted with the class the subject's truth cell uses, or, for medoutcon's own
# pseudo-regressions, the correctly specified class of medoutcon's target:
#   g, q   logistic GLM on every covariate medoutcon passes (A ~ W; Z ~ A + W)
#   b      logistic GLM on every covariate plus A x M2 (Y ~ M + Z + A + W + A:M2)
#   h, r   logistic regression on the law's true logit (P(A = 1 | M, W); P(Z = 1 | A, M, W))
#   u      least squares per (A, Z) cell on 1 and E[b(a', z, M, W) c | A = a', Z = z, W]
#   v      least squares per A arm on 1 and E[sum_z q(z | a', W) b(a', z, M, W) | A, W]
# The law and the features are transcribed from tests/studies/_mediation_static_law.py and
# tests/studies/mediation_static_reference.py, whose NumPy mirror uses the same classes;
# tests/unit/test_mediation_static_reference.py reads the coefficients below back.

# The laws' coefficients (Law in _mediation_static_law.py): S and S0.
mediation_laws <- list(
  S = list(
    g = c(-0.2, 0.8, -0.6, 0.4), q = c(-0.4, 1.0, 0.6, 0.3), m1 = c(-0.3, 0.9, 0.8, -0.5),
    m2 = c(0.5, 0.6, 0.4, 0.3), y = c(-0.8, 0.5, 0.6, 0.5, 0.4, 0.3, 0.4, -0.3, 0.2),
    has_z = TRUE
  ),
  S0 = list(
    g = c(-0.2, 0.8, -0.6, 0.4), q = c(-0.4, 1.0, 0.6, 0.3), m1 = c(-0.3, 0.9, 0.0, -0.5),
    m2 = c(0.5, 0.0, 0.4, 0.3), y = c(-0.8, 0.5, 0.0, 0.5, 0.4, 0.3, 0.4, -0.3, 0.2),
    has_z = FALSE
  )
)
# Gauss-Hermite nodes of every feature (km = 20, the subject's), and medoutcon's precision bound.
MEDIATION_KM <- 20L
MEDIATION_PRECISION <- 1e-5

expit <- function(x) 1 / (1 + exp(-x))
level <- function(p, value) if (value == 1) p else 1 - p

hermite_nodes <- function(km) {
  # Probabilists' Gauss-Hermite by Golub-Welsch; weights normalized to sum to one
  # (numpy.polynomial.hermite_e.hermegauss, divided by its sum).
  off <- sqrt(seq_len(km - 1L))
  jacobi <- matrix(0, km, km)
  jacobi[cbind(seq_len(km - 1L), seq_len(km - 1L) + 1L)] <- off
  jacobi[cbind(seq_len(km - 1L) + 1L, seq_len(km - 1L))] <- off
  decomposition <- eigen(jacobi, symmetric = TRUE)
  weights <- decomposition$vectors[1, ]^2
  ord <- order(decomposition$values)
  list(nodes = decomposition$values[ord], weights = (weights / sum(weights))[ord])
}
MEDIATION_GH <- hermite_nodes(MEDIATION_KM)

law_g1 <- function(L, w1, w2, w3) expit(L$g[1] + L$g[2] * w1 + L$g[3] * w2 + L$g[4] * w3)
law_q1 <- function(L, a, w1, w3) {
  if (!L$has_z) return(0 * w1)
  expit(L$q[1] + L$q[2] * a + L$q[3] * w1 + L$q[4] * w3)
}
law_m1 <- function(L, a, z, w2) expit(L$m1[1] + L$m1[2] * a + L$m1[3] * z + L$m1[4] * w2)
law_m2 <- function(L, a, z, m1, w1) L$m2[1] * a + L$m2[2] * z + L$m2[3] * m1 + L$m2[4] * w1
law_b <- function(L, a, z, m1, m2, w1, w2, w3) {
  c <- L$y
  expit(c[1] + c[2] * a + c[3] * z + c[4] * m1 + c[5] * m2 + c[6] * a * m2 + c[7] * w1 +
          c[8] * w2 + c[9] * w3)
}
law_m_density <- function(L, a, z, m1, m2, w1, w2) {
  # M1 is 0 or 1, a scalar inside the features' quadrature or a column of the data; the
  # arithmetic form keeps the length of p1 (ifelse would take the length of a scalar m1).
  p1 <- law_m1(L, a, z, w2)
  (m1 * p1 + (1 - m1) * (1 - p1)) * exp(-0.5 * (m2 - law_m2(L, a, z, m1, w1))^2)
}
law_m_given_a <- function(L, a, m1, m2, w1, w2, w3) {
  if (!L$has_z) return(law_m_density(L, a, 0, m1, m2, w1, w2))
  q <- law_q1(L, a, w1, w3)
  q * law_m_density(L, a, 1, m1, m2, w1, w2) + (1 - q) * law_m_density(L, a, 0, m1, m2, w1, w2)
}
law_h1 <- function(L, m1, m2, w1, w2, w3) {
  g <- law_g1(L, w1, w2, w3)
  one <- g * law_m_given_a(L, 1, m1, m2, w1, w2, w3)
  zero <- (1 - g) * law_m_given_a(L, 0, m1, m2, w1, w2, w3)
  one / (one + zero)
}
law_r1 <- function(L, a, m1, m2, w1, w2, w3) {
  if (!L$has_z) return(0 * w1)
  law_q1(L, a, w1, w3) * law_m_density(L, a, 1, m1, m2, w1, w2) /
    law_m_given_a(L, a, m1, m2, w1, w2, w3)
}

clip_propensity <- function(p, bound) {
  p <- pmin(pmax(p, MEDIATION_PRECISION), 1 - MEDIATION_PRECISION)
  pmin(pmax(p, bound), 1 - bound)
}

u_feature <- function(L, w1, w2, w3, treated, control, z, bound) {
  # E[b(a', z, M, W) c(z, M, W) | A = a', Z = z, W], c = g(a') q(z|a') h(a*) / (g(a*) r(z|a',M)
  # h(a')) with g and h bounded as medoutcon bounds them (mediation_static_reference.u_feature).
  a <- treated
  zz <- if (L$has_z) z else 0
  g <- law_g1(L, w1, w2, w3)
  ratio_g <- clip_propensity(level(g, a), bound) / clip_propensity(level(g, control), bound)
  q <- if (L$has_z) level(law_q1(L, a, w1, w3), zz) else 1
  out <- 0 * w1
  for (m1 in c(0, 1)) {
    pm <- level(law_m1(L, a, zz, w2), m1)
    for (k in seq_along(MEDIATION_GH$nodes)) {
      m2 <- law_m2(L, a, zz, m1, w1) + MEDIATION_GH$nodes[[k]]
      h <- law_h1(L, m1, m2, w1, w2, w3)
      ratio_h <- clip_propensity(level(h, control), bound) / clip_propensity(level(h, a), bound)
      ratio_z <- if (L$has_z) q / level(law_r1(L, a, m1, m2, w1, w2, w3), zz) else 1
      out <- out + pm * MEDIATION_GH$weights[[k]] * law_b(L, a, zz, m1, m2, w1, w2, w3) *
        ratio_g * ratio_z * ratio_h
    }
  }
  out
}

v_feature <- function(L, a, w1, w2, w3, treated) {
  # E[sum_z q(z | a', W) b(a', z, M, W) | A = a, W] (true_pseudo_features' v column).
  zs <- if (L$has_z) c(0, 1) else 0
  out <- 0 * w1
  for (z in zs) {
    pz <- if (L$has_z) level(law_q1(L, a, w1, w3), z) else 1
    for (m1 in c(0, 1)) {
      pm <- level(law_m1(L, a, z, w2), m1)
      for (k in seq_along(MEDIATION_GH$nodes)) {
        m2 <- law_m2(L, a, z, m1, w1) + MEDIATION_GH$nodes[[k]]
        mass <- pz * pm * MEDIATION_GH$weights[[k]]
        if (L$has_z) {
          one <- law_b(L, treated, 1, m1, m2, w1, w2, w3)
          zero <- law_b(L, treated, 0, m1, m2, w1, w2, w3)
          qt <- law_q1(L, treated, w1, w3)
          out <- out + mass * (qt * one + (1 - qt) * zero)
        } else {
          out <- out + mass * law_b(L, treated, 0, m1, m2, w1, w2, w3)
        }
      }
    }
  }
  out
}

logistic_fit <- function(x, y) {
  # Unpenalized logistic MLE with an intercept, iterated to machine precision.
  fit <- stats::glm.fit(cbind(1, x), y, family = stats::binomial(),
                        control = stats::glm.control(epsilon = 1e-14, maxit = 100L))
  if (!fit$converged) stop("a matched logistic GLM did not converge")
  if (anyNA(fit$coefficients)) stop("a matched logistic GLM is rank deficient")
  fit$coefficients
}
logistic_predict <- function(beta, x) as.numeric(expit(cbind(1, x) %*% beta))
least_squares <- function(x, y) {
  beta <- stats::lm.fit(cbind(1, x), y)$coefficients
  if (anyNA(beta)) stop("a matched least-squares fit is rank deficient")
  beta
}

matched_design <- function(role, L, X, params) {
  # The design a role's model reads from medoutcon's task columns.
  w1 <- X$W_1
  w2 <- X$W_2
  w3 <- X$W_3
  switch(role,
    glm = as.matrix(X),
    glm_am2 = cbind(as.matrix(X), X$A * X$M_2),
    h = cbind(qlogis(pmin(pmax(law_h1(L, X$M_1, X$M_2, w1, w2, w3), 1e-12), 1 - 1e-12))),
    r = cbind(qlogis(pmin(pmax(law_r1(L, X$A, X$M_1, X$M_2, w1, w2, w3), 1e-12), 1 - 1e-12))),
    stop(sprintf("no matched design for role %s", role))
  )
}

Lrnr_x135_matched <- R6::R6Class(
  classname = "Lrnr_x135_matched",
  inherit = sl3::Lrnr_base,
  portable = TRUE,
  class = TRUE,
  public = list(
    initialize = function(role, law, contrast, bound, ...) {
      super$initialize(params = list(role = role, law = law, contrast = contrast, bound = bound))
    }
  ),
  private = list(
    .properties = c("continuous", "binomial"),
    .train = function(task) {
      p <- self$params
      L <- mediation_laws[[p$law]]
      X <- as.data.frame(task$X)
      y <- as.numeric(task$Y)
      if (p$role %in% c("glm", "glm_am2", "h", "r")) {
        x <- matched_design(p$role, L, X, p)
        keep <- apply(x, 2, function(column) stats::sd(column) > 0)
        return(list(keep = keep, beta = logistic_fit(x[, keep, drop = FALSE], y)))
      }
      if (p$role == "u") {
        # medoutcon predicts u only at A = a'; a cell with A != a' is fitted on the same
        # feature, unused.  Without a second Z level (natural effects, Z := 1) Z is ignored.
        levels <- sort(unique(X$Z))
        coef <- list()
        for (arm in c(0, 1)) {
          for (z in levels) {
            rows <- X$A == arm & X$Z == z
            feature <- u_feature(L, X$W_1[rows], X$W_2[rows], X$W_3[rows],
                                 p$contrast[1], p$contrast[2], z, p$bound)
            coef[[paste(arm, z)]] <- least_squares(cbind(feature), y[rows])
          }
        }
        return(list(levels = levels, coef = coef))
      }
      if (p$role == "v") {
        coef <- list()
        for (arm in c(0, 1)) {
          rows <- X$A == arm
          feature <- v_feature(L, arm, X$W_1[rows], X$W_2[rows], X$W_3[rows], p$contrast[1])
          coef[[as.character(arm)]] <- least_squares(cbind(feature), y[rows])
        }
        return(list(coef = coef))
      }
      stop(sprintf("no matched learner for role %s", p$role))
    },
    .predict = function(task) {
      p <- self$params
      L <- mediation_laws[[p$law]]
      fit <- private$.fit_object
      X <- as.data.frame(task$X)
      if (p$role %in% c("glm", "glm_am2", "h", "r")) {
        x <- matched_design(p$role, L, X, p)
        return(logistic_predict(fit$beta, x[, fit$keep, drop = FALSE]))
      }
      out <- rep(NA_real_, nrow(X))
      if (p$role == "u") {
        for (arm in c(0, 1)) {
          for (z in c(0, 1)) {
            rows <- X$A == arm & X$Z == z
            if (!any(rows)) next
            cell <- if (z %in% fit$levels) z else fit$levels[[1]]
            beta <- fit$coef[[paste(arm, cell)]]
            feature <- u_feature(L, X$W_1[rows], X$W_2[rows], X$W_3[rows],
                                 p$contrast[1], p$contrast[2], cell, p$bound)
            out[rows] <- beta[[1]] + beta[[2]] * feature
          }
        }
      } else if (p$role == "v") {
        for (arm in c(0, 1)) {
          rows <- X$A == arm
          if (!any(rows)) next
          beta <- fit$coef[[as.character(arm)]]
          feature <- v_feature(L, arm, X$W_1[rows], X$W_2[rows], X$W_3[rows], p$contrast[1])
          out[rows] <- beta[[1]] + beta[[2]] * feature
        }
      }
      if (anyNA(out)) stop(sprintf("the matched %s learner left a row unpredicted", p$role))
      out
    }
  )
)

matched_learners <- function(law, contrast, bound) {
  make <- function(role) Lrnr_x135_matched$new(role, law, contrast, bound)
  list(
    g_learners = make("glm"), h_learners = make("h"), b_learners = make("glm_am2"),
    q_learners = make("glm"), r_learners = make("r"), u_learners = make("u"),
    v_learners = make("v")
  )
}
