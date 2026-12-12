# cr2meta.R -- Standalone Base R implementation of cr2meta (v1.0.0)
# Small-sample CR2 bias-reduced linearization, Satterthwaite degrees of freedom,
# AHZ multi-parameter Wald F-tests, prediction intervals, and CHE/CE/HE working models.
#
# Author: Alexander Kuznetsov (alex@5steps.edu.sg)
# Affiliation: Center for Educational and Psychological Assessment (CEPA),
#   5 Steps Academy Private Limited, 143 East Coast Road, Singapore, 428833, Singapore
# ORCID: https://orcid.org/0009-0002-6652-3544
# Repository: https://github.com/5-Steps-Learning-Hub/cr2meta
# Reserved Zenodo Version DOI: 10.5281/zenodo.25071665 (https://doi.org/10.5281/zenodo.25071665)
# License: MIT (Uses only standard R distribution packages: 'base', 'stats', and 'utils';
#   zero external CRAN packages required)

CR2META_DF_WARN_THRESH <- 4.0 - 1e-11
CR2META_WHITENED_RANK_TOL <- 1e-10
CR2META_ESTIMABILITY_REL_TOL <- 1e-8
CR2META_SCORE_NOISE_MULT <- 64.0 * .Machine$double.eps
CR2META_MISSING_SENTINELS <- c("na", "nan", "null", "none")
CR2META_DD_SPLIT <- 134217729.0
CR2META_MAX_FINITE_EXP_LOG <- 709.782712893384

.cr2meta_ldexp <- function(x, sh) {
  rem <- as.integer(sh)
  out <- x
  while (rem > 500L) {
    out <- out * (2.0^500L)
    rem <- rem - 500L
  }
  while (rem < -500L) {
    out <- out * (2.0^(-500L))
    rem <- rem + 500L
  }
  if (rem != 0L) {
    out <- out * (2.0^rem)
  }
  out
}

.cr2meta_ldexp_vec <- function(vec, sh_vec) {
  v <- as.numeric(vec)
  if (length(sh_vec) == 1L) {
    return(.cr2meta_ldexp(v, as.integer(sh_vec)))
  }
  sh <- as.integer(sh_vec)
  for (i in seq_along(v)) {
    if (v[i] != 0.0 && sh[i] != 0L) {
      v[i] <- .cr2meta_ldexp(v[i], sh[i])
    }
  }
  v
}

.cr2meta_ldexp_rows <- function(mat, sh_rows) {
  out <- mat
  sh <- as.integer(sh_rows)
  for (i in seq_len(nrow(out))) {
    if (sh[i] != 0L) {
      out[i, ] <- .cr2meta_ldexp(out[i, ], sh[i])
    }
  }
  out
}

.cr2meta_frexp_exp <- function(mx) {
  if (!is.finite(mx) || mx <= 0.0) {
    return(0L)
  }
  off <- 0L
  val <- as.numeric(mx)
  while (val >= (2.0^512L)) {
    val <- val * (2.0^(-512L))
    off <- off + 512L
  }
  while (val < (2.0^(-512L))) {
    val <- val * (2.0^512L)
    off <- off - 512L
  }
  e <- as.integer(floor(log2(val)))
  p2 <- .cr2meta_ldexp(1.0, e)
  if (val >= 2.0 * p2) {
    e <- e + 1L
  } else if (val < p2) {
    e <- e - 1L
  }
  as.integer(e + 1L + off)
}

.cr2meta_ldexp_scalar_exact <- function(x, sh) {
  xf <- as.numeric(x)[1L]
  if (is.na(xf) || !is.finite(xf) || xf == 0.0) {
    return(xf)
  }
  e_x <- .cr2meta_frexp_exp(abs(xf))
  m_x <- .cr2meta_ldexp(xf, -e_x)
  te <- as.integer(e_x + as.integer(sh))
  if (te > 1024L) {
    return(if (m_x > 0.0) Inf else -Inf)
  }
  if (te < -1074L) {
    return(if (m_x > 0.0) 0.0 else -0.0)
  }
  if (te < -1021L) {
    return((m_x * (2.0^(-1021L))) * (2.0^(te + 1021L)))
  }
  .cr2meta_ldexp(m_x, te)
}

.cr2meta_ldexp_vec_exact <- function(vec, sh_vec) {
  v <- as.numeric(vec)
  n <- length(v)
  if (n == 0L) {
    return(v)
  }
  sh <- if (length(sh_vec) == 1L) rep(as.integer(sh_vec), n) else as.integer(sh_vec)
  out <- numeric(n)
  for (i in seq_len(n)) {
    out[i] <- .cr2meta_ldexp_scalar_exact(v[i], sh[i])
  }
  out
}

.cr2meta_ldexp_mat_outer_exact <- function(mat, row_shifts, col_shifts) {
  nr <- nrow(mat)
  nc <- ncol(mat)
  out <- matrix(0.0, nrow = nr, ncol = nc)
  rs <- as.integer(row_shifts)
  cs <- as.integer(col_shifts)
  for (i in seq_len(nr)) {
    for (j in seq_len(nc)) {
      out[i, j] <- .cr2meta_ldexp_scalar_exact(mat[i, j], as.integer(rs[i] + cs[j]))
    }
  }
  dimnames(out) <- dimnames(mat)
  out
}

.cr2meta_common_scaled_sq_norms <- function(mats) {
  n_m <- length(mats)
  if (n_m == 0L) {
    return(numeric(0L))
  }
  mx_all <- 0.0
  for (i in seq_len(n_m)) {
    mi <- mats[[i]]
    if (length(mi) > 0L) {
      vm <- max(abs(mi))
      if (is.finite(vm) && vm > mx_all) {
        mx_all <- vm
      }
    }
  }
  if (!is.finite(mx_all) || mx_all == 0.0) {
    return(numeric(n_m))
  }
  exp_all <- .cr2meta_frexp_exp(mx_all)
  if (exp_all >= -400L && exp_all <= 400L) {
    return(vapply(mats, function(m) sum(m * m), numeric(1L)))
  }
  sh <- as.integer(-exp_all)
  vapply(mats, function(m) {
    ms <- .cr2meta_ldexp(m, sh)
    sum(ms * ms)
  }, numeric(1L))
}

.cr2meta_renorm_dd_vec <- function(vh, vl, scale_exp) {
  vsum <- as.numeric(vh + vl)
  mx <- if (length(vsum) > 0L) max(abs(vsum)) else 0.0
  if (is.finite(mx) && mx > 0.0) {
    e_mx <- .cr2meta_frexp_exp(mx)
    if (e_mx > 400L) {
      delta <- as.integer(e_mx - 256L)
      return(list(
        hi = .cr2meta_ldexp(vh, -delta),
        lo = .cr2meta_ldexp(vl, -delta),
        scale_exp = as.integer(scale_exp + delta)
      ))
    }
  }
  list(hi = vh, lo = vl, scale_exp = as.integer(scale_exp))
}

.cr2meta_nextafter_pair <- function(x) {
  if (x == 0.0) {
    mn <- .Machine$double.xmin * .Machine$double.eps
    return(c(-mn, mn))
  }
  ax <- abs(x)
  e <- .cr2meta_frexp_exp(ax) - 1L
  p2 <- .cr2meta_ldexp(1.0, e)
  up_mag <- ax + .cr2meta_ldexp(1.0, e - 52L)
  dn_step <- if (ax == p2) .cr2meta_ldexp(1.0, e - 53L) else .cr2meta_ldexp(1.0, e - 52L)
  dn_mag <- ax - dn_step
  if (x > 0.0) c(dn_mag, up_mag) else c(-up_mag, -dn_mag)
}

.cr2meta_dd_qts <- function(a, b) {
  s <- a + b
  list(hi = s, lo = b - (s - a))
}

.cr2meta_dd_ts <- function(a, b) {
  s <- a + b
  v <- s - a
  list(hi = s, lo = (a - (s - v)) + (b - v))
}

.cr2meta_dd_tp <- function(a, b) {
  p <- a * b
  ca <- CR2META_DD_SPLIT * a
  ahi <- ca - (ca - a)
  alo <- a - ahi
  cb <- CR2META_DD_SPLIT * b
  bhi <- cb - (cb - b)
  blo <- b - bhi
  list(hi = p, lo = ((ahi * bhi - p) + ahi * blo + alo * bhi) + alo * blo)
}

.cr2meta_dd_add <- function(ahi, alo, bhi, blo) {
  s <- .cr2meta_dd_ts(ahi, bhi)
  t <- .cr2meta_dd_ts(alo, blo)
  u <- .cr2meta_dd_qts(s$hi, s$lo + t$hi)
  .cr2meta_dd_qts(u$hi, u$lo + t$lo)
}

.cr2meta_dd_sub <- function(ahi, alo, bhi, blo) {
  .cr2meta_dd_add(ahi, alo, -bhi, -blo)
}

.cr2meta_dd_mul <- function(ahi, alo, bhi, blo) {
  p <- .cr2meta_dd_tp(ahi, bhi)
  .cr2meta_dd_qts(p$hi, p$lo + (ahi * blo + alo * bhi))
}

.cr2meta_dd_div <- function(ahi, alo, bhi, blo) {
  q1 <- ahi / bhi
  z <- 0.0 * q1
  p1 <- .cr2meta_dd_mul(q1, z, bhi, blo)
  r1 <- .cr2meta_dd_sub(ahi, alo, p1$hi, p1$lo)
  q2 <- (r1$hi + r1$lo) / bhi
  p2 <- .cr2meta_dd_mul(q2, z, bhi, blo)
  r2 <- .cr2meta_dd_sub(r1$hi, r1$lo, p2$hi, p2$lo)
  q3 <- (r2$hi + r2$lo) / bhi
  s12 <- .cr2meta_dd_qts(q1, q2)
  .cr2meta_dd_add(s12$hi, s12$lo, q3, z)
}

.cr2meta_dd_sqrt_scalar <- function(ahi, alo) {
  if (ahi < 0.0 || (ahi == 0.0 && alo <= 0.0)) {
    return(list(hi = 0.0, lo = 0.0))
  }
  scale_exp <- if (ahi < 1e-200) 120L else if (ahi > 1e200) -120L else 0L
  if (scale_exp != 0L) {
    ahi <- .cr2meta_ldexp(ahi, 2L * scale_exp)
    alo <- .cr2meta_ldexp(alo, 2L * scale_exp)
  }
  x <- sqrt(max(0.0, ahi + alo))
  if (x == 0.0) {
    return(list(hi = 0.0, lo = 0.0))
  }
  x2 <- .cr2meta_dd_tp(x, x)
  r1 <- .cr2meta_dd_sub(ahi, alo, x2$hi, x2$lo)
  y <- .cr2meta_dd_qts(x, (r1$hi + r1$lo) / (2.0 * x))
  y2 <- .cr2meta_dd_mul(y$hi, y$lo, y$hi, y$lo)
  r2 <- .cr2meta_dd_sub(ahi, alo, y2$hi, y2$lo)
  y <- .cr2meta_dd_add(y$hi, y$lo, (r2$hi + r2$lo) / (2.0 * y$hi), 0.0)
  if (scale_exp != 0L) {
    return(list(hi = .cr2meta_ldexp(y$hi, -scale_exp), lo = .cr2meta_ldexp(y$lo, -scale_exp)))
  }
  y
}

.cr2meta_dd_matmul <- function(Ahi, Alo, Bhi, Blo) {
  R <- nrow(Ahi)
  K <- ncol(Ahi)
  C <- ncol(Bhi)
  Shi <- matrix(0.0, nrow = R, ncol = C)
  Slo <- matrix(0.0, nrow = R, ncol = C)
  if (K == 0L || R == 0L || C == 0L) {
    return(list(hi = Shi, lo = Slo))
  }
  for (k in seq_len(K)) {
    ah_k <- matrix(Ahi[, k], nrow = R, ncol = C)
    al_k <- matrix(Alo[, k], nrow = R, ncol = C)
    bh_k <- matrix(Bhi[k, ], nrow = R, ncol = C, byrow = TRUE)
    bl_k <- matrix(Blo[k, ], nrow = R, ncol = C, byrow = TRUE)
    pr <- .cr2meta_dd_mul(ah_k, al_k, bh_k, bl_k)
    sm <- .cr2meta_dd_add(Shi, Slo, pr$hi, pr$lo)
    Shi <- sm$hi
    Slo <- sm$lo
  }
  list(hi = Shi, lo = Slo)
}

.cr2meta_dd_sym <- function(Ahi, Alo) {
  sm <- .cr2meta_dd_add(Ahi, Alo, t(Ahi), t(Alo))
  list(hi = 0.5 * sm$hi, lo = 0.5 * sm$lo)
}

.cr2meta_dd_scale_cols <- function(Mhi, Mlo, vhi, vlo) {
  R <- nrow(Mhi)
  C <- ncol(Mhi)
  vh_m <- matrix(vhi, nrow = R, ncol = C, byrow = TRUE)
  vl_m <- matrix(vlo, nrow = R, ncol = C, byrow = TRUE)
  .cr2meta_dd_mul(Mhi, Mlo, vh_m, vl_m)
}

.cr2meta_dd_eigh_sym <- function(Ahi, Alo, max_sweeps = 28L) {
  m <- nrow(Ahi)
  sym <- .cr2meta_dd_sym(Ahi, Alo)
  Dhi <- sym$hi
  Dlo <- sym$lo
  Vhi <- diag(m)
  Vlo <- matrix(0.0, nrow = m, ncol = m)
  if (m <= 1L) {
    return(list(eval_hi = diag(Dhi), eval_lo = diag(Dlo), Vhi = Vhi, Vlo = Vlo))
  }
  for (sw in seq_len(max_sweeps)) {
    max_off <- 0.0
    for (p in seq_len(m - 1L)) {
      for (q in seq.int(p + 1L, m)) {
        apq_hi <- Dhi[p, q]
        apq_lo <- Dlo[p, q]
        app_hi <- Dhi[p, p]
        app_lo <- Dlo[p, p]
        aqq_hi <- Dhi[q, q]
        aqq_lo <- Dlo[q, q]
        abs_apq <- abs(apq_hi) + abs(apq_lo)
        if (abs_apq == 0.0) next
        scale_pq <- sqrt(max(0.0, abs(app_hi))) * sqrt(max(0.0, abs(aqq_hi)))
        rel_off <- if (scale_pq > 0.0) abs_apq / scale_pq else 1.0
        if (rel_off > max_off) max_off <- rel_off
        if (scale_pq > 0.0 && rel_off <= 1e-31) next

        diff_dd <- .cr2meta_dd_sub(aqq_hi, aqq_lo, app_hi, app_lo)
        emax <- max(abs(diff_dd$hi), abs(apq_hi))
        if (emax == 0.0) next
        exp_s <- .cr2meta_frexp_exp(emax)
        dh_s <- .cr2meta_ldexp(diff_dd$hi, -exp_s)
        dl_s <- .cr2meta_ldexp(diff_dd$lo, -exp_s)
        ah_s <- .cr2meta_ldexp(apq_hi, -exp_s)
        al_s <- .cr2meta_ldexp(apq_lo, -exp_s)
        if (abs(ah_s) <= 1e-20 * abs(dh_s)) {
          t_dd <- .cr2meta_dd_div(ah_s, al_s, dh_s, dl_s)
        } else {
          tau_dd <- .cr2meta_dd_div(dh_s, dl_s, 2.0 * ah_s, 2.0 * al_s)
          sgn <- if (tau_dd$hi < 0.0 || (tau_dd$hi == 0.0 && tau_dd$lo < 0.0)) -1.0 else 1.0
          ath <- abs(tau_dd$hi)
          atl <- if (sgn > 0.0) tau_dd$lo else -tau_dd$lo
          if (ath > 1e16) {
            t_dd <- .cr2meta_dd_div(0.5 * sgn, 0.0, ath, atl)
          } else {
            t2 <- .cr2meta_dd_mul(ath, atl, ath, atl)
            op <- .cr2meta_dd_add(1.0, 0.0, t2$hi, t2$lo)
            sq <- .cr2meta_dd_sqrt_scalar(op$hi, op$lo)
            dn <- .cr2meta_dd_add(ath, atl, sq$hi, sq$lo)
            t_dd <- .cr2meta_dd_div(sgn, 0.0, dn$hi, dn$lo)
          }
        }
        tsq <- .cr2meta_dd_mul(t_dd$hi, t_dd$lo, t_dd$hi, t_dd$lo)
        op_c <- .cr2meta_dd_add(1.0, 0.0, tsq$hi, tsq$lo)
        cden <- .cr2meta_dd_sqrt_scalar(op_c$hi, op_c$lo)
        c_dd <- .cr2meta_dd_div(1.0, 0.0, cden$hi, cden$lo)
        s_dd <- .cr2meta_dd_mul(t_dd$hi, t_dd$lo, c_dd$hi, c_dd$lo)

        dp_hi <- Dhi[, p]; dp_lo <- Dlo[, p]
        dq_hi <- Dhi[, q]; dq_lo <- Dlo[, q]
        cdp <- .cr2meta_dd_mul(c_dd$hi, c_dd$lo, dp_hi, dp_lo)
        sdq <- .cr2meta_dd_mul(s_dd$hi, s_dd$lo, dq_hi, dq_lo)
        sdp <- .cr2meta_dd_mul(s_dd$hi, s_dd$lo, dp_hi, dp_lo)
        cdq <- .cr2meta_dd_mul(c_dd$hi, c_dd$lo, dq_hi, dq_lo)
        np_dd <- .cr2meta_dd_sub(cdp$hi, cdp$lo, sdq$hi, sdq$lo)
        nq_dd <- .cr2meta_dd_add(sdp$hi, sdp$lo, cdq$hi, cdq$lo)
        Dhi[, p] <- np_dd$hi; Dlo[, p] <- np_dd$lo
        Dhi[p, ] <- np_dd$hi; Dlo[p, ] <- np_dd$lo
        Dhi[, q] <- nq_dd$hi; Dlo[, q] <- nq_dd$lo
        Dhi[q, ] <- nq_dd$hi; Dlo[q, ] <- nq_dd$lo

        c2 <- .cr2meta_dd_mul(c_dd$hi, c_dd$lo, c_dd$hi, c_dd$lo)
        s2 <- .cr2meta_dd_mul(s_dd$hi, s_dd$lo, s_dd$hi, s_dd$lo)
        cs2 <- .cr2meta_dd_mul(2.0 * c_dd$hi, 2.0 * c_dd$lo, s_dd$hi, s_dd$lo)
        c_app <- .cr2meta_dd_mul(c2$hi, c2$lo, app_hi, app_lo)
        s_aqq <- .cr2meta_dd_mul(s2$hi, s2$lo, aqq_hi, aqq_lo)
        cs_apq <- .cr2meta_dd_mul(cs2$hi, cs2$lo, apq_hi, apq_lo)
        sum_pp <- .cr2meta_dd_add(c_app$hi, c_app$lo, s_aqq$hi, s_aqq$lo)
        dpp <- .cr2meta_dd_sub(sum_pp$hi, sum_pp$lo, cs_apq$hi, cs_apq$lo)
        Dhi[p, p] <- dpp$hi; Dlo[p, p] <- dpp$lo

        s_app <- .cr2meta_dd_mul(s2$hi, s2$lo, app_hi, app_lo)
        c_aqq <- .cr2meta_dd_mul(c2$hi, c2$lo, aqq_hi, aqq_lo)
        sum_qq <- .cr2meta_dd_add(s_app$hi, s_app$lo, c_aqq$hi, c_aqq$lo)
        dqq <- .cr2meta_dd_add(sum_qq$hi, sum_qq$lo, cs_apq$hi, cs_apq$lo)
        Dhi[q, q] <- dqq$hi; Dlo[q, q] <- dqq$lo
        Dhi[p, q] <- 0.0; Dlo[p, q] <- 0.0; Dhi[q, p] <- 0.0; Dlo[q, p] <- 0.0

        vp_hi <- Vhi[, p]; vp_lo <- Vlo[, p]
        vq_hi <- Vhi[, q]; vq_lo <- Vlo[, q]
        cvp <- .cr2meta_dd_mul(c_dd$hi, c_dd$lo, vp_hi, vp_lo)
        svq <- .cr2meta_dd_mul(s_dd$hi, s_dd$lo, vq_hi, vq_lo)
        svp <- .cr2meta_dd_mul(s_dd$hi, s_dd$lo, vp_hi, vp_lo)
        cvq <- .cr2meta_dd_mul(c_dd$hi, c_dd$lo, vq_hi, vq_lo)
        nvp <- .cr2meta_dd_sub(cvp$hi, cvp$lo, svq$hi, svq$lo)
        nvq <- .cr2meta_dd_add(svp$hi, svp$lo, cvq$hi, cvq$lo)
        Vhi[, p] <- nvp$hi; Vlo[, p] <- nvp$lo
        Vhi[, q] <- nvq$hi; Vlo[, q] <- nvq$lo
      }
    }
    if (max_off <= 1e-31) break
  }
  ev_hi <- diag(Dhi)
  ev_lo <- diag(Dlo)
  ord <- order(-ev_hi, -ev_lo, seq_len(m))
  list(
    eval_hi = ev_hi[ord],
    eval_lo = ev_lo[ord],
    Vhi = Vhi[, ord, drop = FALSE],
    Vlo = Vlo[, ord, drop = FALSE]
  )
}

.cr2meta_dd_col_jacobi <- function(Ghi_in, Glo_in, max_sweeps = 30L) {
  Ghi <- as.matrix(Ghi_in)
  Glo <- as.matrix(Glo_in)
  L <- nrow(Ghi)
  k <- ncol(Ghi)
  Jhi <- diag(k)
  Jlo <- matrix(0.0, nrow = k, ncol = k)
  if (k == 0L) {
    return(list(Jhi = Jhi, Jlo = Jlo, sv_hi = numeric(0L), sv_lo = numeric(0L)))
  }

  col_norm_dd <- function(col_hi, col_lo) {
    mx <- max(abs(col_hi))
    if (mx == 0.0) {
      mx_lo <- max(abs(col_lo))
      if (mx_lo == 0.0) {
        return(list(hi = 0.0, lo = 0.0, exp2 = 0L))
      }
      mx <- mx_lo
    }
    exp2 <- .cr2meta_frexp_exp(mx)
    ch <- .cr2meta_ldexp(col_hi, -exp2)
    cl <- .cr2meta_ldexp(col_lo, -exp2)
    nh <- 0.0
    nl <- 0.0
    for (r in seq_len(L)) {
      sq <- .cr2meta_dd_mul(ch[r], cl[r], ch[r], cl[r])
      sm <- .cr2meta_dd_add(nh, nl, sq$hi, sq$lo)
      nh <- sm$hi
      nl <- sm$lo
    }
    rt <- .cr2meta_dd_sqrt_scalar(nh, nl)
    list(hi = .cr2meta_ldexp(rt$hi, exp2), lo = .cr2meta_ldexp(rt$lo, exp2), exp2 = exp2)
  }

  if (k > 1L) {
    init_hi <- vapply(seq_len(k), function(cc) col_norm_dd(Ghi[, cc], Glo[, cc])$hi, numeric(1L))
    perm <- order(-init_hi, seq_len(k))
    Ghi <- Ghi[, perm, drop = FALSE]
    Glo <- Glo[, perm, drop = FALSE]
    Jhi <- Jhi[, perm, drop = FALSE]
    Jlo <- Jlo[, perm, drop = FALSE]

    for (sw in seq_len(max_sweeps)) {
      max_cos <- 0.0
      for (p in seq_len(k - 1L)) {
        for (q in seq.int(p + 1L, k)) {
          np_d <- col_norm_dd(Ghi[, p], Glo[, p])
          nq_d <- col_norm_dd(Ghi[, q], Glo[, q])
          if (np_d$hi <= 0.0 || nq_d$hi <= 0.0) next
          exp_p <- np_d$exp2
          exp_q <- nq_d$exp2
          gp_h <- .cr2meta_ldexp(Ghi[, p], -exp_p)
          gp_l <- .cr2meta_ldexp(Glo[, p], -exp_p)
          gq_h <- .cr2meta_ldexp(Ghi[, q], -exp_q)
          gq_l <- .cr2meta_ldexp(Glo[, q], -exp_q)
          rph <- .cr2meta_ldexp(np_d$hi, -exp_p)
          rpl <- .cr2meta_ldexp(np_d$lo, -exp_p)
          rqh <- .cr2meta_ldexp(nq_d$hi, -exp_q)
          rql <- .cr2meta_ldexp(nq_d$lo, -exp_q)

          doth <- 0.0
          dotl <- 0.0
          for (r in seq_len(L)) {
            pr <- .cr2meta_dd_mul(gp_h[r], gp_l[r], gq_h[r], gq_l[r])
            sm <- .cr2meta_dd_add(doth, dotl, pr$hi, pr$lo)
            doth <- sm$hi
            dotl <- sm$lo
          }
          den_n <- .cr2meta_dd_mul(rph, rpl, rqh, rql)
          cos_dd <- .cr2meta_dd_div(doth, dotl, den_n$hi, den_n$lo)
          abs_cos <- abs(cos_dd$hi)
          if (abs_cos > max_cos) max_cos <- abs_cos
          if (abs_cos <= 1e-31) next

          exp_diff <- exp_q - exp_p
          if (exp_diff < -60L) {
            rat <- .cr2meta_dd_div(.cr2meta_ldexp(rqh, exp_diff), .cr2meta_ldexp(rql, exp_diff), rph, rpl)
            t_dd <- .cr2meta_dd_mul(-rat$hi, -rat$lo, cos_dd$hi, cos_dd$lo)
          } else if (exp_diff > 60L) {
            rat <- .cr2meta_dd_div(.cr2meta_ldexp(rph, -exp_diff), .cr2meta_ldexp(rpl, -exp_diff), rqh, rql)
            t_dd <- .cr2meta_dd_mul(rat$hi, rat$lo, cos_dd$hi, cos_dd$lo)
          } else {
            emax <- max(exp_p, exp_q)
            sp_h <- .cr2meta_ldexp(np_d$hi, -emax)
            sp_l <- .cr2meta_ldexp(np_d$lo, -emax)
            sq_h <- .cr2meta_ldexp(nq_d$hi, -emax)
            sq_l <- .cr2meta_ldexp(nq_d$lo, -emax)
            app <- .cr2meta_dd_mul(sp_h, sp_l, sp_h, sp_l)
            aqq <- .cr2meta_dd_mul(sq_h, sq_l, sq_h, sq_l)
            spq <- .cr2meta_dd_mul(sp_h, sp_l, sq_h, sq_l)
            apq <- .cr2meta_dd_mul(spq$hi, spq$lo, cos_dd$hi, cos_dd$lo)
            diff_a <- .cr2meta_dd_sub(aqq$hi, aqq$lo, app$hi, app$lo)
            tau_dd <- .cr2meta_dd_div(diff_a$hi, diff_a$lo, 2.0 * apq$hi, 2.0 * apq$lo)
            sgn <- if (tau_dd$hi < 0.0 || (tau_dd$hi == 0.0 && tau_dd$lo < 0.0)) -1.0 else 1.0
            ath <- abs(tau_dd$hi)
            atl <- if (sgn > 0.0) tau_dd$lo else -tau_dd$lo
            if (ath > 1e16) {
              t_dd <- .cr2meta_dd_div(0.5 * sgn, 0.0, ath, atl)
            } else {
              t2 <- .cr2meta_dd_mul(ath, atl, ath, atl)
              op <- .cr2meta_dd_add(1.0, 0.0, t2$hi, t2$lo)
              sq <- .cr2meta_dd_sqrt_scalar(op$hi, op$lo)
              dn <- .cr2meta_dd_add(ath, atl, sq$hi, sq$lo)
              t_dd <- .cr2meta_dd_div(sgn, 0.0, dn$hi, dn$lo)
            }
          }
          tsq <- .cr2meta_dd_mul(t_dd$hi, t_dd$lo, t_dd$hi, t_dd$lo)
          opc <- .cr2meta_dd_add(1.0, 0.0, tsq$hi, tsq$lo)
          cden <- .cr2meta_dd_sqrt_scalar(opc$hi, opc$lo)
          c_dd <- .cr2meta_dd_div(1.0, 0.0, cden$hi, cden$lo)
          s_dd <- .cr2meta_dd_mul(t_dd$hi, t_dd$lo, c_dd$hi, c_dd$lo)

          cph <- Ghi[, p]; cpl <- Glo[, p]
          cqh <- Ghi[, q]; cql <- Glo[, q]
          t1 <- .cr2meta_dd_mul(c_dd$hi, c_dd$lo, cph, cpl)
          t2 <- .cr2meta_dd_mul(s_dd$hi, s_dd$lo, cqh, cql)
          t3 <- .cr2meta_dd_mul(s_dd$hi, s_dd$lo, cph, cpl)
          t4 <- .cr2meta_dd_mul(c_dd$hi, c_dd$lo, cqh, cql)
          np_c <- .cr2meta_dd_sub(t1$hi, t1$lo, t2$hi, t2$lo)
          nq_c <- .cr2meta_dd_add(t3$hi, t3$lo, t4$hi, t4$lo)
          Ghi[, p] <- np_c$hi; Glo[, p] <- np_c$lo
          Ghi[, q] <- nq_c$hi; Glo[, q] <- nq_c$lo

          jph <- Jhi[, p]; jpl <- Jlo[, p]
          jqh <- Jhi[, q]; jql <- Jlo[, q]
          u1 <- .cr2meta_dd_mul(c_dd$hi, c_dd$lo, jph, jpl)
          u2 <- .cr2meta_dd_mul(s_dd$hi, s_dd$lo, jqh, jql)
          u3 <- .cr2meta_dd_mul(s_dd$hi, s_dd$lo, jph, jpl)
          u4 <- .cr2meta_dd_mul(c_dd$hi, c_dd$lo, jqh, jql)
          np_j <- .cr2meta_dd_sub(u1$hi, u1$lo, u2$hi, u2$lo)
          nq_j <- .cr2meta_dd_add(u3$hi, u3$lo, u4$hi, u4$lo)
          Jhi[, p] <- np_j$hi; Jlo[, p] <- np_j$lo
          Jhi[, q] <- nq_j$hi; Jlo[, q] <- nq_j$lo
        }
      }
      if (max_cos <= 1e-30) break
    }
  }

  sv_hi <- numeric(k)
  sv_lo <- numeric(k)
  for (cc in seq_len(k)) {
    nd <- col_norm_dd(Ghi[, cc], Glo[, cc])
    sv_hi[cc] <- nd$hi
    sv_lo[cc] <- nd$lo
  }
  ord_s <- order(-sv_hi, -sv_lo, seq_len(k))
  list(
    Jhi = Jhi[, ord_s, drop = FALSE],
    Jlo = Jlo[, ord_s, drop = FALSE],
    sv_hi = sv_hi[ord_s],
    sv_lo = sv_lo[ord_s]
  )
}

.cr2meta_dd_factor_to_spd_roots <- function(L_hi, L_lo) {
  m <- nrow(L_hi)
  jac <- .cr2meta_dd_col_jacobi(L_hi, L_lo)
  if ((jac$sv_hi[m] + jac$sv_lo[m]) <= 0.0) {
    stop("Matrix passed to .cr2meta_dd_spd_roots_and_spectrum is numerically singular.")
  }
  G_orth <- .cr2meta_dd_matmul(L_hi, L_lo, jac$Jhi, jac$Jlo)
  s_inv_hi <- numeric(m)
  s_inv_lo <- numeric(m)
  lam_hi <- numeric(m)
  lam_lo <- numeric(m)
  for (i in seq_len(m)) {
    iv <- .cr2meta_dd_div(1.0, 0.0, jac$sv_hi[i], jac$sv_lo[i])
    if (!is.finite(iv$hi) || abs(iv$hi) > 1e153) {
      stop("Covariance block exceeds IEEE-754 binary64 precision range (inverse square root overflows float64).")
    }
    s_inv_hi[i] <- iv$hi
    s_inv_lo[i] <- iv$lo
    lm <- .cr2meta_dd_mul(jac$sv_hi[i], jac$sv_lo[i], jac$sv_hi[i], jac$sv_lo[i])
    lam_hi[i] <- lm$hi
    lam_lo[i] <- lm$lo
  }
  U_dd <- .cr2meta_dd_scale_cols(G_orth$hi, G_orth$lo, s_inv_hi, s_inv_lo)
  us_dd <- .cr2meta_dd_scale_cols(U_dd$hi, U_dd$lo, jac$sv_hi, jac$sv_lo)
  mp_h <- .cr2meta_dd_matmul(us_dd$hi, us_dd$lo, t(U_dd$hi), t(U_dd$lo))
  Mhalf <- .cr2meta_dd_sym(mp_h$hi, mp_h$lo)
  usi_dd <- .cr2meta_dd_scale_cols(U_dd$hi, U_dd$lo, s_inv_hi, s_inv_lo)
  mp_ih <- .cr2meta_dd_matmul(usi_dd$hi, usi_dd$lo, t(U_dd$hi), t(U_dd$lo))
  Minvhalf <- .cr2meta_dd_sym(mp_ih$hi, mp_ih$lo)
  list(
    half = Mhalf,
    inv_half = Minvhalf,
    U_dd = U_dd,
    lam_dd = list(hi = lam_hi, lo = lam_lo)
  )
}

.cr2meta_dd_spd_roots_and_spectrum <- function(M_f64, M_lo = NULL) {
  M_f64 <- as.matrix(M_f64)
  m <- nrow(M_f64)
  lo_in <- if (is.null(M_lo)) matrix(0.0, nrow = m, ncol = m) else as.matrix(M_lo)
  sym <- .cr2meta_dd_sym(M_f64, lo_in)
  diag_vals <- diag(sym$hi) + diag(sym$lo)
  if (length(diag_vals) == 0L || any(diag_vals <= 0.0)) {
    stop("Matrix passed to .cr2meta_dd_spd_roots_and_spectrum is not strictly positive definite.")
  }
  exps <- as.integer(floor(0.5 * log2(diag_vals)))
  d_p2 <- vapply(exps, function(e) .cr2meta_ldexp(1.0, e), numeric(1L))
  di_p2 <- 1.0 / d_p2
  sc_mat <- outer(di_p2, di_p2)
  eg_r <- .cr2meta_dd_eigh_sym(sc_mat * sym$hi, sc_mat * sym$lo)
  if ((eg_r$eval_hi[m] + eg_r$eval_lo[m]) <= 0.0) {
    stop("Matrix passed to .cr2meta_dd_spd_roots_and_spectrum is not strictly positive definite.")
  }
  sr_hi <- numeric(m)
  sr_lo <- numeric(m)
  for (i in seq_len(m)) {
    rt <- .cr2meta_dd_sqrt_scalar(eg_r$eval_hi[i], eg_r$eval_lo[i])
    sr_hi[i] <- rt$hi
    sr_lo[i] <- rt$lo
  }
  Vr_sc_hi <- sweep(eg_r$Vhi, 1L, d_p2, FUN = "*")
  Vr_sc_lo <- sweep(eg_r$Vlo, 1L, d_p2, FUN = "*")
  L_dd <- .cr2meta_dd_scale_cols(Vr_sc_hi, Vr_sc_lo, sr_hi, sr_lo)
  .cr2meta_dd_factor_to_spd_roots(L_dd$hi, L_dd$lo)
}

.cr2meta_dd_rank1_factor_update <- function(L_hi, L_lo, Linv_hi, Linv_lo, u_hi, u_lo, gamma) {
  m <- nrow(L_hi)
  if (gamma <= 0.0) {
    return(list(L = list(hi = L_hi, lo = L_lo), Linv = list(hi = Linv_hi, lo = Linv_lo)))
  }
  a_dd <- .cr2meta_dd_matmul(Linv_hi, Linv_lo, matrix(u_hi, m, 1L), matrix(u_lo, m, 1L))
  ah <- as.numeric(a_dd$hi)
  al <- as.numeric(a_dd$lo)
  na_dd <- .cr2meta_dd_vec_norm_scaled(ah, al)
  if ((na_dd$hi + na_dd$lo) <= 0.0) {
    return(list(L = list(hi = L_hi, lo = L_lo), Linv = list(hi = Linv_hi, lo = Linv_lo)))
  }
  qa_dd <- .cr2meta_dd_div(ah, al, na_dd$hi, na_dd$lo)

  Qa_hi <- matrix(0.0, nrow = m, ncol = m)
  Qa_lo <- matrix(0.0, nrow = m, ncol = m)
  Qa_hi[, 1L] <- qa_dd$hi
  Qa_lo[, 1L] <- qa_dd$lo
  drop_idx <- which.max(abs(qa_dd$hi + qa_dd$lo))
  col_ptr <- 2L
  for (e_idx in seq_len(m)) {
    if (e_idx == drop_idx) next
    vh <- numeric(m)
    vl <- numeric(m)
    vh[e_idx] <- 1.0
    for (ps in 1:2) {
      for (prev_c in seq_len(col_ptr - 1L)) {
        pr <- .cr2meta_dd_mul(Qa_hi[, prev_c], Qa_lo[, prev_c], vh, vl)
        dh <- 0.0
        dl <- 0.0
        for (ri in seq_len(m)) {
          sm_r <- .cr2meta_dd_add(dh, dl, pr$hi[ri], pr$lo[ri])
          dh <- sm_r$hi
          dl <- sm_r$lo
        }
        sub_v <- .cr2meta_dd_mul(Qa_hi[, prev_c], Qa_lo[, prev_c], dh, dl)
        nw_v <- .cr2meta_dd_sub(vh, vl, sub_v$hi, sub_v$lo)
        vh <- nw_v$hi
        vl <- nw_v$lo
      }
    }
    n_v <- .cr2meta_dd_vec_norm_scaled(vh, vl)
    q_col <- .cr2meta_dd_div(vh, vl, n_v$hi, n_v$lo)
    Qa_hi[, col_ptr] <- q_col$hi
    Qa_lo[, col_ptr] <- q_col$lo
    col_ptr <- col_ptr + 1L
  }

  rt_g <- .cr2meta_dd_sqrt_scalar(gamma, 0.0)
  ta_dd <- .cr2meta_dd_mul(rt_g$hi, rt_g$lo, na_dd$hi, na_dd$lo)
  if (ta_dd$hi > 1e50) {
    inv_ta <- .cr2meta_dd_div(1.0, 0.0, ta_dd$hi, ta_dd$lo)
    inv_ta2 <- .cr2meta_dd_mul(inv_ta$hi, inv_ta$lo, inv_ta$hi, inv_ta$lo)
    op_ta <- .cr2meta_dd_add(1.0, 0.0, inv_ta2$hi, inv_ta2$lo)
    sq_ta <- .cr2meta_dd_sqrt_scalar(op_ta$hi, op_ta$lo)
    gam_rt <- .cr2meta_dd_mul(ta_dd$hi, ta_dd$lo, sq_ta$hi, sq_ta$lo)
  } else {
    ta2 <- .cr2meta_dd_mul(ta_dd$hi, ta_dd$lo, ta_dd$hi, ta_dd$lo)
    op_ta <- .cr2meta_dd_add(1.0, 0.0, ta2$hi, ta2$lo)
    gam_rt <- .cr2meta_dd_sqrt_scalar(op_ta$hi, op_ta$lo)
  }
  igam_rt <- .cr2meta_dd_div(1.0, 0.0, gam_rt$hi, gam_rt$lo)

  Qa_sc_hi <- Qa_hi
  Qa_sc_lo <- Qa_lo
  q1_sc <- .cr2meta_dd_mul(Qa_hi[, 1L], Qa_lo[, 1L], gam_rt$hi, gam_rt$lo)
  Qa_sc_hi[, 1L] <- q1_sc$hi
  Qa_sc_lo[, 1L] <- q1_sc$lo
  L_new <- .cr2meta_dd_matmul(L_hi, L_lo, Qa_sc_hi, Qa_sc_lo)

  Qat_inv_hi <- t(Qa_hi)
  Qat_inv_lo <- t(Qa_lo)
  q1_isc <- .cr2meta_dd_mul(Qat_inv_hi[1L, ], Qat_inv_lo[1L, ], igam_rt$hi, igam_rt$lo)
  Qat_inv_hi[1L, ] <- q1_isc$hi
  Qat_inv_lo[1L, ] <- q1_isc$lo
  Linv_new <- .cr2meta_dd_matmul(Qat_inv_hi, Qat_inv_lo, Linv_hi, Linv_lo)
  list(L = L_new, Linv = Linv_new)
}

.cr2meta_dd_cov_block_roots <- function(Sigma_base, omega2, tau2, v_j = NULL, rho_val = NULL) {
  Sigma_base <- as.matrix(Sigma_base)
  m <- nrow(Sigma_base)
  w2 <- max(0.0, as.numeric(omega2))
  t2 <- max(0.0, as.numeric(tau2))
  base_sym <- 0.5 * (Sigma_base + t(Sigma_base))
  z_m <- matrix(0.0, nrow = m, ncol = m)
  sig0_raw <- .cr2meta_dd_add(base_sym, z_m, w2 * diag(m), z_m)
  Sig0_dd <- .cr2meta_dd_sym(sig0_raw$hi, sig0_raw$lo)
  phi_raw <- .cr2meta_dd_add(Sig0_dd$hi, Sig0_dd$lo, t2 * matrix(1.0, nrow = m, ncol = m), z_m)
  Phi_dd <- .cr2meta_dd_sym(phi_raw$hi, phi_raw$lo)

  if (m == 1L) {
    p_h <- Phi_dd$hi[1L, 1L]
    p_l <- Phi_dd$lo[1L, 1L]
    if ((p_h + p_l) <= 0.0) {
      stop("Working covariance block Phi_j is not strictly positive definite.")
    }
    s_rt <- .cr2meta_dd_sqrt_scalar(p_h, p_l)
    si_rt <- .cr2meta_dd_div(1.0, 0.0, s_rt$hi, s_rt$lo)
    if (!is.finite(si_rt$hi) || abs(si_rt$hi) > 1e153) {
      stop("Working covariance block Phi_j exceeds IEEE-754 binary64 precision range.")
    }
    sp_1 <- list(
      half = list(hi = matrix(s_rt$hi, 1L, 1L), lo = matrix(s_rt$lo, 1L, 1L)),
      inv_half = list(hi = matrix(si_rt$hi, 1L, 1L), lo = matrix(si_rt$lo, 1L, 1L)),
      U_dd = list(hi = matrix(1.0, 1L, 1L), lo = matrix(0.0, 1L, 1L)),
      lam_dd = list(hi = p_h, lo = p_l)
    )
    return(list(Phi_dd = Phi_dd, spectrum = sp_1))
  }

  if (!is.null(v_j) && !is.null(rho_val) && !is.na(rho_val) && as.numeric(rho_val) > 0.0) {
    rho_f <- as.numeric(rho_val)
    omr <- 1.0 - rho_f
    LD_hi <- matrix(0.0, nrow = m, ncol = m)
    LD_lo <- matrix(0.0, nrow = m, ncol = m)
    LDi_hi <- matrix(0.0, nrow = m, ncol = m)
    LDi_lo <- matrix(0.0, nrow = m, ncol = m)
    s_hi <- numeric(m)
    s_lo <- numeric(m)
    for (i in seq_len(m)) {
      vj_i <- as.numeric(v_j[i])
      s_rt_i <- .cr2meta_dd_sqrt_scalar(vj_i, 0.0)
      s_hi[i] <- s_rt_i$hi
      s_lo[i] <- s_rt_i$lo
      dv <- .cr2meta_dd_tp(omr, vj_i)
      di <- .cr2meta_dd_add(dv$hi, dv$lo, w2, 0.0)
      rt_d <- .cr2meta_dd_sqrt_scalar(di$hi, di$lo)
      irt_d <- .cr2meta_dd_div(1.0, 0.0, rt_d$hi, rt_d$lo)
      LD_hi[i, i] <- rt_d$hi
      LD_lo[i, i] <- rt_d$lo
      LDi_hi[i, i] <- irt_d$hi
      LDi_lo[i, i] <- irt_d$lo
    }
    upd0 <- .cr2meta_dd_rank1_factor_update(LD_hi, LD_lo, LDi_hi, LDi_lo, s_hi, s_lo, rho_f)
    L0_dd <- upd0$L
    L0i_dd <- upd0$Linv
  } else {
    diag_0 <- diag(Sig0_dd$hi) + diag(Sig0_dd$lo)
    if (any(diag_0 <= 0.0)) {
      stop("Within-study covariance block Sigma0_j must have strictly positive diagonal.")
    }
    exps_0 <- as.integer(floor(0.5 * log2(diag_0)))
    d0_p2 <- vapply(exps_0, function(e) .cr2meta_ldexp(1.0, e), numeric(1L))
    di0_p2 <- 1.0 / d0_p2
    sc0_mat <- outer(di0_p2, di0_p2)
    eg0 <- .cr2meta_dd_eigh_sym(sc0_mat * Sig0_dd$hi, sc0_mat * Sig0_dd$lo)
    if ((eg0$eval_hi[m] + eg0$eval_lo[m]) <= 0.0) {
      stop("Within-study covariance block Sigma0_j is not strictly positive definite.")
    }

    sr0_hi <- numeric(m)
    sr0_lo <- numeric(m)
    isr0_hi <- numeric(m)
    isr0_lo <- numeric(m)
    for (i in seq_len(m)) {
      rt0 <- .cr2meta_dd_sqrt_scalar(eg0$eval_hi[i], eg0$eval_lo[i])
      sr0_hi[i] <- rt0$hi
      sr0_lo[i] <- rt0$lo
      irt0 <- .cr2meta_dd_div(1.0, 0.0, rt0$hi, rt0$lo)
      isr0_hi[i] <- irt0$hi
      isr0_lo[i] <- irt0$lo
    }
    L0_dd <- .cr2meta_dd_scale_cols(
      sweep(eg0$Vhi, 1L, d0_p2, FUN = "*"),
      sweep(eg0$Vlo, 1L, d0_p2, FUN = "*"),
      sr0_hi,
      sr0_lo
    )
    V0t_di_hi <- sweep(t(eg0$Vhi), 2L, di0_p2, FUN = "*")
    V0t_di_lo <- sweep(t(eg0$Vlo), 2L, di0_p2, FUN = "*")
    isr_m_hi <- matrix(isr0_hi, nrow = m, ncol = m)
    isr_m_lo <- matrix(isr0_lo, nrow = m, ncol = m)
    L0i_dd <- .cr2meta_dd_mul(V0t_di_hi, V0t_di_lo, isr_m_hi, isr_m_lo)
  }

  if (t2 <= 0.0) {
    return(list(Phi_dd = Phi_dd, spectrum = .cr2meta_dd_factor_to_spd_roots(L0_dd$hi, L0_dd$lo)))
  }

  upd_phi <- .cr2meta_dd_rank1_factor_update(
    L0_dd$hi, L0_dd$lo, L0i_dd$hi, L0i_dd$lo, rep(1.0, m), numeric(m), t2
  )
  L_phi <- upd_phi$L
  list(Phi_dd = Phi_dd, spectrum = .cr2meta_dd_factor_to_spd_roots(L_phi$hi, L_phi$lo))
}

cr2meta_sym_sqrt <- function(mat) {
  mat <- as.matrix(mat)
  if (length(mat) == 0L) {
    return(mat)
  }
  sym <- 0.5 * (mat + t(mat))
  eg <- eigen(sym, symmetric = TRUE)
  vals <- pmax(eg$values, 0.0)
  vecs <- eg$vectors
  out <- vecs %*% (sqrt(vals) * t(vecs))
  0.5 * (out + t(out))
}

.cr2meta_jacobi_col_orth <- function(G_in) {
  G <- as.matrix(G_in)
  m_cols <- ncol(G)
  J_rot <- diag(m_cols)
  if (m_cols == 0L) {
    return(list(s = numeric(0L), J = J_rot))
  }
  scaled_norm <- function(col_v) {
    mx <- max(abs(col_v))
    if (mx == 0.0) {
      return(list(val = 0.0, exp2 = 0L))
    }
    exp2 <- .cr2meta_frexp_exp(mx)
    cs <- .cr2meta_ldexp(col_v, -exp2)
    list(val = .cr2meta_ldexp(sqrt(sum(cs * cs)), exp2), exp2 = exp2)
  }
  if (m_cols > 1L) {
    cn <- vapply(seq_len(m_cols), function(cc) scaled_norm(G[, cc])$val, numeric(1L))
    perm <- order(-cn, seq_len(m_cols))
    G <- G[, perm, drop = FALSE]
    J_rot <- J_rot[, perm, drop = FALSE]
    for (sw in seq_len(30L)) {
      max_cos <- 0.0
      for (p in seq_len(m_cols - 1L)) {
        for (q in seq.int(p + 1L, m_cols)) {
          np_s <- scaled_norm(G[, p])
          nq_s <- scaled_norm(G[, q])
          if (np_s$val <= 0.0 || nq_s$val <= 0.0) next
          gp_u <- .cr2meta_ldexp(G[, p], -np_s$exp2) / .cr2meta_ldexp(np_s$val, -np_s$exp2)
          gq_u <- .cr2meta_ldexp(G[, q], -nq_s$exp2) / .cr2meta_ldexp(nq_s$val, -nq_s$exp2)
          cos_signed <- max(-1.0, min(1.0, sum(gp_u * gq_u)))
          cos_pq <- abs(cos_signed)
          if (cos_pq > max_cos) max_cos <- cos_pq
          if (cos_pq <= 1e-15) next
          exp_diff <- nq_s$exp2 - np_s$exp2
          if (exp_diff < -30L) {
            t_val <- -(.cr2meta_ldexp(nq_s$val, -np_s$exp2) / .cr2meta_ldexp(np_s$val, -np_s$exp2)) * cos_signed
          } else if (exp_diff > 30L) {
            t_val <- (.cr2meta_ldexp(np_s$val, -nq_s$exp2) / .cr2meta_ldexp(nq_s$val, -nq_s$exp2)) * cos_signed
          } else {
            emax <- max(np_s$exp2, nq_s$exp2)
            rp <- .cr2meta_ldexp(np_s$val, -emax)
            rq <- .cr2meta_ldexp(nq_s$val, -emax)
            denom <- 2.0 * rp * rq * cos_signed
            if (abs(denom) <= 1e-300) next
            tau <- ((rq - rp) * (rq + rp)) / denom
            sgn <- if (tau >= 0.0) 1.0 else -1.0
            t_val <- sgn / (abs(tau) + sqrt(1.0 + tau * tau))
          }
          c_val <- 1.0 / sqrt(1.0 + t_val * t_val)
          s_val <- t_val * c_val
          gp <- G[, p]
          gq <- G[, q]
          G[, p] <- c_val * gp - s_val * gq
          G[, q] <- s_val * gp + c_val * gq
          jp <- J_rot[, p]
          jq <- J_rot[, q]
          J_rot[, p] <- c_val * jp - s_val * jq
          J_rot[, q] <- s_val * jp + c_val * jq
        }
      }
      if (max_cos <= 1e-15) break
    }
  }
  s_vals <- vapply(seq_len(m_cols), function(cc) scaled_norm(G[, cc])$val, numeric(1L))
  ord_s <- order(-s_vals, seq_len(m_cols))
  list(s = s_vals[ord_s], J = J_rot[, ord_s, drop = FALSE])
}

.cr2meta_jacobi_col_orth_with_u <- function(G_in, max_sweeps = 30L) {
  G <- as.matrix(G_in)
  n_rows <- nrow(G)
  m_cols <- ncol(G)
  J_rot <- diag(m_cols)
  scaled_norm <- function(col_v) {
    mx <- max(abs(col_v))
    if (mx == 0.0) {
      return(list(val = 0.0, exp2 = 0L))
    }
    exp2 <- .cr2meta_frexp_exp(mx)
    cs <- .cr2meta_ldexp(col_v, -exp2)
    list(val = .cr2meta_ldexp(sqrt(sum(cs * cs)), exp2), exp2 = exp2)
  }
  if (m_cols == 0L) {
    return(list(J = J_rot, s = numeric(0L), U = matrix(0.0, nrow = n_rows, ncol = 0L)))
  }
  if (m_cols == 1L) {
    sn0 <- scaled_norm(G[, 1L])
    if (sn0$val <= 0.0) {
      stop("Whitened design matrix is numerically singular.")
    }
    u0 <- .cr2meta_ldexp(G[, 1L], -sn0$exp2) / .cr2meta_ldexp(sn0$val, -sn0$exp2)
    return(list(J = J_rot, s = c(sn0$val), U = matrix(u0, ncol = 1L)))
  }
  cn <- vapply(seq_len(m_cols), function(cc) scaled_norm(G[, cc])$val, numeric(1L))
  perm <- order(-cn, seq_len(m_cols))
  G <- G[, perm, drop = FALSE]
  J_rot <- J_rot[, perm, drop = FALSE]
  for (sw in seq_len(max_sweeps)) {
    max_cos <- 0.0
    for (p in seq_len(m_cols - 1L)) {
      for (q in seq.int(p + 1L, m_cols)) {
        np_s <- scaled_norm(G[, p])
        nq_s <- scaled_norm(G[, q])
        if (np_s$val <= 0.0 || nq_s$val <= 0.0) next
        gp_u <- .cr2meta_ldexp(G[, p], -np_s$exp2) / .cr2meta_ldexp(np_s$val, -np_s$exp2)
        gq_u <- .cr2meta_ldexp(G[, q], -nq_s$exp2) / .cr2meta_ldexp(nq_s$val, -nq_s$exp2)
        cos_signed <- max(-1.0, min(1.0, sum(gp_u * gq_u)))
        cos_pq <- abs(cos_signed)
        if (cos_pq > max_cos) max_cos <- cos_pq
        if (cos_pq <= 1e-15) next
        exp_diff <- nq_s$exp2 - np_s$exp2
        if (exp_diff < -30L) {
          t_val <- -(.cr2meta_ldexp(nq_s$val, -np_s$exp2) / .cr2meta_ldexp(np_s$val, -np_s$exp2)) * cos_signed
        } else if (exp_diff > 30L) {
          t_val <- (.cr2meta_ldexp(np_s$val, -nq_s$exp2) / .cr2meta_ldexp(nq_s$val, -nq_s$exp2)) * cos_signed
        } else {
          emax <- max(np_s$exp2, nq_s$exp2)
          rp <- .cr2meta_ldexp(np_s$val, -emax)
          rq <- .cr2meta_ldexp(nq_s$val, -emax)
          denom <- 2.0 * rp * rq * cos_signed
          if (abs(denom) <= 1e-300) next
          tau <- ((rq - rp) * (rq + rp)) / denom
          sgn <- if (tau >= 0.0) 1.0 else -1.0
          t_val <- sgn / (abs(tau) + sqrt(1.0 + tau * tau))
        }
        c_val <- 1.0 / sqrt(1.0 + t_val * t_val)
        s_val <- t_val * c_val
        gp <- G[, p]
        gq <- G[, q]
        G[, p] <- c_val * gp - s_val * gq
        G[, q] <- s_val * gp + c_val * gq
        jp <- J_rot[, p]
        jq <- J_rot[, q]
        J_rot[, p] <- c_val * jp - s_val * jq
        J_rot[, q] <- s_val * jp + c_val * jq
      }
    }
    if (max_cos <= 1e-15) break
  }
  s_list <- lapply(seq_len(m_cols), function(cc) scaled_norm(G[, cc]))
  s_vals <- vapply(s_list, function(sn) sn$val, numeric(1L))
  ord_s <- order(-s_vals, seq_len(m_cols))
  s_sorted <- s_vals[ord_s]
  if (s_sorted[m_cols] <= 0.0) {
    stop("Whitened design matrix is numerically singular.")
  }
  J_sorted <- J_rot[, ord_s, drop = FALSE]
  G_sorted <- G[, ord_s, drop = FALSE]
  exp_sorted <- vapply(ord_s, function(ii) s_list[[ii]]$exp2, integer(1L))
  U_orth <- matrix(0.0, nrow = n_rows, ncol = m_cols)
  for (c_i in seq_len(m_cols)) {
    ec <- exp_sorted[c_i]
    u_col <- .cr2meta_ldexp(G_sorted[, c_i], -ec) / .cr2meta_ldexp(s_sorted[c_i], -ec)
    if (c_i > 1L) {
      for (p_i in seq_len(c_i - 1L)) {
        u_col <- u_col - sum(U_orth[, p_i] * u_col) * U_orth[, p_i]
      }
    }
    sn_u <- scaled_norm(u_col)
    if (sn_u$val <= 0.0) {
      stop("Whitened design orthonormal basis collapsed.")
    }
    U_orth[, c_i] <- .cr2meta_ldexp(u_col, -sn_u$exp2) / .cr2meta_ldexp(sn_u$val, -sn_u$exp2)
  }
  list(J = J_sorted, s = s_sorted, U = U_orth)
}

cr2meta_sym_spd_roots <- function(mat) {
  mat <- as.matrix(mat)
  sym <- 0.5 * (mat + t(mat))
  diag_vals <- diag(sym)
  if (length(diag_vals) == 0L || any(diag_vals <= 0.0)) {
    stop("Matrix passed to cr2meta_sym_spd_roots is not strictly positive definite.")
  }
  d_scale <- sqrt(diag_vals)
  inv_d <- 1.0 / d_scale
  R_mat <- outer(inv_d, inv_d) * sym
  R_mat <- 0.5 * (R_mat + t(R_mat))
  eg_r <- eigen(R_mat, symmetric = TRUE)
  if (min(eg_r$values) <= 0.0) {
    stop("Matrix passed to cr2meta_sym_spd_roots is not strictly positive definite.")
  }
  L_mat <- sweep(sweep(eg_r$vectors, 1L, d_scale, FUN = "*"), 2L, sqrt(eg_r$values), FUN = "*")
  jac <- .cr2meta_jacobi_col_orth(t(L_mat))
  s_l <- jac$s
  if (min(s_l) <= 0.0) {
    stop("Matrix passed to cr2meta_sym_spd_roots is numerically singular.")
  }
  U_l <- jac$J
  half <- U_l %*% (s_l * t(U_l))
  inv_half <- U_l %*% ((1.0 / s_l) * t(U_l))
  list(
    half = 0.5 * (half + t(half)),
    inv_half = 0.5 * (inv_half + t(inv_half)),
    U_phi = U_l,
    s_phi = s_l
  )
}

cr2meta_sym_inv_sqrt <- function(mat, rel_tol = 1e-12) {
  mat <- as.matrix(mat)
  sym <- 0.5 * (mat + t(mat))
  eg <- eigen(sym, symmetric = TRUE)
  vals <- eg$values
  vecs <- eg$vectors
  lmax <- if (length(vals) > 0L) max(vals) else 0.0
  if (lmax <= 0.0) {
    return(list(mat = matrix(0.0, nrow(sym), ncol(sym)), rank = 0L))
  }
  cutoff <- rel_tol * lmax
  keep <- vals > cutoff
  inv_vals <- ifelse(keep, 1.0 / sqrt(pmax(vals, cutoff)), 0.0)
  out <- vecs %*% (inv_vals * t(vecs))
  list(mat = 0.5 * (out + t(out)), rank = as.integer(sum(keep)))
}

cr2meta_sym_solve_spd <- function(mat, rhs = NULL) {
  mat <- as.matrix(mat)
  sym <- 0.5 * (mat + t(mat))
  diag_vals <- diag(sym)
  if (length(diag_vals) == 0L || any(diag_vals <= 0.0)) {
    stop("Matrix passed to cr2meta_sym_solve_spd must have strictly positive diagonal.")
  }
  inv_d <- 1.0 / sqrt(diag_vals)
  R_mat <- outer(inv_d, inv_d) * sym
  R_mat <- 0.5 * (R_mat + t(R_mat))
  R_chol <- chol(R_mat)
  if (is.null(rhs)) {
    r_inv <- chol2inv(R_chol)
    inv <- outer(inv_d, inv_d) * r_inv
    return(0.5 * (inv + t(inv)))
  }
  if (is.null(dim(rhs))) {
    rhs_s <- inv_d * as.numeric(rhs)
    z <- forwardsolve(t(R_chol), rhs_s)
    sol_s <- backsolve(R_chol, z)
    return(inv_d * as.numeric(sol_s))
  }
  rhs_m <- as.matrix(rhs)
  rhs_s <- sweep(rhs_m, 1L, inv_d, FUN = "*")
  z <- forwardsolve(t(R_chol), rhs_s)
  sol_s <- backsolve(R_chol, z)
  sweep(sol_s, 1L, inv_d, FUN = "*")
}

.cr2meta_validate_ci_level <- function(level, name = "ci_level") {
  if (is.logical(level) || !is.numeric(level) || length(level) != 1L || !is.finite(level)) {
    stop(sprintf("'%s' must be a finite numeric scalar strictly between 0 and 1.", name))
  }
  fval <- as.numeric(level)
  if (fval <= 0.0 || fval >= 1.0) {
    stop(sprintf("'%s' (%g) must lie strictly between 0 and 1.", name, fval))
  }
  fval
}

.cr2meta_validate_fixed_var <- function(val, name) {
  if (is.null(val)) {
    return(NULL)
  }
  if (is.logical(val) || !is.numeric(val) || length(val) != 1L || !is.finite(val)) {
    stop(sprintf("'%s' must be NULL or a non-negative finite scalar.", name))
  }
  fval <- as.numeric(val)
  if (fval < 0.0) {
    stop(sprintf("'%s' (%g) must be >= 0.", name, fval))
  }
  fval
}

.cr2meta_validate_spd_matrix <- function(mat_raw, expected_dim, label) {
  if (is.logical(mat_raw) || !is.numeric(mat_raw)) {
    stop(sprintf("%s must be numeric.", label))
  }
  arr <- as.matrix(mat_raw)
  storage.mode(arr) <- "double"
  if (nrow(arr) != expected_dim || ncol(arr) != expected_dim) {
    stop(sprintf("%s has dimensions (%d, %d), expected (%d, %d).",
                 label, nrow(arr), ncol(arr), expected_dim, expected_dim))
  }
  if (any(!is.finite(arr))) {
    stop(sprintf("%s contains non-finite values.", label))
  }
  diag_raw <- diag(arr)
  if (any(diag_raw <= 0.0)) {
    stop(sprintf("%s must be positive definite with strictly positive diagonal entries.", label))
  }
  sd_raw <- sqrt(diag_raw)
  denom <- outer(sd_raw, sd_raw)
  asym_rel <- max(abs(arr - t(arr)) / denom)
  if (asym_rel > 1e-8) {
    stop(sprintf("%s is not symmetric (max scale-normalized asymmetry %.3e > 1e-8).", label, asym_rel))
  }
  sym <- 0.5 * (arr + t(arr))
  inv_sd <- 1.0 / sqrt(diag(sym))
  R_corr <- outer(inv_sd, inv_sd) * sym
  R_corr <- 0.5 * (R_corr + t(R_corr))
  ev_r <- eigen(R_corr, symmetric = TRUE, only.values = TRUE)$values
  r_min <- min(ev_r)
  r_max <- max(ev_r)
  if (r_min <= 0.0) {
    stop(sprintf("%s must be symmetric positive definite (indefinite/singular correlation form: min_eig=%.3e).",
                 label, r_min))
  }
  if (r_min <= 1e-10 * r_max) {
    stop(sprintf("%s is nearly singular in correlation form (min_eig=%.3e, max_eig=%.3e).",
                 label, r_min, r_max))
  }
  sym
}

cr2meta_sampling_cov_block <- function(v_j, rho) {
  if (is.logical(rho) || !is.numeric(rho) || length(rho) != 1L || !is.finite(rho)) {
    stop("Working correlation 'rho' must be a finite numeric scalar.")
  }
  m_j <- length(v_j)
  if (m_j == 1L) {
    return(matrix(as.numeric(v_j[1L]), nrow = 1L, ncol = 1L))
  }
  if ((1.0 + (m_j - 1.0) * rho) <= 1e-10 || rho >= 1.0) {
    stop(sprintf("Invalid working correlation rho=%g for cluster size m_j=%d (require -1/(m_j-1) < rho < 1).",
                 rho, m_j))
  }
  sd_j <- sqrt(v_j)
  R_j <- (1.0 - rho) * diag(m_j) + rho * matrix(1.0, nrow = m_j, ncol = m_j)
  Sigma_j <- outer(sd_j, sd_j) * R_j
  0.5 * (Sigma_j + t(Sigma_j))
}

.cr2meta_group_clusters <- function(cluster, n_obs) {
  if (is.null(cluster) || length(cluster) != n_obs) {
    stop("Length of 'cluster' must match length of 'y'.")
  }
  if (is.logical(cluster)) {
    stop("Boolean/logical vector is invalid for 'cluster' identifiers.")
  }
  if (any(is.na(cluster))) {
    bad <- which(is.na(cluster))[1L]
    stop(sprintf("Missing (NA/NaN) cluster identifier at observation %d.", bad))
  }
  if (is.numeric(cluster)) {
    num_v <- as.numeric(cluster)
    if (any(!is.finite(num_v))) {
      bad <- which(!is.finite(num_v))[1L]
      stop(sprintf("Non-finite cluster identifier at observation %d.", bad))
    }
    z_mask <- (num_v == 0.0)
    if (any(z_mask)) {
      num_v[z_mask] <- 0.0
    }
    uniq_num <- unique(num_v)
    group_idx <- match(num_v, uniq_num)
    cluster_ids <- character(length(uniq_num))
    for (k_u in seq_along(uniq_num)) {
      u <- uniq_num[k_u]
      if (u == floor(u) && abs(u) <= 9007199254740992.0) {
        lbl <- sprintf("%.0f", u)
      } else {
        lbl <- as.character(u)
        parsed <- suppressWarnings(as.numeric(lbl))
        if (is.na(parsed) || parsed != u) {
          lbl <- sprintf("%.17g", u)
          parsed2 <- suppressWarnings(as.numeric(lbl))
          if (is.na(parsed2) || parsed2 != u) {
            lbl <- sprintf("%.17e", u)
          }
        }
      }
      cluster_ids[k_u] <- lbl
    }
    if (anyDuplicated(cluster_ids) > 0L) {
      cluster_ids <- sprintf("%a", uniq_num)
    }
    obs_labels <- cluster_ids[group_idx]
    return(list(
      cluster_ids = cluster_ids,
      group_idx = group_idx,
      obs_labels = obs_labels,
      is_numeric = TRUE,
      uniq_num = uniq_num
    ))
  }
  out <- as.character(cluster)
  trimmed <- trimws(out)
  bad_sent <- which(nchar(trimmed) == 0L | (tolower(trimmed) %in% CR2META_MISSING_SENTINELS))
  if (length(bad_sent) > 0L) {
    stop(sprintf("Blank or missing-sentinel cluster identifier at observation %d.", bad_sent[1L]))
  }
  cluster_ids <- unique(out)
  group_idx <- match(out, cluster_ids)
  list(
    cluster_ids = cluster_ids,
    group_idx = group_idx,
    obs_labels = out,
    is_numeric = FALSE,
    uniq_num = NULL
  )
}

.cr2meta_normalize_cluster_vec <- function(cluster, n_obs) {
  .cr2meta_group_clusters(cluster, n_obs)$obs_labels
}

.cr2meta_partition_clusters <- function(y, v, cluster, X, add_intercept, coef_names, rho, sigma_list, model_upper) {
  if (is.logical(y) || !is.numeric(y)) {
    stop("Effect size vector 'y' must be numeric.")
  }
  y_vec <- as.numeric(y)
  n_obs <- length(y_vec)
  if (n_obs < 2L || any(!is.finite(y_vec))) {
    stop("Effect size vector 'y' must have length >= 2 and all finite values.")
  }

  grp <- .cr2meta_group_clusters(cluster, n_obs)
  cluster_ids <- grp$cluster_ids
  group_idx <- grp$group_idx
  n_clusters <- length(cluster_ids)
  if (n_clusters < 2L) {
    stop("At least J >= 2 independent study clusters are required.")
  }

  if (is.null(X)) {
    X_mat <- matrix(1.0, nrow = n_obs, ncol = 1L)
    names_out <- if (is.null(coef_names)) "intercept" else as.character(coef_names)
  } else {
    X_raw <- as.matrix(X)
    storage.mode(X_raw) <- "double"
    if (nrow(X_raw) != n_obs) {
      stop("Number of rows in 'X' must match length of 'y'.")
    }
    fill_unnamed_cols <- function(cn_vec, ncol_mat, prefix) {
      if (is.null(cn_vec)) {
        return(paste0(prefix, seq_len(ncol_mat)))
      }
      out_cn <- as.character(cn_vec)
      for (ci in seq_len(ncol_mat)) {
        if (is.na(out_cn[ci]) || !nzchar(trimws(out_cn[ci]))) {
          cand <- paste0(prefix, ci)
          sfx <- 1L
          while (cand %in% out_cn) {
            cand <- paste0(prefix, ci, "_", sfx)
            sfx <- sfx + 1L
          }
          out_cn[ci] <- cand
        }
      }
      out_cn
    }
    if (isTRUE(add_intercept)) {
      X_mat <- cbind(1.0, X_raw)
      if (is.null(coef_names)) {
        raw_cn <- fill_unnamed_cols(colnames(X_raw), ncol(X_raw), "x")
        names_out <- c("intercept", raw_cn)
      } else {
        names_out <- as.character(coef_names)
      }
    } else {
      X_mat <- X_raw
      if (is.null(coef_names)) {
        names_out <- fill_unnamed_cols(colnames(X_raw), ncol(X_mat), "beta")
      } else {
        names_out <- as.character(coef_names)
      }
    }
  }

  if (any(!is.finite(X_mat))) {
    stop("Design matrix 'X' contains non-finite values.")
  }
  p <- ncol(X_mat)
  if (length(names_out) != p) {
    stop("Length of 'coef_names' must equal ncol(X).")
  }
  if (!is.character(names_out) || any(is.na(names_out)) || any(!nzchar(trimws(names_out)))) {
    stop("All entries in 'coef_names' must be non-empty character strings.")
  }
  if (anyDuplicated(names_out) > 0L) {
    dup_idx <- anyDuplicated(names_out)
    dup_nm <- names_out[dup_idx]
    first_idx <- match(dup_nm, names_out)
    stop(sprintf(
      "Coefficient names in 'coef_names' must be unique; duplicate parameter name '%s' at positions %d and %d.",
      dup_nm, first_idx, dup_idx
    ))
  }
  if (n_obs <= p) {
    stop("Number of observations N must exceed number of parameters p.")
  }
  col_max_abs <- apply(abs(X_mat), 2L, max)
  if (any(col_max_abs == 0.0)) {
    stop("Design matrix 'X' contains an identically zero column.")
  }
  rank_x <- .cr2meta_dd_pivoted_col_rank_blocks(list(X_mat), rel_tol = 1e-25)
  if (rank_x < p) {
    stop(sprintf("Stacked design matrix 'X' is rank-deficient (rank=%d < p=%d).", rank_x, p))
  }

  v_vec <- NULL
  if (!is.null(v)) {
    if (is.logical(v) || !is.numeric(v)) {
      stop("Sampling variance vector 'v' must be numeric.")
    }
    v_vec <- as.numeric(v)
    if (length(v_vec) != n_obs || any(!is.finite(v_vec)) || any(v_vec <= 0.0)) {
      stop("Sampling variance vector 'v' must be positive, finite, and match length of 'y'.")
    }
  } else if (is.null(sigma_list)) {
    stop("Either 'v' or 'sigma_list' must be provided.")
  }

  blocks <- vector("list", n_clusters)
  for (j in seq_len(n_clusters)) {
    cid <- cluster_ids[j]
    idx <- which(group_idx == j)
    m_j <- length(idx)
    y_j <- y_vec[idx]
    X_j <- X_mat[idx, , drop = FALSE]

    if (!is.null(sigma_list)) {
      if (!is.null(names(sigma_list))) {
        sig_nms <- names(sigma_list)
        if (cid %in% sig_nms) {
          S_raw <- sigma_list[[which(sig_nms == cid)[1L]]]
        } else if (isTRUE(grp$is_numeric)) {
          num_nms <- suppressWarnings(as.numeric(sig_nms))
          hit_nm <- which(!is.na(num_nms) & num_nms == grp$uniq_num[j])
          if (length(hit_nm) == 1L) {
            S_raw <- sigma_list[[hit_nm]]
          } else {
            stop(sprintf("Cluster '%s' missing from named 'sigma_list'.", cid))
          }
        } else {
          stop(sprintf("Cluster '%s' missing from named 'sigma_list'.", cid))
        }
      } else {
        if (length(sigma_list) != n_clusters) {
          stop("Length of 'sigma_list' must equal number of clusters J.")
        }
        S_raw <- sigma_list[[j]]
      }
      Sigma_j <- .cr2meta_validate_spd_matrix(S_raw, m_j, sprintf("Custom Sigma_j for cluster '%s'", cid))
      diag_sig <- diag(Sigma_j)

      # ISS-10: Enforce scale-aware diagonal agreement whenever both v and sigma_list are supplied
      if (!is.null(v_vec)) {
        v_sup <- v_vec[idx]
        scale_v <- pmax(abs(v_sup), abs(diag_sig))
        bad_v <- which(abs(v_sup - diag_sig) > 1e-10 * scale_v)
        if (length(bad_v) > 0L) {
          loc_i <- bad_v[1L]
          orig_row <- idx[loc_i]
          stop(sprintf(
            "Conflicting sampling variances for cluster '%s' at observation %d: v=%.6g vs diag(Sigma_j)=%.6g.",
            cid, orig_row, v_sup[loc_i], diag_sig[loc_i]
          ))
        }
      }

      if (model_upper == "HE" && m_j > 1L) {
        sd_sig <- sqrt(diag_sig)
        R_sig <- outer(1.0 / sd_sig, 1.0 / sd_sig) * Sigma_j
        off_diag <- R_sig - diag(diag(R_sig), nrow = m_j, ncol = m_j)
        if (max(abs(off_diag)) > 1e-12) {
          stop(sprintf(
            "Custom Sigma_j for cluster '%s' has non-zero off-diagonal covariances, incompatible with model='HE'.",
            cid
          ))
        }
      }
      v_j <- diag_sig
      rho_s_j <- NULL
    } else {
      v_j <- v_vec[idx]
      Sigma_j <- cr2meta_sampling_cov_block(v_j, rho)
      rho_s_j <- if (model_upper != "HE") as.numeric(rho) else NULL
    }

    blocks[[j]] <- list(
      cluster_id = cid,
      indices = idx,
      m_j = m_j,
      y_j = y_j,
      v_j = v_j,
      X_j = X_j,
      Sigma_j = Sigma_j,
      rho_sampling = rho_s_j
    )
  }

  list(blocks = blocks, X_full = X_mat, coef_names = names_out)
}

.cr2meta_geometric_var_scale <- function(blocks) {
  log_vals <- sort(unlist(lapply(blocks, function(b) log(b$v_j)), use.names = FALSE))
  sc <- exp(mean(log_vals))
  if (is.finite(sc) && sc > 0.0) sc else 1.0
}

.cr2meta_lex_max_col <- function(cand_cols, rel_vec, col_keys) {
  best_a <- cand_cols[1L]
  if (length(cand_cols) > 1L) {
    for (ii in 2L:length(cand_cols)) {
      a_try <- cand_cols[ii]
      ka <- col_keys[[a_try]]
      kb <- col_keys[[best_a]]
      diffs <- which(ka != kb)
      if (length(diffs) > 0L) {
        d1 <- diffs[1L]
        if (ka[d1] > kb[d1]) {
          best_a <- a_try
        }
      } else if (rel_vec[a_try] > rel_vec[best_a]) {
        best_a <- a_try
      }
    }
  }
  best_a
}

.cr2meta_dd_pivoted_col_rank_blocks <- function(X_blocks, rel_tol = 1e-25) {
  if (length(X_blocks) == 0L) {
    return(0L)
  }
  n_clusters <- length(X_blocks)
  n_params <- ncol(X_blocks[[1L]])
  n_rows <- sum(vapply(X_blocks, nrow, integer(1L)))
  if (n_rows == 0L || n_params == 0L) {
    return(0L)
  }

  Vh_list <- lapply(X_blocks, function(Xj) {
    M <- as.matrix(Xj)
    storage.mode(M) <- "double"
    M
  })
  Vl_list <- lapply(Vh_list, function(q) matrix(0.0, nrow = nrow(q), ncol = ncol(q)))

  norm_col_dd <- function(h_blocks, l_blocks, a_idx) {
    mx <- 0.0
    for (j in seq_len(n_clusters)) {
      if (nrow(h_blocks[[j]]) > 0L) {
        vm <- max(abs(h_blocks[[j]][, a_idx]))
        if (vm > mx) mx <- vm
      }
    }
    if (mx == 0.0) {
      for (j in seq_len(n_clusters)) {
        if (nrow(l_blocks[[j]]) > 0L) {
          vm <- max(abs(l_blocks[[j]][, a_idx]))
          if (vm > mx) mx <- vm
        }
      }
    }
    if (mx == 0.0) {
      return(list(hi = 0.0, lo = 0.0))
    }
    exp2 <- .cr2meta_frexp_exp(mx)
    sh_exp <- -exp2
    mags <- numeric(0L)
    dhs <- numeric(0L)
    dls <- numeric(0L)
    js <- integer(0L)
    for (j in seq_len(n_clusters)) {
      if (nrow(h_blocks[[j]]) == 0L) next
      ch <- .cr2meta_ldexp(h_blocks[[j]][, a_idx], sh_exp)
      cl <- .cr2meta_ldexp(l_blocks[[j]][, a_idx], sh_exp)
      pr <- .cr2meta_dd_mul(ch, cl, ch, cl)
      dh_j <- 0.0
      dl_j <- 0.0
      for (ri in seq_along(pr$hi)) {
        sm_r <- .cr2meta_dd_add(dh_j, dl_j, pr$hi[ri], pr$lo[ri])
        dh_j <- sm_r$hi
        dl_j <- sm_r$lo
      }
      mags <- c(mags, dh_j + dl_j)
      dhs <- c(dhs, dh_j)
      dls <- c(dls, dl_j)
      js <- c(js, j)
    }
    ord <- order(mags, js)
    tot_h <- 0.0
    tot_l <- 0.0
    for (ii in ord) {
      sm <- .cr2meta_dd_add(tot_h, tot_l, dhs[ii], dls[ii])
      tot_h <- sm$hi
      tot_l <- sm$lo
    }
    rt <- .cr2meta_dd_sqrt_scalar(tot_h, tot_l)
    list(hi = .cr2meta_ldexp(rt$hi, -sh_exp), lo = .cr2meta_ldexp(rt$lo, -sh_exp))
  }

  dot_vecs_dd <- function(uh_b, ul_b, vh_b, vl_b, a_idx) {
    mags <- numeric(0L)
    dhs <- numeric(0L)
    dls <- numeric(0L)
    js <- integer(0L)
    for (j in seq_len(n_clusters)) {
      if (length(uh_b[[j]]) == 0L) next
      pr <- .cr2meta_dd_mul(uh_b[[j]], ul_b[[j]], vh_b[[j]][, a_idx], vl_b[[j]][, a_idx])
      dh_j <- 0.0
      dl_j <- 0.0
      for (ri in seq_along(pr$hi)) {
        sm_r <- .cr2meta_dd_add(dh_j, dl_j, pr$hi[ri], pr$lo[ri])
        dh_j <- sm_r$hi
        dl_j <- sm_r$lo
      }
      mags <- c(mags, abs(dh_j + dl_j))
      dhs <- c(dhs, dh_j)
      dls <- c(dls, dl_j)
      js <- c(js, j)
    }
    ord <- order(mags, js)
    sh <- 0.0
    sl <- 0.0
    for (ii in ord) {
      sm <- .cr2meta_dd_add(sh, sl, dhs[ii], dls[ii])
      sh <- sm$hi
      sl <- sm$lo
    }
    list(hi = sh, lo = sl)
  }

  init_norms <- numeric(n_params)
  col_keys <- vector("list", n_params)
  for (a in seq_len(n_params)) {
    mx_a <- 0.0
    for (j in seq_len(n_clusters)) {
      if (nrow(Vh_list[[j]]) > 0L) {
        vm <- max(abs(Vh_list[[j]][, a]))
        if (vm > mx_a) mx_a <- vm
      }
    }
    if (mx_a > 0.0) {
      exp_a <- .cr2meta_frexp_exp(mx_a)
      if (exp_a < -400L || exp_a > 400L) {
        for (j in seq_len(n_clusters)) {
          if (nrow(Vh_list[[j]]) > 0L) {
            Vh_list[[j]][, a] <- .cr2meta_ldexp_vec_exact(Vh_list[[j]][, a], -exp_a)
          }
        }
      }
    }
    col_keys[[a]] <- sort(unlist(lapply(Vh_list, function(q) as.numeric(q[, a])), use.names = FALSE))
    inm <- norm_col_dd(Vh_list, Vl_list, a)
    init_norms[a] <- inm$hi + inm$lo
    if (init_norms[a] > 0.0) {
      iv <- .cr2meta_dd_div(1.0, 0.0, inm$hi, inm$lo)
      for (j in seq_len(n_clusters)) {
        if (nrow(Vh_list[[j]]) > 0L) {
          sc <- .cr2meta_dd_mul(Vh_list[[j]][, a], Vl_list[[j]][, a], iv$hi, iv$lo)
          Vh_list[[j]][, a] <- sc$hi
          Vl_list[[j]][, a] <- sc$lo
        }
      }
    }
  }

  used <- rep(FALSE, n_params)
  basis_h <- list()
  basis_l <- list()
  r_out <- 0L

  for (step_i in seq_len(n_params)) {
    rel_vec <- rep(-1.0, n_params)
    nh_vec <- numeric(n_params)
    nl_vec <- numeric(n_params)
    for (a in seq_len(n_params)) {
      if (used[a] || init_norms[a] <= 0.0) next
      nm <- norm_col_dd(Vh_list, Vl_list, a)
      nh_vec[a] <- nm$hi
      nl_vec[a] <- nm$lo
      rel_vec[a] <- nm$hi + nm$lo
    }
    max_rel <- max(rel_vec)
    if (max_rel <= rel_tol) {
      break
    }
    tie_floor <- max_rel - 1e-28 * max(1.0, max_rel)
    cand_cols <- which(!used & init_norms > 0.0 & rel_vec >= tie_floor)
    best_a <- .cr2meta_lex_max_col(cand_cols, rel_vec, col_keys)
    used[best_a] <- TRUE
    r_out <- r_out + 1L

    iv <- .cr2meta_dd_div(1.0, 0.0, nh_vec[best_a], nl_vec[best_a])
    uh_cur <- vector("list", n_clusters)
    ul_cur <- vector("list", n_clusters)
    for (j in seq_len(n_clusters)) {
      if (nrow(Vh_list[[j]]) > 0L) {
        u_sc <- .cr2meta_dd_mul(Vh_list[[j]][, best_a], Vl_list[[j]][, best_a], iv$hi, iv$lo)
        uh_cur[[j]] <- u_sc$hi
        ul_cur[[j]] <- u_sc$lo
      } else {
        uh_cur[[j]] <- numeric(0L)
        ul_cur[[j]] <- numeric(0L)
      }
    }

    if (length(basis_h) > 0L) {
      for (b_i in seq_along(basis_h)) {
        bh_prev <- basis_h[[b_i]]
        bl_prev <- basis_l[[b_i]]
        mags <- numeric(0L)
        dhs <- numeric(0L)
        dls <- numeric(0L)
        js <- integer(0L)
        for (j in seq_len(n_clusters)) {
          if (length(uh_cur[[j]]) == 0L) next
          pr <- .cr2meta_dd_mul(bh_prev[[j]], bl_prev[[j]], uh_cur[[j]], ul_cur[[j]])
          dh_j <- 0.0
          dl_j <- 0.0
          for (ri in seq_along(pr$hi)) {
            sm_r <- .cr2meta_dd_add(dh_j, dl_j, pr$hi[ri], pr$lo[ri])
            dh_j <- sm_r$hi
            dl_j <- sm_r$lo
          }
          mags <- c(mags, abs(dh_j + dl_j))
          dhs <- c(dhs, dh_j)
          dls <- c(dls, dl_j)
          js <- c(js, j)
        }
        ord <- order(mags, js)
        dh <- 0.0
        dl <- 0.0
        for (ii in ord) {
          sm <- .cr2meta_dd_add(dh, dl, dhs[ii], dls[ii])
          dh <- sm$hi
          dl <- sm$lo
        }
        for (j in seq_len(n_clusters)) {
          if (length(uh_cur[[j]]) > 0L) {
            pb <- .cr2meta_dd_mul(bh_prev[[j]], bl_prev[[j]], dh, dl)
            sb <- .cr2meta_dd_sub(uh_cur[[j]], ul_cur[[j]], pb$hi, pb$lo)
            uh_cur[[j]] <- sb$hi
            ul_cur[[j]] <- sb$lo
          }
        }
      }
    }

    u_mat_h <- lapply(uh_cur, function(u) matrix(u, ncol = 1L))
    u_mat_l <- lapply(ul_cur, function(u) matrix(u, ncol = 1L))
    unm <- norm_col_dd(u_mat_h, u_mat_l, 1L)
    if ((unm$hi + unm$lo) > 0.0) {
      iu <- .cr2meta_dd_div(1.0, 0.0, unm$hi, unm$lo)
      for (j in seq_len(n_clusters)) {
        if (length(uh_cur[[j]]) > 0L) {
          un_sc <- .cr2meta_dd_mul(uh_cur[[j]], ul_cur[[j]], iu$hi, iu$lo)
          uh_cur[[j]] <- un_sc$hi
          ul_cur[[j]] <- un_sc$lo
        }
      }
    }

    basis_h[[length(basis_h) + 1L]] <- uh_cur
    basis_l[[length(basis_l) + 1L]] <- ul_cur

    for (a in seq_len(n_params)) {
      if (used[a] || init_norms[a] <= 0.0) next
      for (ps in 1:2) {
        dt <- dot_vecs_dd(uh_cur, ul_cur, Vh_list, Vl_list, a)
        for (j in seq_len(n_clusters)) {
          if (nrow(Vh_list[[j]]) > 0L) {
            pv <- .cr2meta_dd_mul(uh_cur[[j]], ul_cur[[j]], dt$hi, dt$lo)
            sv <- .cr2meta_dd_sub(Vh_list[[j]][, a], Vl_list[[j]][, a], pv$hi, pv$lo)
            Vh_list[[j]][, a] <- sv$hi
            Vl_list[[j]][, a] <- sv$lo
          }
        }
      }
    }
  }

  as.integer(r_out)
}

.cr2meta_dd_qr_reparam <- function(X_blocks) {
  n_clusters <- length(X_blocks)
  n_params <- ncol(X_blocks[[1L]])
  Wh_list <- lapply(X_blocks, function(Xj) {
    M <- as.matrix(Xj)
    storage.mode(M) <- "double"
    M
  })
  Wl_list <- lapply(Wh_list, function(q) matrix(0.0, nrow = nrow(q), ncol = ncol(q)))

  dot_basis_col_dd <- function(bh_blocks, bl_blocks, a_idx) {
    mags <- numeric(n_clusters)
    dhs <- numeric(n_clusters)
    dls <- numeric(n_clusters)
    for (j in seq_len(n_clusters)) {
      pr <- .cr2meta_dd_mul(bh_blocks[[j]], bl_blocks[[j]], Wh_list[[j]][, a_idx], Wl_list[[j]][, a_idx])
      dh_j <- 0.0
      dl_j <- 0.0
      for (ri in seq_along(pr$hi)) {
        sm_r <- .cr2meta_dd_add(dh_j, dl_j, pr$hi[ri], pr$lo[ri])
        dh_j <- sm_r$hi
        dl_j <- sm_r$lo
      }
      mags[j] <- abs(dh_j + dl_j)
      dhs[j] <- dh_j
      dls[j] <- dl_j
    }
    ord <- order(mags, seq_len(n_clusters))
    sh <- 0.0
    sl <- 0.0
    for (j in ord) {
      sm <- .cr2meta_dd_add(sh, sl, dhs[j], dls[j])
      sh <- sm$hi
      sl <- sm$lo
    }
    list(hi = sh, lo = sl)
  }

  norm_work_col_dd <- function(a_idx) {
    mx <- 0.0
    for (j in seq_len(n_clusters)) {
      if (nrow(Wh_list[[j]]) > 0L) {
        vm <- max(abs(Wh_list[[j]][, a_idx]))
        if (vm > mx) mx <- vm
      }
    }
    if (mx == 0.0) {
      for (j in seq_len(n_clusters)) {
        if (nrow(Wl_list[[j]]) > 0L) {
          vm <- max(abs(Wl_list[[j]][, a_idx]))
          if (vm > mx) mx <- vm
        }
      }
    }
    if (mx == 0.0) {
      return(list(hi = 0.0, lo = 0.0))
    }
    exp2 <- .cr2meta_frexp_exp(mx)
    sh_exp <- -exp2
    mags <- numeric(n_clusters)
    dhs <- numeric(n_clusters)
    dls <- numeric(n_clusters)
    for (j in seq_len(n_clusters)) {
      ch <- .cr2meta_ldexp(Wh_list[[j]][, a_idx], sh_exp)
      cl <- .cr2meta_ldexp(Wl_list[[j]][, a_idx], sh_exp)
      pr <- .cr2meta_dd_mul(ch, cl, ch, cl)
      dh_j <- 0.0
      dl_j <- 0.0
      for (ri in seq_along(pr$hi)) {
        sm_r <- .cr2meta_dd_add(dh_j, dl_j, pr$hi[ri], pr$lo[ri])
        dh_j <- sm_r$hi
        dl_j <- sm_r$lo
      }
      mags[j] <- dh_j + dl_j
      dhs[j] <- dh_j
      dls[j] <- dl_j
    }
    ord <- order(mags, seq_len(n_clusters))
    tot_h <- 0.0
    tot_l <- 0.0
    for (j in ord) {
      sm <- .cr2meta_dd_add(tot_h, tot_l, dhs[j], dls[j])
      tot_h <- sm$hi
      tot_l <- sm$lo
    }
    rt <- .cr2meta_dd_sqrt_scalar(tot_h, tot_l)
    list(hi = .cr2meta_ldexp(rt$hi, -sh_exp), lo = .cr2meta_ldexp(rt$lo, -sh_exp))
  }

  col_scale_exp <- integer(n_params)
  init_norms <- numeric(n_params)
  col_keys <- vector("list", n_params)
  for (a in seq_len(n_params)) {
    mx_a <- 0.0
    for (j in seq_len(n_clusters)) {
      if (nrow(Wh_list[[j]]) > 0L) {
        vm <- max(abs(Wh_list[[j]][, a]))
        if (vm > mx_a) mx_a <- vm
      }
    }
    if (mx_a <= 0.0) {
      stop("Stacked design matrix 'X' contains an identically zero column.")
    }
    exp_a <- .cr2meta_frexp_exp(mx_a)
    sc_e <- if (exp_a >= -400L && exp_a <= 400L) 0L else as.integer(exp_a)
    col_scale_exp[a] <- sc_e
    if (sc_e != 0L) {
      for (j in seq_len(n_clusters)) {
        if (nrow(Wh_list[[j]]) > 0L) {
          Wh_list[[j]][, a] <- .cr2meta_ldexp_vec_exact(Wh_list[[j]][, a], -sc_e)
        }
      }
    }
    nm0 <- norm_work_col_dd(a)
    init_norms[a] <- nm0$hi + nm0$lo
    if (init_norms[a] <= 0.0) {
      stop("Stacked design matrix 'X' contains an identically zero column.")
    }
    col_keys[[a]] <- sort(unlist(lapply(Wh_list, function(q) as.numeric(q[, a])), use.names = FALSE))
  }

  used <- rep(FALSE, n_params)
  perm <- integer(n_params)
  R_col_hi <- matrix(0.0, nrow = n_params, ncol = n_params)
  R_col_lo <- matrix(0.0, nrow = n_params, ncol = n_params)
  R_tri_hi <- matrix(0.0, nrow = n_params, ncol = n_params)
  R_tri_lo <- matrix(0.0, nrow = n_params, ncol = n_params)
  Qh_list <- lapply(X_blocks, function(Xj) matrix(0.0, nrow = nrow(Xj), ncol = n_params))
  Ql_list <- lapply(X_blocks, function(Xj) matrix(0.0, nrow = nrow(Xj), ncol = n_params))

  for (step in seq_len(n_params)) {
    rel_vec <- rep(-1.0, n_params)
    nh_vec <- numeric(n_params)
    nl_vec <- numeric(n_params)
    for (a in seq_len(n_params)) {
      if (used[a]) next
      nm <- norm_work_col_dd(a)
      nh_vec[a] <- nm$hi
      nl_vec[a] <- nm$lo
      rel_vec[a] <- (nm$hi + nm$lo) / init_norms[a]
    }
    max_rel <- max(rel_vec)
    if (max_rel <= 1e-25) {
      stop(sprintf("Stacked design matrix 'X' is rank-deficient (rank=%d < p=%d).", step - 1L, n_params))
    }
    tie_floor <- max_rel - 1e-28 * max(1.0, max_rel)
    cand_cols <- which(!used & rel_vec >= tie_floor)
    piv <- .cr2meta_lex_max_col(cand_cols, rel_vec, col_keys)
    used[piv] <- TRUE
    perm[step] <- piv

    if (step > 1L) {
      for (b in seq_len(step - 1L)) {
        R_tri_hi[b, step] <- R_col_hi[b, piv]
        R_tri_lo[b, step] <- R_col_lo[b, piv]
      }
    }
    R_tri_hi[step, step] <- nh_vec[piv]
    R_tri_lo[step, step] <- nl_vec[piv]

    iv <- .cr2meta_dd_div(1.0, 0.0, nh_vec[piv], nl_vec[piv])
    q_step_h <- vector("list", n_clusters)
    q_step_l <- vector("list", n_clusters)
    for (j in seq_len(n_clusters)) {
      sc_col <- .cr2meta_dd_mul(Wh_list[[j]][, piv], Wl_list[[j]][, piv], iv$hi, iv$lo)
      Qh_list[[j]][, step] <- sc_col$hi
      Ql_list[[j]][, step] <- sc_col$lo
      q_step_h[[j]] <- sc_col$hi
      q_step_l[[j]] <- sc_col$lo
    }

    for (a in seq_len(n_params)) {
      if (used[a]) next
      for (ps in 1:2) {
        dt <- dot_basis_col_dd(q_step_h, q_step_l, a)
        ur <- .cr2meta_dd_add(R_col_hi[step, a], R_col_lo[step, a], dt$hi, dt$lo)
        R_col_hi[step, a] <- ur$hi
        R_col_lo[step, a] <- ur$lo
        for (j in seq_len(n_clusters)) {
          pr <- .cr2meta_dd_mul(q_step_h[[j]], q_step_l[[j]], dt$hi, dt$lo)
          sb <- .cr2meta_dd_sub(Wh_list[[j]][, a], Wl_list[[j]][, a], pr$hi, pr$lo)
          Wh_list[[j]][, a] <- sb$hi
          Wl_list[[j]][, a] <- sb$lo
        }
      }
    }
  }

  R_tri_inv_hi <- matrix(0.0, nrow = n_params, ncol = n_params)
  R_tri_inv_lo <- matrix(0.0, nrow = n_params, ncol = n_params)
  for (col_i in seq_len(n_params)) {
    iv_d <- .cr2meta_dd_div(1.0, 0.0, R_tri_hi[col_i, col_i], R_tri_lo[col_i, col_i])
    R_tri_inv_hi[col_i, col_i] <- iv_d$hi
    R_tri_inv_lo[col_i, col_i] <- iv_d$lo
    if (col_i > 1L) {
      for (row_i in seq.int(col_i - 1L, 1L, by = -1L)) {
        sh <- 0.0
        sl <- 0.0
        for (k in seq.int(row_i + 1L, col_i)) {
          pr <- .cr2meta_dd_mul(R_tri_hi[row_i, k], R_tri_lo[row_i, k], R_tri_inv_hi[k, col_i], R_tri_inv_lo[k, col_i])
          sm <- .cr2meta_dd_add(sh, sl, pr$hi, pr$lo)
          sh <- sm$hi
          sl <- sm$lo
        }
        dv <- .cr2meta_dd_div(-sh, -sl, R_tri_hi[row_i, row_i], R_tri_lo[row_i, row_i])
        R_tri_inv_hi[row_i, col_i] <- dv$hi
        R_tri_inv_lo[row_i, col_i] <- dv$lo
      }
    }
  }

  R_hi <- matrix(0.0, nrow = n_params, ncol = n_params)
  R_lo <- matrix(0.0, nrow = n_params, ncol = n_params)
  R_inv_hi <- matrix(0.0, nrow = n_params, ncol = n_params)
  R_inv_lo <- matrix(0.0, nrow = n_params, ncol = n_params)
  for (step in seq_len(n_params)) {
    orig_col <- perm[step]
    R_hi[, orig_col] <- R_tri_hi[, step]
    R_lo[, orig_col] <- R_tri_lo[, step]
    R_inv_hi[orig_col, ] <- R_tri_inv_hi[step, ]
    R_inv_lo[orig_col, ] <- R_tri_inv_lo[step, ]
  }

  lt_raw <- vapply(seq_len(n_params), function(a) log(abs(R_tri_hi[a, a] + R_tri_lo[a, a])), numeric(1L))
  log_abs_det_R <- sum(lt_raw[order(abs(lt_raw), seq_len(n_params))]) + sum(as.numeric(col_scale_exp)) * log(2.0)
  Q_blocks_dd <- lapply(seq_len(n_clusters), function(j) list(hi = Qh_list[[j]], lo = Ql_list[[j]]))
  Q_f64_blocks <- lapply(Q_blocks_dd, function(Qd) Qd$hi + Qd$lo)
  list(
    Q_blocks_dd = Q_blocks_dd,
    Q_f64_blocks = Q_f64_blocks,
    R_dd = list(hi = R_hi, lo = R_lo),
    R_inv_dd = list(hi = R_inv_hi, lo = R_inv_lo),
    col_scale_exp = col_scale_exp,
    log_abs_det_R = log_abs_det_R,
    perm = perm
  )
}

.cr2meta_dd_project_y_orth <- function(Q_blocks_dd, y_blocks) {
  n_clusters <- length(Q_blocks_dd)
  n_params <- ncol(Q_blocks_dd[[1L]]$hi)
  gam_h <- numeric(n_params)
  gam_l <- numeric(n_params)
  yp_dd <- lapply(y_blocks, function(yj) list(hi = as.numeric(yj), lo = numeric(length(yj))))

  q_norms <- .cr2meta_common_scaled_sq_norms(lapply(Q_blocks_dd, function(Qd) Qd$hi))
  order_q <- order(q_norms, seq_len(n_clusters))

  for (it in 1:3) {
    dg_h <- matrix(0.0, nrow = n_params, ncol = 1L)
    dg_l <- matrix(0.0, nrow = n_params, ncol = 1L)
    for (k in order_q) {
      Qd_k <- Q_blocks_dd[[k]]
      yk <- yp_dd[[k]]
      qyk <- .cr2meta_dd_matmul(t(Qd_k$hi), t(Qd_k$lo), matrix(yk$hi, ncol = 1L), matrix(yk$lo, ncol = 1L))
      sm <- .cr2meta_dd_add(dg_h, dg_l, qyk$hi, qyk$lo)
      dg_h <- sm$hi
      dg_l <- sm$lo
    }
    ug <- .cr2meta_dd_add(gam_h, gam_l, as.numeric(dg_h), as.numeric(dg_l))
    gam_h <- ug$hi
    gam_l <- ug$lo
    new_yp <- vector("list", n_clusters)
    for (j in seq_len(n_clusters)) {
      Qd_j <- Q_blocks_dd[[j]]
      yj <- y_blocks[[j]]
      qg <- .cr2meta_dd_matmul(Qd_j$hi, Qd_j$lo, matrix(gam_h, ncol = 1L), matrix(gam_l, ncol = 1L))
      new_yp[[j]] <- .cr2meta_dd_sub(yj, numeric(length(yj)), as.numeric(qg$hi), as.numeric(qg$lo))
    }
    yp_dd <- new_yp
  }

  list(
    gamma_ols_dd = list(hi = gam_h, lo = gam_l),
    y_perp_dd_blocks = yp_dd,
    y_perp_blocks = lapply(yp_dd, function(yd) yd$hi + yd$lo)
  )
}

.cr2meta_prepare_reparam_blocks <- function(blocks) {
  qr <- .cr2meta_dd_qr_reparam(lapply(blocks, function(b) b$X_j))
  yp <- .cr2meta_dd_project_y_orth(qr$Q_blocks_dd, lapply(blocks, function(b) b$y_j))
  q_blocks <- lapply(seq_along(blocks), function(j) {
    b <- blocks[[j]]
    m_j <- b$m_j
    Qd <- qr$Q_blocks_dd[[j]]
    yd <- yp$y_perp_dd_blocks[[j]]
    n_p <- ncol(Qd$hi)
    sx_h <- numeric(n_p)
    sx_l <- numeric(n_p)
    sy_h <- 0.0
    sy_l <- 0.0
    for (r_i in seq_len(m_j)) {
      sm_x <- .cr2meta_dd_add(sx_h, sx_l, Qd$hi[r_i, ], Qd$lo[r_i, ])
      sx_h <- sm_x$hi
      sx_l <- sm_x$lo
      sm_y <- .cr2meta_dd_add(sy_h, sy_l, yd$hi[r_i], yd$lo[r_i])
      sy_h <- sm_y$hi
      sy_l <- sm_y$lo
    }
    mux_dd <- .cr2meta_dd_div(sx_h, sx_l, as.numeric(m_j), 0.0)
    muy_dd <- .cr2meta_dd_div(sy_h, sy_l, as.numeric(m_j), 0.0)
    ones_c <- matrix(1.0, nrow = m_j, ncol = 1L)
    dx_dd <- .cr2meta_dd_sub(
      Qd$hi, Qd$lo,
      ones_c %*% matrix(mux_dd$hi, nrow = 1L),
      ones_c %*% matrix(mux_dd$lo, nrow = 1L)
    )
    dy_dd <- .cr2meta_dd_sub(yd$hi, yd$lo, rep(muy_dd$hi, m_j), rep(muy_dd$lo, m_j))
    list(
      cluster_id = b$cluster_id,
      indices = b$indices,
      m_j = m_j,
      y_j = yp$y_perp_blocks[[j]],
      v_j = b$v_j,
      X_j = qr$Q_f64_blocks[[j]],
      Sigma_j = b$Sigma_j,
      X_dd_j = Qd,
      y_dd_j = yd,
      mu_X_j = as.numeric(mux_dd$hi + mux_dd$lo),
      Delta_X_j = dx_dd$hi + dx_dd$lo,
      mu_y_j = as.numeric(muy_dd$hi + muy_dd$lo),
      delta_y_j = as.numeric(dy_dd$hi + dy_dd$lo),
      rho_sampling = b$rho_sampling
    )
  })
  list(q_blocks = q_blocks, log_abs_det_R = qr$log_abs_det_R, qr = qr, yp = yp)
}

.cr2meta_reml_eval <- function(
  tau2,
  omega2,
  blocks,
  n_obs,
  n_params,
  need_derivs = FALSE,
  is_qr_prepared = FALSE,
  log_abs_det_r = 0.0
) {
  if (!isTRUE(is_qr_prepared)) {
    prep <- .cr2meta_prepare_reparam_blocks(blocks)
    work_blocks <- prep$q_blocks
    log_det_r <- prep$log_abs_det_R
  } else {
    work_blocks <- blocks
    log_det_r <- as.numeric(log_abs_det_r)
  }

  t2 <- max(0.0, as.numeric(tau2))
  w2 <- max(0.0, as.numeric(omega2))
  n_clusters <- length(work_blocks)

  logdet_v <- 0.0
  fw_rows <- list()
  fy_vals <- numeric(0L)
  fw_ptr <- 1L
  block_cache <- vector("list", n_clusters)

  for (j in seq_len(n_clusters)) {
    blk <- work_blocks[[j]]
    m_j <- blk$m_j
    rho_s <- blk$rho_sampling
    if (!is.null(rho_s) && !is.na(rho_s) && m_j > 1L && rho_s > 0.0) {
      omr <- 1.0 - rho_s
      d_vec <- omr * blk$v_j + w2
      scale_0 <- min(d_vec)
      d_rel <- d_vec / scale_0
      inv_d_rel <- 1.0 / d_rel
      inv_rt_d_rel <- sqrt(inv_d_rel)
      s_vec <- sqrt(blk$v_j)
      sd_rel <- s_vec * inv_d_rel
      q_rel <- blk$v_j * inv_d_rel
      g_rel <- sum(q_rel)
      rg_j <- (rho_s / scale_0) * g_rel
      logdet_sig0 <- sum(log(d_vec)) + (if (rg_j < 1e8) log1p(rg_j) else log(1.0 + rg_j))

      theta_1 <- sum(sd_rel) / g_rel
      one_perp_s <- 1.0 - s_vec * theta_1
      w0_perp <- inv_rt_d_rel * one_perp_s
      w0_par <- theta_1 * sqrt(g_rel / (1.0 + rg_j))
      s_scaled <- sum(w0_perp * w0_perp) + (w0_par * w0_par)
      a_scaled <- (inv_d_rel * one_perp_s) + (theta_1 / (1.0 + rg_j)) * sd_rel
      pi_f <- a_scaled / s_scaled
      L_W0_j <- NULL
      cs_info <- list(
        s_v = s_vec,
        inv_rt_d = inv_rt_d_rel / sqrt(scale_0),
        g_r = g_rel,
        rg_r = rg_j,
        sc_0 = scale_0
      )
    } else {
      Sig0_j <- blk$Sigma_j
      if (w2 > 0.0) {
        diag(Sig0_j) <- diag(Sig0_j) + w2
      }
      Sig0_j <- 0.5 * (Sig0_j + t(Sig0_j))
      diag_0 <- diag(Sig0_j)
      scale_0 <- min(diag_0)
      sd_0 <- sqrt(diag_0)
      inv_sd_0 <- 1.0 / sd_0
      R_0 <- outer(inv_sd_0, inv_sd_0) * Sig0_j
      R_0 <- 0.5 * (R_0 + t(R_0))
      chol_0 <- chol(R_0)
      logdet_sig0 <- 2.0 * sum(log(sd_0)) + 2.0 * sum(log(diag(chol_0)))

      u0_inv <- backsolve(chol_0, diag(m_j))
      rel_inv_sd_0 <- sqrt(scale_0) * inv_sd_0
      L_W0_scaled <- rel_inv_sd_0 * u0_inv
      w_0 <- as.numeric(crossprod(u0_inv, rel_inv_sd_0))
      s_scaled <- sum(w_0 * w_0)
      a_scaled <- as.numeric(L_W0_scaled %*% w_0)
      pi_f <- a_scaled / s_scaled
      L_W0_j <- inv_sd_0 * u0_inv
      cs_info <- NULL
    }

    ts_j <- (t2 / scale_0) * s_scaled
    logdet_v <- logdet_v + logdet_sig0 + (if (ts_j < 1e8) log1p(ts_j) else log(1.0 + ts_j))
    alpha_j <- s_scaled / (scale_0 + t2 * s_scaled)

    if (!is.null(blk$mu_X_j) && !is.null(blk$Delta_X_j)) {
      mu_x <- blk$mu_X_j
      delta_x <- blk$Delta_X_j
    } else {
      mu_x <- colMeans(blk$X_j)
      delta_x <- sweep(blk$X_j, 2L, mu_x, FUN = "-")
    }
    if (!is.null(blk$mu_y_j) && !is.null(blk$delta_y_j)) {
      mu_y <- blk$mu_y_j
      delta_y <- blk$delta_y_j
    } else {
      mu_y <- mean(blk$y_j)
      delta_y <- blk$y_j - mu_y
    }

    dx_bar <- as.numeric(crossprod(delta_x, pi_f))
    x_bar_j <- mu_x + dx_bar
    X_perp_j <- sweep(delta_x, 2L, dx_bar, FUN = "-")

    dy_bar <- sum(pi_f * delta_y)
    y_bar_j <- mu_y + dy_bar
    y_perp_j <- delta_y - dy_bar

    rt_alpha <- sqrt(alpha_j)
    fw_rows[[fw_ptr]] <- matrix(rt_alpha * x_bar_j, nrow = 1L)
    fy_vals <- c(fy_vals, rt_alpha * y_bar_j)
    fw_ptr <- fw_ptr + 1L
    if (m_j > 1L) {
      if (!is.null(cs_info)) {
        s_v <- cs_info$s_v
        inv_rt_d <- cs_info$inv_rt_d
        g_r <- cs_info$g_r
        rg_r <- cs_info$rg_r
        sc_0 <- cs_info$sc_0
        sd_unscaled <- s_v * (inv_rt_d * inv_rt_d) * sc_0
        th_X <- as.numeric(crossprod(X_perp_j, sd_unscaled)) / g_r
        Xp_ps <- X_perp_j - outer(s_v, th_X)
        th_y <- sum(sd_unscaled * y_perp_j) / g_r
        yp_ps <- y_perp_j - s_v * th_y
        par_scale <- sqrt(g_r / (sc_0 * (1.0 + rg_r)))
        fw_rows[[fw_ptr]] <- inv_rt_d * Xp_ps
        fy_vals <- c(fy_vals, inv_rt_d * yp_ps)
        fw_ptr <- fw_ptr + 1L
        fw_rows[[fw_ptr]] <- matrix(par_scale * th_X, nrow = 1L)
        fy_vals <- c(fy_vals, par_scale * th_y)
        fw_ptr <- fw_ptr + 1L
      } else {
        fw_rows[[fw_ptr]] <- crossprod(L_W0_j, X_perp_j)
        fy_vals <- c(fy_vals, as.numeric(crossprod(L_W0_j, y_perp_j)))
        fw_ptr <- fw_ptr + 1L
      }
    }
    block_cache[[j]] <- list(
      L_W0_j = L_W0_j,
      cs_info = cs_info,
      alpha_j = alpha_j,
      pi_f = pi_f,
      X_perp_j = X_perp_j,
      x_bar_j = x_bar_j,
      y_perp_j = y_perp_j,
      y_bar_j = y_bar_j
    )
  }

  F_W <- do.call(rbind, fw_rows)
  jac_f <- .cr2meta_jacobi_col_orth_with_u(F_W)
  J_f <- jac_f$J
  s_f <- jac_f$s
  U_f <- jac_f$U
  logdet_xtwx <- 2.0 * sum(log(s_f)) + 2.0 * log_det_r

  gamma_f <- as.numeric(crossprod(U_f, fy_vals))
  f_res <- fy_vals - as.numeric(U_f %*% gamma_f)
  d_gam <- as.numeric(crossprod(U_f, f_res))
  gamma_f <- gamma_f + d_gam
  f_res <- f_res - as.numeric(U_f %*% d_gam)
  quad <- sum(f_res * f_res)

  loglik <- -0.5 * ((n_obs - n_params) * log(2.0 * base::pi) + logdet_v + logdet_xtwx + quad)
  if (!isTRUE(need_derivs)) {
    return(list(loglik = loglik))
  }

  M_half <- sweep(J_f, 2L, 1.0 / s_f, FUN = "*")
  beta <- as.numeric(M_half %*% gamma_f)

  sum_w_dot <- 0.0
  sum_w_dot_sq <- 0.0
  sum_tr_W <- 0.0
  sum_norm_W_sq <- 0.0
  sum_norm_w1_sq <- 0.0

  MK1_sym <- matrix(0.0, n_params, n_params)
  MK2_sym <- matrix(0.0, n_params, n_params)
  MK11_sym <- matrix(0.0, n_params, n_params)
  MK22_sym <- matrix(0.0, n_params, n_params)
  tr_MK12 <- 0.0

  uG1u <- 0.0
  uG2u <- 0.0
  gWg <- matrix(0.0, 2L, 2L)
  q_vecs <- matrix(0.0, 2L, n_params)

  for (j in seq_len(n_clusters)) {
    bc <- block_cache[[j]]
    L_W0_j <- bc$L_W0_j
    cs_info <- bc$cs_info
    alpha_j <- bc$alpha_j
    pi_f <- bc$pi_f
    X_perp_j <- bc$X_perp_j
    x_bar_j <- bc$x_bar_j
    y_perp_j <- bc$y_perp_j
    y_bar_j <- bc$y_bar_j
    m_j <- length(pi_f)

    r_perp_j <- y_perp_j - as.numeric(X_perp_j %*% beta)
    r_bar_j <- y_bar_j - sum(x_bar_j * beta)

    P_pi_j <- diag(m_j) - matrix(1.0, nrow = m_j, ncol = 1L) %*% matrix(pi_f, nrow = 1L)
    if (!is.null(cs_info)) {
      s_v <- cs_info$s_v
      inv_rt_d <- cs_info$inv_rt_d
      g_r <- cs_info$g_r
      rg_r <- cs_info$rg_r
      sc_0 <- cs_info$sc_0
      u_s <- (s_v * inv_rt_d) * sqrt(sc_0 / g_r)
      P_us <- diag(m_j) - outer(u_s, u_s)
      L_cs <- cbind(inv_rt_d * P_us, (1.0 / sqrt(1.0 + rg_r)) * (inv_rt_d * u_s))
      L_perp_j <- crossprod(P_pi_j, L_cs)
      W0_Xperp_j <- L_cs %*% crossprod(L_cs, X_perp_j)
      W0_rperp_j <- as.numeric(L_cs %*% crossprod(L_cs, r_perp_j))
    } else {
      L_perp_j <- crossprod(P_pi_j, L_W0_j)
      W0_Xperp_j <- L_W0_j %*% crossprod(L_W0_j, X_perp_j)
      W0_rperp_j <- as.numeric(L_W0_j %*% crossprod(L_W0_j, r_perp_j))
    }

    W_perp_j <- tcrossprod(L_perp_j)
    W_perp_j <- 0.5 * (W_perp_j + t(W_perp_j))
    W_j <- W_perp_j + alpha_j * outer(pi_f, pi_f)
    W_j <- 0.5 * (W_j + t(W_j))

    w1_j <- alpha_j * pi_f
    w_dot <- alpha_j
    sum_w_dot <- sum_w_dot + w_dot
    sum_w_dot_sq <- sum_w_dot_sq + w_dot * w_dot
    sum_tr_W <- sum_tr_W + sum(diag(W_j))
    sum_norm_W_sq <- sum_norm_W_sq + sum(W_j * W_j)
    sum_norm_w1_sq <- sum_norm_w1_sq + sum(w1_j * w1_j)

    z1_j <- alpha_j * x_bar_j
    mz1_j <- as.numeric(crossprod(M_half, z1_j))
    oo_mz1 <- outer(mz1_j, mz1_j)
    MK1_sym <- MK1_sym + oo_mz1
    MK11_sym <- MK11_sym + w_dot * oo_mz1

    WX_j <- crossprod(P_pi_j, W0_Xperp_j) + outer(w1_j, x_bar_j)
    WXM_j <- WX_j %*% M_half
    MK2_sym <- MK2_sym + crossprod(WXM_j)
    MK22_sym <- MK22_sym + crossprod(WXM_j, W_j %*% WXM_j)
    z_w2_1 <- as.numeric(crossprod(WX_j, w1_j))
    tr_MK12 <- tr_MK12 + sum(mz1_j * as.numeric(crossprod(M_half, z_w2_1)))

    s_u <- alpha_j * r_bar_j
    u_j <- as.numeric(crossprod(P_pi_j, W0_rperp_j)) + s_u * pi_f
    uG1u <- uG1u + s_u * s_u
    uG2u <- uG2u + sum(u_j * u_j)

    Wg2 <- as.numeric(W_j %*% u_j)
    gWg[1L, 1L] <- gWg[1L, 1L] + s_u * s_u * w_dot
    gWg[1L, 2L] <- gWg[1L, 2L] + s_u * sum(w1_j * u_j)
    gWg[2L, 1L] <- gWg[1L, 2L]
    gWg[2L, 2L] <- gWg[2L, 2L] + sum(u_j * Wg2)

    q_vecs[1L, ] <- q_vecs[1L, ] + s_u * z1_j
    q_vecs[2L, ] <- q_vecs[2L, ] + as.numeric(crossprod(WX_j, u_j))
  }

  tr_PG1 <- sum_w_dot - sum(diag(MK1_sym))
  tr_PG2 <- sum_tr_W - sum(diag(MK2_sym))

  score <- c(0.5 * (uG1u - tr_PG1), 0.5 * (uG2u - tr_PG2))

  I_11 <- 0.5 * (sum_w_dot_sq - 2.0 * sum(diag(MK11_sym)) + sum(MK1_sym * MK1_sym))
  I_12 <- 0.5 * (sum_norm_w1_sq - 2.0 * tr_MK12 + sum(MK1_sym * MK2_sym))
  I_22 <- 0.5 * (sum_norm_W_sq - 2.0 * sum(diag(MK22_sym)) + sum(MK2_sym * MK2_sym))

  fisher <- matrix(c(I_11, I_12, I_12, I_22), nrow = 2L, ncol = 2L)
  qMh <- q_vecs %*% M_half
  qMq <- tcrossprod(qMh)
  obs_info <- gWg - qMq - fisher
  obs_info <- 0.5 * (obs_info + t(obs_info))

  list(loglik = loglik, score = score, fisher = fisher, obs_info = obs_info)
}

.cr2meta_raw_projected_kkt_grad <- function(theta, score, active_dims) {
  if (length(active_dims) == 0L) {
    return(0.0)
  }
  vals <- numeric(length(active_dims))
  for (k in seq_along(active_dims)) {
    idx <- active_dims[k]
    vals[k] <- if (theta[idx] > 0.0) abs(score[idx]) else max(0.0, score[idx])
  }
  max(vals)
}

.cr2meta_projected_kkt_grad <- function(theta, score, active_dims, fisher = NULL) {
  if (length(active_dims) == 0L) {
    return(0.0)
  }
  vals <- numeric(length(active_dims))
  for (k in seq_along(active_dims)) {
    idx <- active_dims[k]
    g_proj <- if (theta[idx] > 0.0) abs(score[idx]) else max(0.0, score[idx])
    if (!is.null(fisher)) {
      denom <- max(sqrt(max(0.0, fisher[idx, idx])), 1e-300)
      vals[k] <- g_proj / denom
    } else {
      vals[k] <- g_proj
    }
  }
  max(vals)
}

.cr2meta_geomspace <- function(lo_val, hi_val, n_pts) {
  out <- exp(seq(log(lo_val), log(hi_val), length.out = n_pts))
  out[1L] <- lo_val
  out[n_pts] <- hi_val
  out
}

.cr2meta_varcomp_identifiability <- function(Q_blocks_dd, model_upper, tau2_fixed, omega2_fixed) {
  n_clusters <- length(Q_blocks_dd)
  n_params <- ncol(Q_blocks_dd[[1L]]$hi)
  m_vec <- vapply(Q_blocks_dd, function(Qd) nrow(Qd$hi), integer(1L))
  n_obs <- sum(m_vec)
  d_perp <- n_obs - n_params

  Q_all_h <- do.call(rbind, lapply(Q_blocks_dd, function(Qd) Qd$hi))
  Q_all_l <- do.call(rbind, lapply(Q_blocks_dd, function(Qd) Qd$lo))
  Uh <- matrix(0.0, nrow = n_obs, ncol = n_clusters)
  Ul <- matrix(0.0, nrow = n_obs, ncol = n_clusters)
  row_ptr <- 1L
  for (j in seq_len(n_clusters)) {
    m_j <- m_vec[j]
    Uh[seq.int(row_ptr, row_ptr + m_j - 1L), j] <- 1.0
    row_ptr <- row_ptr + m_j
  }

  for (ps in 1:2) {
    S_dd <- .cr2meta_dd_matmul(t(Q_all_h), t(Q_all_l), Uh, Ul)
    QS_dd <- .cr2meta_dd_matmul(Q_all_h, Q_all_l, S_dd$hi, S_dd$lo)
    U_new <- .cr2meta_dd_sub(Uh, Ul, QS_dd$hi, QS_dd$lo)
    Uh <- U_new$hi
    Ul <- U_new$lo
  }

  sq_mags <- numeric(n_clusters)
  sq_hs <- numeric(n_clusters)
  sq_ls <- numeric(n_clusters)
  for (j in seq_len(n_clusters)) {
    nj <- .cr2meta_dd_vec_norm_scaled(Uh[, j], Ul[, j])
    sq_j <- .cr2meta_dd_mul(nj$hi, nj$lo, nj$hi, nj$lo)
    sq_mags[j] <- sq_j$hi + sq_j$lo
    sq_hs[j] <- sq_j$hi
    sq_ls[j] <- sq_j$lo
  }
  ord_u <- order(sq_mags, seq_len(n_clusters))
  t1_h <- 0.0
  t1_l <- 0.0
  for (j in ord_u) {
    sm_t <- .cr2meta_dd_add(t1_h, t1_l, sq_hs[j], sq_ls[j])
    t1_h <- sm_t$hi
    t1_l <- sm_t$lo
  }
  T_1 <- max(0.0, t1_h + t1_l)
  norm_u <- sqrt(T_1)

  d1_zero <- (norm_u <= 1e-22 * sqrt(as.numeric(max(1L, n_obs))))
  c_dd <- if (d_perp > 0L) .cr2meta_dd_div(t1_h, t1_l, as.numeric(d_perp), 0.0) else list(hi = 0.0, lo = 0.0)
  c_ratio <- max(0.0, c_dd$hi + c_dd$lo)

  if (d1_zero || d_perp <= 0L || d_perp > n_clusters || c_ratio <= 0.0) {
    d1_collinear_d2 <- FALSE
  } else {
    Gu <- .cr2meta_dd_matmul(t(Uh), t(Ul), Uh, Ul)
    UG <- .cr2meta_dd_matmul(Uh, Ul, Gu$hi, Gu$lo)
    cU <- .cr2meta_dd_mul(Uh, Ul, c_dd$hi, c_dd$lo)
    Ru <- .cr2meta_dd_sub(UG$hi, UG$lo, cU$hi, cU$lo)
    ru_sq <- numeric(n_clusters)
    for (j in seq_len(n_clusters)) {
      rnj <- .cr2meta_dd_vec_norm_scaled(Ru$hi[, j], Ru$lo[, j])
      rn_val <- rnj$hi + rnj$lo
      ru_sq[j] <- rn_val * rn_val
    }
    norm_ru <- sqrt(max(0.0, sum(sort(ru_sq))))
    d1_collinear_d2 <- (norm_ru <= (1e-20 * as.numeric(max(1L, d_perp))) * (c_ratio * norm_u))
  }

  if (model_upper == "CE") {
    omega2_id <- FALSE
    if (d1_zero) {
      tau2_id <- FALSE
      total_het_id <- !is.null(tau2_fixed)
    } else {
      tau2_id <- TRUE
      total_het_id <- TRUE
    }
  } else {
    if (d1_zero) {
      tau2_id <- FALSE
      omega2_id <- TRUE
      total_het_id <- !is.null(tau2_fixed)
    } else if (d1_collinear_d2) {
      if (!is.null(tau2_fixed) && !is.null(omega2_fixed)) {
        tau2_id <- FALSE
        omega2_id <- FALSE
        total_het_id <- TRUE
      } else if (!is.null(tau2_fixed)) {
        tau2_id <- FALSE
        omega2_id <- TRUE
        total_het_id <- TRUE
      } else if (!is.null(omega2_fixed)) {
        tau2_id <- TRUE
        omega2_id <- FALSE
        total_het_id <- TRUE
      } else {
        tau2_id <- FALSE
        omega2_id <- FALSE
        dc_dd <- .cr2meta_dd_sub(c_dd$hi, c_dd$lo, 1.0, 0.0)
        total_het_id <- (abs(dc_dd$hi + dc_dd$lo) <= 1e-24 * as.numeric(max(1L, d_perp)))
      }
    } else {
      tau2_id <- TRUE
      omega2_id <- TRUE
      total_het_id <- TRUE
    }
  }

  list(
    tau2_identifiable = tau2_id,
    omega2_identifiable = omega2_id,
    total_heterogeneity_identifiable = total_het_id,
    d1_zero = d1_zero,
    d1_collinear_d2 = d1_collinear_d2,
    c_ratio = c_ratio
  )
}

cr2meta_estimate_che_reml <- function(
  blocks,
  X_full = NULL,
  max_iter = 150L,
  tol = 1e-13,
  grad_tol = 1e-10,
  tau2_fixed = NULL,
  omega2_fixed = NULL
) {
  X_grouped <- do.call(rbind, lapply(blocks, function(b) b$X_j))
  n_obs <- nrow(X_grouped)
  n_params <- ncol(X_grouped)

  t_fix <- .cr2meta_validate_fixed_var(tau2_fixed, "tau2_fixed")
  w_fix <- .cr2meta_validate_fixed_var(omega2_fixed, "omega2_fixed")
  prep_reml <- .cr2meta_prepare_reparam_blocks(blocks)
  q_blocks_raw <- prep_reml$q_blocks
  log_det_r <- prep_reml$log_abs_det_R
  id_info <- .cr2meta_varcomp_identifiability(prep_reml$qr$Q_blocks_dd, "CHE", t_fix, w_fix)

  # ISS-45 & ISS-03: Restrict active_dims strictly to identifiable free directions on col(X)^perp
  t_eff_fix <- t_fix
  w_eff_fix <- w_fix
  if (isTRUE(id_info$d1_zero)) {
    if (is.null(t_eff_fix)) t_eff_fix <- 0.0
    active_dims <- if (!is.null(w_eff_fix)) integer(0L) else c(2L)
  } else if (isTRUE(id_info$d1_collinear_d2)) {
    if (is.null(t_eff_fix) && is.null(w_eff_fix)) {
      w_eff_fix <- 0.0
      active_dims <- c(1L)
    } else if (is.null(t_eff_fix)) {
      active_dims <- c(1L)
    } else if (is.null(w_eff_fix)) {
      active_dims <- c(2L)
    } else {
      active_dims <- integer(0L)
    }
  } else {
    active_dims <- integer(0L)
    if (is.null(t_eff_fix)) active_dims <- c(active_dims, 1L)
    if (is.null(w_eff_fix)) active_dims <- c(active_dims, 2L)
  }

  if (length(active_dims) == 0L) {
    t_val <- if (is.null(t_eff_fix)) 0.0 else t_eff_fix
    w_val <- if (is.null(w_eff_fix)) 0.0 else w_eff_fix
    ll_only <- .cr2meta_reml_eval(
      t_val, w_val, q_blocks_raw, n_obs, n_params, FALSE, TRUE, log_det_r
    )$loglik
    return(list(
      tau2 = t_val,
      omega2 = w_val,
      reml_loglik = ll_only,
      converged = TRUE,
      iterations = 0L,
      max_projected_score = 0.0,
      raw_projected_score = 0.0
    ))
  }

  v_scale <- .cr2meta_geometric_var_scale(q_blocks_raw)
  sd_dd <- .cr2meta_dd_sqrt_scalar(v_scale, 0.0)
  sd_scale <- sd_dd$hi + sd_dd$lo
  scaled_blocks <- lapply(q_blocks_raw, function(b) {
    list(
      cluster_id = b$cluster_id,
      indices = b$indices,
      m_j = b$m_j,
      y_j = b$y_j / sd_scale,
      v_j = b$v_j / v_scale,
      X_j = b$X_j,
      Sigma_j = b$Sigma_j / v_scale,
      X_dd_j = b$X_dd_j,
      y_dd_j = if (!is.null(b$y_dd_j)) .cr2meta_dd_div(b$y_dd_j$hi, b$y_dd_j$lo, sd_dd$hi, sd_dd$lo) else NULL,
      mu_X_j = b$mu_X_j,
      Delta_X_j = b$Delta_X_j,
      mu_y_j = if (!is.null(b$mu_y_j)) (b$mu_y_j / sd_scale) else NULL,
      delta_y_j = if (!is.null(b$delta_y_j)) (b$delta_y_j / sd_scale) else NULL
    )
  })
  t_fix_s <- if (is.null(t_eff_fix)) NULL else (t_eff_fix / v_scale)
  w_fix_s <- if (is.null(w_eff_fix)) NULL else (w_eff_fix / v_scale)

  ss_clusters <- sort(vapply(scaled_blocks, function(sb) sum(sb$y_j * sb$y_j), numeric(1L)))
  s0_sq <- max(1e-4, sum(ss_clusters) / as.numeric(n_obs - n_params))
  v_min_s <- min(vapply(scaled_blocks, function(sb) min(sb$v_j), numeric(1L)))
  v_max_s <- max(vapply(scaled_blocks, function(sb) max(sb$v_j), numeric(1L)))
  step_tol <- 1e-14
  pos_floor <- 1e-30 * max(v_min_s, 1e-300)

  polish_active_local <- function(theta_start, dims_use) {
    th <- theta_start
    iters_local <- 0L
    for (it in seq_len(max_iter)) {
      iters_local <- it
      ev <- .cr2meta_reml_eval(th[1L], th[2L], scaled_blocks, n_obs, n_params, TRUE, TRUE, 0.0)
      ll_c <- ev$loglik
      sc_c <- ev$score
      fi_c <- ev$fisher
      ob_c <- ev$obs_info

      free_l <- integer(0L)
      for (idx in dims_use) {
        if (th[idx] > 0.0 || sc_c[idx] > 0.0) {
          free_l <- c(free_l, idx)
        }
      }
      if (length(free_l) == 0L) break

      use_newton <- it > 15L
      stp <- c(0.0, 0.0)
      if (length(free_l) == 1L) {
        f0 <- free_l[1L]
        curv_f <- fi_c[f0, f0]
        curv_h <- ob_c[f0, f0]
        curv <- if (use_newton && curv_h > 1e-10 * max(1e-300, curv_f)) curv_h else max(curv_f, 1e-300)
        stp[f0] <- sc_c[f0] / curv
      } else {
        tr_F <- fi_c[1L, 1L] + fi_c[2L, 2L]
        det_H <- ob_c[1L, 1L] * ob_c[2L, 2L] - ob_c[1L, 2L] * ob_c[2L, 1L]
        tr_H <- ob_c[1L, 1L] + ob_c[2L, 2L]
        min_eig_H <- 0.5 * (tr_H - sqrt(max(0.0, tr_H * tr_H - 4.0 * det_H)))
        B_mat <- if (use_newton && min_eig_H > 1e-9 * max(1e-300, tr_F)) ob_c else fi_c
        det_B <- B_mat[1L, 1L] * B_mat[2L, 2L] - B_mat[1L, 2L] * B_mat[2L, 1L]
        if (det_B <= 1e-24 * max(1e-300, tr_F * tr_F)) {
          B_mat <- fi_c + (1e-10 * max(1e-300, tr_F)) * diag(2L)
          det_B <- B_mat[1L, 1L] * B_mat[2L, 2L] - B_mat[1L, 2L] * B_mat[2L, 1L]
        }
        stp[1L] <- (B_mat[2L, 2L] * sc_c[1L] - B_mat[1L, 2L] * sc_c[2L]) / det_B
        stp[2L] <- (-B_mat[2L, 1L] * sc_c[1L] + B_mat[1L, 1L] * sc_c[2L]) / det_B
      }

      pg <- .cr2meta_projected_kkt_grad(th, sc_c, dims_use, fisher = fi_c)
      max_rs <- max(abs(stp[free_l]) / pmax(th[free_l], v_min_s))
      if (pg < tol && max_rs < step_tol) break

      acc <- FALSE
      stalled <- FALSE
      alp <- 1.0
      for (ls_i in seq_len(45L)) {
        cand <- th
        for (idx in dims_use) {
          cand[idx] <- max(0.0, th[idx] + alp * stp[idx])
        }
        diff <- cand - th
        if (all(abs(diff[dims_use]) <= 1e-15 * pmax(th[dims_use], pos_floor))) {
          th <- cand
          acc <- TRUE
          stalled <- TRUE
          break
        }
        ll_n <- .cr2meta_reml_eval(cand[1L], cand[2L], scaled_blocks, n_obs, n_params, FALSE, TRUE, 0.0)$loglik
        d_der <- sum(sc_c * diff)
        if (ll_n >= ll_c + 1e-4 * max(0.0, d_der) && ll_n >= ll_c - 1e-15 * (1.0 + abs(ll_c))) {
          th <- cand
          acc <- TRUE
          break
        }
        alp <- 0.5 * alp
      }

      if (!acc) {
        moved_fb <- FALSE
        gstp <- c(0.0, 0.0)
        for (idx in free_l) {
          gstp[idx] <- sc_c[idx] / max(fi_c[idx, idx], 1e-300)
        }
        alp <- 0.25
        for (ls_i in seq_len(35L)) {
          cand <- th
          for (idx in dims_use) {
            cand[idx] <- max(0.0, th[idx] + alp * gstp[idx])
          }
          if (all(abs(cand[dims_use] - th[dims_use]) <= 1e-15 * pmax(th[dims_use], pos_floor))) {
            break
          }
          ll_n <- .cr2meta_reml_eval(cand[1L], cand[2L], scaled_blocks, n_obs, n_params, FALSE, TRUE, 0.0)$loglik
          if (ll_n > ll_c) {
            th <- cand
            moved_fb <- TRUE
            break
          }
          alp <- 0.5 * alp
        }
        if (!moved_fb) {
          stalled <- TRUE
        }
      }
      if (stalled) break
    }

    for (cyc in seq_len(3L)) {
      for (idx in dims_use) {
        if (th[idx] > 0.0 && th[idx] < 1e-6 * v_min_s) {
          cz <- th
          cz[idx] <- 0.0
          ll_cur <- .cr2meta_reml_eval(th[1L], th[2L], scaled_blocks, n_obs, n_params, FALSE, TRUE, 0.0)$loglik
          ev_z <- .cr2meta_reml_eval(cz[1L], cz[2L], scaled_blocks, n_obs, n_params, TRUE, TRUE, 0.0)
          if (ev_z$loglik >= ll_cur - 1e-14 &&
              .cr2meta_projected_kkt_grad(cz, ev_z$score, c(idx), fisher = ev_z$fisher) <= 1e-12) {
            th <- cz
          }
        }
        for (sub_it in seq_len(25L)) {
          ev_k <- .cr2meta_reml_eval(th[1L], th[2L], scaled_blocks, n_obs, n_params, TRUE, TRUE, 0.0)
          g_i <- ev_k$score[idx]
          f_ii <- max(ev_k$fisher[idx, idx], 1e-300)
          pg_i <- .cr2meta_projected_kkt_grad(th, ev_k$score, c(idx), fisher = ev_k$fisher)
          if (th[idx] <= 0.0 && pg_i <= 1e-14) break
          curv <- if (ev_k$obs_info[idx, idx] > 1e-10 * f_ii) ev_k$obs_info[idx, idx] else f_ii
          d_i <- g_i / curv
          if (pg_i < 1e-14 && abs(d_i) <= step_tol * max(th[idx], v_min_s)) break
          ll_slack <- 1e-11 * (1.0 + abs(ev_k$loglik))
          alp <- 1.0
          imp <- FALSE
          for (ls_i in seq_len(30L)) {
            cand <- th
            cand[idx] <- max(0.0, th[idx] + alp * d_i)
            if (abs(cand[idx] - th[idx]) <= 1e-15 * max(th[idx], pos_floor)) break
            ev_n <- .cr2meta_reml_eval(cand[1L], cand[2L], scaled_blocks, n_obs, n_params, TRUE, TRUE, 0.0)
            cand_pg_i <- .cr2meta_projected_kkt_grad(cand, ev_n$score, c(idx), fisher = ev_n$fisher)
            if ((ev_n$loglik > ev_k$loglik) ||
                (ev_n$loglik >= ev_k$loglik - ll_slack && cand_pg_i < 0.9 * pg_i)) {
              th <- cand
              imp <- TRUE
              break
            }
            alp <- 0.5 * alp
          }
          if (!imp) break
        }
      }
    }

    ll_end <- .cr2meta_reml_eval(th[1L], th[2L], scaled_blocks, n_obs, n_params, FALSE, TRUE, 0.0)$loglik
    list(theta = th, loglik = ll_end, iters = as.integer(iters_local))
  }

  solve_1d_global <- function(dim_idx, fixed_other) {
    other_idx <- 3L - dim_idx
    t_lo <- min(1e-6, 0.02 * v_min_s)
    t_hi <- max(100.0, 20.0 * v_max_s, 20.0 * s0_sq)

    eval_1d <- function(val) {
      pt <- c(0.0, 0.0)
      pt[dim_idx] <- val
      pt[other_idx] <- fixed_other
      ev <- .cr2meta_reml_eval(pt[1L], pt[2L], scaled_blocks, n_obs, n_params, TRUE, TRUE, 0.0)
      f_vv <- max(ev$fisher[dim_idx, dim_idx], 1e-300)
      curv_v <- if (ev$obs_info[dim_idx, dim_idx] > 1e-10 * f_vv) ev$obs_info[dim_idx, dim_idx] else f_vv
      list(ll = ev$loglik, sc = ev$score[dim_idx], curv = curv_v, fi = f_vv)
    }

    for (ex_i in seq_len(60L)) {
      if (eval_1d(t_hi)$sc <= 0.0) break
      t_hi <- 4.0 * t_hi
    }

    log2_span <- max(8.0, log2(max(2.0, t_hi / max(t_lo, 1e-300))))
    n_grid_1d <- as.integer(min(280L, max(84L, as.integer(ceiling(4.0 * log2_span)))))
    grid_1d <- c(0.0, .cr2meta_geomspace(t_lo, t_hi, n_grid_1d))
    n_g <- length(grid_1d)
    lls_1d <- numeric(n_g)
    scs_1d <- numeric(n_g)
    for (k_g in seq_len(n_g)) {
      ev_g <- eval_1d(grid_1d[k_g])
      lls_1d[k_g] <- ev_g$ll
      scs_1d[k_g] <- ev_g$sc
    }

    br_lo <- numeric(0L)
    br_hi <- numeric(0L)
    for (k_g in seq_len(n_g - 1L)) {
      a_v <- grid_1d[k_g]
      b_v <- grid_1d[k_g + 1L]
      ga <- scs_1d[k_g]
      gb <- scs_1d[k_g + 1L]
      if (ga >= 0.0 && gb <= 0.0) {
        br_lo <- c(br_lo, a_v)
        br_hi <- c(br_hi, b_v)
      } else if (ga < 0.0 && gb < 0.0) {
        mid_v <- if (a_v == 0.0) 0.5 * (a_v + b_v) else sqrt(a_v * b_v)
        ev_m <- eval_1d(mid_v)
        if (ev_m$sc >= 0.0) {
          br_lo <- c(br_lo, mid_v)
          br_hi <- c(br_hi, b_v)
        } else if (ev_m$ll > max(lls_1d[k_g], lls_1d[k_g + 1L])) {
          q1 <- if (a_v == 0.0) 0.5 * (a_v + mid_v) else sqrt(a_v * mid_v)
          if (eval_1d(q1)$sc >= 0.0) {
            br_lo <- c(br_lo, q1)
            br_hi <- c(br_hi, mid_v)
          }
        }
      }
    }

    cand_vals <- c(0.0, grid_1d[which.max(lls_1d)])
    total_iters_1d <- 0L
    for (b_i in seq_along(br_lo)) {
      lo_b <- br_lo[b_i]
      hi_b <- br_hi[b_i]
      cur <- if (lo_b == 0.0) 0.5 * (lo_b + hi_b) else sqrt(lo_b * hi_b)
      for (it_b in seq_len(60L)) {
        total_iters_1d <- total_iters_1d + 1L
        ev_c <- eval_1d(cur)
        if ((abs(ev_c$sc) / sqrt(ev_c$fi)) <= 1e-14 || (hi_b - lo_b) <= 1e-15 * max(cur, pos_floor)) break
        if (ev_c$sc > 0.0) {
          lo_b <- cur
        } else {
          hi_b <- cur
        }
        nw <- cur + ev_c$sc / ev_c$curv
        cur <- if (nw > lo_b && nw < hi_b) nw else 0.5 * (lo_b + hi_b)
      }
      cand_vals <- c(cand_vals, cur)
    }

    best_pt_1d <- c(0.0, 0.0)
    best_pt_1d[other_idx] <- fixed_other
    best_ll_1d <- -Inf
    seen_pos_1d <- numeric(0L)
    seen_zero_1d <- FALSE
    for (cv in cand_vals) {
      if (cv == 0.0) {
        if (seen_zero_1d) next
        seen_zero_1d <- TRUE
      } else {
        if (length(seen_pos_1d) > 0L && any(abs(cv - seen_pos_1d) <= 1e-11 * pmax(cv, seen_pos_1d))) next
        seen_pos_1d <- c(seen_pos_1d, cv)
      }
      st <- c(0.0, 0.0)
      st[dim_idx] <- cv
      st[other_idx] <- fixed_other
      if (cv == 0.0) {
        ev0 <- eval_1d(0.0)
        if ((max(0.0, ev0$sc) / sqrt(ev0$fi)) <= grad_tol) {
          pol <- list(theta = st, loglik = ev0$ll, iters = 0L)
        } else {
          pol <- polish_active_local(st, c(dim_idx))
        }
      } else {
        pol <- polish_active_local(st, c(dim_idx))
      }
      total_iters_1d <- total_iters_1d + pol$iters
      ref_abs <- if (is.finite(best_ll_1d)) abs(best_ll_1d) else 0.0
      tie_tol <- 1e-14 * (1.0 + max(abs(pol$loglik), ref_abs))
      if (pol$loglik > best_ll_1d + tie_tol ||
          (abs(pol$loglik - best_ll_1d) <= tie_tol && pol$theta[dim_idx] < best_pt_1d[dim_idx])) {
        best_ll_1d <- pol$loglik
        best_pt_1d <- pol$theta
      }
    }

    list(theta = best_pt_1d, loglik = best_ll_1d, iters = as.integer(total_iters_1d))
  }

  if (length(active_dims) == 1L) {
    d0 <- active_dims[1L]
    other_val <- if (d0 == 1L) {
      if (is.null(w_fix_s)) 0.0 else w_fix_s
    } else {
      if (is.null(t_fix_s)) 0.0 else t_fix_s
    }
    res_1d <- solve_1d_global(d0, other_val)
    theta <- res_1d$theta
    n_iters <- res_1d$iters
  } else {
    cand_pts <- list()
    cand_lls <- numeric(0L)
    add_cand <- function(pt_v, ll_v) {
      cand_pts[[length(cand_pts) + 1L]] <<- pt_v
      cand_lls <<- c(cand_lls, ll_v)
    }
    n_iters <- 0L

    # 1. Origin corner (0, 0)
    ev_orig <- .cr2meta_reml_eval(0.0, 0.0, scaled_blocks, n_obs, n_params, TRUE, TRUE, 0.0)
    add_cand(c(0.0, 0.0), ev_orig$loglik)
    if (ev_orig$score[1L] > 0.0 || ev_orig$score[2L] > 0.0) {
      po <- polish_active_local(c(0.0, 0.0), c(1L, 2L))
      n_iters <- n_iters + po$iters
      add_cand(po$theta, po$loglik)
    }

    # 2. Boundary face omega^2 = 0
    ft <- solve_1d_global(1L, 0.0)
    n_iters <- n_iters + ft$iters
    add_cand(ft$theta, ft$loglik)
    ev_ft <- .cr2meta_reml_eval(ft$theta[1L], ft$theta[2L], scaled_blocks, n_obs, n_params, TRUE, TRUE, 0.0)
    if (ev_ft$score[2L] > 0.0) {
      pft <- polish_active_local(ft$theta, c(1L, 2L))
      n_iters <- n_iters + pft$iters
      add_cand(pft$theta, pft$loglik)
    }

    # 3. Boundary face tau^2 = 0
    fw <- solve_1d_global(2L, 0.0)
    n_iters <- n_iters + fw$iters
    add_cand(fw$theta, fw$loglik)
    ev_fw <- .cr2meta_reml_eval(fw$theta[1L], fw$theta[2L], scaled_blocks, n_obs, n_params, TRUE, TRUE, 0.0)
    if (ev_fw$score[1L] > 0.0) {
      pfw <- polish_active_local(fw$theta, c(1L, 2L))
      n_iters <- n_iters + pfw$iters
      add_cand(pfw$theta, pfw$loglik)
    }

    # 4. Multi-scale 2D interior log-grid
    g2_lo <- min(1e-5, 0.05 * v_min_s)
    g2_hi <- max(20.0, 10.0 * v_max_s, 10.0 * s0_sq, 2.0 * max(ft$theta[1L], fw$theta[2L]))
    span_2d <- max(8.0, log2(max(2.0, g2_hi / max(g2_lo, 1e-300))))
    n_g2 <- as.integer(min(16L, max(10L, as.integer(ceiling(0.3 * span_2d)))))
    g2_axis <- .cr2meta_geomspace(g2_lo, g2_hi, n_g2)
    ll_grid <- matrix(0.0, nrow = n_g2, ncol = n_g2)
    for (ia in seq_len(n_g2)) {
      for (ib in seq_len(n_g2)) {
        ll_grid[ia, ib] <- .cr2meta_reml_eval(
          g2_axis[ia], g2_axis[ib], scaled_blocks, n_obs, n_params, FALSE, TRUE, 0.0
        )$loglik
      }
    }

    st_pts <- list()
    st_lls <- numeric(0L)
    for (ia in seq_len(n_g2)) {
      for (ib in seq_len(n_g2)) {
        val_c <- ll_grid[ia, ib]
        r_rng <- seq.int(max(1L, ia - 1L), min(n_g2, ia + 1L))
        c_rng <- seq.int(max(1L, ib - 1L), min(n_g2, ib + 1L))
        if (val_c >= max(ll_grid[r_rng, c_rng])) {
          st_pts[[length(st_pts) + 1L]] <- c(g2_axis[ia], g2_axis[ib])
          st_lls <- c(st_lls, val_c)
        }
      }
    }
    best_idx <- which.max(as.numeric(t(ll_grid)))
    ia_b <- ((best_idx - 1L) %/% n_g2) + 1L
    ib_b <- ((best_idx - 1L) %% n_g2) + 1L
    st_pts[[length(st_pts) + 1L]] <- c(g2_axis[ia_b], g2_axis[ib_b])
    st_lls <- c(st_lls, ll_grid[ia_b, ib_b])

    s0_mults <- c(0.02, 0.08, 0.25, 0.75, 2.0, 5.0)
    best_s0_ll <- -Inf
    best_s0_pt <- c(0.25 * s0_sq, 0.25 * s0_sq)
    for (mt in s0_mults) {
      for (mw in s0_mults) {
        ll_s0 <- .cr2meta_reml_eval(
          mt * s0_sq, mw * s0_sq, scaled_blocks, n_obs, n_params, FALSE, TRUE, 0.0
        )$loglik
        if (ll_s0 > best_s0_ll) {
          best_s0_ll <- ll_s0
          best_s0_pt <- c(mt * s0_sq, mw * s0_sq)
        }
      }
    }
    st_pts[[length(st_pts) + 1L]] <- best_s0_pt
    st_lls <- c(st_lls, best_s0_ll)

    ord_st <- order(-st_lls, seq_along(st_lls))
    launched <- list()
    for (s_i in ord_st) {
      st_pt <- st_pts[[s_i]]
      dup_st <- FALSE
      for (lp in launched) {
        if (max(abs(st_pt - lp) / pmax(pmax(st_pt, lp), pos_floor)) < 1e-4) {
          dup_st <- TRUE
          break
        }
      }
      if (dup_st) next
      launched[[length(launched) + 1L]] <- st_pt
      p2d <- polish_active_local(st_pt, c(1L, 2L))
      n_iters <- n_iters + p2d$iters
      add_cand(p2d$theta, p2d$loglik)
      if (length(launched) >= 6L) break
    }

    kkt_idx <- integer(0L)
    for (c_i in seq_along(cand_pts)) {
      c_pt <- cand_pts[[c_i]]
      ev_chk <- .cr2meta_reml_eval(c_pt[1L], c_pt[2L], scaled_blocks, n_obs, n_params, TRUE, TRUE, 0.0)
      if (.cr2meta_projected_kkt_grad(c_pt, ev_chk$score, c(1L, 2L), fisher = ev_chk$fisher) <= grad_tol) {
        kkt_idx <- c(kkt_idx, c_i)
      }
    }
    pool_idx <- if (length(kkt_idx) > 0L) kkt_idx else seq_along(cand_pts)
    theta <- cand_pts[[pool_idx[1L]]]
    best_ll_2d <- cand_lls[pool_idx[1L]]
    if (length(pool_idx) > 1L) {
      for (p_i in pool_idx[-1L]) {
        c_pt <- cand_pts[[p_i]]
        c_ll <- cand_lls[p_i]
        tie_tol <- 1e-14 * (1.0 + max(abs(c_ll), abs(best_ll_2d)))
        better_tie <- (abs(c_ll - best_ll_2d) <= tie_tol) && (
          ((c_pt[1L] + c_pt[2L]) < (theta[1L] + theta[2L])) ||
          (((c_pt[1L] + c_pt[2L]) == (theta[1L] + theta[2L])) && (c_pt[2L] < theta[2L]))
        )
        if (c_ll > best_ll_2d + tie_tol || better_tie) {
          best_ll_2d <- c_ll
          theta <- c_pt
        }
      }
    }
  }

  tau2_out <- if (!is.null(t_eff_fix)) t_eff_fix else (theta[1L] * v_scale)
  omega2_out <- if (!is.null(w_eff_fix)) w_eff_fix else (if (2L %in% active_dims) theta[2L] * v_scale else 0.0)
  theta_unscaled <- c(tau2_out, omega2_out)

  if (v_scale >= 1e-120 && v_scale <= 1e120) {
    ev_fin <- .cr2meta_reml_eval(
      theta_unscaled[1L], theta_unscaled[2L], q_blocks_raw, n_obs, n_params, TRUE, TRUE, log_det_r
    )
    ll_out <- ev_fin$loglik
    raw_proj <- .cr2meta_raw_projected_kkt_grad(theta_unscaled, ev_fin$score, active_dims)
    final_proj <- .cr2meta_projected_kkt_grad(theta_unscaled, ev_fin$score, active_dims, fisher = ev_fin$fisher)
  } else {
    ll_out <- .cr2meta_reml_eval(
      theta_unscaled[1L], theta_unscaled[2L], q_blocks_raw, n_obs, n_params, FALSE, TRUE, log_det_r
    )$loglik
    theta_s_fin <- c(theta_unscaled[1L] / v_scale, theta_unscaled[2L] / v_scale)
    ev_s_fin <- .cr2meta_reml_eval(
      theta_s_fin[1L], theta_s_fin[2L], scaled_blocks, n_obs, n_params, TRUE, TRUE, 0.0
    )
    raw_s <- .cr2meta_raw_projected_kkt_grad(theta_s_fin, ev_s_fin$score, active_dims)
    raw_proj <- if (v_scale >= 1e-290) (raw_s / v_scale) else (if (raw_s > 0.0) Inf else 0.0)
    final_proj <- .cr2meta_projected_kkt_grad(theta_s_fin, ev_s_fin$score, active_dims, fisher = ev_s_fin$fisher)
  }

  list(
    tau2 = tau2_out,
    omega2 = omega2_out,
    reml_loglik = ll_out,
    converged = (final_proj <= grad_tol),
    iterations = as.integer(n_iters),
    max_projected_score = final_proj,
    raw_projected_score = raw_proj
  )
}

cr2meta_estimate_ce_mom <- function(blocks, n_params) {
  prep <- .cr2meta_prepare_reparam_blocks(blocks)
  id_info <- .cr2meta_varcomp_identifiability(prep$qr$Q_blocks_dd, "CE", NULL, NULL)
  if (isTRUE(id_info$d1_zero)) {
    return(0.0)
  }
  q_blocks <- prep$q_blocks
  n_clusters <- length(q_blocks)
  v_scale <- .cr2meta_geometric_var_scale(q_blocks)
  sd_scale <- sqrt(v_scale)

  XtW0X <- matrix(0.0, n_params, n_params)
  XtW0y <- numeric(n_params)
  w0_scalars <- numeric(n_clusters)

  for (j in seq_len(n_clusters)) {
    blk <- q_blocks[[j]]
    v_bar_s <- mean(blk$v_j / v_scale)
    w0 <- 1.0 / (blk$m_j * v_bar_s)
    w0_scalars[j] <- w0
    XtW0X <- XtW0X + w0 * crossprod(blk$X_j)
    XtW0y <- XtW0y + w0 * as.numeric(crossprod(blk$X_j, blk$y_j / sd_scale))
  }

  M0 <- cr2meta_sym_solve_spd(XtW0X)
  beta0 <- as.numeric(M0 %*% XtW0y)

  Q_E <- 0.0
  sum_1W1 <- 0.0
  sum_tr_WSigma <- 0.0
  K_ones <- matrix(0.0, n_params, n_params)
  K_sigma <- matrix(0.0, n_params, n_params)

  for (j in seq_len(n_clusters)) {
    blk <- q_blocks[[j]]
    w0 <- w0_scalars[j]
    y_s <- blk$y_j / sd_scale
    Sig_s <- blk$Sigma_j / v_scale
    r0 <- y_s - as.numeric(blk$X_j %*% beta0)
    Q_E <- Q_E + w0 * sum(r0 * r0)
    sum_1W1 <- sum_1W1 + w0 * as.numeric(blk$m_j)
    sum_tr_WSigma <- sum_tr_WSigma + w0 * sum(diag(Sig_s))

    x_sum <- colSums(blk$X_j)
    K_ones <- K_ones + (w0 * w0) * outer(x_sum, x_sum)
    K_sigma <- K_sigma + (w0 * w0) * (t(blk$X_j) %*% Sig_s %*% blk$X_j)
  }

  A_ce <- sum_1W1 - sum(diag(M0 %*% K_ones))
  C_ce <- sum_tr_WSigma - sum(diag(M0 %*% K_sigma))
  if (A_ce <= 1e-12 * max(1.0, sum_1W1)) {
    return(0.0)
  }
  v_scale * max(0.0, (Q_E - C_ce) / A_ce)
}

cr2meta_estimate_he_mom <- function(blocks, n_obs, n_params, tau2_fixed = NULL, omega2_fixed = NULL) {
  t_fix <- .cr2meta_validate_fixed_var(tau2_fixed, "tau2_fixed")
  w_fix <- .cr2meta_validate_fixed_var(omega2_fixed, "omega2_fixed")
  if (!is.null(t_fix) && !is.null(w_fix)) {
    return(list(tau2 = t_fix, omega2 = w_fix))
  }

  prep <- .cr2meta_prepare_reparam_blocks(blocks)
  q_blocks <- prep$q_blocks
  id_info <- .cr2meta_varcomp_identifiability(prep$qr$Q_blocks_dd, "HE", t_fix, w_fix)
  v_scale <- .cr2meta_geometric_var_scale(q_blocks)
  sd_scale <- sqrt(v_scale)
  t_fix_s <- if (is.null(t_fix)) NULL else (t_fix / v_scale)
  w_fix_s <- if (is.null(w_fix)) NULL else (w_fix / v_scale)
  if (isTRUE(id_info$d1_zero) && is.null(t_fix_s)) {
    t_fix_s <- 0.0
    t_fix <- 0.0
  }

  n_clusters <- length(q_blocks)
  has_non_singleton <- any(vapply(q_blocks, function(b) b$m_j > 1L, logical(1L))) && (!isTRUE(id_info$d1_collinear_d2))
  XtSinvX <- matrix(0.0, n_params, n_params)
  XtSinvy <- numeric(n_params)
  sinv_list <- vector("list", n_clusters)

  for (j in seq_len(n_clusters)) {
    blk <- q_blocks[[j]]
    sinv <- 1.0 / (blk$v_j / v_scale)
    sinv_list[[j]] <- sinv
    XtSinvX <- XtSinvX + crossprod(blk$X_j, sinv * blk$X_j)
    XtSinvy <- XtSinvy + as.numeric(crossprod(blk$X_j, sinv * (blk$y_j / sd_scale)))
  }

  M1 <- cr2meta_sym_solve_spd(XtSinvX)
  beta1 <- as.numeric(M1 %*% XtSinvy)

  Q1 <- 0.0
  Q2 <- 0.0
  sum_w_dot <- 0.0
  K1_ones <- matrix(0.0, n_params, n_params)
  K1_sq <- matrix(0.0, n_params, n_params)
  XUX <- matrix(0.0, n_params, n_params)
  XU_11_SinvX <- matrix(0.0, n_params, n_params)
  XU_SinvX <- matrix(0.0, n_params, n_params)
  tr_UG2 <- 0.0

  for (j in seq_len(n_clusters)) {
    blk <- q_blocks[[j]]
    sinv <- sinv_list[[j]]
    y_s <- blk$y_j / sd_scale
    r1 <- y_s - as.numeric(blk$X_j %*% beta1)
    Q1 <- Q1 + sum(sinv * (r1 * r1))
    w_dot <- sum(sinv)
    sum_w_dot <- sum_w_dot + w_dot
    sr_sum <- sum(sinv * r1)
    Q2 <- Q2 + (sr_sum * sr_sum) / w_dot

    z_j <- as.numeric(crossprod(blk$X_j, sinv))
    oo_z <- outer(z_j, z_j)
    K1_ones <- K1_ones + oo_z
    K1_sq <- K1_sq + crossprod(blk$X_j, (sinv * sinv) * blk$X_j)

    XUX <- XUX + oo_z / w_dot
    XU_11_SinvX <- XU_11_SinvX + oo_z
    z2_j <- as.numeric(crossprod(blk$X_j, sinv * sinv))
    XU_SinvX <- XU_SinvX + outer(z_j, z2_j) / w_dot
    tr_UG2 <- tr_UG2 + sum(sinv * sinv) / w_dot
  }

  A1 <- sum_w_dot - sum(diag(M1 %*% K1_ones))
  B1 <- sum_w_dot - sum(diag(M1 %*% K1_sq))
  C1 <- as.numeric(n_obs - n_params)
  coef_tol_1 <- 1e-12 * max(1.0, sum_w_dot)

  # ISS-03: All-singleton conditional moment solving
  if (!has_non_singleton) {
    if (!is.null(t_fix_s)) {
      w_s <- if (B1 > coef_tol_1) max(0.0, (Q1 - C1 - A1 * t_fix_s) / B1) else 0.0
      return(list(tau2 = t_fix, omega2 = v_scale * w_s))
    }
    w_used_s <- if (is.null(w_fix_s)) 0.0 else w_fix_s
    t_s <- if (A1 > coef_tol_1) max(0.0, (Q1 - C1 - B1 * w_used_s) / A1) else 0.0
    return(list(tau2 = v_scale * t_s, omega2 = v_scale * w_used_s))
  }

  MXUXM <- M1 %*% XUX %*% M1
  A2 <- sum_w_dot - 2.0 * sum(diag(M1 %*% XU_11_SinvX)) + sum(MXUXM * t(K1_ones))
  B2 <- tr_UG2 - 2.0 * sum(diag(M1 %*% XU_SinvX)) + sum(MXUXM * t(K1_sq))
  C2 <- as.numeric(n_clusters) - sum(diag(M1 %*% XUX))
  coef_tol_2 <- 1e-12 * max(1.0, sum_w_dot)

  if (!is.null(w_fix_s)) {
    t_cond_s <- if (A2 > coef_tol_2) max(0.0, ((Q2 - C2) - B2 * w_fix_s) / A2) else 0.0
    return(list(tau2 = v_scale * t_cond_s, omega2 = w_fix))
  }
  if (!is.null(t_fix_s)) {
    w_cond_s <- if (B1 > coef_tol_1) max(0.0, ((Q1 - C1) - A1 * t_fix_s) / B1) else 0.0
    return(list(tau2 = t_fix, omega2 = v_scale * w_cond_s))
  }

  # ISS-29: Row- and column-equilibrated SVD solution of the 2 x 2 moment equations
  A_sys <- matrix(c(A1, A2, B1, B2), nrow = 2L, ncol = 2L)
  rhs_sys <- c(Q1 - C1, Q2 - C2)
  row_scales <- sqrt(rowSums(A_sys * A_sys))
  if (any(row_scales <= coef_tol_1)) {
    t_fb <- if (A2 > coef_tol_2) max(0.0, (Q2 - C2) / A2) else 0.0
    return(list(tau2 = v_scale * t_fb, omega2 = 0.0))
  }
  A_row <- sweep(A_sys, 1L, row_scales, FUN = "/")
  rhs_row <- rhs_sys / row_scales
  col_scales <- sqrt(colSums(A_row * A_row))
  if (any(col_scales <= 1e-12)) {
    t_fb <- if (A2 > coef_tol_2) max(0.0, (Q2 - C2) / A2) else 0.0
    return(list(tau2 = v_scale * t_fb, omega2 = 0.0))
  }
  A_eq <- sweep(A_row, 2L, col_scales, FUN = "/")
  sv_he <- svd(A_eq)
  if (sv_he$d[2L] <= 1e-10 * sv_he$d[1L]) {
    t_fb <- if (A2 > coef_tol_2) max(0.0, (Q2 - C2) / A2) else 0.0
    return(list(tau2 = v_scale * t_fb, omega2 = 0.0))
  }
  sol_eq <- as.numeric(sv_he$v %*% (as.numeric(crossprod(sv_he$u, rhs_row)) / sv_he$d))
  sol_s <- sol_eq / col_scales
  tau2_raw <- sol_s[1L]
  omega2_raw <- sol_s[2L]

  if (tau2_raw >= 0.0 && omega2_raw >= 0.0) {
    return(list(tau2 = v_scale * tau2_raw, omega2 = v_scale * omega2_raw))
  }
  if (omega2_raw < 0.0 && tau2_raw >= 0.0) {
    t_clamp <- if (A2 > coef_tol_2) max(0.0, (Q2 - C2) / A2) else 0.0
    return(list(tau2 = v_scale * t_clamp, omega2 = 0.0))
  }
  if (tau2_raw < 0.0 && omega2_raw >= 0.0) {
    w_clamp <- if (B1 > coef_tol_1) max(0.0, (Q1 - C1) / B1) else 0.0
    return(list(tau2 = 0.0, omega2 = v_scale * w_clamp))
  }
  t_only <- if (A2 > coef_tol_2) max(0.0, (Q2 - C2) / A2) else 0.0
  w_only <- if (B1 > coef_tol_1) max(0.0, (Q1 - C1) / B1) else 0.0
  if (t_only > 0.0 && t_only >= w_only) {
    return(list(tau2 = v_scale * t_only, omega2 = 0.0))
  }
  if (w_only > 0.0) {
    return(list(tau2 = 0.0, omega2 = v_scale * w_only))
  }
  list(tau2 = 0.0, omega2 = 0.0)
}

.cr2meta_dd_vec_norm_scaled <- function(col_hi, col_lo) {
  mx <- if (length(col_hi) > 0L) max(abs(col_hi)) else 0.0
  if (mx == 0.0) {
    mx <- if (length(col_lo) > 0L) max(abs(col_lo)) else 0.0
  }
  if (mx == 0.0) {
    return(list(hi = 0.0, lo = 0.0))
  }
  exp2 <- .cr2meta_frexp_exp(mx)
  sh <- -exp2
  ch <- .cr2meta_ldexp(col_hi, sh)
  cl <- .cr2meta_ldexp(col_lo, sh)
  pr <- .cr2meta_dd_mul(ch, cl, ch, cl)
  nh <- 0.0
  nl <- 0.0
  for (r_i in seq_along(pr$hi)) {
    sm <- .cr2meta_dd_add(nh, nl, pr$hi[r_i], pr$lo[r_i])
    nh <- sm$hi
    nl <- sm$lo
  }
  rt <- .cr2meta_dd_sqrt_scalar(nh, nl)
  list(hi = .cr2meta_ldexp(rt$hi, -sh), lo = .cr2meta_ldexp(rt$lo, -sh))
}

.cr2meta_structural_cluster_ranks <- function(X_blocks) {
  n_clusters <- length(X_blocks)
  n_params <- ncol(X_blocks[[1L]])
  out <- integer(n_clusters)
  for (j in seq_len(n_clusters)) {
    m_j <- nrow(X_blocks[[j]])
    other_idx <- setdiff(seq_len(n_clusters), j)
    off_blocks <- lapply(other_idx, function(k) X_blocks[[k]])
    r_out <- .cr2meta_dd_pivoted_col_rank_blocks(off_blocks, rel_tol = 1e-25)
    out[j] <- max(0L, as.integer(m_j - (n_params - r_out)))
  }
  out
}

.cr2meta_compute_dd_bread_and_h_comp <- function(X_blocks, W_blocks, X_dd_blocks = NULL, W_roots_dd = NULL) {
  n_clusters <- length(X_blocks)
  n_params <- ncol(X_blocks[[1L]])

  Wh_dd <- vector("list", n_clusters)
  Wih_dd <- vector("list", n_clusters)
  Xw_dd <- vector("list", n_clusters)
  for (j in seq_len(n_clusters)) {
    if (!is.null(W_roots_dd)) {
      wh_j <- W_roots_dd[[j]]$half
      wih_j <- W_roots_dd[[j]]$inv_half
    } else {
      sp_w <- .cr2meta_dd_spd_roots_and_spectrum(W_blocks[[j]])
      wh_j <- sp_w$half
      wih_j <- sp_w$inv_half
    }
    Wh_dd[[j]] <- wh_j
    Wih_dd[[j]] <- wih_j
    if (!is.null(X_dd_blocks)) {
      Xjh <- X_dd_blocks[[j]]$hi
      Xjl <- X_dd_blocks[[j]]$lo
    } else {
      Xjh <- X_blocks[[j]]
      Xjl <- matrix(0.0, nrow(X_blocks[[j]]), n_params)
    }
    Xw_dd[[j]] <- .cr2meta_dd_matmul(wh_j$hi, wh_j$lo, Xjh, Xjl)
  }

  exps <- integer(n_params)
  for (c_idx in seq_len(n_params)) {
    mx_c <- 0.0
    for (j in seq_len(n_clusters)) {
      if (nrow(Xw_dd[[j]]$hi) > 0L) {
        vm <- max(abs(Xw_dd[[j]]$hi[, c_idx]))
        if (vm > mx_c) mx_c <- vm
      }
    }
    if (mx_c <= 0.0) {
      exps[c_idx] <- 0L
    } else {
      exp_mc <- .cr2meta_frexp_exp(mx_c)
      if (exp_mc >= -300L && exp_mc <= 300L) {
        sq_terms <- sort(vapply(Xw_dd, function(Xw) sum(Xw$hi[, c_idx] * Xw$hi[, c_idx]), numeric(1L)))
        col_sq_c <- max(1e-300, sum(sq_terms))
        exps[c_idx] <- as.integer(floor(0.5 * log2(col_sq_c)))
      } else {
        sq_terms <- sort(vapply(Xw_dd, function(Xw) {
          xs <- .cr2meta_ldexp_vec_exact(Xw$hi[, c_idx], -exp_mc)
          sum(xs * xs)
        }, numeric(1L)))
        col_sq_c <- max(1e-300, sum(sq_terms))
        exps[c_idx] <- as.integer(floor(0.5 * log2(col_sq_c)) + exp_mc)
      }
    }
  }
  use_fast_p2 <- all(exps >= -950L & exps <= 950L)
  if (use_fast_p2) {
    d_p2 <- vapply(exps, function(e) .cr2meta_ldexp(1.0, e), numeric(1L))
    di_p2 <- 1.0 / d_p2
    Xw_eq_dd <- lapply(Xw_dd, function(Xw) {
      list(
        hi = sweep(Xw$hi, 2L, di_p2, FUN = "*"),
        lo = sweep(Xw$lo, 2L, di_p2, FUN = "*")
      )
    })
  } else {
    di_p2 <- .cr2meta_ldexp_vec_exact(rep(1.0, n_params), -exps)
    Xw_eq_dd <- lapply(Xw_dd, function(Xw) {
      nr_x <- nrow(Xw$hi)
      hi_m <- matrix(0.0, nrow = nr_x, ncol = n_params)
      lo_m <- matrix(0.0, nrow = nr_x, ncol = n_params)
      for (cc in seq_len(n_params)) {
        hi_m[, cc] <- .cr2meta_ldexp_vec_exact(Xw$hi[, cc], -exps[cc])
        lo_m[, cc] <- .cr2meta_ldexp_vec_exact(Xw$lo[, cc], -exps[cc])
      }
      list(hi = hi_m, lo = lo_m)
    })
  }
  xw_norms <- .cr2meta_common_scaled_sq_norms(lapply(Xw_eq_dd, function(Xwe) Xwe$hi))
  order_all <- order(xw_norms, seq_len(n_clusters))

  Seq_hi <- matrix(0.0, nrow = n_params, ncol = n_params)
  Seq_lo <- matrix(0.0, nrow = n_params, ncol = n_params)
  for (k in order_all) {
    Xwe <- Xw_eq_dd[[k]]
    cp <- .cr2meta_dd_matmul(t(Xwe$hi), t(Xwe$lo), Xwe$hi, Xwe$lo)
    sm <- .cr2meta_dd_add(Seq_hi, Seq_lo, cp$hi, cp$lo)
    Seq_hi <- sm$hi
    Seq_lo <- sm$lo
  }
  Seq_dd <- .cr2meta_dd_sym(Seq_hi, Seq_lo)
  eg_s <- .cr2meta_dd_eigh_sym(Seq_dd$hi, Seq_dd$lo)
  sih_h <- numeric(n_params)
  sih_l <- numeric(n_params)
  si_h <- numeric(n_params)
  si_l <- numeric(n_params)
  for (i in seq_len(n_params)) {
    rt <- .cr2meta_dd_sqrt_scalar(eg_s$eval_hi[i], eg_s$eval_lo[i])
    iv_rt <- .cr2meta_dd_div(1.0, 0.0, rt$hi, rt$lo)
    sih_h[i] <- iv_rt$hi
    sih_l[i] <- iv_rt$lo
    iv_ev <- .cr2meta_dd_div(1.0, 0.0, eg_s$eval_hi[i], eg_s$eval_lo[i])
    si_h[i] <- iv_ev$hi
    si_l[i] <- iv_ev$lo
  }
  u_sih <- .cr2meta_dd_scale_cols(eg_s$Vhi, eg_s$Vlo, sih_h, sih_l)
  mp_sih <- .cr2meta_dd_matmul(u_sih$hi, u_sih$lo, t(eg_s$Vhi), t(eg_s$Vlo))
  Seq_ih <- .cr2meta_dd_sym(mp_sih$hi, mp_sih$lo)

  u_si <- .cr2meta_dd_scale_cols(eg_s$Vhi, eg_s$Vlo, si_h, si_l)
  mp_si <- .cr2meta_dd_matmul(u_si$hi, u_si$lo, t(eg_s$Vhi), t(eg_s$Vlo))
  Seq_inv <- .cr2meta_dd_sym(mp_si$hi, mp_si$lo)
  if (use_fast_p2) {
    sc_mat <- outer(di_p2, di_p2)
    M_dd <- list(hi = sc_mat * Seq_inv$hi, lo = sc_mat * Seq_inv$lo)
  } else {
    M_dd <- list(
      hi = .cr2meta_ldexp_mat_outer_exact(Seq_inv$hi, -exps, -exps),
      lo = .cr2meta_ldexp_mat_outer_exact(Seq_inv$lo, -exps, -exps)
    )
  }

  Q_dd <- lapply(Xw_eq_dd, function(Xwe) .cr2meta_dd_matmul(Xwe$hi, Xwe$lo, Seq_ih$hi, Seq_ih$lo))
  q_norms <- .cr2meta_common_scaled_sq_norms(lapply(Q_dd, function(Qd) Qd$hi))

  H_comp_dd <- vector("list", n_clusters)
  for (j in seq_len(n_clusters)) {
    Qd <- Q_dd[[j]]
    m_j <- nrow(Qd$hi)
    qq_mp <- .cr2meta_dd_matmul(Qd$hi, Qd$lo, t(Qd$hi), t(Qd$lo))
    qq_dd <- .cr2meta_dd_sym(qq_mp$hi, qq_mp$lo)
    eg_q <- .cr2meta_dd_eigh_sym(qq_dd$hi, qq_dd$lo)

    other_idx <- setdiff(seq_len(n_clusters), j)
    hi_idx <- which(eg_q$eval_hi > 0.25)
    lo_idx <- which(eg_q$eval_hi <= 0.25)
    Pperp_h <- matrix(0.0, nrow = m_j, ncol = m_j)
    Pperp_l <- matrix(0.0, nrow = m_j, ncol = m_j)

    if (length(hi_idx) > 0L) {
      U1h <- eg_q$Vhi[, hi_idx, drop = FALSE]
      U1l <- eg_q$Vlo[, hi_idx, drop = FALSE]
      QtU1 <- .cr2meta_dd_matmul(t(Qd$hi), t(Qd$lo), U1h, U1l)
      inv_sh <- numeric(length(hi_idx))
      inv_sl <- numeric(length(hi_idx))
      for (idx_a in seq_along(hi_idx)) {
        a <- hi_idx[idx_a]
        sh <- .cr2meta_dd_sqrt_scalar(eg_q$eval_hi[a], eg_q$eval_lo[a])
        iv <- .cr2meta_dd_div(1.0, 0.0, sh$hi, sh$lo)
        inv_sh[idx_a] <- iv$hi
        inv_sl[idx_a] <- iv$lo
      }
      V_dd <- .cr2meta_dd_scale_cols(QtU1$hi, QtU1$lo, inv_sh, inv_sl)
      # ISS-39: Form Q_k %*% V BEFORE squaring so O(delta) singular modes keep 106 - log2(1/delta) bits
      qv_list <- vector("list", length(other_idx))
      for (ii in seq_along(other_idx)) {
        k <- other_idx[ii]
        Qk <- Q_dd[[k]]
        qv_list[[ii]] <- .cr2meta_dd_matmul(Qk$hi, Qk$lo, V_dd$hi, V_dd$lo)
      }
      qv_norms <- .cr2meta_common_scaled_sq_norms(lapply(qv_list, function(qvk) qvk$hi))
      qv_ord <- order(qv_norms, other_idx)
      n_hi <- length(hi_idx)
      Mp_h <- matrix(0.0, nrow = n_hi, ncol = n_hi)
      Mp_l <- matrix(0.0, nrow = n_hi, ncol = n_hi)
      for (ii in qv_ord) {
        qvk <- qv_list[[ii]]
        cp_qv <- .cr2meta_dd_matmul(t(qvk$hi), t(qvk$lo), qvk$hi, qvk$lo)
        sm_mp <- .cr2meta_dd_add(Mp_h, Mp_l, cp_qv$hi, cp_qv$lo)
        Mp_h <- sm_mp$hi
        Mp_l <- sm_mp$lo
      }
      Mp_dd <- .cr2meta_dd_sym(Mp_h, Mp_l)
      um <- .cr2meta_dd_matmul(U1h, U1l, Mp_dd$hi, Mp_dd$lo)
      P1_dd <- .cr2meta_dd_matmul(um$hi, um$lo, t(U1h), t(U1l))
      sm_p1 <- .cr2meta_dd_add(Pperp_h, Pperp_l, P1_dd$hi, P1_dd$lo)
      Pperp_h <- sm_p1$hi
      Pperp_l <- sm_p1$lo
    }

    if (length(lo_idx) > 0L) {
      U0h <- eg_q$Vhi[, lo_idx, drop = FALSE]
      U0l <- eg_q$Vlo[, lo_idx, drop = FALSE]
      oml_h <- numeric(length(lo_idx))
      oml_l <- numeric(length(lo_idx))
      for (idx_a in seq_along(lo_idx)) {
        a <- lo_idx[idx_a]
        om <- .cr2meta_dd_sub(1.0, 0.0, eg_q$eval_hi[a], eg_q$eval_lo[a])
        oml_h[idx_a] <- om$hi
        oml_l[idx_a] <- om$lo
      }
      u0_sc <- .cr2meta_dd_scale_cols(U0h, U0l, oml_h, oml_l)
      P0_dd <- .cr2meta_dd_matmul(u0_sc$hi, u0_sc$lo, t(U0h), t(U0l))
      sm_p0 <- .cr2meta_dd_add(Pperp_h, Pperp_l, P0_dd$hi, P0_dd$lo)
      Pperp_h <- sm_p0$hi
      Pperp_l <- sm_p0$lo
    }

    Pperp_dd <- .cr2meta_dd_sym(Pperp_h, Pperp_l)
    wp <- .cr2meta_dd_matmul(Wih_dd[[j]]$hi, Wih_dd[[j]]$lo, Pperp_dd$hi, Pperp_dd$lo)
    H_comp_dd[[j]] <- .cr2meta_dd_matmul(wp$hi, wp$lo, Wh_dd[[j]]$hi, Wh_dd[[j]]$lo)
  }

  M_f64 <- M_dd$hi + M_dd$lo
  M_f64 <- 0.5 * (M_f64 + t(M_f64))
  H_comp_blocks <- lapply(H_comp_dd, function(Hc) Hc$hi + Hc$lo)
  list(
    M_dd = M_dd,
    M_bread = M_f64,
    Wh_dd = Wh_dd,
    Wih_dd = Wih_dd,
    Q_dd = Q_dd,
    q_norms = q_norms,
    Seq_ih = Seq_ih,
    di_p2 = di_p2,
    exps_p2 = exps,
    H_comp_dd = H_comp_dd,
    H_comp_blocks = H_comp_blocks
  )
}

.cr2meta_compute_dd_projectors_and_b_blocks <- function(
  X_blocks,
  W_blocks,
  Phi_blocks,
  proj_cache = NULL,
  Q_blocks_dd = NULL,
  W_dd_blocks = NULL,
  W_roots_dd = NULL,
  Phi_dd_blocks = NULL,
  Phi_spectrum_dd_blocks = NULL,
  R_dd = NULL,
  col_scale_exp = NULL
) {
  n_clusters <- length(X_blocks)
  if (is.null(Q_blocks_dd)) {
    qr_local <- .cr2meta_dd_qr_reparam(X_blocks)
    q_dd_use <- qr_local$Q_blocks_dd
    q_f64_use <- qr_local$Q_f64_blocks
  } else {
    q_dd_use <- Q_blocks_dd
    q_f64_use <- lapply(q_dd_use, function(Qd) Qd$hi + Qd$lo)
  }

  base <- if (is.null(proj_cache)) {
    .cr2meta_compute_dd_bread_and_h_comp(q_f64_use, W_blocks, X_dd_blocks = q_dd_use, W_roots_dd = W_roots_dd)
  } else {
    proj_cache
  }
  M_dd <- base$M_dd
  H_comp_dd <- base$H_comp_dd
  structural_ranks <- .cr2meta_structural_cluster_ranks(X_blocks)

  Ph_dd <- vector("list", n_clusters)
  Pih_dd <- vector("list", n_clusters)
  Uphi_dd <- vector("list", n_clusters)
  lam_phi_dd <- vector("list", n_clusters)
  F_dd <- vector("list", n_clusters)

  for (j in seq_len(n_clusters)) {
    Q_j <- q_dd_use[[j]]
    W_j <- W_blocks[[j]]
    Wd_j <- if (!is.null(W_dd_blocks)) W_dd_blocks[[j]] else list(hi = W_j, lo = matrix(0.0, nrow(W_j), ncol(W_j)))
    sp_p <- if (!is.null(Phi_spectrum_dd_blocks)) {
      Phi_spectrum_dd_blocks[[j]]
    } else if (!is.null(Phi_dd_blocks)) {
      .cr2meta_dd_spd_roots_and_spectrum(Phi_dd_blocks[[j]]$hi, Phi_dd_blocks[[j]]$lo)
    } else {
      .cr2meta_dd_spd_roots_and_spectrum(Phi_blocks[[j]])
    }
    Ph_dd[[j]] <- sp_p$half
    Pih_dd[[j]] <- sp_p$inv_half
    Uphi_dd[[j]] <- sp_p$U_dd
    lam_phi_dd[[j]] <- sp_p$lam_dd
    xw_dd <- .cr2meta_dd_matmul(t(Q_j$hi), t(Q_j$lo), Wd_j$hi, Wd_j$lo)
    fk_dd <- .cr2meta_dd_matmul(xw_dd$hi, xw_dd$lo, sp_p$half$hi, sp_p$half$lo)
    F_dd[[j]] <- fk_dd
  }

  B_dd_list <- vector("list", n_clusters)
  for (j in seq_len(n_clusters)) {
    Q_j <- q_dd_use[[j]]
    m_j <- nrow(Q_j$hi)
    Pd_j <- if (!is.null(Phi_dd_blocks)) {
      Phi_dd_blocks[[j]]
    } else {
      list(hi = Phi_blocks[[j]], lo = matrix(0.0, m_j, m_j))
    }
    QM_dd <- .cr2meta_dd_matmul(Q_j$hi, Q_j$lo, M_dd$hi, M_dd$lo)
    Hc_j <- H_comp_dd[[j]]
    hp <- .cr2meta_dd_matmul(Hc_j$hi, Hc_j$lo, Pd_j$hi, Pd_j$lo)
    B1_dd <- .cr2meta_dd_matmul(hp$hi, hp$lo, t(Hc_j$hi), t(Hc_j$lo))

    # ISS-39: Form unsquared cross-cluster linear map (Q_j M) F_k BEFORE summing outer products
    other_idx <- setdiff(seq_len(n_clusters), j)
    qf_list <- vector("list", length(other_idx))
    for (ii in seq_along(other_idx)) {
      k <- other_idx[ii]
      Fk <- F_dd[[k]]
      qf_list[[ii]] <- .cr2meta_dd_matmul(QM_dd$hi, QM_dd$lo, Fk$hi, Fk$lo)
    }
    qf_norms <- .cr2meta_common_scaled_sq_norms(lapply(qf_list, function(qfk) qfk$hi))
    qf_ord <- order(qf_norms, other_idx)
    B2_h <- matrix(0.0, nrow = m_j, ncol = m_j)
    B2_l <- matrix(0.0, nrow = m_j, ncol = m_j)
    for (ii in qf_ord) {
      qfk <- qf_list[[ii]]
      cp_qf <- .cr2meta_dd_matmul(qfk$hi, qfk$lo, t(qfk$hi), t(qfk$lo))
      sm_b2 <- .cr2meta_dd_add(B2_h, B2_l, cp_qf$hi, cp_qf$lo)
      B2_h <- sm_b2$hi
      B2_l <- sm_b2$lo
    }

    Bsum <- .cr2meta_dd_add(B1_dd$hi, B1_dd$lo, B2_h, B2_l)
    B_dd_list[[j]] <- .cr2meta_dd_sym(Bsum$hi, Bsum$lo)
  }

  c(
    base,
    list(
      structural_ranks = structural_ranks,
      Ph_dd = Ph_dd,
      Pih_dd = Pih_dd,
      Uphi_dd = Uphi_dd,
      lam_phi_dd = lam_phi_dd,
      F_tilde_dd = F_dd,
      B_dd_list = B_dd_list
    )
  )
}

.cr2meta_compute_h_comp_blocks <- function(X_blocks, W_blocks) {
  base <- .cr2meta_compute_dd_bread_and_h_comp(X_blocks, W_blocks)
  list(
    M_bread = base$M_bread,
    Q_list = lapply(base$Q_dd, function(Qd) Qd$hi + Qd$lo),
    W_half_list = lapply(base$Wh_dd, function(Wh) Wh$hi + Wh$lo),
    W_inv_half_list = lapply(base$Wih_dd, function(Wih) Wih$hi + Wih$lo),
    H_comp_blocks = base$H_comp_blocks,
    d_col = 1.0 / base$di_p2,
    S_eq_inv_half = base$Seq_ih$hi + base$Seq_ih$lo
  )
}

.cr2meta_compute_gls_and_projectors <- function(X_blocks, y_blocks, W_blocks, qr_cache = NULL, W_roots_dd = NULL) {
  qr <- if (is.null(qr_cache)) .cr2meta_dd_qr_reparam(X_blocks) else qr_cache
  Q_blocks_dd <- qr$Q_blocks_dd
  Q_f64_blocks <- qr$Q_f64_blocks
  R_inv_dd <- qr$R_inv_dd
  yp <- .cr2meta_dd_project_y_orth(Q_blocks_dd, y_blocks)
  gam_ols_dd <- yp$gamma_ols_dd
  yp_dd_blocks <- yp$y_perp_dd_blocks

  base <- .cr2meta_compute_dd_bread_and_h_comp(
    Q_f64_blocks, W_blocks, X_dd_blocks = Q_blocks_dd, W_roots_dd = W_roots_dd
  )
  n_clusters <- length(X_blocks)
  n_params <- ncol(X_blocks[[1L]])
  Wh_dd <- base$Wh_dd
  Wih_dd <- base$Wih_dd
  Q_dd <- base$Q_dd
  q_norms <- base$q_norms
  Seq_ih <- base$Seq_ih
  di_p2 <- base$di_p2
  exps_p2 <- if (!is.null(base$exps_p2)) base$exps_p2 else integer(n_params)
  use_fast_exps <- all(exps_p2 >= -950L & exps_p2 <= 950L)
  H_comp_dd <- base$H_comp_dd
  M_tilde_dd <- base$M_dd
  col_scale_exp <- if (!is.null(qr$col_scale_exp)) as.integer(qr$col_scale_exp) else integer(n_params)
  has_col_scale <- any(col_scale_exp != 0L)
  order_q <- order(q_norms, seq_len(n_clusters))

  dgam_h <- numeric(n_params)
  dgam_l <- numeric(n_params)

  for (it_g in seq_len(3L)) {
    r_dd <- vector("list", n_clusters)
    for (j in seq_len(n_clusters)) {
      Qd_j <- Q_blocks_dd[[j]]
      yp_j <- yp_dd_blocks[[j]]
      Qb <- .cr2meta_dd_matmul(
        Qd_j$hi,
        Qd_j$lo,
        matrix(dgam_h, ncol = 1L),
        matrix(dgam_l, ncol = 1L)
      )
      r_dd[[j]] <- .cr2meta_dd_sub(yp_j$hi, yp_j$lo, as.numeric(Qb$hi), as.numeric(Qb$lo))
    }
    qy_h <- matrix(0.0, nrow = n_params, ncol = 1L)
    qy_l <- matrix(0.0, nrow = n_params, ncol = 1L)
    for (k in order_q) {
      wr <- .cr2meta_dd_matmul(
        Wh_dd[[k]]$hi,
        Wh_dd[[k]]$lo,
        matrix(r_dd[[k]]$hi, ncol = 1L),
        matrix(r_dd[[k]]$lo, ncol = 1L)
      )
      qwr <- .cr2meta_dd_matmul(t(Q_dd[[k]]$hi), t(Q_dd[[k]]$lo), wr$hi, wr$lo)
      sm_q <- .cr2meta_dd_add(qy_h, qy_l, qwr$hi, qwr$lo)
      qy_h <- sm_q$hi
      qy_l <- sm_q$lo
    }
    db <- .cr2meta_dd_matmul(Seq_ih$hi, Seq_ih$lo, qy_h, qy_l)
    step_h <- if (use_fast_exps) (as.numeric(db$hi) * di_p2) else .cr2meta_ldexp_vec_exact(as.numeric(db$hi), -exps_p2)
    step_l <- if (use_fast_exps) (as.numeric(db$lo) * di_p2) else .cr2meta_ldexp_vec_exact(as.numeric(db$lo), -exps_p2)
    upd <- .cr2meta_dd_add(dgam_h, dgam_l, step_h, step_l)
    dgam_h <- upd$hi
    dgam_l <- upd$lo
  }

  r_final_dd <- vector("list", n_clusters)
  qy_list_dd <- vector("list", n_clusters)
  for (j in seq_len(n_clusters)) {
    Qd_j <- Q_blocks_dd[[j]]
    yp_j <- yp_dd_blocks[[j]]
    Qb <- .cr2meta_dd_matmul(
      Qd_j$hi,
      Qd_j$lo,
      matrix(dgam_h, ncol = 1L),
      matrix(dgam_l, ncol = 1L)
    )
    rf <- .cr2meta_dd_sub(yp_j$hi, yp_j$lo, as.numeric(Qb$hi), as.numeric(Qb$lo))
    r_final_dd[[j]] <- rf
    wr <- .cr2meta_dd_matmul(Wh_dd[[j]]$hi, Wh_dd[[j]]$lo, matrix(rf$hi, ncol = 1L), matrix(rf$lo, ncol = 1L))
    qy_list_dd[[j]] <- .cr2meta_dd_matmul(t(Q_dd[[j]]$hi), t(Q_dd[[j]]$lo), wr$hi, wr$lo)
  }

  e_blocks <- vector("list", n_clusters)
  e_dd_blocks <- vector("list", n_clusters)
  for (j in seq_len(n_clusters)) {
    qyo_h <- matrix(0.0, nrow = n_params, ncol = 1L)
    qyo_l <- matrix(0.0, nrow = n_params, ncol = 1L)
    for (k in order_q) {
      if (k != j) {
        sm_o <- .cr2meta_dd_add(qyo_h, qyo_l, qy_list_dd[[k]]$hi, qy_list_dd[[k]]$lo)
        qyo_h <- sm_o$hi
        qyo_l <- sm_o$lo
      }
    }
    t1 <- .cr2meta_dd_matmul(
      H_comp_dd[[j]]$hi,
      H_comp_dd[[j]]$lo,
      matrix(r_final_dd[[j]]$hi, ncol = 1L),
      matrix(r_final_dd[[j]]$lo, ncol = 1L)
    )
    qqo <- .cr2meta_dd_matmul(Q_dd[[j]]$hi, Q_dd[[j]]$lo, qyo_h, qyo_l)
    t2 <- .cr2meta_dd_matmul(Wih_dd[[j]]$hi, Wih_dd[[j]]$lo, qqo$hi, qqo$lo)
    ej <- .cr2meta_dd_sub(as.numeric(t1$hi), as.numeric(t1$lo), as.numeric(t2$hi), as.numeric(t2$lo))
    e_dd_blocks[[j]] <- ej
    e_blocks[[j]] <- ej$hi + ej$lo
  }

  gam_hat_dd <- .cr2meta_dd_add(gam_ols_dd$hi, gam_ols_dd$lo, dgam_h, dgam_l)
  beta_col_dd <- .cr2meta_dd_matmul(
    R_inv_dd$hi,
    R_inv_dd$lo,
    matrix(gam_hat_dd$hi, ncol = 1L),
    matrix(gam_hat_dd$lo, ncol = 1L)
  )
  rm1 <- .cr2meta_dd_matmul(R_inv_dd$hi, R_inv_dd$lo, M_tilde_dd$hi, M_tilde_dd$lo)
  rm2 <- .cr2meta_dd_matmul(rm1$hi, rm1$lo, t(R_inv_dd$hi), t(R_inv_dd$lo))
  M_eq_dd <- .cr2meta_dd_sym(rm2$hi, rm2$lo)
  if (!has_col_scale) {
    beta_dd <- list(hi = as.numeric(beta_col_dd$hi), lo = as.numeric(beta_col_dd$lo))
    beta <- beta_dd$hi + beta_dd$lo
    M_orig_dd <- M_eq_dd
    M_bread_orig <- M_eq_dd$hi + M_eq_dd$lo
    M_bread_orig <- 0.5 * (M_bread_orig + t(M_bread_orig))
  } else {
    beta_eq_f <- as.numeric(beta_col_dd$hi + beta_col_dd$lo)
    beta <- .cr2meta_ldexp_vec_exact(beta_eq_f, -col_scale_exp)
    beta_dd <- list(
      hi = .cr2meta_ldexp_vec_exact(as.numeric(beta_col_dd$hi), -col_scale_exp),
      lo = .cr2meta_ldexp_vec_exact(as.numeric(beta_col_dd$lo), -col_scale_exp)
    )
    M_eq_f <- M_eq_dd$hi + M_eq_dd$lo
    M_eq_f <- 0.5 * (M_eq_f + t(M_eq_f))
    M_bread_orig <- .cr2meta_ldexp_mat_outer_exact(M_eq_f, -col_scale_exp, -col_scale_exp)
    M_orig_dd <- list(
      hi = .cr2meta_ldexp_mat_outer_exact(M_eq_dd$hi, -col_scale_exp, -col_scale_exp),
      lo = .cr2meta_ldexp_mat_outer_exact(M_eq_dd$lo, -col_scale_exp, -col_scale_exp)
    )
  }

  # ISS-32 & ISS-36: Exact constant-direction check in col(Q_X) = col(X)
  exact_unit_col <- 0L
  for (c_idx in seq_len(n_params)) {
    if (all(vapply(X_blocks, function(Xj) all(Xj[, c_idx] == 1.0), logical(1L)))) {
      exact_unit_col <- c_idx
      break
    }
  }
  if (exact_unit_col > 0L) {
    has_exact_const <- TRUE
  } else {
    q1_h <- matrix(0.0, nrow = n_params, ncol = 1L)
    q1_l <- matrix(0.0, nrow = n_params, ncol = 1L)
    for (k in order_q) {
      Qd_k <- Q_blocks_dd[[k]]
      m_k <- nrow(Qd_k$hi)
      ones_k <- matrix(1.0, nrow = m_k, ncol = 1L)
      q1k <- .cr2meta_dd_matmul(t(Qd_k$hi), t(Qd_k$lo), ones_k, matrix(0.0, nrow = m_k, ncol = 1L))
      sm_q1 <- .cr2meta_dd_add(q1_h, q1_l, q1k$hi, q1k$lo)
      q1_h <- sm_q1$hi
      q1_l <- sm_q1$lo
    }
    max_const_err <- 0.0
    for (j in seq_len(n_clusters)) {
      Qd_j <- Q_blocks_dd[[j]]
      m_j <- nrow(Qd_j$hi)
      qg <- .cr2meta_dd_matmul(Qd_j$hi, Qd_j$lo, q1_h, q1_l)
      df_c <- .cr2meta_dd_sub(matrix(1.0, m_j, 1L), matrix(0.0, m_j, 1L), qg$hi, qg$lo)
      err_j <- max(abs(df_c$hi + df_c$lo))
      if (err_j > max_const_err) max_const_err <- err_j
    }
    has_exact_const <- (max_const_err <= (64.0 * .Machine$double.eps * sqrt(as.numeric(n_params))))
  }

  if (has_exact_const) {
    y_origin <- y_blocks[[1L]][1L]
    v1_list <- vector("list", n_clusters)
    vy_list <- vector("list", n_clusters)
    v1_max <- 0.0
    for (j in seq_len(n_clusters)) {
      m_j_c <- length(y_blocks[[j]])
      v1_dd <- .cr2meta_dd_matmul(Wh_dd[[j]]$hi, Wh_dd[[j]]$lo, matrix(1.0, m_j_c, 1L), matrix(0.0, m_j_c, 1L))
      v1_f <- as.numeric(v1_dd$hi + v1_dd$lo)
      if (length(v1_f) > 0L) {
        vm1 <- max(abs(v1_f))
        if (is.finite(vm1) && vm1 > v1_max) v1_max <- vm1
      }
      dy_dd <- .cr2meta_dd_sub(y_blocks[[j]], numeric(m_j_c), rep(y_origin, m_j_c), numeric(m_j_c))
      vy_dd <- .cr2meta_dd_matmul(
        Wh_dd[[j]]$hi,
        Wh_dd[[j]]$lo,
        matrix(dy_dd$hi, ncol = 1L),
        matrix(dy_dd$lo, ncol = 1L)
      )
      v1_list[[j]] <- v1_f
      vy_list[[j]] <- as.numeric(vy_dd$hi + vy_dd$lo)
    }
    v1_exp <- if (is.finite(v1_max) && v1_max > 0.0) .cr2meta_frexp_exp(v1_max) else 0L
    v1_shift <- if (v1_exp >= -240L && v1_exp <= 240L) 0L else as.integer(v1_exp)
    w11_vec <- numeric(n_clusters)
    w1y0_vec <- numeric(n_clusters)
    for (j in seq_len(n_clusters)) {
      v1_s <- if (v1_shift == 0L) v1_list[[j]] else .cr2meta_ldexp_vec_exact(v1_list[[j]], -v1_shift)
      w11_vec[j] <- sum(v1_s * v1_s)
      w1y0_vec[j] <- sum(v1_s * vy_list[[j]])
    }
    ord_w <- order(w11_vec, seq_len(n_clusters))
    sum_1W1 <- sum(w11_vec[ord_w])
    y_bar_delta <- if (sum_1W1 > 0.0) .cr2meta_ldexp_scalar_exact(sum(w1y0_vec[ord_w]) / sum_1W1, -v1_shift) else 0.0
    y_ref_blocks <- lapply(y_blocks, function(yj) (yj - y_origin) - y_bar_delta)
  } else {
    y_ref_blocks <- y_blocks
  }

  list(
    M_bread = M_bread_orig,
    M_orig_dd = M_orig_dd,
    M_tilde_dd = M_tilde_dd,
    M_tilde_f64 = base$M_bread,
    beta = beta,
    beta_dd = beta_dd,
    gamma_hat_dd = gam_hat_dd,
    e_blocks = e_blocks,
    e_dd_blocks = e_dd_blocks,
    H_comp_blocks = base$H_comp_blocks,
    y_ref_blocks = y_ref_blocks,
    y_perp_blocks = yp$y_perp_blocks,
    dd_cache = base,
    qr = qr
  )
}

.cr2meta_eval_cr2_identity_err_dd <- function(A_mat, B_dd, Phi_mat, Phi_dd = NULL) {
  m <- nrow(A_mat)
  z_a <- matrix(0.0, nrow = m, ncol = m)
  p_hi <- if (!is.null(Phi_dd)) Phi_dd$hi else Phi_mat
  p_lo <- if (!is.null(Phi_dd)) Phi_dd$lo else z_a
  ab <- .cr2meta_dd_matmul(A_mat, z_a, B_dd$hi, B_dd$lo)
  aba <- .cr2meta_dd_matmul(ab$hi, ab$lo, t(A_mat), z_a)
  diff_dd <- .cr2meta_dd_sub(aba$hi, aba$lo, p_hi, p_lo)
  max(abs(diff_dd$hi + diff_dd$lo))
}

.cr2meta_polish_cr2_block_1ulp <- function(A_base, B_dd, Phi_mat, err_base, Phi_dd = NULL) {
  m <- nrow(A_base)
  z_a <- matrix(0.0, nrow = m, ncol = m)
  p_hi <- if (!is.null(Phi_dd)) Phi_dd$hi else Phi_mat
  p_lo <- if (!is.null(Phi_dd)) Phi_dd$lo else z_a
  ab <- .cr2meta_dd_matmul(A_base, z_a, B_dd$hi, B_dd$lo)
  aba <- .cr2meta_dd_matmul(ab$hi, ab$lo, t(A_base), z_a)
  e0_dd <- .cr2meta_dd_sub(aba$hi, aba$lo, p_hi, p_lo)
  E0 <- e0_dd$hi + e0_dd$lo
  B_f64 <- B_dd$hi + B_dd$lo
  BA_T <- B_f64 %*% t(A_base)

  best_A <- A_base
  best_err <- err_base

  if (m <= 3L) {
    pairs_r <- integer(0L)
    pairs_c <- integer(0L)
    for (ri in seq_len(m)) {
      for (ci in seq.int(ri, m)) {
        pairs_r <- c(pairs_r, ri)
        pairs_c <- c(pairs_c, ci)
      }
    }
    n_pairs <- length(pairs_r)
    grid_args <- replicate(n_pairs, c(-1L, 0L, 1L), simplify = FALSE)
    rev_grid <- do.call(expand.grid, rev(grid_args))
    patterns <- as.matrix(rev_grid[, rev(seq_len(n_pairs)), drop = FALSE])
    n_cand <- nrow(patterns)

    base_vals <- numeric(n_pairs)
    lo_vals <- numeric(n_pairs)
    hi_vals <- numeric(n_pairs)
    for (p_i in seq_len(n_pairs)) {
      v0 <- A_base[pairs_r[p_i], pairs_c[p_i]]
      nb <- .cr2meta_nextafter_pair(v0)
      base_vals[p_i] <- v0
      lo_vals[p_i] <- nb[1L]
      hi_vals[p_i] <- nb[2L]
    }

    cands_list <- vector("list", n_cand)
    approx_errs <- numeric(n_cand)
    for (c_idx in seq_len(n_cand)) {
      cand_mat <- A_base
      pat <- patterns[c_idx, ]
      for (p_i in seq_len(n_pairs)) {
        code <- pat[p_i]
        val_p <- if (code < 0L) lo_vals[p_i] else if (code > 0L) hi_vals[p_i] else base_vals[p_i]
        ri <- pairs_r[p_i]
        ci <- pairs_c[p_i]
        cand_mat[ri, ci] <- val_p
        cand_mat[ci, ri] <- val_p
      }
      cands_list[[c_idx]] <- cand_mat
      D_mat <- cand_mat - A_base
      cross <- D_mat %*% BA_T
      approx_res <- E0 + cross + t(cross) + (D_mat %*% B_f64) %*% t(D_mat)
      approx_errs[c_idx] <- max(abs(approx_res))
    }

    top_order <- order(approx_errs, seq_len(n_cand))[seq_len(min(8L, n_cand))]
    for (idx_c in top_order) {
      cand_A <- 0.5 * (cands_list[[idx_c]] + t(cands_list[[idx_c]]))
      if (min(eigen(cand_A, symmetric = TRUE, only.values = TRUE)$values) <= 0.0) {
        next
      }
      exact_err <- .cr2meta_eval_cr2_identity_err_dd(cand_A, B_dd, Phi_mat, Phi_dd = Phi_dd)
      if (exact_err < best_err) {
        best_err <- exact_err
        best_A <- cand_A
      }
    }
    return(best_A)
  }

  cur_A <- A_base
  for (sw in 1:3) {
    improved <- FALSE
    for (ri in seq_len(m)) {
      for (ci in seq.int(ri, m)) {
        v0 <- cur_A[ri, ci]
        nb <- .cr2meta_nextafter_pair(v0)
        for (v_step in nb) {
          cand_A <- cur_A
          cand_A[ri, ci] <- v_step
          cand_A[ci, ri] <- v_step
          cand_err <- .cr2meta_eval_cr2_identity_err_dd(cand_A, B_dd, Phi_mat, Phi_dd = Phi_dd)
          if (cand_err < best_err && min(eigen(cand_A, symmetric = TRUE, only.values = TRUE)$values) > 0.0) {
            best_err <- cand_err
            best_A <- cand_A
            cur_A <- cand_A
            improved <- TRUE
          }
        }
      }
    }
    if (!improved) break
  }
  best_A
}

.cr2meta_compute_cr2_whitened <- function(
  X_blocks,
  W_blocks,
  Phi_blocks,
  Phi_half_blocks,
  Phi_inv_half_blocks,
  M_bread,
  H_comp_blocks,
  dd_cache = NULL,
  Q_blocks_dd = NULL,
  W_dd_blocks = NULL,
  Phi_dd_blocks = NULL,
  Phi_spectrum_dd_blocks = NULL,
  R_dd = NULL,
  col_scale_exp = NULL
) {
  n_clusters <- length(X_blocks)
  n_params <- ncol(X_blocks[[1L]])
  if (is.null(Q_blocks_dd)) {
    Q_blocks_dd <- .cr2meta_dd_qr_reparam(X_blocks)$Q_blocks_dd
  }
  aux <- .cr2meta_compute_dd_projectors_and_b_blocks(
    X_blocks,
    W_blocks,
    Phi_blocks,
    proj_cache = dd_cache,
    Q_blocks_dd = Q_blocks_dd,
    W_dd_blocks = W_dd_blocks,
    Phi_dd_blocks = Phi_dd_blocks,
    Phi_spectrum_dd_blocks = Phi_spectrum_dd_blocks
  )
  structural_ranks <- aux$structural_ranks
  B_dd_list <- aux$B_dd_list
  Ph_dd <- aux$Ph_dd
  Pih_dd <- aux$Pih_dd
  Uphi_dd <- aux$Uphi_dd
  lam_phi_dd <- aux$lam_phi_dd
  H_comp_dd <- aux$H_comp_dd

  B_blocks <- vector("list", n_clusters)
  A_blocks <- vector("list", n_clusters)
  A_dd_blocks <- vector("list", n_clusters)
  G_score_own_blocks <- vector("list", n_clusters)
  G_tilde_score_own_dd_blocks <- vector("list", n_clusters)
  num_ranks <- integer(n_clusters)

  for (j in seq_len(n_clusters)) {
    X_j <- X_blocks[[j]]
    Qd_j <- Q_blocks_dd[[j]]
    W_j <- W_blocks[[j]]
    Wd_j <- if (!is.null(W_dd_blocks)) W_dd_blocks[[j]] else list(hi = W_j, lo = matrix(0.0, nrow(W_j), ncol(W_j)))
    m_j <- nrow(X_j)
    Bj_dd <- B_dd_list[[j]]
    B_f64 <- Bj_dd$hi + Bj_dd$lo
    B_blocks[[j]] <- 0.5 * (B_f64 + t(B_f64))

    r_struct <- structural_ranks[j]
    if (r_struct == 0L) {
      num_ranks[j] <- 0L
      z_mm <- matrix(0.0, nrow = m_j, ncol = m_j)
      A_blocks[[j]] <- z_mm
      A_dd_blocks[[j]] <- list(hi = z_mm, lo = z_mm)
      G_score_own_blocks[[j]] <- matrix(0.0, nrow = n_params, ncol = m_j)
      G_tilde_score_own_dd_blocks[[j]] <- list(
        hi = matrix(0.0, nrow = n_params, ncol = m_j),
        lo = matrix(0.0, nrow = n_params, ncol = m_j)
      )
      next
    }

    pb <- .cr2meta_dd_matmul(Pih_dd[[j]]$hi, Pih_dd[[j]]$lo, Bj_dd$hi, Bj_dd$lo)
    pbp <- .cr2meta_dd_matmul(pb$hi, pb$lo, Pih_dd[[j]]$hi, Pih_dd[[j]]$lo)
    Bt_dd <- .cr2meta_dd_sym(pbp$hi, pbp$lo)
    eg_bt <- .cr2meta_dd_eigh_sym(Bt_dd$hi, Bt_dd$lo)
    s1 <- sqrt(max(0.0, eg_bt$eval_hi[1L] + eg_bt$eval_lo[1L]))
    keep_idx <- integer(0L)
    for (a in seq_len(r_struct)) {
      val_a <- eg_bt$eval_hi[a] + eg_bt$eval_lo[a]
      sa <- sqrt(max(0.0, val_a))
      if (val_a > 0.0 && sa > 1e-28 * max(1e-120, s1)) {
        keep_idx <- c(keep_idx, a)
      }
    }

    r_num <- length(keep_idx)
    if (r_num == 0L) {
      num_ranks[j] <- 0L
      z_mm <- matrix(0.0, nrow = m_j, ncol = m_j)
      A_blocks[[j]] <- z_mm
      A_dd_blocks[[j]] <- list(hi = z_mm, lo = z_mm)
      G_score_own_blocks[[j]] <- matrix(0.0, nrow = n_params, ncol = m_j)
      G_tilde_score_own_dd_blocks[[j]] <- list(
        hi = matrix(0.0, nrow = n_params, ncol = m_j),
        lo = matrix(0.0, nrow = n_params, ncol = m_j)
      )
      next
    }

    rt_h <- numeric(r_num)
    rt_l <- numeric(r_num)
    for (idx_a in seq_len(r_num)) {
      a <- keep_idx[idx_a]
      rt <- .cr2meta_dd_sqrt_scalar(eg_bt$eval_hi[a], eg_bt$eval_lo[a])
      rt_h[idx_a] <- rt$hi
      rt_l[idx_a] <- rt$lo
    }
    Ft_dd <- .cr2meta_dd_scale_cols(
      eg_bt$Vhi[, keep_idx, drop = FALSE],
      eg_bt$Vlo[, keep_idx, drop = FALSE],
      rt_h,
      rt_l
    )
    WF_dd <- .cr2meta_dd_matmul(t(Uphi_dd[[j]]$hi), t(Uphi_dd[[j]]$lo), Ft_dd$hi, Ft_dd$lo)
    G_in_dd <- .cr2meta_dd_scale_cols(t(WF_dd$hi), t(WF_dd$lo), lam_phi_dd[[j]]$hi, lam_phi_dd[[j]]$lo)
    jac_z <- .cr2meta_dd_col_jacobi(G_in_dd$hi, G_in_dd$lo)

    pos_idx <- which((jac_z$sv_hi[seq_len(r_num)] + jac_z$sv_lo[seq_len(r_num)]) > 0.0)
    actual_rank <- length(pos_idx)
    num_ranks[j] <- as.integer(actual_rank)
    if (actual_rank == 0L) {
      z_mm <- matrix(0.0, nrow = m_j, ncol = m_j)
      A_blocks[[j]] <- z_mm
      A_dd_blocks[[j]] <- list(hi = z_mm, lo = z_mm)
      G_score_own_blocks[[j]] <- matrix(0.0, nrow = n_params, ncol = m_j)
      G_tilde_score_own_dd_blocks[[j]] <- list(
        hi = matrix(0.0, nrow = n_params, ncol = m_j),
        lo = matrix(0.0, nrow = n_params, ncol = m_j)
      )
      next
    }

    inv_sz_h <- numeric(actual_rank)
    inv_sz_l <- numeric(actual_rank)
    for (idx_a in seq_len(actual_rank)) {
      a <- pos_idx[idx_a]
      iv <- .cr2meta_dd_div(1.0, 0.0, jac_z$sv_hi[a], jac_z$sv_lo[a])
      inv_sz_h[idx_a] <- iv$hi
      inv_sz_l[idx_a] <- iv$lo
    }
    Uz_dd <- .cr2meta_dd_matmul(
      Uphi_dd[[j]]$hi,
      Uphi_dd[[j]]$lo,
      jac_z$Jhi[, pos_idx, drop = FALSE],
      jac_z$Jlo[, pos_idx, drop = FALSE]
    )
    uz_sc <- .cr2meta_dd_scale_cols(Uz_dd$hi, Uz_dd$lo, inv_sz_h, inv_sz_l)
    cih_mp <- .cr2meta_dd_matmul(uz_sc$hi, uz_sc$lo, t(Uz_dd$hi), t(Uz_dd$lo))
    Cih_dd <- .cr2meta_dd_sym(cih_mp$hi, cih_mp$lo)
    pc <- .cr2meta_dd_matmul(Ph_dd[[j]]$hi, Ph_dd[[j]]$lo, Cih_dd$hi, Cih_dd$lo)
    pcp <- .cr2meta_dd_matmul(pc$hi, pc$lo, Ph_dd[[j]]$hi, Ph_dd[[j]]$lo)
    Aj_dd <- .cr2meta_dd_sym(pcp$hi, pcp$lo)
    A_j <- Aj_dd$hi + Aj_dd$lo
    A_j <- 0.5 * (A_j + t(A_j))
    pd_j <- if (!is.null(Phi_dd_blocks)) Phi_dd_blocks[[j]] else NULL
    if (actual_rank == m_j && r_struct == m_j) {
      raw_err_j <- .cr2meta_eval_cr2_identity_err_dd(A_j, Bj_dd, Phi_blocks[[j]], Phi_dd = pd_j)
      if (raw_err_j > 1e-12 && raw_err_j <= 1e-6) {
        A_j <- .cr2meta_polish_cr2_block_1ulp(A_j, Bj_dd, Phi_blocks[[j]], raw_err_j, Phi_dd = pd_j)
      }
    }
    A_blocks[[j]] <- A_j
    A_dd_blocks[[j]] <- Aj_dd

    wa_dd <- .cr2meta_dd_matmul(Wd_j$hi, Wd_j$lo, Aj_dd$hi, Aj_dd$lo)
    wah_dd <- .cr2meta_dd_matmul(wa_dd$hi, wa_dd$lo, H_comp_dd[[j]]$hi, H_comp_dd[[j]]$lo)
    wahp_dd <- .cr2meta_dd_matmul(wah_dd$hi, wah_dd$lo, Ph_dd[[j]]$hi, Ph_dd[[j]]$lo)

    gt_own_dd <- .cr2meta_dd_matmul(t(Qd_j$hi), t(Qd_j$lo), wahp_dd$hi, wahp_dd$lo)
    G_tilde_score_own_dd_blocks[[j]] <- gt_own_dd

    if (!is.null(R_dd) && !is.null(col_scale_exp) && any(col_scale_exp != 0L)) {
      g_eq_dd <- .cr2meta_dd_matmul(t(R_dd$hi), t(R_dd$lo), gt_own_dd$hi, gt_own_dd$lo)
      g_eq_f <- g_eq_dd$hi + g_eq_dd$lo
      g_out <- matrix(0.0, nrow = n_params, ncol = m_j)
      for (r_p in seq_len(n_params)) {
        g_out[r_p, ] <- .cr2meta_ldexp_vec_exact(g_eq_f[r_p, ], col_scale_exp[r_p])
      }
      G_score_own_blocks[[j]] <- g_out
    } else {
      g_own_dd <- .cr2meta_dd_matmul(t(X_j), matrix(0.0, n_params, m_j), wahp_dd$hi, wahp_dd$lo)
      G_score_own_blocks[[j]] <- g_own_dd$hi + g_own_dd$lo
    }
  }

  list(
    B_blocks = B_blocks,
    A_blocks = A_blocks,
    A_dd_blocks = A_dd_blocks,
    ranks = num_ranks,
    structural_ranks = structural_ranks,
    G_score_own_blocks = G_score_own_blocks,
    G_tilde_score_own_dd_blocks = G_tilde_score_own_dd_blocks
  )
}

cr2meta_identity_diagnostics <- function(fit, tol = 1e-12) {
  n_clusters <- fit$n_clusters
  rc <- fit$reparam_cache
  q_dd <- if (!is.null(rc)) rc$Q_blocks_dd else NULL
  w_dd <- if (!is.null(rc)) rc$W_dd_blocks else NULL
  w_roots_dd <- if (!is.null(rc)) rc$W_roots_dd else NULL
  phi_dd <- if (!is.null(rc)) rc$Phi_dd_blocks else NULL
  phi_sp <- if (!is.null(rc)) rc$Phi_spectrum_dd_blocks else NULL
  aux <- .cr2meta_compute_dd_projectors_and_b_blocks(
    fit$X_blocks,
    fit$W_blocks,
    fit$Phi_blocks,
    Q_blocks_dd = q_dd,
    W_dd_blocks = w_dd,
    W_roots_dd = w_roots_dd,
    Phi_dd_blocks = phi_dd,
    Phi_spectrum_dd_blocks = phi_sp
  )
  B_dd_list <- aux$B_dd_list
  Pih_dd <- aux$Pih_dd
  struct_ranks <- if (!is.null(fit$cluster_structural_ranks) && length(fit$cluster_structural_ranks) == n_clusters) {
    as.integer(fit$cluster_structural_ranks)
  } else {
    aux$structural_ranks
  }

  max_full <- NA_real_
  max_rel_full <- NA_real_
  max_all <- 0.0
  max_cond_scale <- 0.0
  n_full <- 0L
  n_struct_sat <- 0L
  n_unresolved_num <- 0L
  block_errors <- numeric(n_clusters)
  block_rel_errors <- numeric(n_clusters)
  block_phi_scales <- numeric(n_clusters)
  block_cond_scales <- numeric(n_clusters)
  skipped_blocks <- list()
  eps_b64 <- .Machine$double.eps

  for (j in seq_len(n_clusters)) {
    A_j <- fit$A_cr2_blocks[[j]]
    Phi_j <- fit$Phi_blocks[[j]]
    Pd_j <- if (!is.null(phi_dd)) phi_dd[[j]] else list(hi = Phi_j, lo = matrix(0.0, nrow(Phi_j), ncol(Phi_j)))
    Bj_dd <- B_dd_list[[j]]
    r_num <- as.integer(fit$cluster_ranks[j])
    r_struct <- as.integer(struct_ranks[j])
    m_j <- as.integer(fit$cluster_sizes[j])

    z_a <- matrix(0.0, m_j, m_j)
    ab <- .cr2meta_dd_matmul(A_j, z_a, Bj_dd$hi, Bj_dd$lo)
    aba <- .cr2meta_dd_matmul(ab$hi, ab$lo, t(A_j), z_a)
    diff_dd <- .cr2meta_dd_sub(aba$hi, aba$lo, Pd_j$hi, Pd_j$lo)
    err <- max(abs(diff_dd$hi + diff_dd$lo))
    phi_scale <- max(1e-300, max(abs(Pd_j$hi + Pd_j$lo)))
    rel_err <- err / phi_scale

    pb <- .cr2meta_dd_matmul(Pih_dd[[j]]$hi, Pih_dd[[j]]$lo, Bj_dd$hi, Bj_dd$lo)
    pbp <- .cr2meta_dd_matmul(pb$hi, pb$lo, Pih_dd[[j]]$hi, Pih_dd[[j]]$lo)
    Bt_dd <- .cr2meta_dd_sym(pbp$hi, pbp$lo)
    eg_bt <- .cr2meta_dd_eigh_sym(Bt_dd$hi, Bt_dd$lo)
    lam_max <- max(1e-300, eg_bt$eval_hi[1L] + eg_bt$eval_lo[1L])
    lam_min <- eg_bt$eval_hi[m_j] + eg_bt$eval_lo[m_j]
    cond_bt <- if (lam_min > 0.0) (lam_max / lam_min) else Inf
    cond_err_scale_j <- if (is.finite(cond_bt)) (eps_b64 * phi_scale * sqrt(cond_bt)) else Inf

    block_errors[j] <- err
    block_rel_errors[j] <- rel_err
    block_phi_scales[j] <- phi_scale
    block_cond_scales[j] <- cond_err_scale_j

    if (err > max_all) max_all <- err
    if (r_num == m_j && r_struct == m_j) {
      n_full <- n_full + 1L
      if (is.na(max_full) || err > max_full) max_full <- err
      if (is.na(max_rel_full) || rel_err > max_rel_full) max_rel_full <- rel_err
      if (cond_err_scale_j > max_cond_scale) max_cond_scale <- cond_err_scale_j
    } else {
      if (r_struct < m_j) {
        n_struct_sat <- n_struct_sat + 1L
        reason <- "structural_cluster_saturation"
      } else {
        n_unresolved_num <- n_unresolved_num + 1L
        reason <- "unresolved_numerical_rank"
      }
      skipped_blocks[[length(skipped_blocks) + 1L]] <- list(
        cluster_index = as.integer(j - 1L),
        cluster_id = as.character(fit$cluster_ids[j]),
        cluster_size = m_j,
        structural_rank = r_struct,
        numerical_rank = r_num,
        reason = reason
      )
    }
  }

  tol_val <- as.numeric(tol)
  abs_ok <- if (is.na(max_full)) TRUE else (max_full <= 1e-12)
  rel_ok <- if (is.na(max_rel_full)) TRUE else (max_rel_full <= 1e-10)
  tol_met <- if (is.na(max_full)) TRUE else (max_full <= tol_val)
  list(
    norm = "elementwise_max",
    max_error = max_full,
    max_error_full_rank_blocks = max_full,
    max_rel_error_full_rank_blocks = max_rel_full,
    max_error_all_blocks = max_all,
    block_errors = block_errors,
    block_rel_errors = block_rel_errors,
    block_phi_scales = block_phi_scales,
    block_condition_error_scales = block_cond_scales,
    condition_error_scale_max = max_cond_scale,
    n_full_rank_blocks = n_full,
    n_structurally_saturated_blocks = n_struct_sat,
    n_unresolved_numerical_rank_blocks = n_unresolved_num,
    n_rank_deficient_blocks = as.integer(n_clusters - n_full),
    skipped_blocks = skipped_blocks,
    tolerance = tol_val,
    abs_tol_1e12 = 1e-12,
    rel_tol_1e10 = 1e-10,
    abs_tolerance_1e12_met = abs_ok,
    rel_tolerance_met = rel_ok,
    tolerance_met = tol_met
  )
}

.cr2meta_accumulate_p_from_col_blocks <- function(col_blocks, n_clusters) {
  cb_max <- 0.0
  for (i in seq_along(col_blocks)) {
    cb <- col_blocks[[i]]
    if (length(cb) > 0L) {
      vm <- max(abs(cb))
      if (is.finite(vm) && vm > cb_max) cb_max <- vm
    }
  }
  if (!is.finite(cb_max) || cb_max == 0.0) {
    return(list(P_norm = matrix(0.0, nrow = n_clusters, ncol = n_clusters), tot_p_exp = 0L))
  }
  exp_cb <- .cr2meta_frexp_exp(cb_max)
  cb_shift <- if (exp_cb >= -240L && exp_cb <= 240L) 0L else as.integer(exp_cb)
  P_acc <- matrix(0.0, nrow = n_clusters, ncol = n_clusters)
  for (i in seq_along(col_blocks)) {
    cb <- col_blocks[[i]]
    cb_s <- if (cb_shift == 0L) cb else .cr2meta_ldexp(cb, -cb_shift)
    P_acc <- P_acc + tcrossprod(cb_s)
  }
  P_acc <- 0.5 * (P_acc + t(P_acc))
  p_max <- if (length(P_acc) > 0L) max(abs(P_acc)) else 0.0
  if (!is.finite(p_max) || p_max == 0.0) {
    return(list(P_norm = P_acc, tot_p_exp = as.integer(2L * cb_shift)))
  }
  exp_p <- .cr2meta_frexp_exp(p_max)
  p_norm_shift <- if (exp_p >= -240L && exp_p <= 240L) 0L else as.integer(exp_p)
  P_norm <- if (p_norm_shift == 0L) P_acc else .cr2meta_ldexp(P_acc, -p_norm_shift)
  list(P_norm = P_norm, tot_p_exp = as.integer(2L * cb_shift + p_norm_shift))
}

.cr2meta_p_matrix_single_scaled <- function(
  c_vec,
  M_bread,
  K_phi,
  X_blocks,
  W_blocks,
  Phi_half_blocks,
  A_blocks,
  H_comp_blocks = NULL,
  G_score_own_blocks = NULL
) {
  c_arr <- as.numeric(c_vec)
  n_clusters <- length(X_blocks)
  n_params <- ncol(X_blocks[[1L]])

  x_max_all <- max(vapply(X_blocks, function(Xj) if (length(Xj) > 0L) max(abs(Xj)) else 0.0, numeric(1L)))
  x_exp_all <- if (is.finite(x_max_all) && x_max_all > 0.0) .cr2meta_frexp_exp(x_max_all) else 0L
  if (n_params >= 2L || x_exp_all < -400L || x_exp_all > 400L) {
    qr <- .cr2meta_dd_qr_reparam(X_blocks)
    Q_dd_list <- qr$Q_blocks_dd
    Q_f64_list <- qr$Q_f64_blocks
    R_inv_dd <- qr$R_inv_dd
    col_sc <- if (!is.null(qr$col_scale_exp)) as.integer(qr$col_scale_exp) else integer(n_params)
    has_cs <- any(col_sc != 0L)
    base <- .cr2meta_compute_dd_bread_and_h_comp(Q_f64_list, W_blocks, X_dd_blocks = Q_dd_list)
    M_t <- base$M_dd
    Hc_dd_list <- base$H_comp_dd
    rm1 <- .cr2meta_dd_matmul(R_inv_dd$hi, R_inv_dd$lo, M_t$hi, M_t$lo)
    rm2 <- .cr2meta_dd_matmul(rm1$hi, rm1$lo, t(R_inv_dd$hi), t(R_inv_dd$lo))
    M_eq_dd <- .cr2meta_dd_sym(rm2$hi, rm2$lo)
    M_eq_f64 <- M_eq_dd$hi + M_eq_dd$lo
    M_eq_f64 <- 0.5 * (M_eq_f64 + t(M_eq_f64))
    M_orig_f64 <- if (!has_cs) M_eq_f64 else .cr2meta_ldexp_mat_outer_exact(M_eq_f64, -col_sc, -col_sc)
    m_bread_ok <- all(is.finite(M_bread)) && all(is.finite(M_orig_f64))
    m_scale <- if (m_bread_ok) max(1e-300, max(abs(M_bread))) else 1.0
    if (has_cs || (m_bread_ok && max(abs(M_orig_f64 - M_bread)) <= 1e-5 * m_scale)) {
      if (!has_cs) {
        c_eq <- c_arr
        c_eq_shift <- 0L
      } else {
        nz_c <- which(c_arr != 0.0)
        if (length(nz_c) == 0L) {
          return(list(P_norm = matrix(0.0, nrow = n_clusters, ncol = n_clusters), tot_p_exp = 0L))
        }
        eff_exp_c <- max(vapply(nz_c, function(a) as.integer(.cr2meta_frexp_exp(abs(c_arr[a])) - col_sc[a]), integer(1L)))
        c_eq_shift <- if (eff_exp_c >= -400L && eff_exp_c <= 400L) 0L else as.integer(eff_exp_c)
        c_eq <- .cr2meta_ldexp_vec_exact(c_arr, as.integer(-col_sc - c_eq_shift))
      }
      ct_dd <- .cr2meta_dd_matmul(
        t(R_inv_dd$hi),
        t(R_inv_dd$lo),
        matrix(c_eq, ncol = 1L),
        matrix(0.0, nrow = n_params, ncol = 1L)
      )
      cM_dd <- .cr2meta_dd_matmul(t(ct_dd$hi), t(ct_dd$lo), M_t$hi, M_t$lo)
      F_dd_list <- vector("list", n_clusters)
      for (k in seq_len(n_clusters)) {
        Qd_k <- Q_dd_list[[k]]
        W_k <- W_blocks[[k]]
        Ph_k <- Phi_half_blocks[[k]]
        m_k <- nrow(W_k)
        qw_dd <- .cr2meta_dd_matmul(t(Qd_k$hi), t(Qd_k$lo), W_k, matrix(0.0, m_k, m_k))
        fk_dd <- .cr2meta_dd_matmul(qw_dd$hi, qw_dd$lo, Ph_k, matrix(0.0, m_k, m_k))
        F_dd_list[[k]] <- fk_dd
      }
      f_norms_dd <- .cr2meta_common_scaled_sq_norms(lapply(F_dd_list, function(fk) fk$hi))
      k_order <- order(f_norms_dd, seq_len(n_clusters))

      r_dd_list <- vector("list", n_clusters)
      g_own_dd <- vector("list", n_clusters)
      for (j in seq_len(n_clusters)) {
        Qd_j <- Q_dd_list[[j]]
        W_j <- W_blocks[[j]]
        Ph_j <- Phi_half_blocks[[j]]
        A_j <- A_blocks[[j]]
        m_j <- nrow(W_j)
        cMQ_dd <- .cr2meta_dd_matmul(cM_dd$hi, cM_dd$lo, t(Qd_j$hi), t(Qd_j$lo))
        cMQW_dd <- .cr2meta_dd_matmul(cMQ_dd$hi, cMQ_dd$lo, W_j, matrix(0.0, m_j, m_j))
        lj_dd <- .cr2meta_dd_matmul(cMQW_dd$hi, cMQW_dd$lo, A_j, matrix(0.0, m_j, m_j))
        lQ_dd <- .cr2meta_dd_matmul(lj_dd$hi, lj_dd$lo, Qd_j$hi, Qd_j$lo)
        r_dd_list[[j]] <- .cr2meta_dd_matmul(lQ_dd$hi, lQ_dd$lo, M_t$hi, M_t$lo)
        lh_dd <- .cr2meta_dd_matmul(lj_dd$hi, lj_dd$lo, Hc_dd_list[[j]]$hi, Hc_dd_list[[j]]$lo)
        lhp_dd <- .cr2meta_dd_matmul(lh_dd$hi, lh_dd$lo, Ph_j, matrix(0.0, m_j, m_j))
        g_own_dd[[j]] <- as.numeric(lhp_dd$hi + lhp_dd$lo)
      }

      col_blocks_dd <- vector("list", n_clusters)
      for (idx_k in seq_along(k_order)) {
        k <- k_order[idx_k]
        Fk <- F_dd_list[[k]]
        m_k <- ncol(Fk$hi)
        col_block <- matrix(0.0, nrow = n_clusters, ncol = m_k)
        for (j in seq_len(n_clusters)) {
          if (j == k) {
            col_block[j, ] <- g_own_dd[[j]]
          } else {
            rf_dd <- .cr2meta_dd_matmul(r_dd_list[[j]]$hi, r_dd_list[[j]]$lo, Fk$hi, Fk$lo)
            col_block[j, ] <- -as.numeric(rf_dd$hi + rf_dd$lo)
          }
        }
        col_blocks_dd[[idx_k]] <- col_block
      }
      sc_dd <- .cr2meta_accumulate_p_from_col_blocks(col_blocks_dd, n_clusters)
      return(list(P_norm = sc_dd$P_norm, tot_p_exp = as.integer(sc_dd$tot_p_exp + 2L * c_eq_shift)))
    }
  }

  c_row <- matrix(c_arr, nrow = 1L)
  cM <- c_row %*% M_bread

  use_g_own <- (!is.null(G_score_own_blocks) && length(G_score_own_blocks) == n_clusters)
  h_blocks <- if (!use_g_own) {
    if (!is.null(H_comp_blocks) && length(H_comp_blocks) == n_clusters) {
      H_comp_blocks
    } else {
      .cr2meta_compute_h_comp_blocks(X_blocks, W_blocks)$H_comp_blocks
    }
  } else {
    NULL
  }

  f_list <- lapply(seq_len(n_clusters), function(k) {
    (t(X_blocks[[k]]) %*% W_blocks[[k]]) %*% Phi_half_blocks[[k]]
  })
  f_norms <- .cr2meta_common_scaled_sq_norms(f_list)
  k_order <- order(f_norms, seq_len(n_clusters))

  r_list <- vector("list", n_clusters)
  g_own_list <- vector("list", n_clusters)
  for (j in seq_len(n_clusters)) {
    l_j <- ((cM %*% t(X_blocks[[j]])) %*% W_blocks[[j]]) %*% A_blocks[[j]]
    r_list[[j]] <- (l_j %*% X_blocks[[j]]) %*% M_bread
    g_own_list[[j]] <- if (use_g_own) {
      as.numeric(cM %*% G_score_own_blocks[[j]])
    } else {
      as.numeric((l_j %*% h_blocks[[j]]) %*% Phi_half_blocks[[j]])
    }
  }

  col_blocks_raw <- vector("list", n_clusters)
  for (idx_k in seq_along(k_order)) {
    k <- k_order[idx_k]
    Fk <- f_list[[k]]
    m_k <- ncol(Fk)
    col_block <- matrix(0.0, nrow = n_clusters, ncol = m_k)
    for (j in seq_len(n_clusters)) {
      if (j == k) {
        col_block[j, ] <- g_own_list[[j]]
      } else {
        col_block[j, ] <- -as.numeric(r_list[[j]] %*% Fk)
      }
    }
    col_blocks_raw[[idx_k]] <- col_block
  }
  .cr2meta_accumulate_p_from_col_blocks(col_blocks_raw, n_clusters)
}

cr2meta_p_matrix_single <- function(
  c_vec,
  M_bread,
  K_phi,
  X_blocks,
  W_blocks,
  Phi_half_blocks,
  A_blocks,
  H_comp_blocks = NULL,
  G_score_own_blocks = NULL
) {
  sc_p <- .cr2meta_p_matrix_single_scaled(
    c_vec, M_bread, K_phi, X_blocks, W_blocks, Phi_half_blocks, A_blocks, H_comp_blocks, G_score_own_blocks
  )
  if (sc_p$tot_p_exp == 0L) {
    return(sc_p$P_norm)
  }
  P_out <- .cr2meta_ldexp_mat_outer_exact(
    sc_p$P_norm,
    rep(sc_p$tot_p_exp, nrow(sc_p$P_norm)),
    integer(ncol(sc_p$P_norm))
  )
  0.5 * (P_out + t(P_out))
}

cr2meta_satterthwaite_df_single <- function(
  c_vec,
  M_bread,
  K_phi,
  X_blocks,
  W_blocks,
  Phi_half_blocks,
  A_blocks,
  H_comp_blocks = NULL
) {
  c_arr <- as.numeric(c_vec)
  if (length(c_arr) == 0L || any(!is.finite(c_arr))) {
    return(NaN)
  }
  c_scale <- max(abs(c_arr))
  if (c_scale == 0.0) {
    return(NaN)
  }
  exp_c <- .cr2meta_frexp_exp(c_scale)
  c_unit <- .cr2meta_ldexp_vec_exact(c_arr, -exp_c)
  sc_p <- .cr2meta_p_matrix_single_scaled(
    c_unit, M_bread, K_phi, X_blocks, W_blocks, Phi_half_blocks, A_blocks, H_comp_blocks
  )
  P_norm <- sc_p$P_norm
  tr_P <- sum(diag(P_norm))
  tr_P2 <- sum(P_norm * P_norm)
  if (!is.finite(tr_P) || !is.finite(tr_P2) || tr_P <= 0.0 || tr_P2 <= 0.0) {
    return(NaN)
  }
  (tr_P * tr_P) / tr_P2
}

.cr2meta_eval_scaled_score_se <- function(u_raw, noise_raw) {
  sc_max <- max(c(0.0, abs(as.numeric(u_raw)), abs(as.numeric(noise_raw))))
  if (!is.finite(sc_max) || sc_max == 0.0) {
    return(list(is_zero = TRUE, se_scaled = 0.0, u_shift = 0L))
  }
  exp_u <- .cr2meta_frexp_exp(sc_max)
  u_shift <- if (exp_u >= -400L && exp_u <= 400L) 0L else as.integer(exp_u)
  if (u_shift == 0L) {
    u_sq <- as.numeric(u_raw) * as.numeric(u_raw)
    n_sq <- as.numeric(noise_raw) * as.numeric(noise_raw)
  } else {
    u_s <- .cr2meta_ldexp_vec_exact(u_raw, -u_shift)
    n_s <- .cr2meta_ldexp_vec_exact(noise_raw, -u_shift)
    u_sq <- u_s * u_s
    n_sq <- n_s * n_s
  }
  var_scaled <- max(0.0, sum(sort(u_sq)))
  noise_sum <- sum(sort(n_sq))
  is_deg <- (var_scaled <= noise_sum)
  list(
    is_zero = is_deg,
    se_scaled = if (is_deg) 0.0 else sqrt(var_scaled),
    u_shift = u_shift
  )
}

.cr2meta_check_1d_score_degeneracy <- function(l_list, e_blocks, y_ref_blocks) {
  n_clusters <- length(l_list)
  u_raw <- numeric(n_clusters)
  noise_raw <- numeric(n_clusters)
  for (j in seq_len(n_clusters)) {
    l_j <- as.numeric(l_list[[j]])
    e_j <- e_blocks[[j]]
    y_ref_j <- y_ref_blocks[[j]]
    u_raw[j] <- sum(l_j * e_j)
    amp_j <- sum(abs(l_j) * (abs(e_j) + abs(y_ref_j)))
    noise_raw[j] <- CR2META_SCORE_NOISE_MULT * amp_j
  }
  sc_res <- .cr2meta_eval_scaled_score_se(u_raw, noise_raw)
  var_sum <- if (sc_res$is_zero) 0.0 else .cr2meta_ldexp_scalar_exact(sc_res$se_scaled * sc_res$se_scaled, 2L * sc_res$u_shift)
  list(is_degenerate = sc_res$is_zero, var_sum = var_sum)
}

.cr2meta_exact_betaln <- function(a, b) {
  a_f <- as.numeric(a)
  b_f <- as.numeric(b)
  mx <- max(a_f, b_f)
  mn <- min(a_f, b_f)
  if (mx >= 1e5 && mn < 100.0) {
    ratio <- mn / mx
    lg_diff <- (
      (mx - 0.5) * log1p(ratio)
      + mn * (log(mx) + log1p(ratio) - 1.0)
      + (1.0 / (12.0 * mx)) * (1.0 / (1.0 + ratio) - 1.0)
      - (1.0 / (360.0 * (mx^3))) * (1.0 / ((1.0 + ratio)^3) - 1.0)
    )
    return(lgamma(mn) - lg_diff)
  }
  lgamma(a_f) + lgamma(b_f) - lgamma(a_f + b_f)
}

.cr2meta_betacf_lentz <- function(a, b, z) {
  fpmin <- 1e-300
  qab <- a + b
  qap <- a + 1.0
  qam <- a - 1.0
  c_val <- 1.0
  d_val <- 1.0 - (qab * z) / qap
  if (abs(d_val) < fpmin) d_val <- fpmin
  d_val <- 1.0 / d_val
  h_val <- d_val
  for (m_idx in seq_len(400L)) {
    m_f <- as.numeric(m_idx)
    m2 <- 2.0 * m_f
    aa <- (m_f * (b - m_f) * z) / ((qam + m2) * (a + m2))
    d_val <- 1.0 + aa * d_val
    if (abs(d_val) < fpmin) d_val <- fpmin
    c_val <- 1.0 + aa / c_val
    if (abs(c_val) < fpmin) c_val <- fpmin
    d_val <- 1.0 / d_val
    h_val <- h_val * d_val * c_val

    aa <- -((a + m_f) * (qab + m_f) * z) / ((a + m2) * (qap + m2))
    d_val <- 1.0 + aa * d_val
    if (abs(d_val) < fpmin) d_val <- fpmin
    c_val <- 1.0 + aa / c_val
    if (abs(c_val) < fpmin) c_val <- fpmin
    d_val <- 1.0 / d_val
    del_v <- d_val * c_val
    h_val <- h_val * del_v
    if (abs(del_v - 1.0) <= 2e-16) break
  }
  h_val
}

.cr2meta_betainc_reg_pair <- function(a, b, z, omz, log_z_override = NULL, log_omz_override = NULL) {
  if (is.null(log_z_override) && z <= 0.0) return(0.0)
  if (is.null(log_omz_override) && omz <= 0.0) return(1.0)
  log_b <- .cr2meta_exact_betaln(a, b)
  log_z <- if (!is.null(log_z_override)) log_z_override else (if (omz < 0.25) log1p(-omz) else log(z))
  log_omz <- if (!is.null(log_omz_override)) log_omz_override else (if (z < 0.25) log1p(-z) else log(omz))
  thresh <- (a + 1.0) / (a + b + 2.0)
  if (z < thresh && (omz > 0.0 || !is.null(log_z_override))) {
    log_pref <- a * log_z + b * log_omz - log(a) - log_b
    if (log_pref < -746.0) return(0.0)
    return(min(1.0, max(0.0, exp(log_pref) * .cr2meta_betacf_lentz(a, b, max(0.0, z)))))
  }
  log_pref <- b * log_omz + a * log_z - log(b) - log_b
  if (log_pref < -746.0) return(1.0)
  min(1.0, max(0.0, 1.0 - exp(log_pref) * .cr2meta_betacf_lentz(b, a, max(0.0, omz))))
}

.cr2meta_betainc_from_log_ratio <- function(a, b, log_ratio) {
  if (log_ratio < 0.0) {
    u <- if (log_ratio >= -746.0) exp(log_ratio) else 0.0
    z <- u / (1.0 + u)
    omz <- 1.0 / (1.0 + u)
    log_z <- log_ratio - log1p(u)
    log_omz <- -log1p(u)
  } else {
    v <- if ((-log_ratio) >= -746.0) exp(-log_ratio) else 0.0
    z <- 1.0 / (1.0 + v)
    omz <- v / (1.0 + v)
    log_z <- -log1p(v)
    log_omz <- -log_ratio - log1p(v)
  }
  .cr2meta_betainc_reg_pair(a, b, z, omz, log_z_override = log_z, log_omz_override = log_omz)
}

.cr2meta_student_t_two_sided_pval <- function(abs_t, df) {
  if (is.na(abs_t) || is.na(df) || !is.finite(df) || df <= 0.0) return(NaN)
  if (is.infinite(abs_t)) return(0.0)
  at <- abs(as.numeric(abs_t))
  if (at == 0.0) return(1.0)
  if (at >= 1e-70 && at <= 1e70 && df >= 1e-70 && df <= 1e70) {
    t2 <- at * at
    denom <- df + t2
    return(.cr2meta_betainc_reg_pair(0.5 * df, 0.5, df / denom, t2 / denom))
  }
  .cr2meta_betainc_from_log_ratio(0.5 * df, 0.5, log(df) - 2.0 * log(at))
}

.cr2meta_student_t_central_prob <- function(abs_t, df) {
  if (is.na(abs_t) || is.na(df) || !is.finite(df) || df <= 0.0) return(NaN)
  if (is.infinite(abs_t)) return(1.0)
  at <- abs(as.numeric(abs_t))
  if (at == 0.0) return(0.0)
  if (at >= 1e-70 && at <= 1e70 && df >= 1e-70 && df <= 1e70) {
    t2 <- at * at
    denom <- df + t2
    return(.cr2meta_betainc_reg_pair(0.5, 0.5 * df, t2 / denom, df / denom))
  }
  .cr2meta_betainc_from_log_ratio(0.5, 0.5 * df, 2.0 * log(at) - log(df))
}

.cr2meta_t_crit_level <- function(level, df) {
  if (!is.finite(level) || !is.finite(df) || df <= 0.0 || !(level > 0.0 && level < 1.0)) {
    return(NaN)
  }
  lvl <- as.numeric(level)
  log_b <- .cr2meta_exact_betaln(0.5 * df, 0.5)
  log_c_pdf <- -0.5 * log(df) - log_b

  if (lvl < 0.5) {
    if (lvl < 1e-2) {
      rt_u0 <- min(0.5, 0.5 * lvl * exp(log_b))
      x <- sqrt(df) * rt_u0 / sqrt(max(1e-300, 1.0 - rt_u0 * rt_u0))
    } else {
      x <- stats::qt(0.5 + 0.5 * lvl, df = df)
      if (!is.finite(x) || x <= 0.0) {
        rt_u0 <- min(0.5, 0.5 * lvl * exp(log_b))
        x <- sqrt(df) * rt_u0 / sqrt(max(1e-300, 1.0 - rt_u0 * rt_u0))
      }
    }
    x <- max(1e-308, x)
    cur_err <- .cr2meta_student_t_central_prob(x, df) - lvl
    for (it in seq_len(6L)) {
      if (abs(cur_err) <= 1e-16 * lvl) break
      r <- (x * x) / df
      log_two_pdf <- log(2.0) + log_c_pdf - 0.5 * (df + 1.0) * (if (r < 1e8) log1p(r) else log(1.0 + r))
      if (log_two_pdf < -745.0) break
      two_pdf <- exp(log_two_pdf)
      delta_n <- -cur_err / two_pdf
      halley_denom <- 1.0 + 0.5 * delta_n * ((df + 1.0) * x) / (df + x * x)
      step <- if (halley_denom > 0.25) (delta_n / halley_denom) else delta_n
      accepted <- FALSE
      damp <- 1.0
      for (ls in seq_len(8L)) {
        x_cand <- x + damp * step
        if (x_cand > 0.0 && is.finite(x_cand)) {
          cand_err <- .cr2meta_student_t_central_prob(x_cand, df) - lvl
          if (abs(cand_err) < abs(cur_err)) {
            x <- x_cand
            cur_err <- cand_err
            accepted <- TRUE
            break
          }
        }
        damp <- damp * 0.5
      }
      if (!accepted || abs(damp * step) <= 1e-15 * x) break
    }
    return(as.numeric(x))
  }

  alp <- 1.0 - lvl
  x <- stats::qt(0.5 * alp, df = df, lower.tail = FALSE)
  if (!is.finite(x) || x <= 0.0) {
    log_z0 <- (2.0 / df) * (log(0.5 * df * alp) + log_b)
    if (log_z0 >= -1e-15) {
      x <- 1.0
    } else {
      x <- sqrt(df) * exp(-0.5 * log_z0) * sqrt(max(1e-300, -expm1(log_z0)))
    }
  }
  if (!is.finite(x) || x <= 0.0) return(Inf)
  cur_err <- .cr2meta_student_t_two_sided_pval(x, df) - alp
  for (it in seq_len(6L)) {
    if (abs(cur_err) <= 1e-16 * alp) break
    r <- (x * x) / df
    log_two_pdf <- log(2.0) + log_c_pdf - 0.5 * (df + 1.0) * (if (r < 1e8) log1p(r) else log(1.0 + r))
    if (log_two_pdf < -745.0) break
    two_pdf <- exp(log_two_pdf)
    delta_n <- cur_err / two_pdf
    halley_denom <- 1.0 + 0.5 * delta_n * ((df + 1.0) * x) / (df + x * x)
    step <- if (halley_denom > 0.25) (delta_n / halley_denom) else delta_n
    accepted <- FALSE
    damp <- 1.0
    for (ls in seq_len(8L)) {
      x_cand <- x + damp * step
      if (x_cand > 0.0 && is.finite(x_cand)) {
        cand_err <- .cr2meta_student_t_two_sided_pval(x_cand, df) - alp
        if (abs(cand_err) < abs(cur_err)) {
          x <- x_cand
          cur_err <- cand_err
          accepted <- TRUE
          break
        }
      }
      damp <- damp * 0.5
    }
    if (!accepted || abs(damp * step) <= 1e-15 * x) break
  }
  as.numeric(x)
}

.cr2meta_fisher_f_sf <- function(f_stat, dfn, dfd) {
  if (is.na(f_stat) || !is.finite(dfn) || !is.finite(dfd) || dfn <= 0.0 || dfd <= 0.0) {
    return(NaN)
  }
  if (is.infinite(f_stat) && f_stat < 0.0) return(NaN)
  if (is.infinite(f_stat)) return(0.0)
  if (f_stat <= 0.0) return(1.0)
  f_val <- as.numeric(f_stat)
  dfn_f <- as.numeric(dfn)
  dfd_f <- as.numeric(dfd)
  if (f_val >= 1e-70 && f_val <= 1e70 && dfn_f >= 1e-70 && dfn_f <= 1e70 && dfd_f >= 1e-70 && dfd_f <= 1e70) {
    num_part <- dfn_f * f_val
    denom <- dfd_f + num_part
    return(.cr2meta_betainc_reg_pair(0.5 * dfd_f, 0.5 * dfn_f, dfd_f / denom, num_part / denom))
  }
  .cr2meta_betainc_from_log_ratio(0.5 * dfd_f, 0.5 * dfn_f, log(dfd_f) - log(dfn_f) - log(f_val))
}

.cr2meta_eval_single_contrast <- function(
  c_vec,
  rhs,
  ci_level,
  beta,
  vcov_cr2,
  vcov_model,
  M_bread,
  K_phi,
  X_blocks,
  y_blocks,
  e_blocks,
  W_blocks,
  Phi_half_blocks,
  A_blocks,
  H_comp_blocks = NULL,
  y_ref_blocks = NULL,
  G_score_own_blocks = NULL,
  reparam_cache = NULL,
  skip_col_equil = FALSE
) {
  c_arr <- as.numeric(c_vec)
  n_clusters <- length(X_blocks)

  if (is.null(H_comp_blocks) || length(H_comp_blocks) != n_clusters ||
      is.null(y_ref_blocks) || length(y_ref_blocks) != n_clusters) {
    gls_aux <- .cr2meta_compute_gls_and_projectors(X_blocks, y_blocks, W_blocks)
    h_blocks <- gls_aux$H_comp_blocks
    y_refs <- gls_aux$y_ref_blocks
  } else {
    h_blocks <- H_comp_blocks
    y_refs <- y_ref_blocks
  }

  c_valid <- (length(c_arr) > 0L) && all(is.finite(c_arr))
  c_raw_max <- if (c_valid) max(abs(c_arr)) else 0.0
  if (!c_valid || c_raw_max == 0.0) {
    est_bad <- if (c_valid && length(c_arr) == length(beta)) sum(c_arr * beta) else NaN
    return(list(
      estimable = FALSE,
      non_estimable_reason = "rank_deficient_cluster_subspace",
      estimate = est_bad,
      se_cr2 = NaN,
      t_stat = NaN,
      df_satt = NaN,
      p_value = NaN,
      ci_lower = NaN,
      ci_upper = NaN,
      small_df_warning = NA
    ))
  }

  col_sc_cache <- if (!is.null(reparam_cache) && !isTRUE(skip_col_equil)) reparam_cache$col_scale_exp else NULL
  has_col_sc <- (!is.null(col_sc_cache) && any(as.integer(col_sc_cache) != 0L))
  if (has_col_sc) {
    cs_arr <- as.integer(col_sc_cache)
    nz_idx <- which(c_arr != 0.0)
    eff_exp_c <- max(vapply(nz_idx, function(a) as.integer(.cr2meta_frexp_exp(abs(c_arr[a])) - cs_arr[a]), integer(1L)))
    pre_exp_c <- if (eff_exp_c >= -400L && eff_exp_c <= 400L) 0L else as.integer(eff_exp_c)
    c_pre <- .cr2meta_ldexp_vec_exact(c_arr, as.integer(-cs_arr - pre_exp_c))
  } else {
    raw_exp_c <- .cr2meta_frexp_exp(c_raw_max)
    pre_exp_c <- if (raw_exp_c >= -500L && raw_exp_c <= 500L) 0L else as.integer(raw_exp_c)
    c_pre <- if (pre_exp_c == 0L) c_arr else .cr2meta_ldexp(c_arr, -pre_exp_c)
  }
  rhs_f <- as.numeric(rhs)
  diff_scale_exp <- 0L

  if (!is.null(reparam_cache)) {
    R_inv_dd <- reparam_cache$R_inv_dd
    gam_dd <- reparam_cache$gamma_hat_dd
    ct_dd <- .cr2meta_dd_matmul(
      t(R_inv_dd$hi),
      t(R_inv_dd$lo),
      matrix(c_pre, ncol = 1L),
      matrix(0.0, nrow = length(c_pre), ncol = 1L)
    )
    est_dd <- .cr2meta_dd_matmul(
      t(ct_dd$hi),
      t(ct_dd$lo),
      matrix(gam_dd$hi, ncol = 1L),
      matrix(gam_dd$lo, ncol = 1L)
    )
    est_eq_h <- as.numeric(est_dd$hi[1L, 1L])
    est_eq_l <- as.numeric(est_dd$lo[1L, 1L])
    est_eq <- est_eq_h + est_eq_l
    est <- if (pre_exp_c == 0L) est_eq else .cr2meta_ldexp_scalar_exact(est_eq, pre_exp_c)

    est_exp <- if (est_eq != 0.0) .cr2meta_frexp_exp(abs(est_eq)) else -1075L
    rhs_exp <- if (rhs_f != 0.0) as.integer(.cr2meta_frexp_exp(abs(rhs_f)) - pre_exp_c) else -1075L
    max_diff_exp <- max(est_exp, rhs_exp)
    if (max_diff_exp > 400L) {
      diff_scale_exp <- as.integer(max_diff_exp - 256L)
      est_sh <- .cr2meta_ldexp(est_eq_h, -diff_scale_exp)
      est_sl <- .cr2meta_ldexp(est_eq_l, -diff_scale_exp)
      rhs_s <- .cr2meta_ldexp(rhs_f, as.integer(-pre_exp_c - diff_scale_exp))
      diff_dd <- .cr2meta_dd_sub(est_sh, est_sl, rhs_s, 0.0)
    } else {
      rhs_eq <- if (pre_exp_c == 0L) rhs_f else .cr2meta_ldexp(rhs_f, -pre_exp_c)
      diff_dd <- .cr2meta_dd_sub(est_eq_h, est_eq_l, rhs_eq, 0.0)
    }
    diff_eq <- as.numeric(diff_dd$hi + diff_dd$lo)

    c_tilde_approx <- as.numeric(ct_dd$hi + ct_dd$lo)
    c_scale_raw <- max(abs(c_tilde_approx))
    if (!all(is.finite(c_tilde_approx)) || c_scale_raw == 0.0) {
      return(list(
        estimable = FALSE,
        non_estimable_reason = "rank_deficient_cluster_subspace",
        estimate = est,
        se_cr2 = NaN,
        t_stat = NaN,
        df_satt = NaN,
        p_value = NaN,
        ci_lower = NaN,
        ci_upper = NaN,
        small_df_warning = NA
      ))
    }
    exp_c <- .cr2meta_frexp_exp(c_scale_raw)
    cu_h <- .cr2meta_ldexp(as.numeric(ct_dd$hi), -exp_c)
    cu_l <- .cr2meta_ldexp(as.numeric(ct_dd$lo), -exp_c)

    M_t <- reparam_cache$M_tilde_dd
    Vm_t <- reparam_cache$Vmod_tilde_dd
    Q_dd_list <- reparam_cache$Q_blocks_dd
    F_dd_list <- reparam_cache$F_tilde_dd
    G_own_dd_list <- reparam_cache$G_tilde_score_own_dd_blocks
    e_dd_list <- reparam_cache$e_dd_blocks
    W_dd_list <- reparam_cache$W_dd_blocks
    A_dd_list <- reparam_cache$A_cr2_dd_blocks
    y_perp_list <- reparam_cache$y_perp_blocks

    vm_c <- .cr2meta_dd_matmul(Vm_t$hi, Vm_t$lo, matrix(cu_h, ncol = 1L), matrix(cu_l, ncol = 1L))
    vw_dd <- .cr2meta_dd_matmul(matrix(cu_h, nrow = 1L), matrix(cu_l, nrow = 1L), vm_c$hi, vm_c$lo)

    cM_dd <- .cr2meta_dd_matmul(matrix(cu_h, nrow = 1L), matrix(cu_l, nrow = 1L), M_t$hi, M_t$lo)
    f_norms <- .cr2meta_common_scaled_sq_norms(lapply(F_dd_list, function(Fd) Fd$hi))
    k_order <- order(f_norms, seq_len(n_clusters))

    l_unit_dd <- vector("list", n_clusters)
    l_unit_list <- vector("list", n_clusters)
    r_dd_list <- vector("list", n_clusters)
    g_own_list <- vector("list", n_clusters)

    for (j in seq_len(n_clusters)) {
      Qd_j <- Q_dd_list[[j]]
      Wd_j <- if (!is.null(W_dd_list)) {
        W_dd_list[[j]]
      } else {
        list(hi = W_blocks[[j]], lo = matrix(0.0, nrow(W_blocks[[j]]), ncol(W_blocks[[j]])))
      }
      Ad_j <- if (!is.null(A_dd_list)) {
        A_dd_list[[j]]
      } else {
        list(hi = A_blocks[[j]], lo = matrix(0.0, nrow(A_blocks[[j]]), ncol(A_blocks[[j]])))
      }
      cMQ_dd <- .cr2meta_dd_matmul(cM_dd$hi, cM_dd$lo, t(Qd_j$hi), t(Qd_j$lo))
      cMQW_dd <- .cr2meta_dd_matmul(cMQ_dd$hi, cMQ_dd$lo, Wd_j$hi, Wd_j$lo)
      lj_dd <- .cr2meta_dd_matmul(cMQW_dd$hi, cMQW_dd$lo, Ad_j$hi, Ad_j$lo)
      l_unit_dd[[j]] <- lj_dd
      l_unit_list[[j]] <- as.numeric(lj_dd$hi + lj_dd$lo)

      lQ_dd <- .cr2meta_dd_matmul(lj_dd$hi, lj_dd$lo, Qd_j$hi, Qd_j$lo)
      r_dd_list[[j]] <- .cr2meta_dd_matmul(lQ_dd$hi, lQ_dd$lo, M_t$hi, M_t$lo)

      Go_j <- G_own_dd_list[[j]]
      gjj_dd <- .cr2meta_dd_matmul(cM_dd$hi, cM_dd$lo, Go_j$hi, Go_j$lo)
      g_own_list[[j]] <- as.numeric(gjj_dd$hi + gjj_dd$lo)
    }

    col_blocks_unit <- vector("list", n_clusters)
    for (idx_k in seq_along(k_order)) {
      k <- k_order[idx_k]
      Fk <- F_dd_list[[k]]
      m_k <- ncol(Fk$hi)
      col_block <- matrix(0.0, nrow = n_clusters, ncol = m_k)
      for (j in seq_len(n_clusters)) {
        if (j == k) {
          col_block[j, ] <- g_own_list[[j]]
        } else {
          rf_dd <- .cr2meta_dd_matmul(r_dd_list[[j]]$hi, r_dd_list[[j]]$lo, Fk$hi, Fk$lo)
          col_block[j, ] <- -as.numeric(rf_dd$hi + rf_dd$lo)
        }
      }
      col_blocks_unit[[idx_k]] <- col_block
    }
    sc_p_unit <- .cr2meta_accumulate_p_from_col_blocks(col_blocks_unit, n_clusters)
    P_norm <- sc_p_unit$P_norm
    tot_p_exp <- sc_p_unit$tot_p_exp
    tr_P_norm <- sum(diag(P_norm))
    tr_P2_norm <- sum(P_norm * P_norm)
    var_work_norm <- (
      .cr2meta_ldexp_scalar_exact(as.numeric(vw_dd$hi[1L, 1L]), -tot_p_exp) +
        .cr2meta_ldexp_scalar_exact(as.numeric(vw_dd$lo[1L, 1L]), -tot_p_exp)
    )

    if (!is.finite(var_work_norm) || var_work_norm <= 0.0 ||
        !is.finite(tr_P_norm) || tr_P_norm <= 0.0 ||
        !is.finite(tr_P2_norm) || tr_P2_norm <= 0.0 ||
        abs(tr_P_norm - var_work_norm) > CR2META_ESTIMABILITY_REL_TOL * var_work_norm) {
      return(list(
        estimable = FALSE,
        non_estimable_reason = "rank_deficient_cluster_subspace",
        estimate = est,
        se_cr2 = NaN,
        t_stat = NaN,
        df_satt = NaN,
        p_value = NaN,
        ci_lower = NaN,
        ci_upper = NaN,
        small_df_warning = NA
      ))
    }

    df_satt <- (tr_P_norm * tr_P_norm) / tr_P2_norm
    u_raw <- numeric(n_clusters)
    noise_raw <- numeric(n_clusters)
    eps_106 <- 2.0^-104
    for (j in seq_len(n_clusters)) {
      lj_d <- l_unit_dd[[j]]
      ej_d <- e_dd_list[[j]]
      uj_dd <- .cr2meta_dd_matmul(lj_d$hi, lj_d$lo, matrix(ej_d$hi, ncol = 1L), matrix(ej_d$lo, ncol = 1L))
      u_raw[j] <- as.numeric(uj_dd$hi[1L, 1L] + uj_dd$lo[1L, 1L])
      yp_j <- if (!is.null(y_perp_list)) y_perp_list[[j]] else e_blocks[[j]]
      amp_j <- sum(abs(l_unit_list[[j]]) * (abs(e_blocks[[j]]) + abs(yp_j) + abs(y_blocks[[j]])))
      noise_raw[j] <- 1024.0 * eps_106 * amp_j
    }
    sc_u <- .cr2meta_eval_scaled_score_se(u_raw, noise_raw)
    is_zero_score <- sc_u$is_zero
    se_unit_scaled <- sc_u$se_scaled
    u_shift <- sc_u$u_shift
  } else {
    est_eq <- sum(c_pre * beta)
    est <- if (pre_exp_c == 0L) est_eq else .cr2meta_ldexp_scalar_exact(est_eq, pre_exp_c)
    est_exp <- if (est_eq != 0.0) .cr2meta_frexp_exp(abs(est_eq)) else -1075L
    rhs_exp <- if (rhs_f != 0.0) as.integer(.cr2meta_frexp_exp(abs(rhs_f)) - pre_exp_c) else -1075L
    max_diff_exp <- max(est_exp, rhs_exp)
    if (max_diff_exp > 400L) {
      diff_scale_exp <- as.integer(max_diff_exp - 256L)
      diff_eq <- .cr2meta_ldexp(est_eq, -diff_scale_exp) - .cr2meta_ldexp(rhs_f, as.integer(-pre_exp_c - diff_scale_exp))
    } else {
      rhs_eq <- if (pre_exp_c == 0L) rhs_f else .cr2meta_ldexp(rhs_f, -pre_exp_c)
      diff_eq <- est_eq - rhs_eq
    }
    c_scale_eq <- max(abs(c_pre))
    exp_c <- .cr2meta_frexp_exp(c_scale_eq)
    c_unit <- .cr2meta_ldexp(c_pre, -exp_c)
    var_work_raw <- as.numeric(t(c_unit) %*% vcov_model %*% c_unit)
    sc_p_fb <- .cr2meta_p_matrix_single_scaled(
      c_unit, M_bread, K_phi, X_blocks, W_blocks, Phi_half_blocks, A_blocks, h_blocks, G_score_own_blocks
    )
    P_norm <- sc_p_fb$P_norm
    tot_p_exp <- sc_p_fb$tot_p_exp
    tr_P_norm <- sum(diag(P_norm))
    tr_P2_norm <- sum(P_norm * P_norm)
    var_work_norm <- .cr2meta_ldexp_scalar_exact(var_work_raw, -tot_p_exp)
    if (!is.finite(var_work_norm) || var_work_norm <= 0.0 ||
        !is.finite(tr_P_norm) || tr_P_norm <= 0.0 ||
        !is.finite(tr_P2_norm) || tr_P2_norm <= 0.0 ||
        abs(tr_P_norm - var_work_norm) > CR2META_ESTIMABILITY_REL_TOL * var_work_norm) {
      return(list(
        estimable = FALSE,
        non_estimable_reason = "rank_deficient_cluster_subspace",
        estimate = est,
        se_cr2 = NaN,
        t_stat = NaN,
        df_satt = NaN,
        p_value = NaN,
        ci_lower = NaN,
        ci_upper = NaN,
        small_df_warning = NA
      ))
    }
    df_satt <- (tr_P_norm * tr_P_norm) / tr_P2_norm
    cM_unit <- matrix(c_unit, nrow = 1L) %*% M_bread
    l_unit_list <- lapply(seq_len(n_clusters), function(j) {
      as.numeric(((cM_unit %*% t(X_blocks[[j]])) %*% W_blocks[[j]]) %*% A_blocks[[j]])
    })
    u_raw_fb <- vapply(seq_len(n_clusters), function(j) sum(l_unit_list[[j]] * e_blocks[[j]]), numeric(1L))
    noise_raw_fb <- vapply(seq_len(n_clusters), function(j) {
      CR2META_SCORE_NOISE_MULT * sum(abs(l_unit_list[[j]]) * (abs(e_blocks[[j]]) + abs(y_refs[[j]])))
    }, numeric(1L))
    sc_u_fb <- .cr2meta_eval_scaled_score_se(u_raw_fb, noise_raw_fb)
    is_zero_score <- sc_u_fb$is_zero
    se_unit_scaled <- sc_u_fb$se_scaled
    u_shift <- sc_u_fb$u_shift
  }

  tot_exp_c <- as.integer(pre_exp_c + exp_c)
  rem_p_exp <- as.integer(tot_p_exp %% 2L)
  half_p_exp <- as.integer((tot_p_exp - rem_p_exp) %/% 2L)
  rt_work_norm <- sqrt(.cr2meta_ldexp_scalar_exact(var_work_norm, rem_p_exp))
  se_model_eq <- .cr2meta_ldexp_scalar_exact(rt_work_norm, as.integer(exp_c + half_p_exp))
  se_model_c <- .cr2meta_ldexp_scalar_exact(rt_work_norm, as.integer(tot_exp_c + half_p_exp))
  se_unit <- if (is_zero_score) 0.0 else .cr2meta_ldexp_scalar_exact(se_unit_scaled, u_shift)
  se_cr2_eq <- if (is_zero_score) 0.0 else .cr2meta_ldexp_scalar_exact(se_unit_scaled, as.integer(u_shift + exp_c))
  se_cr2 <- if (is_zero_score) 0.0 else .cr2meta_ldexp_scalar_exact(se_unit_scaled, as.integer(u_shift + tot_exp_c))

  # ISS-63: Withhold unconditional contrast inference when estimate, working-model SE, CR2 SE,
  # or Satterthwaite df vary across feasible allocations along an unfixed flat heterogeneity ridge
  comp_fits <- if (!is.null(reparam_cache)) reparam_cache$ridge_companion_fits else NULL
  if (!is.null(comp_fits) && length(comp_fits) > 0L) {
    for (comp_fit in comp_fits) {
      comp_inf <- .cr2meta_eval_single_contrast(
        c_vec = c_pre,
        rhs = 0.0,
        ci_level = ci_level,
        beta = comp_fit$beta,
        vcov_cr2 = comp_fit$vcov_cr2,
        vcov_model = comp_fit$vcov_model,
        M_bread = comp_fit$M_bread,
        K_phi = comp_fit$K_phi,
        X_blocks = comp_fit$X_blocks,
        y_blocks = comp_fit$y_blocks,
        e_blocks = comp_fit$e_blocks,
        W_blocks = comp_fit$W_blocks,
        Phi_half_blocks = comp_fit$Phi_half_blocks,
        A_blocks = comp_fit$A_cr2_blocks,
        H_comp_blocks = comp_fit$H_comp_blocks,
        y_ref_blocks = comp_fit$y_ref_blocks,
        G_score_own_blocks = comp_fit$G_score_own_blocks,
        reparam_cache = comp_fit$reparam_cache,
        skip_col_equil = TRUE
      )
      comp_zero <- (!is.na(comp_inf$non_estimable_reason) && comp_inf$non_estimable_reason == "zero_cluster_score_variance")
      comp_bad_struct <- (!isTRUE(comp_inf$estimable)) && (!comp_zero)
      comp_se <- if (comp_zero) 0.0 else comp_inf$se_cr2
      comp_se_mod <- if (!is.null(comp_inf$se_model_c)) comp_inf$se_model_c else NaN
      comp_df <- comp_inf$df_satt
      max_se <- max(se_cr2_eq, if (is.finite(comp_se)) comp_se else 0.0)
      max_se_mod <- max(se_model_eq, if (is.finite(comp_se_mod)) comp_se_mod else 0.0, 1e-300)
      est_tol <- 1e-10 * max(1.0, abs(est_eq), abs(comp_inf$estimate), max_se, na.rm = TRUE)
      se_tol <- 1e-10 * max(max_se, 1e-300)
      df_tol <- 1e-9 * max(1.0, df_satt)
      if (comp_bad_struct ||
          !is.finite(comp_se_mod) || abs(comp_se_mod - se_model_eq) > 1e-10 * max_se_mod ||
          !identical(comp_zero, is_zero_score) ||
          !is.finite(comp_inf$estimate) || abs(comp_inf$estimate - est_eq) > est_tol ||
          (!is_zero_score && (!is.finite(comp_se) || abs(comp_se - se_cr2_eq) > se_tol)) ||
          !is.finite(comp_df) || abs(comp_df - df_satt) > df_tol) {
        return(list(
          estimable = FALSE,
          non_estimable_reason = "allocation_dependent_on_heterogeneity_ridge",
          estimate = est,
          se_model_c = se_model_c,
          se_cr2 = NaN,
          t_stat = NaN,
          df_satt = NaN,
          p_value = NaN,
          ci_lower = NaN,
          ci_upper = NaN,
          small_df_warning = NA
        ))
      }
    }
  }

  if (is_zero_score) {
    return(list(
      estimable = FALSE,
      non_estimable_reason = "zero_cluster_score_variance",
      estimate = est,
      se_model_c = se_model_c,
      se_cr2 = 0.0,
      t_stat = NaN,
      df_satt = df_satt,
      p_value = NaN,
      ci_lower = NaN,
      ci_upper = NaN,
      small_df_warning = NA
    ))
  }

  if (u_shift == 0L) {
    diff_unit_s <- .cr2meta_ldexp(diff_eq, -exp_c)
    t_scaled <- diff_unit_s / se_unit
    if (diff_scale_exp == 0L) {
      t_stat <- t_scaled
      p_val <- .cr2meta_student_t_two_sided_pval(abs(t_stat), df_satt)
      log_t_abs <- if (t_stat != 0.0) log(abs(t_stat)) else -Inf
    } else {
      t_stat <- .cr2meta_ldexp(t_scaled, diff_scale_exp)
      if (t_scaled == 0.0) {
        p_val <- 1.0
        log_t_abs <- -Inf
      } else {
        log_t_abs <- log(abs(t_scaled)) + as.numeric(diff_scale_exp) * log(2.0)
        p_val <- .cr2meta_betainc_from_log_ratio(0.5 * df_satt, 0.5, log(df_satt) - 2.0 * log_t_abs)
      }
    }
    t_crit <- .cr2meta_t_crit_level(ci_level, df_satt)
    est_unit_out <- .cr2meta_ldexp_scalar_exact(est_eq, -exp_c)
    se_unit_out <- se_unit
    tot_exp_out <- tot_exp_c
    half_w_unit <- t_crit * se_unit
    ci_low <- if (is.finite(t_crit)) .cr2meta_ldexp_scalar_exact(est_unit_out - half_w_unit, tot_exp_c) else NaN
    ci_high <- if (is.finite(t_crit)) .cr2meta_ldexp_scalar_exact(est_unit_out + half_w_unit, tot_exp_c) else NaN
  } else {
    if (diff_eq == 0.0) {
      t_stat <- 0.0
      p_val <- 1.0
      log_t_abs <- -Inf
    } else {
      de <- .cr2meta_frexp_exp(abs(diff_eq))
      dm <- .cr2meta_ldexp_scalar_exact(diff_eq, -de)
      t_mant <- dm / se_unit_scaled
      t_tot_exp <- as.integer(de - exp_c - u_shift + diff_scale_exp)
      t_stat <- .cr2meta_ldexp_scalar_exact(t_mant, t_tot_exp)
      log_t_abs <- log(abs(t_mant)) + as.numeric(t_tot_exp) * log(2.0)
      p_val <- .cr2meta_betainc_from_log_ratio(0.5 * df_satt, 0.5, log(df_satt) - 2.0 * log_t_abs)
    }
    t_crit <- .cr2meta_t_crit_level(ci_level, df_satt)
    e_est_u <- if (est_eq != 0.0) as.integer(.cr2meta_frexp_exp(abs(est_eq)) - exp_c) else -2000L
    e_se_u <- if (se_unit_scaled > 0.0) as.integer(.cr2meta_frexp_exp(se_unit_scaled) + u_shift) else -2000L
    ci_shift <- as.integer(max(e_est_u, e_se_u))
    est_unit_out <- .cr2meta_ldexp_scalar_exact(est_eq, as.integer(-exp_c - ci_shift))
    se_unit_out <- .cr2meta_ldexp_scalar_exact(se_unit_scaled, as.integer(u_shift - ci_shift))
    tot_exp_out <- as.integer(tot_exp_c + ci_shift)
    ci_low <- if (is.finite(t_crit)) .cr2meta_ldexp_scalar_exact(est_unit_out - t_crit * se_unit_out, tot_exp_out) else NaN
    ci_high <- if (is.finite(t_crit)) .cr2meta_ldexp_scalar_exact(est_unit_out + t_crit * se_unit_out, tot_exp_out) else NaN
  }
  if (!is.finite(t_crit) || !is.finite(ci_low) || !is.finite(ci_high)) {
    return(list(
      estimable = FALSE,
      non_estimable_reason = "numerical_interval_overflow",
      estimate = est,
      se_model_c = se_model_c,
      se_cr2 = se_cr2,
      t_stat = t_stat,
      log_t_abs = log_t_abs,
      df_satt = df_satt,
      p_value = p_val,
      ci_lower = NaN,
      ci_upper = NaN,
      small_df_warning = (df_satt < CR2META_DF_WARN_THRESH)
    ))
  }

  list(
    estimable = TRUE,
    non_estimable_reason = NA_character_,
    estimate = est,
    se_model_c = se_model_c,
    se_cr2 = se_cr2,
    est_unit = est_unit_out,
    se_unit = se_unit_out,
    tot_exp_c = tot_exp_out,
    t_stat = t_stat,
    log_t_abs = log_t_abs,
    df_satt = df_satt,
    p_value = p_val,
    ci_lower = ci_low,
    ci_upper = ci_high,
    small_df_warning = (df_satt < CR2META_DF_WARN_THRESH)
  )
}

cr2meta_fit <- function(
  y,
  v = NULL,
  cluster,
  X = NULL,
  model = "CHE",
  rho = 0.6,
  add_intercept = FALSE,
  coef_names = NULL,
  sigma_list = NULL,
  weights_list = NULL,
  tau2_fixed = NULL,
  omega2_fixed = NULL,
  ci_level = 0.95,
  reml_max_iter = 150L,
  reml_tol = 1e-13,
  reml_grad_tol = 1e-10
) {
  if (!is.character(model) || length(model) != 1L) {
    stop("Working model 'model' must be a single character string.")
  }
  model_upper <- toupper(trimws(model))
  if (!(model_upper %in% c("CHE", "CE", "HE"))) {
    stop(sprintf("Unsupported working model '%s'; choose 'CHE', 'CE', or 'HE'.", model))
  }
  ci_level_val <- .cr2meta_validate_ci_level(ci_level, "ci_level")
  has_custom_sigma <- !is.null(sigma_list)
  if (is.null(rho) || (length(rho) == 1L && is.na(rho) && !is.nan(rho))) {
    if (!has_custom_sigma && model_upper != "HE") {
      stop("Working correlation 'rho' cannot be NULL/NA unless explicit 'sigma_list' is supplied or model = 'HE'.")
    }
    requested_rho <- NA_real_
    rho_for_partition <- 0.0
  } else {
    if (is.logical(rho) || !is.numeric(rho) || length(rho) != 1L || !is.finite(rho)) {
      stop("Working correlation 'rho' must be a finite numeric scalar.")
    }
    rho_float <- as.numeric(rho)
    if (!(rho_float > -1.0 && rho_float < 1.0)) {
      stop(sprintf("Working correlation 'rho'=%g must satisfy -1 < rho < 1.", rho_float))
    }
    requested_rho <- rho_float
    rho_for_partition <- if (model_upper == "HE") 0.0 else rho_float
  }

  t_fix <- .cr2meta_validate_fixed_var(tau2_fixed, "tau2_fixed")
  w_fix <- .cr2meta_validate_fixed_var(omega2_fixed, "omega2_fixed")
  if (model_upper == "CE" && !is.null(w_fix) && w_fix > 0.0) {
    stop("Correlated Effects ('CE') fixes omega^2 = 0; positive 'omega2_fixed' is unsupported.")
  }

  # ISS-43 & ISS-47: HE enforces rho = 0; CHE/CE with explicit sigma_list report rho = NA_real_
  reported_rho <- if (model_upper == "HE") {
    0.0
  } else if (has_custom_sigma) {
    NA_real_
  } else {
    requested_rho
  }

  part <- .cr2meta_partition_clusters(
    y = y,
    v = v,
    cluster = cluster,
    X = X,
    add_intercept = add_intercept,
    coef_names = coef_names,
    rho = rho_for_partition,
    sigma_list = sigma_list,
    model_upper = model_upper
  )
  blocks <- part$blocks
  X_full <- part$X_full
  names_out <- part$coef_names

  n_obs <- nrow(X_full)
  n_params <- ncol(X_full)
  n_clusters <- length(blocks)

  reml_loglik <- NULL
  converged <- TRUE
  reml_iters <- 0L
  reml_proj_score <- NULL
  reml_raw_score <- NULL
  reml_gtol_out <- NULL

  if (model_upper == "CHE") {
    reml_res <- cr2meta_estimate_che_reml(
      blocks = blocks,
      max_iter = reml_max_iter,
      tol = reml_tol,
      grad_tol = reml_grad_tol,
      tau2_fixed = t_fix,
      omega2_fixed = w_fix
    )
    tau2 <- reml_res$tau2
    omega2 <- reml_res$omega2
    reml_loglik <- reml_res$reml_loglik
    converged <- reml_res$converged
    reml_iters <- reml_res$iterations
    reml_proj_score <- reml_res$max_projected_score
    reml_raw_score <- reml_res$raw_projected_score
    reml_gtol_out <- as.numeric(reml_grad_tol)
  } else if (model_upper == "CE") {
    tau2 <- if (!is.null(t_fix)) t_fix else cr2meta_estimate_ce_mom(blocks, n_params)
    omega2 <- 0.0
  } else {
    he_res <- cr2meta_estimate_he_mom(
      blocks = blocks,
      n_obs = n_obs,
      n_params = n_params,
      tau2_fixed = t_fix,
      omega2_fixed = w_fix
    )
    tau2 <- he_res$tau2
    omega2 <- he_res$omega2
  }

  if (!is.null(weights_list) && length(weights_list) != n_clusters) {
    stop("Length of 'weights_list' must equal number of clusters J.")
  }

  Phi_blocks <- vector("list", n_clusters)
  Phi_dd_blocks <- vector("list", n_clusters)
  Phi_spectrum_dd_blocks <- vector("list", n_clusters)
  Phi_half_blocks <- vector("list", n_clusters)
  Phi_inv_half_blocks <- vector("list", n_clusters)
  Ph_dd_blocks <- vector("list", n_clusters)
  W_blocks <- vector("list", n_clusters)
  W_dd_blocks <- vector("list", n_clusters)
  W_roots_dd <- vector("list", n_clusters)
  X_blocks <- vector("list", n_clusters)
  y_blocks <- vector("list", n_clusters)

  for (j in seq_len(n_clusters)) {
    blk <- blocks[[j]]
    m_j <- blk$m_j
    if (model_upper == "HE") {
      base_sig_j <- diag(blk$v_j, nrow = m_j, ncol = m_j)
      w_comp_j <- omega2
      v_j_arg <- NULL
      rho_arg <- NULL
    } else if (model_upper == "CE") {
      base_sig_j <- blk$Sigma_j
      w_comp_j <- 0.0
      v_j_arg <- if (!is.null(blk$rho_sampling)) blk$v_j else NULL
      rho_arg <- blk$rho_sampling
    } else {
      base_sig_j <- blk$Sigma_j
      w_comp_j <- omega2
      v_j_arg <- if (!is.null(blk$rho_sampling)) blk$v_j else NULL
      rho_arg <- blk$rho_sampling
    }
    cov_dd_j <- .cr2meta_dd_cov_block_roots(base_sig_j, w_comp_j, tau2, v_j = v_j_arg, rho_val = rho_arg)
    phi_dd_j <- cov_dd_j$Phi_dd
    sp_phi <- cov_dd_j$spectrum
    Phi_j <- phi_dd_j$hi + phi_dd_j$lo
    Phi_j <- 0.5 * (Phi_j + t(Phi_j))
    ph_f64 <- sp_phi$half$hi + sp_phi$half$lo
    ph_f64 <- 0.5 * (ph_f64 + t(ph_f64))
    pih_f64 <- sp_phi$inv_half$hi + sp_phi$inv_half$lo
    pih_f64 <- 0.5 * (pih_f64 + t(pih_f64))

    Phi_dd_blocks[[j]] <- phi_dd_j
    Phi_spectrum_dd_blocks[[j]] <- sp_phi
    Ph_dd_blocks[[j]] <- sp_phi$half

    if (!is.null(weights_list)) {
      W_j <- .cr2meta_validate_spd_matrix(
        weights_list[[j]], m_j, sprintf("Custom weight W_j for cluster '%s'", blk$cluster_id)
      )
      W_dd_j <- list(hi = W_j, lo = matrix(0.0, nrow = m_j, ncol = m_j))
      sp_w <- .cr2meta_dd_spd_roots_and_spectrum(W_j)
      W_roots_dd[[j]] <- list(half = sp_w$half, inv_half = sp_w$inv_half)
    } else if (model_upper == "CE") {
      v_bar <- mean(blk$v_j)
      eye_m <- diag(m_j)
      denom_ce <- as.numeric(m_j) * (v_bar + tau2)
      w_sc <- .cr2meta_dd_div(1.0, 0.0, denom_ce, 0.0)
      wh_sc <- .cr2meta_dd_sqrt_scalar(w_sc$hi, w_sc$lo)
      wih_sc <- .cr2meta_dd_sqrt_scalar(denom_ce, 0.0)
      W_j <- (w_sc$hi + w_sc$lo) * eye_m
      W_dd_j <- list(hi = w_sc$hi * eye_m, lo = w_sc$lo * eye_m)
      W_roots_dd[[j]] <- list(
        half = list(hi = wh_sc$hi * eye_m, lo = wh_sc$lo * eye_m),
        inv_half = list(hi = wih_sc$hi * eye_m, lo = wih_sc$lo * eye_m)
      )
    } else {
      pih_sq <- .cr2meta_dd_matmul(sp_phi$inv_half$hi, sp_phi$inv_half$lo, sp_phi$inv_half$hi, sp_phi$inv_half$lo)
      W_dd_j <- .cr2meta_dd_sym(pih_sq$hi, pih_sq$lo)
      W_j <- W_dd_j$hi + W_dd_j$lo
      W_j <- 0.5 * (W_j + t(W_j))
      if (any(!is.finite(W_j))) {
        stop(sprintf("Working precision matrix W_j for cluster '%s' overflowed IEEE-754 binary64.", blk$cluster_id))
      }
      W_roots_dd[[j]] <- list(half = sp_phi$inv_half, inv_half = sp_phi$half)
    }

    Phi_blocks[[j]] <- Phi_j
    Phi_half_blocks[[j]] <- ph_f64
    Phi_inv_half_blocks[[j]] <- pih_f64
    W_blocks[[j]] <- W_j
    W_dd_blocks[[j]] <- W_dd_j
    X_blocks[[j]] <- blk$X_j
    y_blocks[[j]] <- blk$y_j
  }

  gls <- .cr2meta_compute_gls_and_projectors(X_blocks, y_blocks, W_blocks, W_roots_dd = W_roots_dd)
  M_bread <- gls$M_bread
  M_tilde_dd <- gls$M_tilde_dd
  M_tilde_f64 <- gls$M_tilde_f64
  beta <- gls$beta
  names(beta) <- names_out
  gamma_hat_dd <- gls$gamma_hat_dd
  e_blocks <- gls$e_blocks
  e_dd_blocks <- gls$e_dd_blocks
  H_comp_blocks <- gls$H_comp_blocks
  y_ref_blocks <- gls$y_ref_blocks
  y_perp_blocks <- gls$y_perp_blocks
  dd_cache <- gls$dd_cache
  qr_x <- gls$qr
  Q_blocks_dd <- qr_x$Q_blocks_dd
  Q_f64_blocks <- qr_x$Q_f64_blocks
  R_dd <- qr_x$R_dd
  R_inv_dd <- qr_x$R_inv_dd
  col_scale_exp <- if (!is.null(qr_x$col_scale_exp)) as.integer(qr_x$col_scale_exp) else integer(n_params)
  has_col_scale <- any(col_scale_exp != 0L)

  id_flags <- .cr2meta_varcomp_identifiability(Q_blocks_dd, model_upper, t_fix, w_fix)

  ft_dd_list <- vector("list", n_clusters)
  for (k in seq_len(n_clusters)) {
    Qd_k <- Q_blocks_dd[[k]]
    Wd_k <- W_dd_blocks[[k]]
    Ph_k <- Ph_dd_blocks[[k]]
    qw_dd <- .cr2meta_dd_matmul(t(Qd_k$hi), t(Qd_k$lo), Wd_k$hi, Wd_k$lo)
    f_dd <- .cr2meta_dd_matmul(qw_dd$hi, qw_dd$lo, Ph_k$hi, Ph_k$lo)
    ft_dd_list[[k]] <- f_dd
  }
  ft_norms <- .cr2meta_common_scaled_sq_norms(lapply(ft_dd_list, function(fd) fd$hi))
  f_order <- order(ft_norms, seq_len(n_clusters))
  Kt_h <- matrix(0.0, nrow = n_params, ncol = n_params)
  Kt_l <- matrix(0.0, nrow = n_params, ncol = n_params)
  for (k in f_order) {
    Fk <- ft_dd_list[[k]]
    cp_f <- .cr2meta_dd_matmul(Fk$hi, Fk$lo, t(Fk$hi), t(Fk$lo))
    sm_k <- .cr2meta_dd_add(Kt_h, Kt_l, cp_f$hi, cp_f$lo)
    Kt_h <- sm_k$hi
    Kt_l <- sm_k$lo
  }
  Kt_dd <- .cr2meta_dd_sym(Kt_h, Kt_l)
  K_tilde_f64 <- Kt_dd$hi + Kt_dd$lo
  K_tilde_f64 <- 0.5 * (K_tilde_f64 + t(K_tilde_f64))

  mk1 <- .cr2meta_dd_matmul(M_tilde_dd$hi, M_tilde_dd$lo, Kt_dd$hi, Kt_dd$lo)
  mk2 <- .cr2meta_dd_matmul(mk1$hi, mk1$lo, M_tilde_dd$hi, M_tilde_dd$lo)
  Vmod_tilde_dd <- .cr2meta_dd_sym(mk2$hi, mk2$lo)
  vcov_model_tilde_f64 <- Vmod_tilde_dd$hi + Vmod_tilde_dd$lo
  vcov_model_tilde_f64 <- 0.5 * (vcov_model_tilde_f64 + t(vcov_model_tilde_f64))

  rk1 <- .cr2meta_dd_matmul(t(R_dd$hi), t(R_dd$lo), Kt_dd$hi, Kt_dd$lo)
  rk2 <- .cr2meta_dd_matmul(rk1$hi, rk1$lo, R_dd$hi, R_dd$lo)
  K_eq_dd <- .cr2meta_dd_sym(rk2$hi, rk2$lo)
  K_eq_f64 <- K_eq_dd$hi + K_eq_dd$lo
  K_eq_f64 <- 0.5 * (K_eq_f64 + t(K_eq_f64))
  K_phi <- if (!has_col_scale) K_eq_f64 else .cr2meta_ldexp_mat_outer_exact(K_eq_f64, col_scale_exp, col_scale_exp)

  rv1 <- .cr2meta_dd_matmul(R_inv_dd$hi, R_inv_dd$lo, Vmod_tilde_dd$hi, Vmod_tilde_dd$lo)
  rv2 <- .cr2meta_dd_matmul(rv1$hi, rv1$lo, t(R_inv_dd$hi), t(R_inv_dd$lo))
  Vmod_eq_dd <- .cr2meta_dd_sym(rv2$hi, rv2$lo)
  Vmod_eq_f64 <- Vmod_eq_dd$hi + Vmod_eq_dd$lo
  Vmod_eq_f64 <- 0.5 * (Vmod_eq_f64 + t(Vmod_eq_f64))
  vcov_model <- if (!has_col_scale) Vmod_eq_f64 else .cr2meta_ldexp_mat_outer_exact(Vmod_eq_f64, -col_scale_exp, -col_scale_exp)

  cr2_adj <- .cr2meta_compute_cr2_whitened(
    X_blocks = X_blocks,
    W_blocks = W_blocks,
    Phi_blocks = Phi_blocks,
    Phi_half_blocks = Phi_half_blocks,
    Phi_inv_half_blocks = Phi_inv_half_blocks,
    M_bread = M_bread,
    H_comp_blocks = H_comp_blocks,
    dd_cache = dd_cache,
    Q_blocks_dd = Q_blocks_dd,
    W_dd_blocks = W_dd_blocks,
    Phi_dd_blocks = Phi_dd_blocks,
    Phi_spectrum_dd_blocks = Phi_spectrum_dd_blocks,
    R_dd = R_dd,
    col_scale_exp = col_scale_exp
  )
  B_blocks <- cr2_adj$B_blocks
  A_cr2_blocks <- cr2_adj$A_blocks
  A_cr2_dd_blocks <- cr2_adj$A_dd_blocks
  cluster_ranks <- cr2_adj$ranks
  cluster_structural_ranks <- cr2_adj$structural_ranks
  G_score_own_blocks <- cr2_adj$G_score_own_blocks
  G_tilde_score_own_dd_blocks <- cr2_adj$G_tilde_score_own_dd_blocks

  s0_dd_list <- vector("list", n_clusters)
  s2_dd_list <- vector("list", n_clusters)
  s0_f_list <- vector("list", n_clusters)
  s2_f_list <- vector("list", n_clusters)
  for (j in seq_len(n_clusters)) {
    Qd_j <- Q_blocks_dd[[j]]
    Wd_j <- W_dd_blocks[[j]]
    Ad_j <- A_cr2_dd_blocks[[j]]
    ej_d <- e_dd_blocks[[j]]
    we0 <- .cr2meta_dd_matmul(Wd_j$hi, Wd_j$lo, matrix(ej_d$hi, ncol = 1L), matrix(ej_d$lo, ncol = 1L))
    s0_dd <- .cr2meta_dd_matmul(t(Qd_j$hi), t(Qd_j$lo), we0$hi, we0$lo)
    s0_dd_list[[j]] <- s0_dd
    s0_f_list[[j]] <- as.numeric(s0_dd$hi + s0_dd$lo)

    ae <- .cr2meta_dd_matmul(Ad_j$hi, Ad_j$lo, matrix(ej_d$hi, ncol = 1L), matrix(ej_d$lo, ncol = 1L))
    wae <- .cr2meta_dd_matmul(Wd_j$hi, Wd_j$lo, ae$hi, ae$lo)
    s2_dd <- .cr2meta_dd_matmul(t(Qd_j$hi), t(Qd_j$lo), wae$hi, wae$lo)
    s2_dd_list[[j]] <- s2_dd
    s2_f_list[[j]] <- as.numeric(s2_dd$hi + s2_dd$lo)
  }
  s0_norms <- .cr2meta_common_scaled_sq_norms(s0_f_list)
  s2_norms <- .cr2meta_common_scaled_sq_norms(s2_f_list)
  s0_order <- order(s0_norms, seq_len(n_clusters))
  s2_order <- order(s2_norms, seq_len(n_clusters))

  meat0_h <- matrix(0.0, n_params, n_params)
  meat0_l <- matrix(0.0, n_params, n_params)
  for (k in s0_order) {
    s0k <- s0_dd_list[[k]]
    cp0 <- .cr2meta_dd_matmul(s0k$hi, s0k$lo, t(s0k$hi), t(s0k$lo))
    sm0 <- .cr2meta_dd_add(meat0_h, meat0_l, cp0$hi, cp0$lo)
    meat0_h <- sm0$hi
    meat0_l <- sm0$lo
  }
  meat2_h <- matrix(0.0, n_params, n_params)
  meat2_l <- matrix(0.0, n_params, n_params)
  for (k in s2_order) {
    s2k <- s2_dd_list[[k]]
    cp2 <- .cr2meta_dd_matmul(s2k$hi, s2k$lo, t(s2k$hi), t(s2k$lo))
    sm2 <- .cr2meta_dd_add(meat2_h, meat2_l, cp2$hi, cp2$lo)
    meat2_h <- sm2$hi
    meat2_l <- sm2$lo
  }

  v0_1 <- .cr2meta_dd_matmul(M_tilde_dd$hi, M_tilde_dd$lo, meat0_h, meat0_l)
  v0_2 <- .cr2meta_dd_matmul(v0_1$hi, v0_1$lo, M_tilde_dd$hi, M_tilde_dd$lo)
  Vcr0_tilde_dd <- .cr2meta_dd_sym(v0_2$hi, v0_2$lo)

  v2_1 <- .cr2meta_dd_matmul(M_tilde_dd$hi, M_tilde_dd$lo, meat2_h, meat2_l)
  v2_2 <- .cr2meta_dd_matmul(v2_1$hi, v2_1$lo, M_tilde_dd$hi, M_tilde_dd$lo)
  Vcr2_tilde_dd <- .cr2meta_dd_sym(v2_2$hi, v2_2$lo)
  vcov_cr2_tilde_f64 <- Vcr2_tilde_dd$hi + Vcr2_tilde_dd$lo
  vcov_cr2_tilde_f64 <- 0.5 * (vcov_cr2_tilde_f64 + t(vcov_cr2_tilde_f64))

  rv0_1 <- .cr2meta_dd_matmul(R_inv_dd$hi, R_inv_dd$lo, Vcr0_tilde_dd$hi, Vcr0_tilde_dd$lo)
  rv0_2 <- .cr2meta_dd_matmul(rv0_1$hi, rv0_1$lo, t(R_inv_dd$hi), t(R_inv_dd$lo))
  Vcr0_eq_dd <- .cr2meta_dd_sym(rv0_2$hi, rv0_2$lo)
  Vcr0_eq_f64 <- Vcr0_eq_dd$hi + Vcr0_eq_dd$lo
  Vcr0_eq_f64 <- 0.5 * (Vcr0_eq_f64 + t(Vcr0_eq_f64))

  scale_cr1 <- as.numeric(n_clusters) / as.numeric(n_clusters - 1L)
  cr1p_available <- (n_clusters > n_params)
  scale_cr1p <- if (cr1p_available) (as.numeric(n_clusters) / as.numeric(n_clusters - n_params)) else NaN
  scale_cr1s <- (as.numeric(n_clusters) * as.numeric(n_obs - 1L)) /
    (as.numeric(n_clusters - 1L) * as.numeric(n_obs - n_params))

  rv2_1 <- .cr2meta_dd_matmul(R_inv_dd$hi, R_inv_dd$lo, Vcr2_tilde_dd$hi, Vcr2_tilde_dd$lo)
  rv2_2 <- .cr2meta_dd_matmul(rv2_1$hi, rv2_1$lo, t(R_inv_dd$hi), t(R_inv_dd$lo))
  Vcr2_eq_dd <- .cr2meta_dd_sym(rv2_2$hi, rv2_2$lo)
  Vcr2_eq_f64 <- Vcr2_eq_dd$hi + Vcr2_eq_dd$lo
  Vcr2_eq_f64 <- 0.5 * (Vcr2_eq_f64 + t(Vcr2_eq_f64))

  if (!has_col_scale) {
    vcov_cr0 <- Vcr0_eq_f64
    vcov_cr1 <- scale_cr1 * vcov_cr0
    vcov_cr1p <- if (cr1p_available) (scale_cr1p * vcov_cr0) else matrix(NaN, nrow = n_params, ncol = n_params)
    vcov_cr1s <- scale_cr1s * vcov_cr0
    vcov_cr2 <- Vcr2_eq_f64
  } else {
    vcov_cr0 <- .cr2meta_ldexp_mat_outer_exact(Vcr0_eq_f64, -col_scale_exp, -col_scale_exp)
    vcov_cr1 <- .cr2meta_ldexp_mat_outer_exact(scale_cr1 * Vcr0_eq_f64, -col_scale_exp, -col_scale_exp)
    vcov_cr1p <- if (cr1p_available) {
      .cr2meta_ldexp_mat_outer_exact(scale_cr1p * Vcr0_eq_f64, -col_scale_exp, -col_scale_exp)
    } else {
      matrix(NaN, nrow = n_params, ncol = n_params)
    }
    vcov_cr1s <- .cr2meta_ldexp_mat_outer_exact(scale_cr1s * Vcr0_eq_f64, -col_scale_exp, -col_scale_exp)
    vcov_cr2 <- .cr2meta_ldexp_mat_outer_exact(Vcr2_eq_f64, -col_scale_exp, -col_scale_exp)
  }

  reparam_cache <- list(
    Q_blocks_dd = Q_blocks_dd,
    Q_f64_blocks = Q_f64_blocks,
    R_dd = R_dd,
    R_inv_dd = R_inv_dd,
    col_scale_exp = col_scale_exp,
    gamma_hat_dd = gamma_hat_dd,
    M_tilde_dd = M_tilde_dd,
    M_tilde_f64 = M_tilde_f64,
    K_tilde_dd = Kt_dd,
    K_tilde_f64 = K_tilde_f64,
    F_tilde_dd = ft_dd_list,
    Vmod_tilde_dd = Vmod_tilde_dd,
    vcov_model_tilde_f64 = vcov_model_tilde_f64,
    vcov_cr2_tilde_f64 = vcov_cr2_tilde_f64,
    G_tilde_score_own_dd_blocks = G_tilde_score_own_dd_blocks,
    Ph_f64_blocks = Phi_half_blocks,
    Ph_dd_blocks = Ph_dd_blocks,
    Phi_dd_blocks = Phi_dd_blocks,
    Phi_spectrum_dd_blocks = Phi_spectrum_dd_blocks,
    W_dd_blocks = W_dd_blocks,
    W_roots_dd = W_roots_dd,
    A_cr2_dd_blocks = A_cr2_dd_blocks,
    e_dd_blocks = e_dd_blocks,
    y_perp_blocks = y_perp_blocks,
    unfixed_collinear_ridge = isTRUE(
      (model_upper %in% c("CHE", "HE")) &&
        isTRUE(id_flags$d1_collinear_d2) &&
        isTRUE(id_flags$total_heterogeneity_identifiable) &&
        is.null(t_fix) &&
        is.null(w_fix) &&
        max(vapply(blocks, function(b) b$m_j, integer(1L))) > 1L &&
        (tau2 + omega2) > 0.0
    ),
    orig_v_grouped = if (!has_custom_sigma) unlist(lapply(blocks, function(b) b$v_j), use.names = FALSE) else NULL,
    orig_sigma_list = if (has_custom_sigma) lapply(blocks, function(b) b$Sigma_j) else NULL,
    orig_weights_list = if (!is.null(weights_list)) W_blocks else NULL,
    ridge_companion_fits = list()
  )

  # ISS-63: Build non-recursive fixed-variance companion fits spanning any unfixed flat heterogeneity ridge
  max_m_obs <- max(vapply(blocks, function(b) b$m_j, integer(1L)))
  companion_specs <- list()
  if ((model_upper %in% c("CHE", "HE")) &&
      isTRUE(id_flags$d1_collinear_d2) &&
      is.null(t_fix) &&
      is.null(w_fix) &&
      max_m_obs > 1L) {
    c_rat <- as.numeric(id_flags$c_ratio)
    gamma_ridge <- c_rat * tau2 + omega2
    if (c_rat > 0.0 && gamma_ridge > 0.0) {
      alt_t2 <- if (c_rat * tau2 >= 0.5 * gamma_ridge) 0.0 else (gamma_ridge / c_rat)
      alt_w2 <- max(0.0, gamma_ridge - c_rat * alt_t2)
      mid_t2 <- 0.5 * gamma_ridge / c_rat
      mid_w2 <- 0.5 * gamma_ridge
      companion_specs[[length(companion_specs) + 1L]] <- list(t2 = alt_t2, w2 = alt_w2)
      companion_specs[[length(companion_specs) + 1L]] <- list(t2 = mid_t2, w2 = mid_w2)
    }
  } else if (isTRUE(id_flags$d1_zero) && is.null(t_fix) && max_m_obs > 1L) {
    v_ray <- max(1e-6, .cr2meta_geometric_var_scale(blocks))
    if (model_upper == "CE") {
      companion_specs[[length(companion_specs) + 1L]] <- list(t2 = v_ray, w2 = NULL)
    } else {
      companion_specs[[length(companion_specs) + 1L]] <- list(t2 = v_ray, w2 = omega2)
    }
  }

  if (length(companion_specs) > 0L) {
    y_cat <- unlist(y_blocks, use.names = FALSE)
    X_cat <- do.call(rbind, X_blocks)
    cl_cat <- rep(
      vapply(blocks, function(b) b$cluster_id, character(1L)),
      times = vapply(blocks, function(b) b$m_j, integer(1L))
    )
    rho_comp <- if (has_custom_sigma) {
      if (is.na(requested_rho)) NULL else requested_rho
    } else {
      reported_rho
    }
    ridge_companions <- vector("list", length(companion_specs))
    for (idx_cs in seq_along(companion_specs)) {
      cs <- companion_specs[[idx_cs]]
      ridge_companions[[idx_cs]] <- cr2meta_fit(
        y = y_cat,
        v = reparam_cache$orig_v_grouped,
        cluster = cl_cat,
        X = X_cat,
        model = model_upper,
        rho = rho_comp,
        add_intercept = FALSE,
        coef_names = names_out,
        sigma_list = reparam_cache$orig_sigma_list,
        weights_list = reparam_cache$orig_weights_list,
        tau2_fixed = cs$t2,
        omega2_fixed = cs$w2,
        ci_level = ci_level_val
      )
    }
    reparam_cache$ridge_companion_fits <- ridge_companions
  }

  dimnames(vcov_cr2) <- list(names_out, names_out)
  dimnames(vcov_cr1) <- list(names_out, names_out)
  dimnames(vcov_cr1p) <- list(names_out, names_out)
  dimnames(vcov_cr0) <- list(names_out, names_out)
  dimnames(vcov_model) <- list(names_out, names_out)

  if (!has_col_scale) {
    se_cr1 <- sqrt(pmax(0.0, diag(vcov_cr1)))
    se_cr0 <- sqrt(pmax(0.0, diag(vcov_cr0)))
    se_model <- sqrt(pmax(0.0, diag(vcov_model)))
  } else {
    se_cr0_eq <- sqrt(pmax(0.0, diag(Vcr0_eq_f64)))
    se_cr0 <- .cr2meta_ldexp_vec_exact(se_cr0_eq, -col_scale_exp)
    se_cr1 <- .cr2meta_ldexp_vec_exact(sqrt(scale_cr1) * se_cr0_eq, -col_scale_exp)
    se_model <- .cr2meta_ldexp_vec_exact(sqrt(pmax(0.0, diag(Vmod_eq_f64))), -col_scale_exp)
    names(se_cr0) <- names_out
    names(se_cr1) <- names_out
    names(se_model) <- names_out
  }

  se_cr2 <- rep(NaN, n_params)
  t_cr2 <- rep(NaN, n_params)
  df_satt <- rep(NaN, n_params)
  p_cr2 <- rep(NaN, n_params)
  ci_lower_cr2 <- rep(NaN, n_params)
  ci_upper_cr2 <- rep(NaN, n_params)
  small_df_flags <- rep(NA, n_params)
  estimable <- logical(n_params)
  non_estimable_reasons <- rep(NA_character_, n_params)

  for (k in seq_len(n_params)) {
    c_vec <- numeric(n_params)
    c_vec[k] <- 1.0
    inf_k <- .cr2meta_eval_single_contrast(
      c_vec = c_vec,
      rhs = 0.0,
      ci_level = ci_level_val,
      beta = beta,
      vcov_cr2 = vcov_cr2,
      vcov_model = vcov_model,
      M_bread = M_bread,
      K_phi = K_phi,
      X_blocks = X_blocks,
      y_blocks = y_blocks,
      e_blocks = e_blocks,
      W_blocks = W_blocks,
      Phi_half_blocks = Phi_half_blocks,
      A_blocks = A_cr2_blocks,
      H_comp_blocks = H_comp_blocks,
      y_ref_blocks = y_ref_blocks,
      G_score_own_blocks = G_score_own_blocks,
      reparam_cache = reparam_cache
    )
    estimable[k] <- inf_k$estimable
    non_estimable_reasons[k] <- inf_k$non_estimable_reason
    se_cr2[k] <- inf_k$se_cr2
    t_cr2[k] <- inf_k$t_stat
    df_satt[k] <- inf_k$df_satt
    p_cr2[k] <- inf_k$p_value
    ci_lower_cr2[k] <- inf_k$ci_lower
    ci_upper_cr2[k] <- inf_k$ci_upper
    small_df_flags[k] <- inf_k$small_df_warning

    if (!is.na(inf_k$non_estimable_reason) && inf_k$non_estimable_reason == "zero_cluster_score_variance") {
      vcov_cr2[k, ] <- 0.0
      vcov_cr2[, k] <- 0.0
      vcov_cr0[k, ] <- 0.0
      vcov_cr0[, k] <- 0.0
      vcov_cr1[k, ] <- 0.0
      vcov_cr1[, k] <- 0.0
      vcov_cr1s[k, ] <- 0.0
      vcov_cr1s[, k] <- 0.0
      if (isTRUE(cr1p_available)) {
        vcov_cr1p[k, ] <- 0.0
        vcov_cr1p[, k] <- 0.0
      }
      se_cr0[k] <- 0.0
      se_cr1[k] <- 0.0
    }
  }

  res <- list(
    model = model_upper,
    beta = beta,
    coef_names = names_out,
    vcov_cr2 = vcov_cr2,
    vcov_cr1 = vcov_cr1,
    vcov_cr1p = vcov_cr1p,
    vcov_cr1s = vcov_cr1s,
    vcov_cr0 = vcov_cr0,
    vcov_model = vcov_model,
    se_cr2 = se_cr2,
    se_cr1 = se_cr1,
    se_cr0 = se_cr0,
    se_model = se_model,
    t_cr2 = t_cr2,
    df_satt = df_satt,
    p_cr2 = p_cr2,
    ci_lower_cr2 = ci_lower_cr2,
    ci_upper_cr2 = ci_upper_cr2,
    small_df_flags = small_df_flags,
    estimable = estimable,
    non_estimable_reasons = non_estimable_reasons,
    cr1p_available = cr1p_available,
    tau2 = tau2,
    omega2 = omega2,
    rho = reported_rho,
    custom_sigma = has_custom_sigma,
    requested_rho = requested_rho,
    tau2_identifiable = isTRUE(id_flags$tau2_identifiable),
    omega2_identifiable = isTRUE(id_flags$omega2_identifiable),
    total_heterogeneity_identifiable = isTRUE(id_flags$total_heterogeneity_identifiable),
    reml_loglik = reml_loglik,
    converged = converged,
    reml_iterations = reml_iters,
    reml_max_projected_score = reml_proj_score,
    reml_raw_projected_score = reml_raw_score,
    reml_grad_tol = reml_gtol_out,
    n_obs = n_obs,
    n_clusters = n_clusters,
    n_params = n_params,
    cluster_ids = vapply(blocks, function(b) b$cluster_id, character(1L)),
    cluster_sizes = vapply(blocks, function(b) b$m_j, integer(1L)),
    cluster_structural_ranks = cluster_structural_ranks,
    cluster_ranks = cluster_ranks,
    ci_level = ci_level_val,
    M_bread = M_bread,
    K_phi = K_phi,
    X_blocks = X_blocks,
    y_blocks = y_blocks,
    e_blocks = e_blocks,
    Phi_blocks = Phi_blocks,
    Phi_half_blocks = Phi_half_blocks,
    Phi_inv_half_blocks = Phi_inv_half_blocks,
    W_blocks = W_blocks,
    B_blocks = B_blocks,
    A_cr2_blocks = A_cr2_blocks,
    H_comp_blocks = H_comp_blocks,
    y_ref_blocks = y_ref_blocks,
    G_score_own_blocks = G_score_own_blocks,
    reparam_cache = reparam_cache
  )
  res$cr2_identity_diagnostics <- cr2meta_identity_diagnostics(res)
  class(res) <- "cr2meta"
  res
}

cr2meta_contrast <- function(fit, c_vec, rhs = 0.0, ci_level = NULL) {
  if (is.logical(c_vec) || !is.numeric(c_vec)) {
    stop("Contrast vector 'c_vec' must be numeric.")
  }
  c_arr <- as.numeric(c_vec)
  if (length(c_arr) != fit$n_params) {
    stop("Contrast vector length must match number of parameters p.")
  }
  if (any(!is.finite(c_arr))) {
    stop("Contrast vector 'c_vec' contains non-finite values.")
  }
  if (all(c_arr == 0.0)) {
    stop("Contrast vector 'c_vec' must be non-zero.")
  }
  if (is.logical(rhs) || !is.numeric(rhs) || length(rhs) != 1L || !is.finite(rhs)) {
    stop("Null hypothesis value 'rhs' must be a finite numeric scalar.")
  }
  level <- if (is.null(ci_level)) fit$ci_level else .cr2meta_validate_ci_level(ci_level, "ci_level")

  inf <- .cr2meta_eval_single_contrast(
    c_vec = c_arr,
    rhs = as.numeric(rhs),
    ci_level = level,
    beta = fit$beta,
    vcov_cr2 = fit$vcov_cr2,
    vcov_model = fit$vcov_model,
    M_bread = fit$M_bread,
    K_phi = fit$K_phi,
    X_blocks = fit$X_blocks,
    y_blocks = fit$y_blocks,
    e_blocks = fit$e_blocks,
    W_blocks = fit$W_blocks,
    Phi_half_blocks = fit$Phi_half_blocks,
    A_blocks = fit$A_cr2_blocks,
    H_comp_blocks = fit$H_comp_blocks,
    y_ref_blocks = fit$y_ref_blocks,
    G_score_own_blocks = fit$G_score_own_blocks,
    reparam_cache = fit$reparam_cache
  )

  list(
    contrast = c_arr,
    rhs = as.numeric(rhs),
    estimable = inf$estimable,
    non_estimable_reason = inf$non_estimable_reason,
    estimate = inf$estimate,
    se_cr2 = inf$se_cr2,
    t_stat = inf$t_stat,
    df_satt = inf$df_satt,
    p_value = inf$p_value,
    ci_lower = inf$ci_lower,
    ci_upper = inf$ci_upper,
    ci_level = level,
    small_df_warning = inf$small_df_warning
  )
}

cr2meta_wald_ahz <- function(fit, C_mat, d_vec = NULL) {
  if (is.logical(C_mat) || !is.numeric(C_mat)) {
    stop("Constraint matrix 'C_mat' must be numeric.")
  }
  if (is.null(dim(C_mat))) {
    C <- matrix(as.numeric(C_mat), nrow = 1L)
  } else {
    C <- as.matrix(C_mat)
    storage.mode(C) <- "double"
  }
  if (ncol(C) != fit$n_params) {
    stop("Constraint matrix 'C_mat' must have p columns.")
  }
  if (any(!is.finite(C))) {
    stop("Constraint matrix 'C_mat' contains non-finite values.")
  }
  q <- nrow(C)
  if (q < 1L) {
    stop("Constraint matrix 'C_mat' must have q >= 1 row.")
  }
  if (is.null(d_vec)) {
    d <- numeric(q)
  } else {
    if (is.logical(d_vec) || !is.numeric(d_vec) || length(d_vec) != q || any(!is.finite(d_vec))) {
      stop("Null vector 'd_vec' must be a finite numeric vector of length q.")
    }
    d <- as.numeric(d_vec)
  }

  row_max <- apply(abs(C), 1L, max)
  if (any(row_max == 0.0)) {
    stop("Constraint matrix 'C_mat' contains an identically zero row.")
  }

  core_res <- .cr2meta_eval_wald_ahz_core(fit, C, d)
  core_res$log_Q <- NULL
  core_res
}

.cr2meta_eval_wald_ahz_core <- function(fit, C, d) {
  q <- nrow(C)
  # ISS-02: Exact 1-row consistency (F = t^2, eta_AHZ = df_Satt, identical availability)
  if (q == 1L) {
    inf_1 <- .cr2meta_eval_single_contrast(
      c_vec = C[1L, ],
      rhs = d[1L],
      ci_level = fit$ci_level,
      beta = fit$beta,
      vcov_cr2 = fit$vcov_cr2,
      vcov_model = fit$vcov_model,
      M_bread = fit$M_bread,
      K_phi = fit$K_phi,
      X_blocks = fit$X_blocks,
      y_blocks = fit$y_blocks,
      e_blocks = fit$e_blocks,
      W_blocks = fit$W_blocks,
      Phi_half_blocks = fit$Phi_half_blocks,
      A_blocks = fit$A_cr2_blocks,
      H_comp_blocks = fit$H_comp_blocks,
      y_ref_blocks = fit$y_ref_blocks,
      G_score_own_blocks = fit$G_score_own_blocks,
      reparam_cache = fit$reparam_cache
    )
    df_1 <- inf_1$df_satt
    ci_only_overflow <- (!is.na(inf_1$non_estimable_reason) && inf_1$non_estimable_reason == "numerical_interval_overflow")
    if (!isTRUE(inf_1$estimable) && !ci_only_overflow) {
      return(list(
        q_num_df = 1L,
        estimable = FALSE,
        non_estimable_reason = inf_1$non_estimable_reason,
        Q_wald = NaN,
        F_stat = NaN,
        wishart_df = df_1,
        eta_ahz = df_1,
        p_value = NaN,
        small_df_warning = NA,
        log_Q = NaN
      ))
    }
    t_1 <- inf_1$t_stat
    log_t_1 <- if (!is.null(inf_1$log_t_abs)) inf_1$log_t_abs else (if (t_1 != 0.0) log(abs(t_1)) else -Inf)
    q_1 <- t_1 * t_1
    p_1 <- inf_1$p_value
    return(list(
      q_num_df = 1L,
      estimable = TRUE,
      non_estimable_reason = NA_character_,
      Q_wald = q_1,
      F_stat = q_1,
      wishart_df = df_1,
      eta_ahz = df_1,
      p_value = p_1,
      small_df_warning = (df_1 < CR2META_DF_WARN_THRESH),
      log_Q = 2.0 * log_t_1
    ))
  }

  raw_row_max <- apply(abs(C), 1L, max)
  if (any(raw_row_max == 0.0)) {
    stop("Constraint matrix 'C_mat' contains an identically zero row.")
  }
  raw_exps <- vapply(raw_row_max, .cr2meta_frexp_exp, integer(1L))
  C_row_eq <- .cr2meta_ldexp_rows(C, -raw_exps)
  rank_c_input <- .cr2meta_dd_pivoted_col_rank_blocks(list(t(C_row_eq)), rel_tol = 1e-25)
  if (rank_c_input < q) {
    stop(sprintf("Constraint matrix 'C_mat' must have full row rank q (rank=%d < q=%d).", rank_c_input, q))
  }

  col_sc_ahz <- if (!is.null(fit$reparam_cache)) fit$reparam_cache$col_scale_exp else NULL
  if (!is.null(col_sc_ahz) && any(as.integer(col_sc_ahz) != 0L)) {
    cs_ahz <- as.integer(col_sc_ahz)
    eff_exps <- integer(q)
    for (r_i in seq_len(q)) {
      nz_a <- which(C[r_i, ] != 0.0)
      eff_exps[r_i] <- max(vapply(nz_a, function(a) as.integer(.cr2meta_frexp_exp(abs(C[r_i, a])) - cs_ahz[a]), integer(1L)))
    }
    pre_exps <- ifelse(eff_exps < -400L | eff_exps > 400L, eff_exps, 0L)
    C_pre <- .cr2meta_ldexp_mat_outer_exact(C, -pre_exps, -cs_ahz)
  } else {
    pre_exps <- ifelse(raw_exps < -500L | raw_exps > 500L, raw_exps, 0L)
    C_pre <- if (any(pre_exps != 0L)) .cr2meta_ldexp_rows(C, -pre_exps) else C
  }
  diff_scale_exp <- 0L

  n_clusters <- fit$n_clusters
  n_params <- fit$n_params
  if (!is.null(fit$H_comp_blocks) && length(fit$H_comp_blocks) == n_clusters &&
      !is.null(fit$y_ref_blocks) && length(fit$y_ref_blocks) == n_clusters) {
    h_blocks <- fit$H_comp_blocks
  } else {
    gls_aux <- .cr2meta_compute_gls_and_projectors(fit$X_blocks, fit$y_blocks, fit$W_blocks)
    h_blocks <- gls_aux$H_comp_blocks
  }

  if (!is.null(fit$reparam_cache)) {
    rc <- fit$reparam_cache
    R_inv_dd <- rc$R_inv_dd
    gam_dd <- rc$gamma_hat_dd
    Ct_dd <- .cr2meta_dd_matmul(C_pre, matrix(0.0, q, n_params), R_inv_dd$hi, R_inv_dd$lo)
    cg_dd <- .cr2meta_dd_matmul(
      Ct_dd$hi,
      Ct_dd$lo,
      matrix(gam_dd$hi, ncol = 1L),
      matrix(gam_dd$lo, ncol = 1L)
    )
    cg_f <- as.numeric(cg_dd$hi + cg_dd$lo)
    max_diff_exp <- -1075L
    for (r_i in seq_len(q)) {
      if (cg_f[r_i] != 0.0) {
        max_diff_exp <- max(max_diff_exp, .cr2meta_frexp_exp(abs(cg_f[r_i])))
      }
      if (d[r_i] != 0.0) {
        max_diff_exp <- max(max_diff_exp, as.integer(.cr2meta_frexp_exp(abs(d[r_i])) - pre_exps[r_i]))
      }
    }
    if (max_diff_exp > 400L) {
      diff_scale_exp <- as.integer(max_diff_exp - 256L)
      cg_sh <- .cr2meta_ldexp(as.numeric(cg_dd$hi), -diff_scale_exp)
      cg_sl <- .cr2meta_ldexp(as.numeric(cg_dd$lo), -diff_scale_exp)
      d_pre_s <- .cr2meta_ldexp_vec(d, as.integer(-pre_exps - diff_scale_exp))
      raw_diff_dd <- .cr2meta_dd_sub(cg_sh, cg_sl, d_pre_s, numeric(q))
    } else {
      d_pre <- if (any(pre_exps != 0L)) .cr2meta_ldexp_vec(d, -pre_exps) else d
      raw_diff_dd <- .cr2meta_dd_sub(as.numeric(cg_dd$hi), as.numeric(cg_dd$lo), d_pre, numeric(q))
    }
    Vm_dd <- rc$Vmod_tilde_dd
    M_t <- rc$M_tilde_dd
    Q_dd_list <- rc$Q_blocks_dd
    F_dd_list <- rc$F_tilde_dd
    G_own_dd_list <- rc$G_tilde_score_own_dd_blocks
    e_dd_list <- rc$e_dd_blocks
    W_dd_list <- rc$W_dd_blocks
    A_dd_list <- rc$A_cr2_dd_blocks
    y_perp_list <- rc$y_perp_blocks
  } else {
    Ct_dd <- list(hi = C_pre, lo = matrix(0.0, q, n_params))
    cg_f <- as.numeric(C_pre %*% fit$beta)
    max_diff_exp <- -1075L
    for (r_i in seq_len(q)) {
      if (cg_f[r_i] != 0.0) {
        max_diff_exp <- max(max_diff_exp, .cr2meta_frexp_exp(abs(cg_f[r_i])))
      }
      if (d[r_i] != 0.0) {
        max_diff_exp <- max(max_diff_exp, as.integer(.cr2meta_frexp_exp(abs(d[r_i])) - pre_exps[r_i]))
      }
    }
    if (max_diff_exp > 400L) {
      diff_scale_exp <- as.integer(max_diff_exp - 256L)
      raw_diff_dd <- list(
        hi = .cr2meta_ldexp(cg_f, -diff_scale_exp) - .cr2meta_ldexp_vec(d, as.integer(-pre_exps - diff_scale_exp)),
        lo = numeric(q)
      )
    } else {
      d_pre <- if (any(pre_exps != 0L)) .cr2meta_ldexp_vec(d, -pre_exps) else d
      raw_diff_dd <- list(hi = cg_f - d_pre, lo = numeric(q))
    }
    Vm_dd <- list(hi = fit$vcov_model, lo = matrix(0.0, n_params, n_params))
    M_t <- list(hi = fit$M_bread, lo = matrix(0.0, n_params, n_params))
    Q_dd_list <- lapply(fit$X_blocks, function(Xj) list(hi = Xj, lo = matrix(0.0, nrow(Xj), ncol(Xj))))
    F_dd_list <- lapply(seq_len(n_clusters), function(k) {
      fk <- (t(fit$X_blocks[[k]]) %*% fit$W_blocks[[k]]) %*% fit$Phi_half_blocks[[k]]
      list(hi = fk, lo = matrix(0.0, nrow(fk), ncol(fk)))
    })
    G_own_dd_list <- if (!is.null(fit$G_score_own_blocks) && length(fit$G_score_own_blocks) == n_clusters) {
      lapply(fit$G_score_own_blocks, function(Gj) list(hi = Gj, lo = matrix(0.0, nrow(Gj), ncol(Gj))))
    } else {
      list()
    }
    e_dd_list <- lapply(fit$e_blocks, function(ej) list(hi = ej, lo = numeric(length(ej))))
    W_dd_list <- NULL
    A_dd_list <- NULL
    y_perp_list <- NULL
  }

  row_max_w <- apply(abs(Ct_dd$hi + Ct_dd$lo), 1L, max)
  if (any(row_max_w == 0.0)) {
    stop("Constraint matrix 'C_mat' contains an identically zero row.")
  }
  row_exps <- vapply(row_max_w, .cr2meta_frexp_exp, integer(1L))
  Cr_h <- .cr2meta_ldexp_rows(Ct_dd$hi, -row_exps)
  Cr_l <- .cr2meta_ldexp_rows(Ct_dd$lo, -row_exps)
  diff_rh <- .cr2meta_ldexp_vec(raw_diff_dd$hi, -row_exps)
  diff_rl <- .cr2meta_ldexp_vec(raw_diff_dd$lo, -row_exps)
  rn_r <- .cr2meta_renorm_dd_vec(diff_rh, diff_rl, diff_scale_exp)
  diff_rh <- rn_r$hi
  diff_rl <- rn_r$lo
  diff_scale_exp <- rn_r$scale_exp

  # ISS-05 + ISS-02 + ISS-73: 106-bit working-metric orthonormalization of C_row without squaring C_w
  vm_sp <- .cr2meta_dd_spd_roots_and_spectrum(Vm_dd$hi, Vm_dd$lo)
  Cw_dd <- .cr2meta_dd_matmul(Cr_h, Cr_l, vm_sp$half$hi, vm_sp$half$lo)
  cw_f <- Cw_dd$hi + Cw_dd$lo
  cw_row_max <- apply(abs(cw_f), 1L, max)
  if (any(cw_row_max == 0.0)) {
    return(list(
      q_num_df = as.integer(q),
      estimable = FALSE,
      non_estimable_reason = "unresolved_constraint_rank",
      Q_wald = NaN,
      F_stat = NaN,
      wishart_df = NaN,
      eta_ahz = NaN,
      p_value = NaN,
      small_df_warning = NA,
      log_Q = NaN
    ))
  }
  cw_exps <- vapply(cw_row_max, .cr2meta_frexp_exp, integer(1L))
  Cw_h <- .cr2meta_ldexp_rows(Cw_dd$hi, -cw_exps)
  Cw_l <- .cr2meta_ldexp_rows(Cw_dd$lo, -cw_exps)
  diff_wh <- .cr2meta_ldexp_vec(diff_rh, -cw_exps)
  diff_wl <- .cr2meta_ldexp_vec(diff_rl, -cw_exps)
  rn_w <- .cr2meta_renorm_dd_vec(diff_wh, diff_wl, diff_scale_exp)
  diff_wh <- rn_w$hi
  diff_wl <- rn_w$lo
  diff_scale_exp <- rn_w$scale_exp

  jac_c <- .cr2meta_dd_col_jacobi(t(Cw_h), t(Cw_l), max_sweeps = 40L)
  sc_f <- jac_c$sv_hi + jac_c$sv_lo
  if (length(sc_f) < q || sc_f[q] <= 1e-24 * sc_f[1L]) {
    return(list(
      q_num_df = as.integer(q),
      estimable = FALSE,
      non_estimable_reason = "unresolved_constraint_rank",
      Q_wald = NaN,
      F_stat = NaN,
      wishart_df = NaN,
      eta_ahz = NaN,
      p_value = NaN,
      small_df_warning = NA,
      log_Q = NaN
    ))
  }

  inv_sc_h <- numeric(q)
  inv_sc_l <- numeric(q)
  for (r_i in seq_len(q)) {
    iv_c <- .cr2meta_dd_div(1.0, 0.0, jac_c$sv_hi[r_i], jac_c$sv_lo[r_i])
    inv_sc_h[r_i] <- iv_c$hi
    inv_sc_l[r_i] <- iv_c$lo
  }
  UtCw <- .cr2meta_dd_matmul(t(jac_c$Jhi), t(jac_c$Jlo), Cw_h, Cw_l)
  isc_mh <- matrix(inv_sc_h, nrow = q, ncol = ncol(UtCw$hi))
  isc_ml <- matrix(inv_sc_l, nrow = q, ncol = ncol(UtCw$lo))
  Vsub_dd <- .cr2meta_dd_mul(UtCw$hi, UtCw$lo, isc_mh, isc_ml)
  Corth_dd <- .cr2meta_dd_matmul(Vsub_dd$hi, Vsub_dd$lo, vm_sp$inv_half$hi, vm_sp$inv_half$lo)
  Ut_diff <- .cr2meta_dd_matmul(
    t(jac_c$Jhi),
    t(jac_c$Jlo),
    matrix(diff_wh, ncol = 1L),
    matrix(diff_wl, ncol = 1L)
  )
  diff_orth_dd <- .cr2meta_dd_mul(as.numeric(Ut_diff$hi), as.numeric(Ut_diff$lo), inv_sc_h, inv_sc_l)
  rn_o <- .cr2meta_renorm_dd_vec(diff_orth_dd$hi, diff_orth_dd$lo, diff_scale_exp)
  diff_orth_dd <- list(hi = rn_o$hi, lo = rn_o$lo)
  diff_scale_exp <- rn_o$scale_exp

  CM_dd <- .cr2meta_dd_matmul(Corth_dd$hi, Corth_dd$lo, M_t$hi, M_t$lo)
  f_norms <- .cr2meta_common_scaled_sq_norms(lapply(F_dd_list, function(Fd) Fd$hi))
  k_order <- order(f_norms, seq_len(n_clusters))

  L_raw_dd <- vector("list", n_clusters)
  R_raw_dd <- vector("list", n_clusters)
  G_own_raw <- vector("list", n_clusters)

  use_g_own <- (length(G_own_dd_list) == n_clusters)
  for (j in seq_len(n_clusters)) {
    Qd_j <- Q_dd_list[[j]]
    Wd_j <- if (!is.null(W_dd_list)) {
      W_dd_list[[j]]
    } else {
      list(hi = fit$W_blocks[[j]], lo = matrix(0.0, nrow(fit$W_blocks[[j]]), ncol(fit$W_blocks[[j]])))
    }
    Phi_half_j <- fit$Phi_half_blocks[[j]]
    Ad_j <- if (!is.null(A_dd_list)) {
      A_dd_list[[j]]
    } else {
      list(hi = fit$A_cr2_blocks[[j]], lo = matrix(0.0, nrow(fit$A_cr2_blocks[[j]]), ncol(fit$A_cr2_blocks[[j]])))
    }
    H_comp_j <- h_blocks[[j]]

    cmq_dd <- .cr2meta_dd_matmul(CM_dd$hi, CM_dd$lo, t(Qd_j$hi), t(Qd_j$lo))
    cmqw_dd <- .cr2meta_dd_matmul(cmq_dd$hi, cmq_dd$lo, Wd_j$hi, Wd_j$lo)
    L_dd <- .cr2meta_dd_matmul(cmqw_dd$hi, cmqw_dd$lo, Ad_j$hi, Ad_j$lo)
    lQ_dd <- .cr2meta_dd_matmul(L_dd$hi, L_dd$lo, Qd_j$hi, Qd_j$lo)
    R_dd_j <- .cr2meta_dd_matmul(lQ_dd$hi, lQ_dd$lo, M_t$hi, M_t$lo)
    if (use_g_own) {
      Go_j <- G_own_dd_list[[j]]
      gjj_dd <- .cr2meta_dd_matmul(CM_dd$hi, CM_dd$lo, Go_j$hi, Go_j$lo)
      G_jj <- gjj_dd$hi + gjj_dd$lo
    } else {
      G_jj <- ((L_dd$hi + L_dd$lo) %*% H_comp_j) %*% Phi_half_j
    }

    L_raw_dd[[j]] <- L_dd
    R_raw_dd[[j]] <- R_dd_j
    G_own_raw[[j]] <- G_jj
  }

  G_raw <- vector("list", n_clusters)
  G_raw_dd <- vector("list", n_clusters)
  for (j in seq_len(n_clusters)) {
    pieces_h <- vector("list", n_clusters)
    pieces_l <- vector("list", n_clusters)
    for (ii in seq_along(k_order)) {
      k <- k_order[ii]
      if (k == j) {
        if (use_g_own) {
          Go_j <- G_own_dd_list[[j]]
          gjj_dd <- .cr2meta_dd_matmul(CM_dd$hi, CM_dd$lo, Go_j$hi, Go_j$lo)
          pieces_h[[ii]] <- gjj_dd$hi
          pieces_l[[ii]] <- gjj_dd$lo
        } else {
          pieces_h[[ii]] <- G_own_raw[[j]]
          pieces_l[[ii]] <- matrix(0.0, nrow(G_own_raw[[j]]), ncol(G_own_raw[[j]]))
        }
      } else {
        Fk <- F_dd_list[[k]]
        rf_dd <- .cr2meta_dd_matmul(R_raw_dd[[j]]$hi, R_raw_dd[[j]]$lo, Fk$hi, Fk$lo)
        pieces_h[[ii]] <- -rf_dd$hi
        pieces_l[[ii]] <- -rf_dd$lo
      }
    }
    Gh_j <- do.call(cbind, pieces_h)
    Gl_j <- do.call(cbind, pieces_l)
    G_raw_dd[[j]] <- list(hi = Gh_j, lo = Gl_j)
    G_raw[[j]] <- Gh_j + Gl_j
  }

  g_norms <- .cr2meta_common_scaled_sq_norms(G_raw)
  j_order <- order(g_norms, seq_len(n_clusters))

  Om_h <- matrix(0.0, nrow = q, ncol = q)
  Om_l <- matrix(0.0, nrow = q, ncol = q)
  for (j in j_order) {
    Gd_j <- G_raw_dd[[j]]
    cp_g <- .cr2meta_dd_matmul(Gd_j$hi, Gd_j$lo, t(Gd_j$hi), t(Gd_j$lo))
    sm_om <- .cr2meta_dd_add(Om_h, Om_l, cp_g$hi, cp_g$lo)
    Om_h <- sm_om$hi
    Om_l <- sm_om$lo
  }
  Om_dd <- .cr2meta_dd_sym(Om_h, Om_l)
  Omega <- Om_dd$hi + Om_dd$lo
  Omega <- 0.5 * (Omega + t(Omega))

  if (max(abs(Omega - diag(q))) > CR2META_ESTIMABILITY_REL_TOL) {
    return(list(
      q_num_df = as.integer(q),
      estimable = FALSE,
      non_estimable_reason = "rank_deficient_cluster_subspace",
      Q_wald = NaN,
      F_stat = NaN,
      wishart_df = NaN,
      eta_ahz = NaN,
      p_value = NaN,
      small_df_warning = NA
    ))
  }

  om_inv <- cr2meta_sym_inv_sqrt(Omega, rel_tol = 1e-11)
  if (om_inv$rank < q) {
    return(list(
      q_num_df = as.integer(q),
      estimable = FALSE,
      non_estimable_reason = "rank_deficient_cluster_subspace",
      Q_wald = NaN,
      F_stat = NaN,
      wishart_df = NaN,
      eta_ahz = NaN,
      p_value = NaN,
      small_df_warning = NA
    ))
  }

  Wom_h <- om_inv$mat
  Wom_l <- matrix(0.0, nrow = q, ncol = q)
  three_I_h <- 3.0 * diag(q)
  zero_q <- matrix(0.0, nrow = q, ncol = q)
  for (it_ns in 1:3) {
    w2_dd <- .cr2meta_dd_matmul(Wom_h, Wom_l, Wom_h, Wom_l)
    ow2_dd <- .cr2meta_dd_matmul(Om_dd$hi, Om_dd$lo, w2_dd$hi, w2_dd$lo)
    rem_dd <- .cr2meta_dd_sub(three_I_h, zero_q, ow2_dd$hi, ow2_dd$lo)
    prod_dd <- .cr2meta_dd_matmul(Wom_h, Wom_l, rem_dd$hi, rem_dd$lo)
    ns_sym <- .cr2meta_dd_sym(0.5 * prod_dd$hi, 0.5 * prod_dd$lo)
    Wom_h <- ns_sym$hi
    Wom_l <- ns_sym$lo
  }

  # 106-bit Wishart variance sum so eta_ahz = nu - q + 1 preserves full precision when nu -> (q - 1)^+ (ISS-02)
  G_std_dd <- lapply(G_raw_dd, function(Gd) .cr2meta_dd_matmul(Wom_h, Wom_l, Gd$hi, Gd$lo))
  All_G_h <- do.call(rbind, lapply(G_std_dd, function(Gs) Gs$hi))
  All_G_l <- do.call(rbind, lapply(G_std_dd, function(Gs) Gs$lo))
  BigP_dd <- .cr2meta_dd_matmul(All_G_h, All_G_l, t(All_G_h), t(All_G_l))
  n_vt <- n_clusters * n_clusters
  vt_abs <- numeric(n_vt)
  vt_j <- integer(n_vt)
  vt_l <- integer(n_vt)
  vt_h <- numeric(n_vt)
  vt_lo <- numeric(n_vt)
  idx_vt <- 1L
  for (j in seq_len(n_clusters)) {
    rj <- ((j - 1L) * q + 1L):(j * q)
    for (l in seq_len(n_clusters)) {
      cl_idx <- ((l - 1L) * q + 1L):(l * q)
      Pjl_hi <- BigP_dd$hi[rj, cl_idx, drop = FALSE]
      Pjl_lo <- BigP_dd$lo[rj, cl_idx, drop = FALSE]
      tr_h <- 0.0
      tr_l <- 0.0
      for (d_i in seq_len(q)) {
        sm_tr <- .cr2meta_dd_add(tr_h, tr_l, Pjl_hi[d_i, d_i], Pjl_lo[d_i, d_i])
        tr_h <- sm_tr$hi
        tr_l <- sm_tr$lo
      }
      tr_sq <- .cr2meta_dd_mul(tr_h, tr_l, tr_h, tr_l)
      p2_dd <- .cr2meta_dd_mul(Pjl_hi, Pjl_lo, t(Pjl_hi), t(Pjl_lo))
      trp2_h <- 0.0
      trp2_l <- 0.0
      for (r_i in seq_len(q)) {
        for (c_i in seq_len(q)) {
          sm_p2 <- .cr2meta_dd_add(trp2_h, trp2_l, p2_dd$hi[r_i, c_i], p2_dd$lo[r_i, c_i])
          trp2_h <- sm_p2$hi
          trp2_l <- sm_p2$lo
        }
      }
      term_dd <- .cr2meta_dd_add(tr_sq$hi, tr_sq$lo, trp2_h, trp2_l)
      vt_abs[idx_vt] <- abs(term_dd$hi + term_dd$lo)
      vt_j[idx_vt] <- j
      vt_l[idx_vt] <- l
      vt_h[idx_vt] <- term_dd$hi
      vt_lo[idx_vt] <- term_dd$lo
      idx_vt <- idx_vt + 1L
    }
  }
  vt_ord <- order(vt_abs, vt_j, vt_l)
  tvh <- 0.0
  tvl <- 0.0
  for (ii in vt_ord) {
    sm_tv <- .cr2meta_dd_add(tvh, tvl, vt_h[ii], vt_lo[ii])
    tvh <- sm_tv$hi
    tvl <- sm_tv$lo
  }
  if (tvh + tvl > 0.0) {
    wdf_dd <- .cr2meta_dd_div(as.numeric(q * (q + 1L)), 0.0, tvh, tvl)
    eta_dd <- .cr2meta_dd_sub(wdf_dd$hi, wdf_dd$lo, as.numeric(q - 1L), 0.0)
    wishart_df <- as.numeric(wdf_dd$hi + wdf_dd$lo)
    eta_ahz <- as.numeric(eta_dd$hi + eta_dd$lo)
  } else {
    wishart_df <- NaN
    eta_ahz <- NaN
  }

  # ISS-02: Un-squared 106-bit column-Jacobi score factor rank & fitted-coordinate cancellation check
  L_std_dd <- lapply(L_raw_dd, function(Ld) .cr2meta_dd_matmul(Wom_h, Wom_l, Ld$hi, Ld$lo))
  S_obs_hi <- matrix(0.0, nrow = n_clusters, ncol = q)
  S_obs_lo <- matrix(0.0, nrow = n_clusters, ncol = q)
  for (j in seq_len(n_clusters)) {
    Ls_j <- L_std_dd[[j]]
    ej_d <- e_dd_list[[j]]
    u_dd <- .cr2meta_dd_matmul(Ls_j$hi, Ls_j$lo, matrix(ej_d$hi, ncol = 1L), matrix(ej_d$lo, ncol = 1L))
    S_obs_hi[j, ] <- as.numeric(u_dd$hi)
    S_obs_lo[j, ] <- as.numeric(u_dd$lo)
  }

  jac_s <- .cr2meta_dd_col_jacobi(S_obs_hi, S_obs_lo)
  sig_obs <- jac_s$sv_hi + jac_s$sv_lo

  is_zero_score_ahz <- any(sig_obs <= 0.0)
  if (!is_zero_score_ahz) {
    eps_106 <- 2.0^-104
    for (r_idx in seq_len(q)) {
      wh_dir <- matrix(jac_s$Jhi[, r_idx], nrow = 1L)
      wl_dir <- matrix(jac_s$Jlo[, r_idx], nrow = 1L)
      u_dir_raw <- numeric(n_clusters)
      noise_dir_raw <- numeric(n_clusters)
      for (j in seq_len(n_clusters)) {
        Ls_j <- L_std_dd[[j]]
        ldir_dd <- .cr2meta_dd_matmul(wh_dir, wl_dir, Ls_j$hi, Ls_j$lo)
        ej_d <- e_dd_list[[j]]
        uj_dd <- .cr2meta_dd_matmul(ldir_dd$hi, ldir_dd$lo, matrix(ej_d$hi, ncol = 1L), matrix(ej_d$lo, ncol = 1L))
        u_dir_raw[j] <- as.numeric(uj_dd$hi[1L, 1L] + uj_dd$lo[1L, 1L])
        ldir_f <- as.numeric(ldir_dd$hi + ldir_dd$lo)
        yp_j <- if (!is.null(y_perp_list)) y_perp_list[[j]] else fit$e_blocks[[j]]
        amp_j <- sum(abs(ldir_f) * (abs(fit$e_blocks[[j]]) + abs(yp_j) + abs(fit$y_blocks[[j]])))
        noise_dir_raw[j] <- 1024.0 * eps_106 * amp_j
      }
      sc_dir <- .cr2meta_eval_scaled_score_se(u_dir_raw, noise_dir_raw)
      if (sc_dir$is_zero) {
        is_zero_score_ahz <- TRUE
        break
      }
    }
  }

  Q_wald <- NaN
  log_Q <- NaN
  use_log_tail_ahz <- FALSE
  if (!is_zero_score_ahz) {
    diff_std_dd <- .cr2meta_dd_matmul(
      Wom_h,
      Wom_l,
      matrix(diff_orth_dd$hi, ncol = 1L),
      matrix(diff_orth_dd$lo, ncol = 1L)
    )
    proj_diff_dd <- .cr2meta_dd_matmul(t(jac_s$Jhi), t(jac_s$Jlo), diff_std_dd$hi, diff_std_dd$lo)
    proj_diff <- as.numeric(proj_diff_dd$hi + proj_diff_dd$lo)
    z_ratios <- proj_diff / sig_obs
    z_max <- max(abs(z_ratios))
    if (z_max == 0.0) {
      Q_wald <- 0.0
      log_Q <- -Inf
    } else if (diff_scale_exp == 0L && z_max <= 1e140) {
      Q_wald <- sum(z_ratios * z_ratios)
      log_Q <- if (Q_wald > 0.0) log(Q_wald) else -Inf
      use_log_tail_ahz <- (Q_wald > 1e70)
    } else {
      z_scaled <- z_ratios / z_max
      ssq_scaled <- sum(z_scaled * z_scaled)
      log_Q <- 2.0 * (log(z_max) + as.numeric(diff_scale_exp) * log(2.0)) + log(ssq_scaled)
      Q_wald <- if (log_Q <= CR2META_MAX_FINITE_EXP_LOG) exp(log_Q) else Inf
      use_log_tail_ahz <- TRUE
    }
  }

  pos_eta_ahz <- (is.finite(eta_ahz) && eta_ahz > 0.0 && wishart_df > 0.0)
  if (!is_zero_score_ahz && pos_eta_ahz) {
    if (Q_wald == 0.0) {
      F_stat <- 0.0
    } else if (!use_log_tail_ahz && is.finite(Q_wald)) {
      F_stat <- (eta_ahz / (wishart_df * as.numeric(q))) * Q_wald
    } else {
      log_F <- log(eta_ahz) - log(wishart_df * as.numeric(q)) + log_Q
      F_stat <- if (log_F <= CR2META_MAX_FINITE_EXP_LOG) exp(log_F) else Inf
    }
  } else {
    F_stat <- NaN
  }

  # ISS-63: Check ridge-allocation invariance BEFORE returning zero_cluster_score_variance or estimable=TRUE
  comp_fits_ahz <- if (!is.null(fit$reparam_cache)) fit$reparam_cache$ridge_companion_fits else NULL
  if (!is.null(comp_fits_ahz) && length(comp_fits_ahz) > 0L) {
    rc_cur <- fit$reparam_cache
    Corth_f <- Corth_dd$hi + Corth_dd$lo
    V_cr2_cur <- (Corth_f %*% rc_cur$vcov_cr2_tilde_f64) %*% t(Corth_f)
    v_scale_orth <- max(1.0, sqrt(sum(V_cr2_cur * V_cr2_cur)))
    gam_cur <- rc_cur$gamma_hat_dd
    est_orth_v <- as.numeric(Corth_f %*% (gam_cur$hi + gam_cur$lo))
    est_orth_norm <- sqrt(sum(est_orth_v * est_orth_v))
    for (comp_fit in comp_fits_ahz) {
      comp_w <- .cr2meta_eval_wald_ahz_core(comp_fit, C, d)
      comp_zero_ahz <- (!is.na(comp_w$non_estimable_reason) && comp_w$non_estimable_reason == "zero_cluster_score_variance")
      comp_nonpos_eta <- (!is.na(comp_w$non_estimable_reason) && comp_w$non_estimable_reason == "nonpositive_ahz_denominator_df")
      rc_comp <- comp_fit$reparam_cache
      gam_ch <- rc_comp$gamma_hat_dd
      dg_dd <- .cr2meta_dd_sub(gam_ch$hi, gam_ch$lo, gam_cur$hi, gam_cur$lo)
      cdg_dd <- .cr2meta_dd_matmul(
        Corth_dd$hi,
        Corth_dd$lo,
        matrix(dg_dd$hi, ncol = 1L),
        matrix(dg_dd$lo, ncol = 1L)
      )
      cdg_f <- as.numeric(cdg_dd$hi + cdg_dd$lo)
      norm_cdg <- sqrt(sum(cdg_f * cdg_f))
      V_cr2_comp <- (Corth_f %*% rc_comp$vcov_cr2_tilde_f64) %*% t(Corth_f)
      V_mod_comp <- (Corth_f %*% rc_comp$vcov_model_tilde_f64) %*% t(Corth_f)
      vmod_fro <- sqrt(sum((V_mod_comp - diag(q)) * (V_mod_comp - diag(q))))
      vmod_mismatch <- (vmod_fro > 1e-10 * sqrt(as.numeric(q)))
      dv_fro <- sqrt(sum((V_cr2_comp - V_cr2_cur) * (V_cr2_comp - V_cr2_cur)))
      eta_mismatch <- (!is.finite(comp_w$eta_ahz)) || (is.finite(eta_ahz) && abs(comp_w$eta_ahz - eta_ahz) > 1e-9 * max(1.0, abs(eta_ahz)))
      if (!is_zero_score_ahz && pos_eta_ahz) {
        if (!isTRUE(comp_w$estimable)) {
          stat_mismatch <- TRUE
        } else if (is.finite(Q_wald) && is.finite(F_stat) && is.finite(comp_w$Q_wald) && is.finite(comp_w$F_stat)) {
          stat_mismatch <- (
            abs(comp_w$Q_wald - Q_wald) > 1e-9 * max(1.0, abs(Q_wald)) ||
            abs(comp_w$F_stat - F_stat) > 1e-9 * max(1.0, abs(F_stat))
          )
        } else {
          stat_mismatch <- (!is.finite(comp_w$log_Q)) || (abs(comp_w$log_Q - log_Q) > 1e-9)
        }
      } else {
        stat_mismatch <- FALSE
      }
      if ((!isTRUE(comp_w$estimable) && !comp_zero_ahz && !comp_nonpos_eta) ||
          vmod_mismatch ||
          !identical(comp_zero_ahz, is_zero_score_ahz) ||
          norm_cdg > 1e-10 * max(1.0, sqrt(v_scale_orth), est_orth_norm) ||
          dv_fro > 1e-10 * v_scale_orth ||
          eta_mismatch ||
          stat_mismatch) {
        return(list(
          q_num_df = as.integer(q),
          estimable = FALSE,
          non_estimable_reason = "allocation_dependent_on_heterogeneity_ridge",
          Q_wald = NaN,
          F_stat = NaN,
          wishart_df = NaN,
          eta_ahz = NaN,
          p_value = NaN,
          small_df_warning = NA,
          log_Q = NaN
        ))
      }
    }
  }

  if (is_zero_score_ahz) {
    return(list(
      q_num_df = as.integer(q),
      estimable = FALSE,
      non_estimable_reason = "zero_cluster_score_variance",
      Q_wald = NaN,
      F_stat = NaN,
      wishart_df = wishart_df,
      eta_ahz = eta_ahz,
      p_value = NaN,
      small_df_warning = NA,
      log_Q = NaN
    ))
  }

  if (pos_eta_ahz) {
    p_val <- if (Q_wald == 0.0) {
      1.0
    } else if (!use_log_tail_ahz && is.finite(F_stat)) {
      .cr2meta_fisher_f_sf(F_stat, as.numeric(q), eta_ahz)
    } else {
      .cr2meta_betainc_from_log_ratio(0.5 * eta_ahz, 0.5 * as.numeric(q), log(wishart_df) - log_Q)
    }
    return(list(
      q_num_df = as.integer(q),
      estimable = TRUE,
      non_estimable_reason = NA_character_,
      Q_wald = Q_wald,
      F_stat = F_stat,
      wishart_df = wishart_df,
      eta_ahz = eta_ahz,
      p_value = p_val,
      small_df_warning = (eta_ahz < CR2META_DF_WARN_THRESH),
      log_Q = log_Q
    ))
  }

  list(
    q_num_df = as.integer(q),
    estimable = FALSE,
    non_estimable_reason = "nonpositive_ahz_denominator_df",
    Q_wald = Q_wald,
    F_stat = NaN,
    wishart_df = wishart_df,
    eta_ahz = eta_ahz,
    p_value = NaN,
    small_df_warning = TRUE,
    log_Q = log_Q
  )
}

cr2meta_predict <- function(fit, x_new = NULL, level = 0.95) {
  level_val <- .cr2meta_validate_ci_level(level, "level")
  if (is.null(x_new)) {
    x_vec <- numeric(fit$n_params)
    x_vec[1L] <- 1.0
  } else {
    if (is.logical(x_new) || !is.numeric(x_new)) {
      stop("Covariate vector 'x_new' must be numeric.")
    }
    x_vec <- as.numeric(x_new)
    if (length(x_vec) != fit$n_params || any(!is.finite(x_vec)) || all(x_vec == 0.0)) {
      stop("Covariate vector 'x_new' must be finite, non-zero, and have length p.")
    }
  }

  inf <- .cr2meta_eval_single_contrast(
    c_vec = x_vec,
    rhs = 0.0,
    ci_level = level_val,
    beta = fit$beta,
    vcov_cr2 = fit$vcov_cr2,
    vcov_model = fit$vcov_model,
    M_bread = fit$M_bread,
    K_phi = fit$K_phi,
    X_blocks = fit$X_blocks,
    y_blocks = fit$y_blocks,
    e_blocks = fit$e_blocks,
    W_blocks = fit$W_blocks,
    Phi_half_blocks = fit$Phi_half_blocks,
    A_blocks = fit$A_cr2_blocks,
    H_comp_blocks = fit$H_comp_blocks,
    y_ref_blocks = fit$y_ref_blocks,
    G_score_own_blocks = fit$G_score_own_blocks,
    reparam_cache = fit$reparam_cache
  )

  pred_mean <- inf$estimate
  total_het <- fit$tau2 + fit$omega2
  if (!is.null(fit$total_heterogeneity_identifiable) && !isTRUE(fit$total_heterogeneity_identifiable)) {
    return(list(
      x_new = x_vec,
      estimable = FALSE,
      non_estimable_reason = "unidentifiable_heterogeneity_component",
      predicted_mean = pred_mean,
      se_mean_cr2 = inf$se_cr2,
      tau2 = fit$tau2,
      omega2 = fit$omega2,
      total_heterogeneity = total_het,
      se_pred = NaN,
      df_satt = inf$df_satt,
      t_crit = NaN,
      pi_lower = NaN,
      pi_upper = NaN,
      ci_mean_lower = inf$ci_lower,
      ci_mean_upper = inf$ci_upper,
      level = level_val,
      small_df_warning = inf$small_df_warning
    ))
  }
  if (!isTRUE(inf$estimable)) {
    return(list(
      x_new = x_vec,
      estimable = FALSE,
      non_estimable_reason = inf$non_estimable_reason,
      predicted_mean = pred_mean,
      se_mean_cr2 = inf$se_cr2,
      tau2 = fit$tau2,
      omega2 = fit$omega2,
      total_heterogeneity = total_het,
      se_pred = NaN,
      df_satt = inf$df_satt,
      t_crit = NaN,
      pi_lower = NaN,
      pi_upper = NaN,
      ci_mean_lower = NaN,
      ci_mean_upper = NaN,
      level = level_val,
      small_df_warning = NA
    ))
  }

  se_mean_cr2 <- inf$se_cr2
  df_satt <- inf$df_satt
  est_unit_p <- inf$est_unit
  se_unit_p <- inf$se_unit
  tot_exp_p <- as.integer(inf$tot_exp_c)

  t_crit <- .cr2meta_t_crit_level(level_val, df_satt)
  if (total_het == 0.0) {
    se_pred <- se_mean_cr2
    pi_low <- if (is.finite(t_crit)) .cr2meta_ldexp_scalar_exact(est_unit_p - t_crit * se_unit_p, tot_exp_p) else NaN
    pi_high <- if (is.finite(t_crit)) .cr2meta_ldexp_scalar_exact(est_unit_p + t_crit * se_unit_p, tot_exp_p) else NaN
  } else if (tot_exp_p == 0L && total_het > 1e-290 && total_het < 1e290 && abs(pred_mean) < 1e145 && se_mean_cr2 > 1e-145 && se_mean_cr2 < 1e145) {
    se_pred <- sqrt(se_mean_cr2 * se_mean_cr2 + total_het)
    pi_low <- pred_mean - t_crit * se_pred
    pi_high <- pred_mean + t_crit * se_pred
  } else {
    e_h <- as.integer(floor(0.5 * (.cr2meta_frexp_exp(total_het))))
    e_p <- max(tot_exp_p, e_h)
    est_p <- .cr2meta_ldexp_scalar_exact(est_unit_p, tot_exp_p - e_p)
    se_m_p <- .cr2meta_ldexp_scalar_exact(se_unit_p, tot_exp_p - e_p)
    het_sqrt_p <- sqrt(.cr2meta_ldexp_scalar_exact(total_het, -2L * e_p))
    mx_p <- max(abs(se_m_p), abs(het_sqrt_p))
    se_pred_p <- if (mx_p == 0.0) 0.0 else mx_p * sqrt((se_m_p / mx_p)^2 + (het_sqrt_p / mx_p)^2)
    se_pred <- .cr2meta_ldexp_scalar_exact(se_pred_p, e_p)
    pi_low <- if (is.finite(t_crit)) .cr2meta_ldexp_scalar_exact(est_p - t_crit * se_pred_p, e_p) else NaN
    pi_high <- if (is.finite(t_crit)) .cr2meta_ldexp_scalar_exact(est_p + t_crit * se_pred_p, e_p) else NaN
  }
  if (!is.finite(t_crit) || !is.finite(pi_low) || !is.finite(pi_high)) {
    return(list(
      x_new = x_vec,
      estimable = FALSE,
      non_estimable_reason = "numerical_interval_overflow",
      predicted_mean = pred_mean,
      se_mean_cr2 = se_mean_cr2,
      tau2 = fit$tau2,
      omega2 = fit$omega2,
      total_heterogeneity = total_het,
      se_pred = se_pred,
      df_satt = df_satt,
      t_crit = NaN,
      pi_lower = NaN,
      pi_upper = NaN,
      ci_mean_lower = inf$ci_lower,
      ci_mean_upper = inf$ci_upper,
      level = level_val,
      small_df_warning = inf$small_df_warning
    ))
  }

  list(
    x_new = x_vec,
    estimable = TRUE,
    non_estimable_reason = NA_character_,
    predicted_mean = pred_mean,
    se_mean_cr2 = se_mean_cr2,
    tau2 = fit$tau2,
    omega2 = fit$omega2,
    total_heterogeneity = total_het,
    se_pred = se_pred,
    df_satt = df_satt,
    t_crit = t_crit,
    pi_lower = pi_low,
    pi_upper = pi_high,
    ci_mean_lower = inf$ci_lower,
    ci_mean_upper = inf$ci_upper,
    level = level_val,
    small_df_warning = inf$small_df_warning
  )
}

cr2meta_sensitivity <- function(
  y,
  v = NULL,
  cluster,
  X = NULL,
  rhos = NULL,
  model = "CHE",
  add_intercept = FALSE,
  coef_names = NULL,
  ci_level = 0.95,
  x_pred = NULL,
  sigma_list = NULL
) {
  if (!is.character(model) || length(model) != 1L) {
    stop("Working model 'model' must be a single character string.")
  }
  model_upper <- toupper(trimws(model))
  if (!(model_upper %in% c("CHE", "CE", "HE"))) {
    stop(sprintf("Unsupported working model '%s'; choose 'CHE', 'CE', or 'HE'.", model))
  }
  level_val <- .cr2meta_validate_ci_level(ci_level, "ci_level")

  if (!is.null(sigma_list) && (model_upper %in% c("CHE", "CE"))) {
    if (!is.null(rhos)) {
      stop(sprintf(
        "Scalar working-correlation grid 'rhos' is inapplicable when explicit 'sigma_list' covariance blocks are supplied under model = '%s'; omit 'rhos' to evaluate a single custom-covariance profile row.",
        model_upper
      ))
    }
    rho_grid <- c(NA_real_)
  } else if (is.null(rhos)) {
    rho_grid <- if (model_upper == "HE") c(0.0) else c(0.0, 0.2, 0.4, 0.6, 0.8, 0.95)
  } else {
    if (is.logical(rhos) || !is.numeric(rhos) || length(rhos) < 1L || any(!is.finite(rhos))) {
      stop("Correlation grid 'rhos' must be a non-empty finite numeric vector.")
    }
    rho_grid <- as.numeric(rhos)
    if (any(!(rho_grid > -1.0 & rho_grid < 1.0))) {
      stop("Invalid correlation in 'rhos': every working correlation must satisfy -1 < rho < 1.")
    }
    if (model_upper == "HE") {
      if (any(rho_grid != 0.0)) {
        stop(paste0(
          "Hierarchical Effects ('HE') enforces diagonal conditional sampling covariances (rho = 0.0); ",
          "nonzero working-correlation sensitivity grids are inapplicable to HE ",
          "(pass rhos = c(0.0), or profile model = 'CHE' or 'CE')."
        ))
      }
      rho_grid <- c(0.0)
    }
  }

  out <- vector("list", length(rho_grid))
  for (i in seq_along(rho_grid)) {
    rv <- rho_grid[i]
    fit <- cr2meta_fit(
      y = y,
      v = v,
      cluster = cluster,
      X = X,
      model = model_upper,
      rho = if (is.na(rv)) NULL else rv,
      add_intercept = add_intercept,
      coef_names = coef_names,
      sigma_list = sigma_list,
      ci_level = level_val
    )
    pred_res <- cr2meta_predict(fit, x_new = x_pred, level = level_val)
    out[[i]] <- list(
      rho = fit$rho,
      custom_sigma = isTRUE(fit$custom_sigma),
      fit = fit,
      prediction_interval = pred_res
    )
  }
  out
}

.cr2meta_parse_csv_numeric <- function(vec_chr, col_name) {
  trimmed <- trimws(vec_chr)
  bad_miss <- which(is.na(trimmed) | nchar(trimmed) == 0L | (tolower(trimmed) %in% CR2META_MISSING_SENTINELS))
  if (length(bad_miss) > 0L) {
    stop(sprintf("Missing numeric value in column '%s' at CSV row %d.", col_name, bad_miss[1L]))
  }
  vals <- suppressWarnings(as.numeric(trimmed))
  bad_num <- which(is.na(vals) | !is.finite(vals))
  if (length(bad_num) > 0L) {
    stop(sprintf("Non-numeric or non-finite value in column '%s' at CSV row %d.", col_name, bad_num[1L]))
  }
  vals
}

cr2meta_from_csv <- function(
  csv_path,
  y_col = "yi",
  v_col = "vi",
  cluster_col = "study_id",
  covariate_cols = character(0L),
  include_intercept = TRUE,
  model = "CHE",
  rho = 0.6,
  ci_level = 0.95
) {
  # ISS-28: Read all CSV columns as raw character strings first so textual study IDs like '01' vs '1'
  # preserve leading zeros and missing-ID policies match Python identically.
  df <- utils::read.csv(
    csv_path,
    colClasses = "character",
    stringsAsFactors = FALSE,
    na.strings = character(0L),
    check.names = FALSE
  )
  if (nrow(df) < 2L) {
    stop("CSV file must contain at least 2 effect-size rows.")
  }
  req <- c(y_col, v_col, cluster_col, covariate_cols)
  miss <- setdiff(req, names(df))
  if (length(miss) > 0L) {
    stop(sprintf("Missing required columns in CSV: %s", paste(miss, collapse = ", ")))
  }

  raw_cluster <- df[[cluster_col]]
  trim_cluster <- trimws(raw_cluster)
  bad_cl <- which(is.na(raw_cluster) | nchar(trim_cluster) == 0L | (tolower(trim_cluster) %in% CR2META_MISSING_SENTINELS))
  if (length(bad_cl) > 0L) {
    stop(sprintf("Missing or sentinel cluster identifier in column '%s' at CSV row %d.", cluster_col, bad_cl[1L]))
  }

  if (length(covariate_cols) > 0L) {
    if (anyDuplicated(covariate_cols) > 0L) {
      stop(sprintf("Duplicate covariate column names are not permitted: %s", paste(covariate_cols, collapse = ", ")))
    }
    if (isTRUE(include_intercept) && ("intercept" %in% covariate_cols)) {
      stop(paste0(
        "Covariate column 'intercept' collides with the automatically prepended intercept column; ",
        "set include_intercept = FALSE or rename the covariate column."
      ))
    }
  }

  cols <- list()
  cnames <- character(0L)
  if (isTRUE(include_intercept)) {
    cols[[length(cols) + 1L]] <- rep(1.0, nrow(df))
    cnames <- c(cnames, "intercept")
  }
  for (cc in covariate_cols) {
    cols[[length(cols) + 1L]] <- .cr2meta_parse_csv_numeric(df[[cc]], cc)
    cnames <- c(cnames, cc)
  }
  if (length(cols) == 0L) {
    stop("Design matrix must include an intercept or at least one covariate column.")
  }
  X_mat <- do.call(cbind, cols)

  cr2meta_fit(
    y = .cr2meta_parse_csv_numeric(df[[y_col]], y_col),
    v = .cr2meta_parse_csv_numeric(df[[v_col]], v_col),
    cluster = raw_cluster,
    X = X_mat,
    model = model,
    rho = rho,
    add_intercept = FALSE,
    coef_names = cnames,
    ci_level = ci_level
  )
}

print.cr2meta <- function(x, digits = 4L, ...) {
  cat(sprintf("cr2meta (%s) Cluster-Robust Meta-Regression\n", x$model))
  cat(sprintf("Clusters (J): %d | Effect sizes (N): %d | Parameters (p): %d\n", x$n_clusters, x$n_obs, x$n_params))
  rho_str <- if (is.null(x$rho) || is.na(x$rho)) "custom (sigma_list)" else sprintf("%.*f", digits, x$rho)
  cat(sprintf("Working rho: %s | tau^2: %.*f | omega^2: %.*f\n", rho_str, digits, x$tau2, digits, x$omega2))
  if (!is.null(x$reml_loglik)) {
    cat(sprintf("REML log-likelihood: %.*f (iterations: %d, converged: %s)\n",
                digits, x$reml_loglik, x$reml_iterations, x$converged))
  }
  flag_chr <- ifelse(!x$estimable, "non-est", ifelse(isTRUE(x$small_df_flags) | (!is.na(x$small_df_flags) & x$small_df_flags), "df<4", ""))
  tab <- data.frame(
    Estimate = round(x$beta, digits),
    SE_CR2 = ifelse(x$estimable, round(x$se_cr2, digits), NA_real_),
    t_CR2 = ifelse(x$estimable, round(x$t_cr2, digits), NA_real_),
    df_Satt = ifelse(x$estimable, round(x$df_satt, 2L), NA_real_),
    p_value = ifelse(x$estimable, signif(x$p_cr2, 4L), NA_real_),
    CI_Lower = ifelse(x$estimable, round(x$ci_lower_cr2, digits), NA_real_),
    CI_Upper = ifelse(x$estimable, round(x$ci_upper_cr2, digits), NA_real_),
    Flag = flag_chr,
    row.names = x$coef_names,
    stringsAsFactors = FALSE
  )
  print(tab)
  if (any(!is.na(x$small_df_flags) & x$small_df_flags)) {
    cat("Diagnostic note: One or more contrasts have df_Satt < 4.0; interpret t-approximations cautiously.\n")
  }
  if (any(!x$estimable)) {
    cat("Diagnostic note: One or more parameters are non-estimable under cluster-robust inference.\n")
  }
  invisible(x)
}
