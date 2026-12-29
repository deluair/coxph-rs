* Independent StataNow 19.5 SE benchmark and numerical parity oracle for coxph-rs.
*
* Uses built-in Stata survival commands (stset, stcox, estat concordance,
* estat phtest, sts generate, stci) and built-in Mata (no SSC packages).
*
* Usage (from repository root):
*   stata-se -b do benchmarks/bench_stata.do
*
* Writes clean RFC 8259 JSON to benchmarks/stata_results.json.

clear all
set more off
set type double
set seed 42
timer clear

* ---------------------------------------------------------------------------
* Built-in Mata library: JSON writer, Cox score test, exact Schoenfeld,
* KM/Nelson-Aalen, RMST + Greenwood variance, Aalen-Johansen CIF, Fine-Gray.
* ---------------------------------------------------------------------------
mata:
mata set matastrict off

real scalar round_even(real scalar x)
{
    real scalar f, frac
    f = floor(x)
    frac = x - f
    if (frac < 0.5) return(f)
    if (frac > 0.5) return(f + 1.0)
    if (mod(f, 2.0) == 0.0) return(f)
    return(f + 1.0)
}

real scalar median_row(real rowvector v)
{
    real colvector s
    real scalar n
    s = sort(v', 1)
    n = length(s)
    if (mod(n, 2) == 1) return(s[(n + 1) / 2])
    return(0.5 * (s[n / 2] + s[n / 2 + 1]))
}

real matrix col_runningsum(real matrix M)
{
    real matrix out
    real scalar j, c
    c = cols(M)
    out = J(rows(M), c, 0)
    for (j = 1; j <= c; j++) {
        out[., j] = runningsum(M[., j])
    }
    return(out)
}

string scalar json_escape(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, char(34), "\" + char(34), .)
    out = subinstr(out, char(9), "\t", .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    return(char(34) + out + char(34))
}

string scalar json_num(real scalar x)
{
    string scalar s
    if (missing(x)) return("null")
    if (x == 0) return("0")
    s = strtrim(strofreal(x, "%24.16g"))
    if (substr(s, 1, 1) == ".") s = "0" + s
    else if (substr(s, 1, 2) == "-.") s = "-0." + substr(s, 3, .)
    if (s == "-0") s = "0"
    return(s)
}

string scalar json_int(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%21.0f")))
}

void fw_chunk(string scalar s)
{
    st_global("COXPH_FW_BUF", s)
    stata("file write fh " + char(96) + char(34) + char(36) + "COXPH_FW_BUF" + char(34) + char(39))
}

void fw_num_array(real vector v)
{
    real scalar i, n
    string scalar buf
    n = length(v)
    fw_chunk("[")
    buf = ""
    for (i = 1; i <= n; i++) {
        if (i > 1) buf = buf + ","
        buf = buf + json_num(v[i])
        if (strlen(buf) >= 400 || i == n) {
            fw_chunk(buf)
            buf = ""
        }
    }
    fw_chunk("]")
}

void fw_str_array(string rowvector v)
{
    real scalar i, n
    string scalar buf
    n = length(v)
    fw_chunk("[")
    buf = ""
    for (i = 1; i <= n; i++) {
        if (i > 1) buf = buf + ","
        buf = buf + json_escape(v[i])
        if (strlen(buf) >= 400 || i == n) {
            fw_chunk(buf)
            buf = ""
        }
    }
    fw_chunk("]")
}

void fw_chi2(real scalar stat, real scalar df, real scalar pval)
{
    string scalar q
    q = char(34)
    fw_chunk("{" + q + "statistic" + q + ":" + json_num(stat) + "," + ///
        q + "df" + q + ":" + json_int(df) + "," + ///
        q + "p_value" + q + ":" + json_num(pval) + "}")
}

real colvector step_lookup_vec(real colvector ct, real colvector cv, real colvector qt, real scalar defval)
{
    real scalar nq, nc, i, lo, hi, mid
    real colvector out
    nq = length(qt)
    nc = length(ct)
    out = J(nq, 1, defval)
    if (nc == 0 || nq == 0) return(out)
    for (i = 1; i <= nq; i++) {
        if (qt[i] < ct[1]) continue
        lo = 1
        hi = nc
        while (lo < hi) {
            mid = ceil((lo + hi + 1) / 2)
            if (ct[mid] <= qt[i]) lo = mid
            else hi = mid - 1
        }
        out[i] = cv[lo]
    }
    return(out)
}

real colvector step_left_lookup_vec(real colvector ct, real colvector cv, real colvector qt, real scalar defval)
{
    real scalar nq, nc, i, lo, hi, mid
    real colvector out
    nq = length(qt)
    nc = length(ct)
    out = J(nq, 1, defval)
    if (nc == 0 || nq == 0) return(out)
    for (i = 1; i <= nq; i++) {
        if (qt[i] <= ct[1]) continue
        lo = 1
        hi = nc
        while (lo < hi) {
            mid = ceil((lo + hi + 1) / 2)
            if (ct[mid] < qt[i]) lo = mid
            else hi = mid - 1
        }
        out[i] = cv[lo]
    }
    return(out)
}

real colvector eval_quantile_times_mata(real colvector times)
{
    real colvector st, qs, out
    real scalar n, i, idx
    st = sort(times, 1)
    n = rows(st)
    qs = (0.10 \ 0.25 \ 0.50 \ 0.75 \ 0.90)
    out = J(5, 1, 0)
    for (i = 1; i <= 5; i++) {
        idx = min((round_even(qs[i] * (n - 1)), n - 1)) + 1
        out[i] = st[idx]
    }
    return(out)
}

real scalar default_rmst_tau_mata(real colvector times)
{
    real colvector st
    real scalar n, idx, cand
    st = sort(times, 1)
    n = rows(st)
    idx = floor(((n - 1) * 3) / 4) + 1
    cand = st[idx]
    if (cand > 0) return(cand)
    return(max((st[n], 1e-6)))
}

struct CoxScoreRes {
    real scalar statistic, df, p_value
}

real scalar concordance_fenwick_mata(real colvector times, real colvector events, real colvector lp)
{
    real scalar n, cur_rank, i, pos, num, den, total_in_tree, t, r_i, less_w, leq_w, tie_w
    real colvector ord_t, t_d, e_d, lp_d, ord_lp, ranks, bit, lowbit
    real scalar prev_lp, idx, j, ev_start

    n = length(times)
    if (n < 2) return(.)
    ord_t = order((-times, events), (1, 2))
    t_d = times[ord_t]
    e_d = events[ord_t]
    lp_d = lp[ord_t]

    ord_lp = order(lp_d, 1)
    ranks = J(n, 1, 0)
    cur_rank = 1
    ranks[ord_lp[1]] = 1
    prev_lp = lp_d[ord_lp[1]]
    for (i = 2; i <= n; i++) {
        if (lp_d[ord_lp[i]] != prev_lp) {
            cur_rank++
            prev_lp = lp_d[ord_lp[i]]
        }
        ranks[ord_lp[i]] = cur_rank
    }

    lowbit = J(cur_rank, 1, 1)
    for (i = 2; i <= cur_rank; i++) {
        if (mod(i, 2) == 0) lowbit[i] = 2 * lowbit[i / 2]
    }

    bit = J(cur_rank, 1, 0)
    total_in_tree = 0.0
    num = 0.0
    den = 0.0

    pos = 1
    while (pos <= n) {
        t = t_d[pos]
        while (pos <= n) {
            if (t_d[pos] != t || e_d[pos] != 0) break
            idx = ranks[pos]
            while (idx <= cur_rank) {
                bit[idx] = bit[idx] + 1.0
                idx = idx + lowbit[idx]
            }
            total_in_tree = total_in_tree + 1.0
            pos++
        }
        ev_start = pos
        while (pos <= n) {
            if (t_d[pos] != t || e_d[pos] != 1) break
            r_i = ranks[pos]
            less_w = 0.0
            idx = r_i - 1
            while (idx > 0) {
                less_w = less_w + bit[idx]
                idx = idx - lowbit[idx]
            }
            leq_w = 0.0
            idx = r_i
            while (idx > 0) {
                leq_w = leq_w + bit[idx]
                idx = idx - lowbit[idx]
            }
            tie_w = max((leq_w - less_w, 0.0))
            num = num + (less_w + 0.5 * tie_w)
            den = den + total_in_tree
            pos++
        }
        for (j = ev_start; j < pos; j++) {
            idx = ranks[j]
            while (idx <= cur_rank) {
                bit[idx] = bit[idx] + 1.0
                idx = idx + lowbit[idx]
            }
            total_in_tree = total_in_tree + 1.0
        }
    }
    if (den > 0.0) return(min((max((num / den, 0.0)), 1.0)))
    return(.)
}

real matrix lin_wei_robust_cov_efron_mata(
    real colvector times,
    real colvector events,
    real matrix X,
    real rowvector beta,
    real matrix cov_model,
    real colvector strata,
    real scalar has_strata
)
{
    real scalar p, g_idx, ng, n_g, m, b, lo, hi, d, s0, d0, l, phi, a0, hf, he, hl, ev_w, i_b
    real colvector u_strata, idxs, t_g, e_g, lp, r_g, ord, t_d, e_d, r_d, ev_cnt, s0_all
    real colvector h_full, cum_h, cum_h_lt, blk_idx, r_ev, r_c
    real rowvector s1, d1, xb, gf, ge, a1, xbl
    real matrix meat, X_g, X_d, info_blk, s1_all, u_mat, g_full, X_ev, X_c, cum_g, cum_g_lt, rcov

    p = cols(X)
    meat = J(p, p, 0)
    if (has_strata) {
        u_strata = uniqrows(strata)
        ng = length(u_strata)
    } else {
        ng = 1
    }

    for (g_idx = 1; g_idx <= ng; g_idx++) {
        if (has_strata) {
            idxs = select(1::rows(X), strata :== u_strata[g_idx])
        } else {
            idxs = 1::rows(X)
        }
        t_g = times[idxs]
        e_g = events[idxs]
        X_g = X[idxs, .]
        lp = X_g * beta'
        r_g = exp(lp :- max(lp))

        ord = order((-t_g, e_g), (1, 2))
        t_d = t_g[ord]
        e_d = e_g[ord]
        X_d = X_g[ord, .]
        r_d = r_g[ord]
        n_g = length(t_d)

        info_blk = panelsetup(t_d, 1)
        m = rows(info_blk)
        s0_all = runningsum(r_d)
        s1_all = col_runningsum(r_d :* X_d)
        ev_cnt = panelsum(e_d, info_blk)

        u_mat = J(n_g, p, 0)
        h_full = J(m, 1, 0)
        g_full = J(m, p, 0)
        blk_idx = J(n_g, 1, 0)

        for (b = 1; b <= m; b++) {
            lo = info_blk[b, 1]
            hi = info_blk[b, 2]
            blk_idx[|lo \ hi|] = J(hi - lo + 1, 1, b)
            d = ev_cnt[b]
            if (d <= 0) continue

            s0 = s0_all[hi]
            s1 = s1_all[hi, .]
            X_ev = X_d[|(hi - d + 1, 1) \ (hi, p)|]
            r_ev = r_d[|(hi - d + 1, 1) \ (hi, 1)|]
            d0 = sum(r_ev)
            d1 = colsum(r_ev :* X_ev)

            if (d == 1) {
                xb = s1 / s0
                hf = 1.0 / s0
                gf = hf * xb
                he = hf
                ge = gf
            } else {
                xb = J(1, p, 0)
                hf = 0.0
                gf = J(1, p, 0)
                he = 0.0
                ge = J(1, p, 0)
                for (l = 0; l < d; l++) {
                    phi = l / d
                    a0 = s0 - phi * d0
                    a1 = s1 - phi * d1
                    xbl = a1 / a0
                    xb = xb + xbl
                    hl = 1.0 / a0
                    hf = hf + hl
                    gf = gf + hl * xbl
                    ev_w = (1.0 - phi) * hl
                    he = he + ev_w
                    ge = ge + ev_w * xbl
                }
                xb = xb / d
            }

            h_full[b] = hf
            g_full[b, .] = gf
            u_mat[|(hi - d + 1, 1) \ (hi, p)|] = u_mat[|(hi - d + 1, 1) \ (hi, p)|] + (X_ev :- xb) - r_ev :* (X_ev * he :- ge)
            if (hi - d >= lo) {
                X_c = X_d[|(lo, 1) \ (hi - d, p)|]
                r_c = r_d[|(lo, 1) \ (hi - d, 1)|]
                u_mat[|(lo, 1) \ (hi - d, p)|] = u_mat[|(lo, 1) \ (hi - d, p)|] - r_c :* (X_c * hf :- gf)
            }
        }

        cum_h = J(m, 1, 0)
        cum_g = J(m, p, 0)
        cum_h[m] = h_full[m]
        cum_g[m, .] = g_full[m, .]
        for (i_b = m - 1; i_b >= 1; i_b--) {
            cum_h[i_b] = cum_h[i_b + 1] + h_full[i_b]
            cum_g[i_b, .] = cum_g[i_b + 1, .] + g_full[i_b, .]
        }
        cum_h_lt = (cum_h[|2 \ m|] \ 0)
        cum_g_lt = (cum_g[|(2, 1) \ (m, p)|] \ J(1, p, 0))

        u_mat = u_mat - r_d :* (X_d :* cum_h_lt[blk_idx] - cum_g_lt[blk_idx, .])
        meat = meat + quadcross(u_mat, u_mat)
    }

    rcov = cov_model * meat * cov_model
    return(0.5 * (rcov + rcov'))
}

struct CoxScoreRes scalar cox_score_efron_mata(real colvector times, real colvector events, real matrix X)
{
    struct CoxScoreRes scalar res
    real scalar n, p, m, b, hi, d, s0, d0, l, phi, a0, iu, ju, k, tri_len
    real colvector ord, t_d, e_d, ev_cnt, idx_i, idx_j
    real rowvector u, s1, d1, a1, xbar
    real matrix X_d, info, s1_all, s2_all, xx_flat, info_blk, s2, d2, a2, X_ev

    n = rows(X)
    p = cols(X)
    ord = order((-times, events), (1, 2))
    t_d = times[ord]
    e_d = events[ord]
    X_d = X[ord, .]

    info_blk = panelsetup(t_d, 1)
    m = rows(info_blk)
    ev_cnt = panelsum(e_d, info_blk)

    tri_len = p * (p + 1) / 2
    idx_i = J(tri_len, 1, 0)
    idx_j = J(tri_len, 1, 0)
    k = 1
    for (iu = 1; iu <= p; iu++) {
        for (ju = iu; ju <= p; ju++) {
            idx_i[k] = iu
            idx_j[k] = ju
            k++
        }
    }

    s1_all = col_runningsum(X_d)
    xx_flat = X_d[., idx_i] :* X_d[., idx_j]
    s2_all = col_runningsum(xx_flat)

    u = J(1, p, 0)
    info = J(p, p, 0)

    for (b = 1; b <= m; b++) {
        d = ev_cnt[b]
        if (d <= 0) continue
        hi = info_blk[b, 2]
        s0 = hi
        s1 = s1_all[hi, .]
        s2 = J(p, p, 0)
        for (k = 1; k <= tri_len; k++) {
            iu = idx_i[k]; ju = idx_j[k]
            s2[iu, ju] = s2_all[hi, k]
            s2[ju, iu] = s2[iu, ju]
        }
        X_ev = X_d[|(hi - d + 1, 1) \ (hi, p)|]
        d0 = d
        d1 = colsum(X_ev)
        d2 = quadcross(X_ev, X_ev)
        u = u + d1
        for (l = 0; l < d; l++) {
            phi = l / d
            a0 = s0 - phi * d0
            a1 = s1 - phi * d1
            xbar = a1 / a0
            u = u - xbar
            a2 = s2 - phi * d2
            info = info + (a2 / a0 - cross(xbar, xbar))
        }
    }
    info = 0.5 * (info + info')
    res.statistic = u * invsym(info) * u'
    res.df = p
    res.p_value = chi2tail(p, res.statistic)
    return(res)
}

struct ZphRes {
    real scalar n_events, global_stat, global_df, global_p
    real colvector rho, chi2, p_value
}

struct ZphRes scalar schoenfeld_exact_mata(
    real colvector times,
    real colvector events,
    real matrix X,
    real rowvector beta,
    real matrix cov_beta,
    real colvector km_times,
    real colvector km_surv
)
{
    struct ZphRes scalar res
    real scalar n, p, m, b, hi, d, s0, d0, l, phi, a0, d_total, nb, idx, k, iu, ju, tri_len, b_out
    real colvector lp, r, ord, t_d, e_d, r_d, ev_cnt, s0_all, ev_times, g, g_c, idx_i, idx_j
    real colvector blk_t, blk_d, g_blk, gc_blk
    real rowvector s1, d1, xbar, xbar_l, u_g
    real matrix X_d, info_blk, rx, s1_all, rxx, s2_all, s2, d2, a2, v_blk, v_l, X_ev, r_ev, rx_ev
    real matrix u_res, scaled, a_mat, b_mat, i_g, c_mat, blk_v

    n = rows(X)
    p = cols(X)
    lp = X * beta'
    r = exp(lp :- max(lp))

    ord = order((-times, events), (1, 2))
    t_d = times[ord]
    e_d = events[ord]
    X_d = X[ord, .]
    r_d = r[ord]

    info_blk = panelsetup(t_d, 1)
    m = rows(info_blk)
    ev_cnt = panelsum(e_d, info_blk)
    d_total = sum(ev_cnt)

    tri_len = p * (p + 1) / 2
    idx_i = J(tri_len, 1, 0)
    idx_j = J(tri_len, 1, 0)
    k = 1
    for (iu = 1; iu <= p; iu++) {
        for (ju = iu; ju <= p; ju++) {
            idx_i[k] = iu
            idx_j[k] = ju
            k++
        }
    }

    s0_all = runningsum(r_d)
    rx = r_d :* X_d
    s1_all = col_runningsum(rx)
    rxx = rx[., idx_i] :* X_d[., idx_j]
    s2_all = col_runningsum(rxx)

    nb = sum(ev_cnt :> 0)
    ev_times = J(d_total, 1, 0)
    u_res = J(d_total, p, 0)

    blk_t = J(nb, 1, 0)
    blk_d = J(nb, 1, 0)
    blk_v = J(nb, p * p, 0)

    idx = d_total
    b_out = nb
    for (b = 1; b <= m; b++) {
        d = ev_cnt[b]
        if (d <= 0) continue
        hi = info_blk[b, 2]
        s0 = s0_all[hi]
        s1 = s1_all[hi, .]
        s2 = J(p, p, 0)
        for (k = 1; k <= tri_len; k++) {
            iu = idx_i[k]; ju = idx_j[k]
            s2[iu, ju] = s2_all[hi, k]
            s2[ju, iu] = s2[iu, ju]
        }

        X_ev = X_d[|(hi - d + 1, 1) \ (hi, p)|]
        r_ev = r_d[|(hi - d + 1, 1) \ (hi, 1)|]
        d0 = sum(r_ev)
        rx_ev = r_ev :* X_ev
        d1 = colsum(rx_ev)
        d2 = quadcross(rx_ev, X_ev)

        if (d == 1) {
            xbar = s1 / s0
            v_blk = s2 / s0 - cross(xbar, xbar)
        } else {
            xbar = J(1, p, 0)
            v_blk = J(p, p, 0)
            for (l = 0; l < d; l++) {
                phi = l / d
                a0 = s0 - phi * d0
                a1 = s1 - phi * d1
                xbar_l = a1 / a0
                xbar = xbar + xbar_l
                a2 = s2 - phi * d2
                v_l = a2 / a0 - cross(xbar_l, xbar_l)
                v_blk = v_blk + v_l
            }
            xbar = xbar / d
            v_blk = v_blk / d
        }

        blk_t[b_out] = t_d[hi]
        blk_d[b_out] = d
        blk_v[b_out, .] = rowshape(v_blk, 1)
        b_out--

        for (l = 1; l <= d; l++) {
            ev_times[idx - d + l] = t_d[hi]
            u_res[idx - d + l, .] = X_ev[l, .] - xbar
        }
        idx = idx - d
    }

    // Left-continuous KM transform matching R survival::cox.zph(transform = "km")
    g = 1.0 :- step_left_lookup_vec(km_times, km_surv, ev_times, 1.0)
    g_c = g :- mean(g)

    g_blk = 1.0 :- step_left_lookup_vec(km_times, km_surv, blk_t, 1.0)
    gc_blk = g_blk :- mean(g)

    scaled = J(d_total, 1, beta) + d_total * (u_res * cov_beta')
    u_g = g_c' * u_res

    a_mat = J(p, p, 0)
    b_mat = J(p, p, 0)
    for (b = 1; b <= nb; b++) {
        v_blk = rowshape(blk_v[b, .], p)
        a_mat = a_mat + (blk_d[b] * gc_blk[b]^2) * v_blk
        b_mat = b_mat + (blk_d[b] * gc_blk[b]) * v_blk
    }
    i_g = a_mat - b_mat * cov_beta * b_mat
    i_g = 0.5 * (i_g + i_g')

    res.n_events = d_total
    res.global_stat = max((u_g * invsym(i_g) * u_g', 0.0))
    res.global_df = p
    res.global_p = chi2tail(p, res.global_stat)

    res.rho = J(p, 1, 0)
    res.chi2 = J(p, 1, 0)
    res.p_value = J(p, 1, 0)
    for (iu = 1; iu <= p; iu++) {
        c_mat = correlation((g_c, scaled[., iu]))
        res.rho[iu] = c_mat[1, 2]
        if (i_g[iu, iu] > 1e-15) {
            res.chi2[iu] = max((u_g[iu]^2 / i_g[iu, iu], 0.0))
        } else {
            res.chi2[iu] = 0.0
        }
        res.p_value[iu] = chi2tail(1, res.chi2[iu])
    }
    return(res)
}

struct KmNaRes {
    real colvector times, n_risk, n_event, survival, std_err, lower_ci, upper_ci
    real colvector eval_times, eval_survival, na_cum_hazard, na_std_err
}

struct KmNaRes scalar km_na_mata(real colvector times, real colvector events, real scalar alpha)
{
    struct KmNaRes scalar res
    real scalar z, n, m, i, hit
    real colvector ord, t_s, e_s, u_t, counts, d_ev, y, mask, km_t, km_y, km_d
    real colvector log_s, surv, gw_inc, gw_cum, sigma_log, se, lci, uci, na_h, na_v, na_se
    real matrix info, agg

    z = invnormal(1.0 - 0.5 * alpha)
    n = length(times)
    ord = order(times, 1)
    t_s = times[ord]
    e_s = events[ord]

    info = panelsetup(t_s, 1)
    m = rows(info)
    u_t = t_s[info[., 1]]
    agg = panelsum((J(n, 1, 1), e_s), info)
    counts = agg[., 1]
    d_ev = agg[., 2]

    y = J(m, 1, 0)
    y[m] = counts[m]
    for (i = m - 1; i >= 1; i--) y[i] = y[i + 1] + counts[i]

    mask = d_ev :> 0
    km_t = select(u_t, mask)
    km_y = select(y, mask)
    km_d = select(d_ev, mask)

    m = length(km_t)
    log_s = J(m, 1, 0)
    surv = J(m, 1, 0)
    gw_inc = J(m, 1, 0)
    gw_cum = J(m, 1, 0)
    se = J(m, 1, 0)
    lci = J(m, 1, 0)
    uci = J(m, 1, 0)

    hit = 0
    for (i = 1; i <= m; i++) {
        if (hit == 0 && km_d[i] < km_y[i]) {
            log_s[i] = ln1p(-km_d[i] / km_y[i])
            gw_inc[i] = km_d[i] / (km_y[i] * (km_y[i] - km_d[i]))
        } else {
            hit = 1
        }
        if (i == 1) {
            surv[i] = (hit ? 0.0 : exp(log_s[i]))
            gw_cum[i] = (hit ? 0.0 : gw_inc[i])
        } else {
            surv[i] = (hit ? 0.0 : surv[i - 1] * exp(log_s[i]))
            gw_cum[i] = (hit ? 0.0 : gw_cum[i - 1] + gw_inc[i])
        }
        if (hit == 0 && surv[i] > 0.0) {
            sigma_log = sqrt(max((gw_cum[i], 0.0)))
            se[i] = surv[i] * sigma_log
            lci[i] = min((max((surv[i] * exp(-z * sigma_log), 0.0)), 1.0))
            uci[i] = min((max((surv[i] * exp(z * sigma_log), 0.0)), 1.0))
        }
    }

    na_h = runningsum(km_d :/ km_y)
    na_v = runningsum(km_d :/ (km_y :^ 2))
    na_se = sqrt(rowmax((na_v, J(m, 1, 0))))

    res.times = km_t
    res.n_risk = km_y
    res.n_event = km_d
    res.survival = surv
    res.std_err = se
    res.lower_ci = lci
    res.upper_ci = uci
    res.eval_times = eval_quantile_times_mata(times)
    res.eval_survival = step_lookup_vec(km_t, surv, res.eval_times, 1.0)
    res.na_cum_hazard = na_h
    res.na_std_err = na_se
    return(res)
}

struct RmstRes {
    real scalar tau, rmst, variance, std_err, lower_ci, upper_ci, rmtl, rmtl_lower_ci, rmtl_upper_ci
}

struct RmstRes scalar rmst_from_km_mata(
    real colvector km_times,
    real colvector n_risk,
    real colvector n_event,
    real colvector surv,
    real scalar tau,
    real scalar alpha
)
{
    struct RmstRes scalar res
    real scalar z, m, s_idx, e_idx, k, s0, n_sub, variance, rmst_val
    real colvector t_sub, s_sub, edges, levels, step_areas, tail_areas, y_sub, d_sub, a_k, var_terms
    real colvector alive, y0, d0, a0

    z = invnormal(1.0 - 0.5 * alpha)
    m = length(km_times)

    s_idx = 1
    while (s_idx <= m && km_times[s_idx] <= 0.0) s_idx++
    e_idx = s_idx
    while (e_idx <= m && km_times[e_idx] < tau) e_idx++

    s0 = step_lookup_vec(km_times, surv, (0.0), 1.0)[1]
    n_sub = e_idx - s_idx

    if (n_sub > 0) {
        t_sub = km_times[|s_idx \ (e_idx - 1)|]
        s_sub = surv[|s_idx \ (e_idx - 1)|]
        edges = (0.0 \ t_sub \ tau)
        levels = (s0 \ s_sub)
    } else {
        edges = (0.0 \ tau)
        levels = (s0)
    }

    step_areas = levels :* (edges[|2 \ rows(edges)|] - edges[|1 \ (rows(edges) - 1)|])
    tail_areas = J(rows(step_areas), 1, 0)
    tail_areas[rows(step_areas)] = step_areas[rows(step_areas)]
    for (k = rows(step_areas) - 1; k >= 1; k--) {
        tail_areas[k] = tail_areas[k + 1] + step_areas[k]
    }
    rmst_val = tail_areas[1]

    variance = 0.0
    if (n_sub > 0) {
        y_sub = n_risk[|s_idx \ (e_idx - 1)|]
        d_sub = n_event[|s_idx \ (e_idx - 1)|]
        a_k = tail_areas[|2 \ rows(tail_areas)|]
        alive = y_sub :> d_sub
        var_terms = (alive :* (d_sub :/ (y_sub :* rowmax((y_sub - d_sub, J(n_sub, 1, 1)))))) :* (a_k :^ 2)
        variance = sum(var_terms)
    }
    if (s_idx > 1) {
        y0 = n_risk[|1 \ (s_idx - 1)|]
        d0 = n_event[|1 \ (s_idx - 1)|]
        a0 = y0 :> d0
        variance = variance + sum(a0 :* (d0 :/ (y0 :* rowmax((y0 - d0, J(s_idx - 1, 1, 1)))))) * (rmst_val^2)
    }

    res.tau = tau
    res.rmst = rmst_val
    res.variance = variance
    res.std_err = sqrt(max((variance, 0.0)))
    res.lower_ci = rmst_val - z * res.std_err
    res.upper_ci = rmst_val + z * res.std_err
    res.rmtl = tau - rmst_val
    res.rmtl_lower_ci = res.rmtl - z * res.std_err
    res.rmtl_upper_ci = res.rmtl + z * res.std_err
    return(res)
}

struct RmstCmpRes {
    real scalar tau, arm0_rmst, arm0_se, arm1_rmst, arm1_se
    real scalar diff, diff_se, diff_lower_ci, diff_upper_ci, diff_p_value
    real scalar ratio, ratio_lower_ci, ratio_upper_ci, ratio_p_value
}

struct RmstCmpRes scalar rmst_compare_mata(
    real colvector times,
    real colvector events,
    real colvector arm,
    real scalar tau,
    real scalar alpha
)
{
    struct RmstCmpRes scalar res
    struct KmNaRes scalar km0, km1
    struct RmstRes scalar r0, r1
    real scalar z, tau_cmp, log_r_se
    real colvector m0, m1

    z = invnormal(1.0 - 0.5 * alpha)
    m0 = arm :== 0
    m1 = arm :== 1
    tau_cmp = min((tau, max(select(times, m0)), max(select(times, m1))))

    km0 = km_na_mata(select(times, m0), select(events, m0), alpha)
    km1 = km_na_mata(select(times, m1), select(events, m1), alpha)
    r0 = rmst_from_km_mata(km0.times, km0.n_risk, km0.n_event, km0.survival, tau_cmp, alpha)
    r1 = rmst_from_km_mata(km1.times, km1.n_risk, km1.n_event, km1.survival, tau_cmp, alpha)

    res.tau = tau_cmp
    res.arm0_rmst = r0.rmst
    res.arm0_se = r0.std_err
    res.arm1_rmst = r1.rmst
    res.arm1_se = r1.std_err
    res.diff = r1.rmst - r0.rmst
    res.diff_se = sqrt(r1.variance + r0.variance)
    res.diff_lower_ci = res.diff - z * res.diff_se
    res.diff_upper_ci = res.diff + z * res.diff_se
    res.diff_p_value = (res.diff_se > 0 ? 2.0 * normal(-abs(res.diff / res.diff_se)) : (res.diff == 0 ? 1.0 : 0.0))
    res.ratio = r1.rmst / r0.rmst
    log_r_se = sqrt(r1.variance / (r1.rmst^2) + r0.variance / (r0.rmst^2))
    res.ratio_lower_ci = res.ratio * exp(-z * log_r_se)
    res.ratio_upper_ci = res.ratio * exp(z * log_r_se)
    res.ratio_p_value = (log_r_se > 0 ? 2.0 * normal(-abs(ln(res.ratio) / log_r_se)) : (res.ratio == 1.0 ? 1.0 : 0.0))
    return(res)
}

struct AjCifRes {
    real scalar target_cause
    real colvector times, cif, std_err, lower_ci, upper_ci, eval_times, eval_cif
}

struct AjCifRes scalar aalen_johansen_mata(
    real colvector times,
    real colvector status,
    real scalar target_cause,
    real scalar alpha
)
{
    struct AjCifRes scalar res
    real scalar z, n, m, i, hit, cum_ls, f_val, se_val, denom, arg, w
    real colvector ord, t_s, st_s, u_t, counts, dc_all, da_all, y_all, mask
    real colvector t_ev, y, dc, da, s_all, s_left, cif
    real colvector a_m, b_m, c_m, p0, p1, p2, q0, r0, r1, var_v, se, lci, uci
    real matrix info, agg

    z = invnormal(1.0 - 0.5 * alpha)
    n = length(times)
    ord = order(times, 1)
    t_s = times[ord]
    st_s = status[ord]

    info = panelsetup(t_s, 1)
    m = rows(info)
    u_t = t_s[info[., 1]]
    agg = panelsum((J(n, 1, 1), st_s :== target_cause, st_s :>= 1), info)
    counts = agg[., 1]
    dc_all = agg[., 2]
    da_all = agg[., 3]

    y_all = J(m, 1, 0)
    y_all[m] = counts[m]
    for (i = m - 1; i >= 1; i--) y_all[i] = y_all[i + 1] + counts[i]

    mask = da_all :> 0
    t_ev = select(u_t, mask)
    y = select(y_all, mask)
    dc = select(dc_all, mask)
    da = select(da_all, mask)

    m = length(t_ev)
    s_all = J(m, 1, 0)
    s_left = J(m, 1, 1)
    a_m = J(m, 1, 0)
    hit = 0
    cum_ls = 0.0
    for (i = 1; i <= m; i++) {
        if (hit == 0 && da[i] < y[i]) {
            cum_ls = cum_ls + ln1p(-da[i] / y[i])
            s_all[i] = exp(cum_ls)
            a_m[i] = da[i] / (y[i] * (y[i] - da[i]))
        } else {
            hit = 1
            s_all[i] = 0.0
        }
        if (i > 1) s_left[i] = s_all[i - 1]
    }

    cif = runningsum(s_left :* (dc :/ y))
    b_m = (s_left :^ 2) :* dc :* (y - dc) :/ (y :^ 3)
    c_m = s_left :* dc :/ (y :^ 2)

    p0 = runningsum(a_m)
    p1 = runningsum(cif :* a_m)
    p2 = runningsum((cif :^ 2) :* a_m)
    q0 = runningsum(b_m)
    r0 = runningsum(c_m)
    r1 = runningsum(cif :* c_m)

    var_v = (cif :^ 2) :* p0 - 2.0 * cif :* p1 + p2 + q0 - 2.0 * cif :* r0 + 2.0 * r1
    se = sqrt(rowmax((var_v, J(m, 1, 0))))

    // Choudhury (2002) log-log confidence intervals on F_k(t) bounded in [0, 1] (matches coxph-core).
    lci = J(m, 1, 0)
    uci = J(m, 1, 0)
    for (i = 1; i <= m; i++) {
        f_val = cif[i]
        se_val = se[i]
        if (f_val <= 0.0) {
            lci[i] = 0.0
            uci[i] = 0.0
        } else if (f_val >= 1.0 || se_val <= 0.0) {
            lci[i] = min((max((f_val, 0.0)), 1.0))
            uci[i] = min((max((f_val, 0.0)), 1.0))
        } else {
            denom = f_val * (-ln(f_val))
            if (denom > 0.0) {
                arg = z * se_val / denom
                if (arg > 700.0) {
                    lci[i] = 0.0
                    uci[i] = 1.0
                } else {
                    w = exp(arg)
                    lci[i] = min((max((f_val ^ w, 0.0)), 1.0))
                    uci[i] = min((max((f_val ^ (1.0 / w), 0.0)), 1.0))
                }
            } else {
                lci[i] = min((max((f_val - z * se_val, 0.0)), 1.0))
                uci[i] = min((max((f_val + z * se_val, 0.0)), 1.0))
            }
        }
    }

    res.target_cause = target_cause
    res.times = t_ev
    res.cif = cif
    res.std_err = se
    res.lower_ci = lci
    res.upper_ci = uci
    res.eval_times = eval_quantile_times_mata(times)
    res.eval_cif = step_lookup_vec(t_ev, cif, res.eval_times, 0.0)
    return(res)
}

struct FineGrayRes {
    real scalar target_cause, n_obs, n_events_primary, n_events_competing, n_censored
    real scalar iterations, converged, log_likelihood_null, log_likelihood
    real rowvector coefficients, std_errors, naive_std_errors, sub_hazard_ratios
}

struct FineGrayRes scalar fine_gray_mata(
    real colvector times_in,
    real colvector status_in,
    real matrix X_raw_in,
    real scalar target_cause
)
{
    struct FineGrayRes scalar res
    struct KmNaRes scalar km_c
    real scalar n, p, m, mp, iu, ju, k, tri_len, max_iter, rel_tol, beta_tol, grad_tol
    real scalar it, iters, converged, ll_null, ll, alpha_step, accepted, max_step, ll_c, d_ll, max_eta, i_b
    real scalar try_idx, max_tries
    real colvector ord, times, status, u_t, g_left, inv_g, is_prim, is_comp, is_cens, d_prim, pm_blocks
    real colvector d_pm, g_pm, obs_inv_g, idx_i, idx_j, cens_ev, counts_blk, blk_of_obs
    real colvector lp, r, act_b0, comp_b0, act_s0, comp_s0, s0_t, s0_c, r_comp
    real colvector h_pm, pref_h, cum_h, gh_pm, suff_gh_inc, suff_gh, prim_idx_map, r_c, c_blocks, d_cens, pi_u
    real colvector comp_all_b0, comp_pref_0
    real matrix info, X_raw, mu, sd, X, x_outer_flat, d_prim_sum_x
    real matrix act_b1, act_b2, act_s1, act_s2, comp_b1, comp_b2, comp_s1, comp_s2, s1_t, s2_t
    real matrix xbar, xbar_c, xbar_outer, omega, omega_c, omega_inv_s, cov_naive, cov_fg_s, cov_fg
    real matrix h_pm_xb, pref_h_xb, cum_h_xb, gh_pm_xb, suff_gh_xb_inc, suff_gh_xb
    real matrix eta, comp_all_b1, comp_pref_1, q_c, q_over_pi, c_haz_term, cum_c_haz, q_over_pi_full, psi, infl, meat
    real rowvector total_prim_x, beta, cand, step, score, sc_c, omega_tri, inv_sd, beta_orig, naive_se, fg_se

    n = rows(X_raw_in)
    p = cols(X_raw_in)
    max_iter = 50
    rel_tol = 1e-11
    beta_tol = 1e-10
    grad_tol = 1e-9

    ord = order(times_in, 1)
    times = times_in[ord]
    status = status_in[ord]
    X_raw = X_raw_in[ord, .]

    mu = mean(X_raw)
    sd = sqrt(mean((X_raw :- mu) :^ 2))
    X = (X_raw :- mu) :/ sd

    cens_ev = (status :== 0)
    km_c = km_na_mata(times, cens_ev, 0.05)

    info = panelsetup(times, 1)
    m = rows(info)
    u_t = times[info[., 1]]
    counts_blk = info[., 2] - info[., 1] :+ 1

    g_left = step_left_lookup_vec(km_c.times, km_c.survival, u_t, 1.0)
    inv_g = (g_left :> 0) :/ rowmax((g_left, J(m, 1, 1e-300)))

    blk_of_obs = J(n, 1, 0)
    for (k = 1; k <= m; k++) {
        blk_of_obs[|info[k, 1] \ info[k, 2]|] = J(counts_blk[k], 1, k)
    }
    obs_inv_g = inv_g[blk_of_obs]

    is_prim = (status :== target_cause)
    is_comp = (status :!= 0) :& (status :!= target_cause)
    is_cens = (status :== 0)

    d_prim = panelsum(is_prim, info)
    pm_blocks = select(1::m, d_prim :> 0)
    mp = length(pm_blocks)
    d_pm = d_prim[pm_blocks]
    g_pm = g_left[pm_blocks]

    d_prim_sum_x = panelsum(X, is_prim, info)[pm_blocks, .]
    total_prim_x = colsum(d_prim_sum_x)

    tri_len = p * (p + 1) / 2
    idx_i = J(tri_len, 1, 0)
    idx_j = J(tri_len, 1, 0)
    k = 1
    for (iu = 1; iu <= p; iu++) {
        for (ju = iu; ju <= p; ju++) {
            idx_i[k] = iu
            idx_j[k] = ju
            k++
        }
    }
    x_outer_flat = X[., idx_i] :* X[., idx_j]

    beta = J(1, p, 0)
    ll = 0; score = J(1, p, 0); omega = J(p, p, 0); s0_t = J(mp, 1, 0); xbar = J(mp, p, 0)

    for (it = 0; it <= max_iter; it++) {
        if (it == 0) {
            cand = beta
        } else {
            step = (invsym(omega) * score')'
            max_step = max(abs(step))
            alpha_step = 1.0
            accepted = 0
        }

        max_tries = (it == 0 ? 1 : 20)
        for (try_idx = 1; try_idx <= max_tries; try_idx++) {
            if (it > 0) cand = beta + alpha_step * step
            lp = X * cand'
            max_eta = max(lp)
            r = exp(lp :- max_eta)

            act_b0 = panelsum(r, info)
            act_b1 = panelsum(X, r, info)
            act_b2 = panelsum(x_outer_flat, r, info)

            act_s0 = J(m, 1, 0); act_s1 = J(m, p, 0); act_s2 = J(m, tri_len, 0)
            act_s0[m] = act_b0[m]; act_s1[m, .] = act_b1[m, .]; act_s2[m, .] = act_b2[m, .]
            for (i_b = m - 1; i_b >= 1; i_b--) {
                act_s0[i_b] = act_s0[i_b + 1] + act_b0[i_b]
                act_s1[i_b, .] = act_s1[i_b + 1, .] + act_b1[i_b, .]
                act_s2[i_b, .] = act_s2[i_b + 1, .] + act_b2[i_b, .]
            }

            r_comp = is_comp :* r :* obs_inv_g
            comp_b0 = panelsum(r_comp, info)
            comp_b1 = panelsum(X, r_comp, info)
            comp_b2 = panelsum(x_outer_flat, r_comp, info)

            comp_s0 = (0 \ runningsum(comp_b0)[|1 \ (m - 1)|])
            comp_s1 = (J(1, p, 0) \ col_runningsum(comp_b1)[|(1, 1) \ (m - 1, p)|])
            comp_s2 = (J(1, tri_len, 0) \ col_runningsum(comp_b2)[|(1, 1) \ (m - 1, tri_len)|])

            s0_c = act_s0[pm_blocks] + g_pm :* comp_s0[pm_blocks]
            s1_t = act_s1[pm_blocks, .] + g_pm :* comp_s1[pm_blocks, .]
            s2_t = act_s2[pm_blocks, .] + g_pm :* comp_s2[pm_blocks, .]

            ll_c = sum(select(lp :- max_eta, is_prim)) - sum(d_pm :* ln(s0_c))
            xbar_c = s1_t :/ s0_c
            sc_c = total_prim_x - colsum(d_pm :* xbar_c)

            xbar_outer = xbar_c[., idx_i] :* xbar_c[., idx_j]
            omega_tri = colsum(d_pm :* (s2_t :/ s0_c - xbar_outer))
            omega_c = J(p, p, 0)
            for (k = 1; k <= tri_len; k++) {
                iu = idx_i[k]; ju = idx_j[k]
                omega_c[iu, ju] = omega_tri[k]
                omega_c[ju, iu] = omega_tri[k]
            }

            if (it == 0) {
                ll_null = ll_c; ll = ll_c; score = sc_c; omega = omega_c; s0_t = s0_c; xbar = xbar_c
                iters = 0; converged = 0
                break
            }
            if (!missing(ll_c) && ll_c >= ll - 1e-12 * (1.0 + abs(ll))) {
                d_ll = abs(ll_c - ll)
                beta = cand; ll = ll_c; score = sc_c; omega = omega_c; s0_t = s0_c; xbar = xbar_c
                accepted = 1
                iters = it
                if (d_ll <= rel_tol * (1.0 + abs(ll)) && max_step * alpha_step <= beta_tol && max(abs(score)) <= grad_tol) {
                    converged = 1
                }
                break
            }
            alpha_step = 0.5 * alpha_step
        }
        if (it > 0 && (converged == 1 || accepted == 0)) break
    }

    omega_inv_s = invsym(omega)
    inv_sd = 1.0 :/ sd
    beta_orig = beta :* inv_sd
    cov_naive = omega_inv_s :* (inv_sd' * inv_sd)
    naive_se = sqrt(colmax((diagonal(cov_naive)' \ J(1, p, 0))))

    // Fine & Gray (1999) O(N p) asymptotic sandwich variance: eta_i + psi_i
    lp = X * beta'
    max_eta = max(lp)
    r = exp(lp :- max_eta)

    h_pm = d_pm :/ s0_t
    h_pm_xb = h_pm :* xbar

    pref_h = J(m, 1, 0); pref_h_xb = J(m, p, 0)
    pref_h[pm_blocks] = h_pm
    pref_h_xb[pm_blocks, .] = h_pm_xb
    cum_h = runningsum(pref_h)
    cum_h_xb = col_runningsum(pref_h_xb)

    gh_pm = g_pm :* h_pm
    gh_pm_xb = g_pm :* h_pm_xb
    suff_gh_inc = J(m, 1, 0); suff_gh_xb_inc = J(m, p, 0)
    suff_gh_inc[pm_blocks] = gh_pm
    suff_gh_xb_inc[pm_blocks, .] = gh_pm_xb

    suff_gh = J(m, 1, 0); suff_gh_xb = J(m, p, 0)
    for (i_b = m - 1; i_b >= 1; i_b--) {
        suff_gh[i_b] = suff_gh[i_b + 1] + suff_gh_inc[i_b + 1]
        suff_gh_xb[i_b, .] = suff_gh_xb[i_b + 1, .] + suff_gh_xb_inc[i_b + 1, .]
    }

    eta = -(r :* cum_h[blk_of_obs]) :* X + r :* cum_h_xb[blk_of_obs, .]
    prim_idx_map = J(m, 1, 1)
    prim_idx_map[pm_blocks] = 1::mp
    eta = eta + is_prim :* (X - xbar[prim_idx_map[blk_of_obs], .])
    r_c = is_comp :* r :* obs_inv_g
    eta = eta - (r_c :* suff_gh[blk_of_obs]) :* X + r_c :* suff_gh_xb[blk_of_obs, .]

    comp_all_b0 = panelsum(r_c, info)
    comp_all_b1 = panelsum(X, r_c, info)
    comp_pref_0 = runningsum(comp_all_b0)
    comp_pref_1 = col_runningsum(comp_all_b1)

    d_cens = panelsum(is_cens, info)
    pi_u = J(m, 1, 0)
    pi_u[m] = counts_blk[m]
    for (i_b = m - 1; i_b >= 1; i_b--) pi_u[i_b] = pi_u[i_b + 1] + counts_blk[i_b]

    c_blocks = select(1::m, d_cens :> 0)
    // Exact Fine & Gray (1999, eq. 9) sign: +(comp_pref_1 * suff_gh - comp_pref_0 * suff_gh_xb)
    q_c = (comp_pref_1[c_blocks, .] :* suff_gh[c_blocks] - comp_pref_0[c_blocks] :* suff_gh_xb[c_blocks, .])
    q_over_pi = q_c :/ pi_u[c_blocks]

    c_haz_term = J(m, p, 0)
    c_haz_term[c_blocks, .] = q_over_pi :* (d_cens[c_blocks] :/ pi_u[c_blocks])
    cum_c_haz = col_runningsum(c_haz_term)

    q_over_pi_full = J(m, p, 0)
    q_over_pi_full[c_blocks, .] = q_over_pi
    psi = -cum_c_haz[blk_of_obs, .] + is_cens :* q_over_pi_full[blk_of_obs, .]

    infl = eta + psi
    meat = quadcross(infl, infl)
    cov_fg_s = omega_inv_s * meat * omega_inv_s
    cov_fg = cov_fg_s :* (inv_sd' * inv_sd)
    fg_se = sqrt(colmax((diagonal(cov_fg)' \ J(1, p, 0))))

    res.target_cause = target_cause
    res.n_obs = n
    res.n_events_primary = sum(is_prim)
    res.n_events_competing = sum(is_comp)
    res.n_censored = sum(is_cens)
    res.iterations = iters
    res.converged = converged
    res.log_likelihood_null = ll_null
    res.log_likelihood = ll
    res.coefficients = beta_orig
    res.std_errors = fg_se
    res.naive_std_errors = naive_se
    res.sub_hazard_ratios = exp(beta_orig)
    return(res)
}

struct DatasetBenchRes {
    string scalar csv_path
    real scalar n_obs, n_events, has_strata, has_cr
    real scalar io_ms, cox_unstrat_efron_ms, median_ms, median_e2e_ms, cox_breslow_ms
    real scalar km_ms, schoenfeld_ms, rmst_ms, aj_cif_ms, fine_gray_ms
    string rowvector covs
    real rowvector bench_runs_ms
    real rowvector b_efron, se_efron, rse_efron
    real scalar ll0_efron, ll_efron, wald_efron_stat, conc_efron
    struct CoxScoreRes scalar score_efron
    real rowvector b_breslow, se_breslow
    real scalar ll0_breslow, ll_breslow
    real rowvector b_strat, se_strat, rse_strat
    real scalar ll0_strat, ll_strat, wald_strat_stat
    struct KmNaRes scalar km_res
    struct ZphRes scalar zph_res
    struct RmstRes scalar rmst_res
    struct RmstCmpRes scalar rmst_cmp
    struct AjCifRes scalar aj_res
    struct FineGrayRes scalar fg_res
}

g_parity_res = DatasetBenchRes()
g_scale_res = DatasetBenchRes()

void finalize_dataset_mata(string scalar csv_path, string scalar covs_str, string scalar prefix)
{
    struct DatasetBenchRes scalar ds
    real colvector t_v, e_v, st_v, arm_v, strat_v
    real matrix X_m, V_e, Vrob_e, V_b, V_s, Vrob_s
    real scalar tau, use_stata_slow

    ds.csv_path = csv_path
    ds.covs = tokens(covs_str)
    ds.n_obs = st_nobs()
    t_v = st_data(., "time")
    e_v = st_data(., "event")
    st_v = st_data(., "status")
    strat_v = st_data(., "stratum")
    arm_v = st_data(., "treatment")
    X_m = st_data(., ds.covs)

    ds.n_events = sum(e_v)
    ds.has_strata = 1
    ds.has_cr = 1
    use_stata_slow = (ds.n_obs <= 5000)

    ds.io_ms = strtoreal(st_local("io_ms"))
    ds.cox_unstrat_efron_ms = strtoreal(st_local("cox_unstrat_efron_ms"))
    ds.cox_breslow_ms = strtoreal(st_local("cox_breslow_ms"))
    ds.bench_runs_ms = st_matrix(prefix + "_runs")
    ds.median_ms = median_row(ds.bench_runs_ms)
    ds.median_e2e_ms = ds.io_ms + ds.median_ms

    ds.b_efron = st_matrix(prefix + "_b_e")
    V_e = st_matrix(prefix + "_V_e")
    ds.se_efron = sqrt(diagonal(V_e))'
    if (use_stata_slow) {
        Vrob_e = st_matrix(prefix + "_Vrob_e")
        ds.conc_efron = st_numscalar(prefix + "_conc_e")
    } else {
        Vrob_e = lin_wei_robust_cov_efron_mata(t_v, e_v, X_m, ds.b_efron, V_e, strat_v, 0)
        ds.conc_efron = concordance_fenwick_mata(t_v, e_v, X_m * ds.b_efron')
    }
    ds.rse_efron = sqrt(diagonal(Vrob_e))'
    ds.ll0_efron = st_numscalar(prefix + "_ll0_e")
    ds.ll_efron = st_numscalar(prefix + "_ll_e")
    ds.wald_efron_stat = ds.b_efron * invsym(Vrob_e) * ds.b_efron'
    ds.score_efron = cox_score_efron_mata(t_v, e_v, X_m)

    ds.b_breslow = st_matrix(prefix + "_b_b")
    V_b = st_matrix(prefix + "_V_b")
    ds.se_breslow = sqrt(diagonal(V_b))'
    ds.ll0_breslow = st_numscalar(prefix + "_ll0_b")
    ds.ll_breslow = st_numscalar(prefix + "_ll_b")

    ds.b_strat = st_matrix(prefix + "_b_s")
    V_s = st_matrix(prefix + "_V_s")
    ds.se_strat = sqrt(diagonal(V_s))'
    if (use_stata_slow) {
        Vrob_s = st_matrix(prefix + "_Vrob_s")
    } else {
        Vrob_s = lin_wei_robust_cov_efron_mata(t_v, e_v, X_m, ds.b_strat, V_s, strat_v, 1)
    }
    ds.rse_strat = sqrt(diagonal(Vrob_s))'
    ds.ll0_strat = st_numscalar(prefix + "_ll0_s")
    ds.ll_strat = st_numscalar(prefix + "_ll_s")
    ds.wald_strat_stat = ds.b_strat * invsym(Vrob_s) * ds.b_strat'

    // KM & Nelson-Aalen: report native Stata sts generate timing without double-counting Mata helper
    ds.km_res = km_na_mata(t_v, e_v, 0.05)
    ds.km_ms = strtoreal(st_local("sts_ms"))

    // Schoenfeld exact score test (Grambsch & Therneau, 1994)
    timer_clear(21)
    timer_on(21)
    ds.zph_res = schoenfeld_exact_mata(t_v, e_v, X_m, ds.b_efron, V_e, ds.km_res.times, ds.km_res.survival)
    timer_off(21)
    ds.schoenfeld_ms = timer_value(21)[1] * 1000.0

    // RMST & two-sample RMST comparison
    tau = default_rmst_tau_mata(t_v)
    timer_clear(22)
    timer_on(22)
    ds.rmst_res = rmst_from_km_mata(ds.km_res.times, ds.km_res.n_risk, ds.km_res.n_event, ds.km_res.survival, tau, 0.05)
    timer_off(22)
    ds.rmst_ms = timer_value(22)[1] * 1000.0
    ds.rmst_cmp = rmst_compare_mata(t_v, e_v, arm_v, tau, 0.05)

    // Aalen-Johansen CIF
    timer_clear(23)
    timer_on(23)
    ds.aj_res = aalen_johansen_mata(t_v, st_v, 1, 0.05)
    timer_off(23)
    ds.aj_cif_ms = timer_value(23)[1] * 1000.0

    // Fine & Gray (1999) IPCW subdistribution hazards
    timer_clear(24)
    timer_on(24)
    ds.fg_res = fine_gray_mata(t_v, st_v, X_m, 1)
    timer_off(24)
    ds.fine_gray_ms = timer_value(24)[1] * 1000.0

    external struct DatasetBenchRes scalar g_parity_res, g_scale_res
    if (prefix == "p") {
        g_parity_res = ds
    } else {
        g_scale_res = ds
    }
}

void write_dataset_json(struct DatasetBenchRes scalar ds)
{
    real scalar p, i, lrt_efron, lrt_strat
    string scalar q
    q = char(34)
    p = length(ds.covs)

    fw_chunk("{")
    fw_chunk(q + "input" + q + ":" + json_escape(ds.csv_path) + ",")
    fw_chunk(q + "n_obs" + q + ":" + json_int(ds.n_obs) + ",")
    fw_chunk(q + "n_events" + q + ":" + json_int(ds.n_events) + ",")
    fw_chunk(q + "n_covariates" + q + ":" + json_int(p) + ",")
    fw_chunk(q + "covariates" + q + ":"); fw_str_array(ds.covs); fw_chunk(",")
    fw_chunk(q + "has_strata" + q + ":" + (ds.has_strata ? "true" : "false") + ",")
    fw_chunk(q + "has_competing_risks" + q + ":" + (ds.has_cr ? "true" : "false") + ",")
    fw_chunk(q + "io_ms" + q + ":" + json_num(ds.io_ms) + ",")
    fw_chunk(q + "cox_unstrat_efron_ms" + q + ":" + json_num(ds.cox_unstrat_efron_ms) + ",")
    fw_chunk(q + "bench_runs_ms" + q + ":"); fw_num_array(ds.bench_runs_ms); fw_chunk(",")
    fw_chunk(q + "median_ms" + q + ":" + json_num(ds.median_ms) + ",")
    fw_chunk(q + "median_e2e_ms" + q + ":" + json_num(ds.median_e2e_ms) + ",")

    // cox_efron
    lrt_efron = 2.0 * (ds.ll_efron - ds.ll0_efron)
    fw_chunk(q + "cox_efron" + q + ":{")
    fw_chunk(q + "coefficients" + q + ":"); fw_num_array(ds.b_efron); fw_chunk(",")
    fw_chunk(q + "std_errors" + q + ":"); fw_num_array(ds.se_efron); fw_chunk(",")
    fw_chunk(q + "hazard_ratios" + q + ":"); fw_num_array(exp(ds.b_efron)); fw_chunk(",")
    fw_chunk(q + "log_likelihood_null" + q + ":" + json_num(ds.ll0_efron) + ",")
    fw_chunk(q + "log_likelihood" + q + ":" + json_num(ds.ll_efron) + ",")
    fw_chunk(q + "lrt" + q + ":"); fw_chi2(lrt_efron, p, chi2tail(p, lrt_efron)); fw_chunk(",")
    fw_chunk(q + "wald" + q + ":"); fw_chi2(ds.wald_efron_stat, p, chi2tail(p, ds.wald_efron_stat)); fw_chunk(",")
    fw_chunk(q + "robust_std_errors" + q + ":"); fw_num_array(ds.rse_efron); fw_chunk(",")
    fw_chunk(q + "concordance" + q + ":" + json_num(ds.conc_efron) + ",")
    fw_chunk(q + "score" + q + ":"); fw_chi2(ds.score_efron.statistic, ds.score_efron.df, ds.score_efron.p_value)
    fw_chunk("},")

    // cox_breslow
    fw_chunk(q + "cox_breslow_ms" + q + ":" + json_num(ds.cox_breslow_ms) + ",")
    fw_chunk(q + "cox_breslow" + q + ":{")
    fw_chunk(q + "coefficients" + q + ":"); fw_num_array(ds.b_breslow); fw_chunk(",")
    fw_chunk(q + "std_errors" + q + ":"); fw_num_array(ds.se_breslow); fw_chunk(",")
    fw_chunk(q + "hazard_ratios" + q + ":"); fw_num_array(exp(ds.b_breslow)); fw_chunk(",")
    fw_chunk(q + "log_likelihood_null" + q + ":" + json_num(ds.ll0_breslow) + ",")
    fw_chunk(q + "log_likelihood" + q + ":" + json_num(ds.ll_breslow))
    fw_chunk("},")

    // cox_stratified
    lrt_strat = 2.0 * (ds.ll_strat - ds.ll0_strat)
    fw_chunk(q + "cox_stratified" + q + ":{")
    fw_chunk(q + "coefficients" + q + ":"); fw_num_array(ds.b_strat); fw_chunk(",")
    fw_chunk(q + "std_errors" + q + ":"); fw_num_array(ds.se_strat); fw_chunk(",")
    fw_chunk(q + "hazard_ratios" + q + ":"); fw_num_array(exp(ds.b_strat)); fw_chunk(",")
    fw_chunk(q + "log_likelihood_null" + q + ":" + json_num(ds.ll0_strat) + ",")
    fw_chunk(q + "log_likelihood" + q + ":" + json_num(ds.ll_strat) + ",")
    fw_chunk(q + "lrt" + q + ":"); fw_chi2(lrt_strat, p, chi2tail(p, lrt_strat)); fw_chunk(",")
    fw_chunk(q + "wald" + q + ":"); fw_chi2(ds.wald_strat_stat, p, chi2tail(p, ds.wald_strat_stat)); fw_chunk(",")
    fw_chunk(q + "robust_std_errors" + q + ":"); fw_num_array(ds.rse_strat)
    fw_chunk("},")

    // kaplan_meier
    fw_chunk(q + "km_ms" + q + ":" + json_num(ds.km_ms) + ",")
    fw_chunk(q + "kaplan_meier" + q + ":{")
    fw_chunk(q + "times" + q + ":"); fw_num_array(ds.km_res.times); fw_chunk(",")
    fw_chunk(q + "n_risk" + q + ":"); fw_num_array(ds.km_res.n_risk); fw_chunk(",")
    fw_chunk(q + "n_event" + q + ":"); fw_num_array(ds.km_res.n_event); fw_chunk(",")
    fw_chunk(q + "survival" + q + ":"); fw_num_array(ds.km_res.survival); fw_chunk(",")
    fw_chunk(q + "std_err" + q + ":"); fw_num_array(ds.km_res.std_err); fw_chunk(",")
    fw_chunk(q + "lower_ci" + q + ":"); fw_num_array(ds.km_res.lower_ci); fw_chunk(",")
    fw_chunk(q + "upper_ci" + q + ":"); fw_num_array(ds.km_res.upper_ci); fw_chunk(",")
    fw_chunk(q + "eval_times" + q + ":"); fw_num_array(ds.km_res.eval_times); fw_chunk(",")
    fw_chunk(q + "eval_survival" + q + ":"); fw_num_array(ds.km_res.eval_survival); fw_chunk(",")
    fw_chunk(q + "nelson_aalen_cum_hazard" + q + ":"); fw_num_array(ds.km_res.na_cum_hazard); fw_chunk(",")
    fw_chunk(q + "nelson_aalen_std_err" + q + ":"); fw_num_array(ds.km_res.na_std_err)
    fw_chunk("},")

    // schoenfeld
    fw_chunk(q + "schoenfeld_ms" + q + ":" + json_num(ds.schoenfeld_ms) + ",")
    fw_chunk(q + "schoenfeld" + q + ":{")
    fw_chunk(q + "n_events" + q + ":" + json_int(ds.zph_res.n_events) + ",")
    fw_chunk(q + "global_test" + q + ":"); fw_chi2(ds.zph_res.global_stat, ds.zph_res.global_df, ds.zph_res.global_p); fw_chunk(",")
    fw_chunk(q + "covariate_tests" + q + ":[")
    for (i = 1; i <= p; i++) {
        if (i > 1) fw_chunk(",")
        fw_chunk("{" + q + "name" + q + ":" + json_escape(ds.covs[i]) + "," + ///
            q + "rho" + q + ":" + json_num(ds.zph_res.rho[i]) + "," + ///
            q + "chi2" + q + ":" + json_num(ds.zph_res.chi2[i]) + "," + ///
            q + "p_value" + q + ":" + json_num(ds.zph_res.p_value[i]) + "}")
    }
    fw_chunk("]},")

    // rmst
    fw_chunk(q + "rmst_ms" + q + ":" + json_num(ds.rmst_ms) + ",")
    fw_chunk(q + "rmst" + q + ":{")
    fw_chunk(q + "tau" + q + ":" + json_num(ds.rmst_res.tau) + ",")
    fw_chunk(q + "rmst" + q + ":" + json_num(ds.rmst_res.rmst) + ",")
    fw_chunk(q + "variance" + q + ":" + json_num(ds.rmst_res.variance) + ",")
    fw_chunk(q + "std_err" + q + ":" + json_num(ds.rmst_res.std_err) + ",")
    fw_chunk(q + "lower_ci" + q + ":" + json_num(ds.rmst_res.lower_ci) + ",")
    fw_chunk(q + "upper_ci" + q + ":" + json_num(ds.rmst_res.upper_ci) + ",")
    fw_chunk(q + "rmtl" + q + ":" + json_num(ds.rmst_res.rmtl) + ",")
    fw_chunk(q + "rmtl_lower_ci" + q + ":" + json_num(ds.rmst_res.rmtl_lower_ci) + ",")
    fw_chunk(q + "rmtl_upper_ci" + q + ":" + json_num(ds.rmst_res.rmtl_upper_ci))
    fw_chunk("},")

    // rmst_compare
    fw_chunk(q + "rmst_compare" + q + ":{")
    fw_chunk(q + "tau" + q + ":" + json_num(ds.rmst_cmp.tau) + ",")
    fw_chunk(q + "arm0_rmst" + q + ":" + json_num(ds.rmst_cmp.arm0_rmst) + ",")
    fw_chunk(q + "arm0_se" + q + ":" + json_num(ds.rmst_cmp.arm0_se) + ",")
    fw_chunk(q + "arm1_rmst" + q + ":" + json_num(ds.rmst_cmp.arm1_rmst) + ",")
    fw_chunk(q + "arm1_se" + q + ":" + json_num(ds.rmst_cmp.arm1_se) + ",")
    fw_chunk(q + "diff" + q + ":" + json_num(ds.rmst_cmp.diff) + ",")
    fw_chunk(q + "diff_se" + q + ":" + json_num(ds.rmst_cmp.diff_se) + ",")
    fw_chunk(q + "diff_lower_ci" + q + ":" + json_num(ds.rmst_cmp.diff_lower_ci) + ",")
    fw_chunk(q + "diff_upper_ci" + q + ":" + json_num(ds.rmst_cmp.diff_upper_ci) + ",")
    fw_chunk(q + "diff_p_value" + q + ":" + json_num(ds.rmst_cmp.diff_p_value) + ",")
    fw_chunk(q + "ratio" + q + ":" + json_num(ds.rmst_cmp.ratio) + ",")
    fw_chunk(q + "ratio_lower_ci" + q + ":" + json_num(ds.rmst_cmp.ratio_lower_ci) + ",")
    fw_chunk(q + "ratio_upper_ci" + q + ":" + json_num(ds.rmst_cmp.ratio_upper_ci) + ",")
    fw_chunk(q + "ratio_p_value" + q + ":" + json_num(ds.rmst_cmp.ratio_p_value))
    fw_chunk("},")

    // aalen_johansen_cif
    fw_chunk(q + "aj_cif_ms" + q + ":" + json_num(ds.aj_cif_ms) + ",")
    fw_chunk(q + "aalen_johansen_cif" + q + ":{")
    fw_chunk(q + "target_cause" + q + ":" + json_int(ds.aj_res.target_cause) + ",")
    fw_chunk(q + "times" + q + ":"); fw_num_array(ds.aj_res.times); fw_chunk(",")
    fw_chunk(q + "cif" + q + ":"); fw_num_array(ds.aj_res.cif); fw_chunk(",")
    fw_chunk(q + "std_err" + q + ":"); fw_num_array(ds.aj_res.std_err); fw_chunk(",")
    fw_chunk(q + "lower_ci" + q + ":"); fw_num_array(ds.aj_res.lower_ci); fw_chunk(",")
    fw_chunk(q + "upper_ci" + q + ":"); fw_num_array(ds.aj_res.upper_ci); fw_chunk(",")
    fw_chunk(q + "eval_times" + q + ":"); fw_num_array(ds.aj_res.eval_times); fw_chunk(",")
    fw_chunk(q + "eval_cif" + q + ":"); fw_num_array(ds.aj_res.eval_cif)
    fw_chunk("},")

    // fine_gray
    fw_chunk(q + "fine_gray_ms" + q + ":" + json_num(ds.fine_gray_ms) + ",")
    fw_chunk(q + "fine_gray" + q + ":{")
    fw_chunk(q + "target_cause" + q + ":" + json_int(ds.fg_res.target_cause) + ",")
    fw_chunk(q + "n_obs" + q + ":" + json_int(ds.fg_res.n_obs) + ",")
    fw_chunk(q + "n_events_primary" + q + ":" + json_int(ds.fg_res.n_events_primary) + ",")
    fw_chunk(q + "n_events_competing" + q + ":" + json_int(ds.fg_res.n_events_competing) + ",")
    fw_chunk(q + "n_censored" + q + ":" + json_int(ds.fg_res.n_censored) + ",")
    fw_chunk(q + "iterations" + q + ":" + json_int(ds.fg_res.iterations) + ",")
    fw_chunk(q + "converged" + q + ":" + (ds.fg_res.converged ? "true" : "false") + ",")
    fw_chunk(q + "log_likelihood_null" + q + ":" + json_num(ds.fg_res.log_likelihood_null) + ",")
    fw_chunk(q + "log_likelihood" + q + ":" + json_num(ds.fg_res.log_likelihood) + ",")
    fw_chunk(q + "coefficients" + q + ":"); fw_num_array(ds.fg_res.coefficients); fw_chunk(",")
    fw_chunk(q + "std_errors" + q + ":"); fw_num_array(ds.fg_res.std_errors); fw_chunk(",")
    fw_chunk(q + "naive_std_errors" + q + ":"); fw_num_array(ds.fg_res.naive_std_errors); fw_chunk(",")
    fw_chunk(q + "sub_hazard_ratios" + q + ":"); fw_num_array(ds.fg_res.sub_hazard_ratios)
    fw_chunk("}")

    fw_chunk("}")
}

void write_full_stata_json(string scalar stata_ver)
{
    external struct DatasetBenchRes scalar g_parity_res
    external struct DatasetBenchRes scalar g_scale_res
    string scalar q
    q = char(34)

    fw_chunk("{")
    fw_chunk(q + "engine" + q + ":" + json_escape("StataNow 19.5 SE") + ",")
    fw_chunk(q + "stata_version" + q + ":" + json_escape(stata_ver) + ",")
    fw_chunk(q + "parity_metrics" + q + ":")
    write_dataset_json(g_parity_res)
    fw_chunk(",")
    fw_chunk(q + "parity_ms" + q + ":" + json_num(g_parity_res.median_ms) + ",")
    fw_chunk(q + "scale_ms_median" + q + ":" + json_num(g_scale_res.median_ms) + ",")
    fw_chunk(q + "scale_runs_ms" + q + ":"); fw_num_array(g_scale_res.bench_runs_ms); fw_chunk(",")
    fw_chunk(q + "scale_n" + q + ":" + json_int(g_scale_res.n_obs) + ",")
    fw_chunk(q + "scale_io_ms" + q + ":" + json_num(g_scale_res.io_ms) + ",")
    fw_chunk(q + "scale_e2e_ms_median" + q + ":" + json_num(g_scale_res.median_e2e_ms) + ",")
    fw_chunk(q + "scale_km_ms" + q + ":" + json_num(g_scale_res.km_ms) + ",")
    fw_chunk(q + "scale_schoenfeld_ms" + q + ":" + json_num(g_scale_res.schoenfeld_ms) + ",")
    fw_chunk(q + "scale_rmst_ms" + q + ":" + json_num(g_scale_res.rmst_ms) + ",")
    fw_chunk(q + "scale_aj_cif_ms" + q + ":" + json_num(g_scale_res.aj_cif_ms) + ",")
    fw_chunk(q + "scale_fine_gray_ms" + q + ":" + json_num(g_scale_res.fine_gray_ms) + ",")
    fw_chunk(q + "scale_metrics" + q + ":")
    write_dataset_json(g_scale_res)
    fw_chunk("}" + char(10))
}

end

* ---------------------------------------------------------------------------
* Dataset runner program (Stata built-ins + Mata exact MATH_SPEC oracles)
* ---------------------------------------------------------------------------
program define run_coxph_dataset
    args csv_path warm_runs prefix timer_main

    local covs "le_birth_yr se_le_birth_yr bene_avg_age bene_avg_risk_scre avg_los_days stays_per_bene log_bene_cnt pymt_per_day_100 allowed_charge_ratio cost_share_ratio dual_pct treatment"

    timer clear 10
    timer on 10
    import delimited using "`csv_path'", clear
    quietly stset time, failure(event==1)
    timer off 10
    quietly timer list 10
    local io_ms = r(t10) * 1000.0

    local n_obs = _N

    * 1. Unstratified Cox PH (Efron) via Stata stcox
    timer clear 11
    timer on 11
    quietly stcox `covs', efron nohr tolerance(1e-12) ltolerance(1e-12) nrtolerance(1e-12)
    timer off 11
    quietly timer list 11
    local cox_unstrat_efron_ms = r(t11) * 1000.0

    matrix `prefix'_b_e = e(b)
    matrix `prefix'_V_e = e(V)
    scalar `prefix'_ll0_e = e(ll_0)
    scalar `prefix'_ll_e = e(ll)

    if (`n_obs' <= 5000) {
        quietly estat concordance
        scalar `prefix'_conc_e = r(C)

        * Built-in Stata estat phtest (exact Grambsch-Therneau score test follows in Mata)
        quietly estat phtest, km detail

        * Robust Lin-Wei sandwich SE (remove Stata N/(N-1) cluster-df multiplier)
        quietly stcox `covs', efron vce(robust) nohr tolerance(1e-12) ltolerance(1e-12) nrtolerance(1e-12)
        matrix `prefix'_Vrob_e = e(V) * ((`n_obs' - 1.0) / `n_obs')
    }

    * 2. Timed primary benchmark runs: Stratified Cox PH (Efron) via Stata stcox
    matrix `prefix'_runs = J(1, `warm_runs', 0)
    forvalues r_idx = 1/`warm_runs' {
        timer clear `timer_main'
        timer on `timer_main'
        quietly stcox `covs', strata(stratum) efron nohr tolerance(1e-12) ltolerance(1e-12) nrtolerance(1e-12)
        timer off `timer_main'
        quietly timer list `timer_main'
        local r_ms = r(t`timer_main') * 1000.0
        matrix `prefix'_runs[1, `r_idx'] = `r_ms'
    }
    matrix `prefix'_b_s = e(b)
    matrix `prefix'_V_s = e(V)
    scalar `prefix'_ll0_s = e(ll_0)
    scalar `prefix'_ll_s = e(ll)

    if (`n_obs' <= 5000) {
        quietly stcox `covs', strata(stratum) efron vce(robust) nohr tolerance(1e-12) ltolerance(1e-12) nrtolerance(1e-12)
        matrix `prefix'_Vrob_s = e(V) * ((`n_obs' - 1.0) / `n_obs')
    }

    * 3. Unstratified Cox PH (Breslow) via Stata stcox
    timer clear 12
    timer on 12
    quietly stcox `covs', breslow nohr tolerance(1e-12) ltolerance(1e-12) nrtolerance(1e-12)
    timer off 12
    quietly timer list 12
    local cox_breslow_ms = r(t12) * 1000.0

    matrix `prefix'_b_b = e(b)
    matrix `prefix'_V_b = e(V)
    scalar `prefix'_ll0_b = e(ll_0)
    scalar `prefix'_ll_b = e(ll)

    * 4. Built-in Stata Kaplan-Meier & Nelson-Aalen (sts generate)
    timer clear 13
    timer on 13
    quietly sts generate `prefix'_st_s = s `prefix'_st_se = se(s) `prefix'_st_na = na
    timer off 13
    quietly timer list 13
    local sts_ms = r(t13) * 1000.0

    * 5. Built-in Stata RMST verification via stci, rmean at default tau (N <= 5000)
    if (`n_obs' <= 5000) {
        preserve
        quietly sort time
        local tau_str : display %24.16g time[floor(((_N - 1) * 3) / 4) + 1]
        local tau_str = strtrim("`tau_str'")
        quietly stset time, failure(event==1) exit(time `tau_str')
        quietly stci, rmean
        scalar `prefix'_stci_rmean = r(rmean)
        scalar `prefix'_stci_se = r(se)
        restore
    }

    * 6. Compute exact MATH_SPEC oracles in Mata
    mata: finalize_dataset_mata("`csv_path'", "`covs'", "`prefix'")
end

* ---------------------------------------------------------------------------
* Main execution: parity.csv (timer 1) and scale.csv (timer 2)
* ---------------------------------------------------------------------------
run_coxph_dataset "benchmarks/data/parity.csv" 1 p 1
run_coxph_dataset "benchmarks/data/scale.csv" 3 s 2

local sver "`c(stata_version)'"
capture file close fh
file open fh using "benchmarks/stata_results.json", write replace
mata: write_full_stata_json("`sver'")
file close fh
macro drop COXPH_FW_BUF

mata: printf("Wrote benchmarks/stata_results.json | parity_ms=%9.2f | scale_ms_median=%9.2f | scale_fg_ms=%9.2f\n", g_parity_res.median_ms, g_scale_res.median_ms, g_scale_res.fine_gray_ms)

exit, clear
