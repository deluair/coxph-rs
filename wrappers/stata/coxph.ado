*! version 0.1.0  2026-12-29  Zero-dependency Stata wrapper for pure-Rust coxph-cli
*!
*! Calls the compiled Rust `coxph-cli` binary via a temporary CSV + `shell`,
*! parses the JSON output in built-in Mata (zero SSC packages required),
*! posts estimation results into `e()` (`e(b)`, `e(V)`, scalars, matrices,
*! macros) AND mirrors summary scalars + `r(table)` into `r()`.
*!
*! SYNTAX:
*!   coxph varlist [if] [in] [pw iw], [time(varname) event(varname)
*!         status(varname) strata(varname) offset(varname)
*!         model(cox|fine-gray) cause(integer 1) ties(efron|breslow)
*!         robust bootstrap(integer 0) level(cilevel) threads(integer 0)
*!         hr bin(string) noheader]
*!
*!   If time() and event() are omitted after `stset`, coxph automatically uses
*!   `_t` and `_d` (restricted to `_st == 1`).
*!
*!   Typing `coxph` without arguments replays the last estimation table.
*!
*! NOTE ON e(V):
*!   `coxph-cli` emits per-covariate standard errors (`std_errors`, plus
*!   `robust_std_errors` when `robust` is requested). `e(V)` is constructed as
*!   `diag(SE^2)` so `ereturn display`, single-parameter Wald z-tests, p-values,
*!   and hazard-ratio CIs are exact. Joint multi-parameter contrasts requiring
*!   off-diagonal covariances should use the global `e(chi2_wald)` / `e(chi2)`
*!   tests computed directly by the Rust engine.

program define coxph
    version 16.0

    * Replay previous estimation results if invoked with no arguments.
    if replay() {
        if `"`e(cmd)'"' != "coxph" {
            error 301
        }
        syntax [, Level(cilevel) HR NOHeader]
        _coxph_display_results, level(`level') `hr' `noheader'
        exit
    }

    syntax varlist(numeric) [if] [in] [pweight iweight] , ///
        [ TIME(varname numeric) EVENT(varname numeric) STATUS(varname numeric) ///
          STRATA(varname) OFFset(varname numeric) ///
          MODel(string) CAUSe(integer 1) TIES(string) ///
          ROBust BOOTstrap(integer 0) ///
          Level(cilevel) THReads(integer 0) ///
          HR BIN(string) NOHeader ]

    * Validate model choice.
    if `"`model'"' == "" {
        local model "cox"
    }
    else {
        local model = lower(trim(`"`model'"'))
        if `"`model'"' == "fine_gray" | `"`model'"' == "fg" {
            local model "fine-gray"
        }
        if !inlist(`"`model'"', "cox", "fine-gray") {
            di as err `"model() must be "cox" or "fine-gray""'
            exit 198
        }
    }

    * Validate tie-handling choice.
    if `"`ties'"' == "" {
        local ties = cond(`"`model'"' == "fine-gray", "breslow", "efron")
    }
    else {
        local ties = lower(trim(`"`ties'"'))
        if !inlist(`"`ties'"', "efron", "breslow") {
            di as err `"ties() must be "efron" or "breslow""'
            exit 198
        }
    }

    if `bootstrap' < 0 {
        di as err "bootstrap() must be a non-negative integer"
        exit 198
    }
    if `threads' < 0 {
        di as err "threads() must be a non-negative integer"
        exit 198
    }
    if `cause' < 1 | `cause' > 255 {
        di as err "cause() must be an integer in [1, 255]"
        exit 198
    }

    * Enforce model-specific option compatibility.
    if `"`model'"' == "fine-gray" {
        if `"`strata'"' != "" {
            di as err "strata() is not supported with model(fine-gray)"
            exit 198
        }
        if `"`offset'"' != "" {
            di as err "offset() is not supported with model(fine-gray)"
            exit 198
        }
        if "`robust'" != "" {
            di as err "robust is not needed with model(fine-gray); Fine-Gray sandwich SEs are always computed"
            exit 198
        }
        if `bootstrap' > 0 {
            di as err "bootstrap() is only supported with model(cox)"
            exit 198
        }
    }

    * Resolve time and event/status columns (with automatic `stset` fallback).
    local used_stset = 0
    if `"`model'"' == "cox" {
        if `"`time'"' == "" & `"`event'"' == "" {
            capture confirm numeric variable _t _d
            if _rc == 0 {
                local time "_t"
                local event "_d"
                local used_stset = 1
            }
            else {
                di as err "specify time(varname) and event(varname), or stset your data first"
                exit 198
            }
        }
        else if `"`time'"' == "" | `"`event'"' == "" {
            di as err "both time() and event() must be specified together"
            exit 198
        }
        local depvar "`event'"
    }
    else {
        if `"`time'"' == "" {
            capture confirm numeric variable _t
            if _rc == 0 {
                local time "_t"
                local used_stset = 1
            }
            else {
                di as err "specify time(varname) with model(fine-gray)"
                exit 198
            }
        }
        if `"`status'"' == "" {
            di as err "specify status(varname) with model(fine-gray)"
            exit 198
        }
        local depvar "`status'"
    }

    * Build sample indicator.
    marksample touse
    markout `touse' `time' `depvar'
    if `used_stset' {
        capture confirm numeric variable _st
        if _rc == 0 {
            quietly replace `touse' = 0 if _st != 1
        }
    }
    if `"`strata'"' != "" {
        markout `touse' `strata', strok
    }
    if `"`offset'"' != "" {
        markout `touse' `offset'
    }

    local has_weight = 0
    if `"`weight'"' != "" {
        tempvar wvar
        quietly gen double `wvar' `exp' if `touse'
        markout `touse' `wvar'
        local has_weight = 1
    }

    quietly count if `touse'
    if r(N) == 0 {
        error 2000
    }

    * Locate compiled coxph-cli binary.
    capture findfile coxph.ado
    local ado_path `"`r(fn)'"'
    local global_bin `"$COXPH_CLI"'
    mata: st_local("bin_path", _coxph_find_bin(st_local("bin"), st_local("global_bin"), st_local("ado_path")))
    if `"`bin_path'"' == "" {
        di as err "Could not locate 'coxph-cli'. Build with `cargo build --release`, set global COXPH_CLI, or pass bin()."
        exit 601
    }

    * Prepare temporary CSV input, JSON output, and stderr log.
    tempfile csv_in json_out err_log
    local p : word count `varlist'
    local cov_csv ""
    forvalues j = 1/`p' {
        if `j' > 1 local cov_csv "`cov_csv',x`j'"
        else local cov_csv "x`j'"
    }

    * Export estimation sample with internal safe headers and full numeric precision.
    preserve
    quietly keep if `touse'

    tempvar c_time c_dep c_strata c_weight c_offset
    quietly gen double `c_time' = `time'
    quietly gen long `c_dep' = `depvar'

    if `"`model'"' == "cox" {
        local dep_hdr "coxph_event"
    }
    else {
        local dep_hdr "coxph_status"
    }

    local keep_vars "`c_time' `c_dep'"
    forvalues j = 1/`p' {
        local vname : word `j' of `varlist'
        tempvar cx`j'
        quietly gen double `cx`j'' = `vname'
        local keep_vars "`keep_vars' `cx`j''"
    }

    local has_strata = (`"`strata'"' != "")
    if `has_strata' {
        capture confirm string variable `strata'
        if _rc == 0 {
            quietly gen strL `c_strata' = `strata'
        }
        else {
            quietly gen double `c_strata' = `strata'
        }
        local keep_vars "`keep_vars' `c_strata'"
    }
    local has_offset = (`"`offset'"' != "")
    if `has_offset' {
        quietly gen double `c_offset' = `offset'
        local keep_vars "`keep_vars' `c_offset'"
    }
    if `has_weight' {
        quietly gen double `c_weight' = `wvar'
        local keep_vars "`keep_vars' `c_weight'"
    }

    keep `keep_vars'
    rename `c_time' coxph_time
    rename `c_dep' `dep_hdr'
    forvalues j = 1/`p' {
        rename `cx`j'' x`j'
    }
    if `has_strata' rename `c_strata' coxph_strata
    if `has_weight' rename `c_weight' coxph_weight
    if `has_offset' rename `c_offset' coxph_offset

    quietly export delimited using `"`csv_in'"', delimiter(",") nolabel replace
    restore

    * Assemble coxph-cli command line.
    local alpha : display %18.16g (1 - `level'/100)
    local alpha = trim("`alpha'")

    if `"`model'"' == "cox" {
        if `bootstrap' > 0 {
            local subcmd "estimate"
            local cli_args `"--model cox --bootstrap `bootstrap' --input "`csv_in'" --output "`json_out'" --time coxph_time --event coxph_event --covariates `cov_csv' --ties `ties' --alpha `alpha' --threads `threads'"'
        }
        else {
            local subcmd "cox"
            local cli_args `"--input "`csv_in'" --output "`json_out'" --time coxph_time --event coxph_event --covariates `cov_csv' --ties `ties' --alpha `alpha' --threads `threads'"'
        }
        if `has_strata' local cli_args `"`cli_args' --strata coxph_strata"'
        if `has_weight' local cli_args `"`cli_args' --weight coxph_weight"'
        if `has_offset' local cli_args `"`cli_args' --offset coxph_offset"'
        if "`robust'" != "" local cli_args `"`cli_args' --robust"'
    }
    else {
        local subcmd "fine-gray"
        local cli_args `"--input "`csv_in'" --output "`json_out'" --time coxph_time --status coxph_status --covariates `cov_csv' --cause `cause' --ties `ties' --alpha `alpha' --threads `threads'"'
        if `has_weight' local cli_args `"`cli_args' --weight coxph_weight"'
    }

    * Invoke Rust binary via shell, redirecting stdout and capturing stderr.
    if `"`c(os)'"' == "Windows" {
        quietly shell cmd /c ""`bin_path'" `subcmd' `cli_args' > NUL 2> "`err_log'""
    }
    else {
        quietly shell "`bin_path'" `subcmd' `cli_args' > /dev/null 2> "`err_log'"
    }

    * Verify JSON output exists and is non-empty.
    mata: st_local("json_ok", strofreal(_coxph_file_nonempty(st_local("json_out"))))
    if `json_ok' != 1 {
        di as err "coxph-cli failed to produce JSON output."
        mata: _coxph_print_errlog(st_local("err_log"))
        exit 198
    }

    * Parse JSON in Mata and create temporary matrices + locals.
    tempname b V m_se m_rse m_nse m_hr m_lo m_hi m_z m_pv m_bse m_blo m_bhi
    local is_robust = ("`robust'" != "")
    local has_boot = (`bootstrap' > 0)

    mata: _coxph_load_results( ///
        st_local("json_out"), ///
        st_local("model"), ///
        `p', ///
        `is_robust', ///
        `has_boot', ///
        "`b'", "`V'", "`m_se'", "`m_rse'", "`m_nse'", ///
        "`m_hr'", "`m_lo'", "`m_hi'", "`m_z'", "`m_pv'", ///
        "`m_bse'", "`m_blo'", "`m_bhi'" ///
    )

    * Post estimation results into e().
    local cmdline `"coxph `0'"'
    _coxph_post_e, ///
        varlist(`varlist') touse(`touse') model(`model') ties(`ties') ///
        depvar(`depvar') timevar(`time') strata(`strata') ///
        robust(`is_robust') hasboot(`has_boot') level(`level') alpha(`alpha') ///
        cause(`cause') bin(`"`bin_path'"') cmdline(`"`cmdline'"') ///
        bmat(`b') vmat(`V') semat(`m_se') rsemat(`m_rse') nsemat(`m_nse') ///
        hrmat(`m_hr') lomat(`m_lo') himat(`m_hi') zmat(`m_z') pvmat(`m_pv') ///
        bsemat(`m_bse') blomat(`m_blo') bhimat(`m_bhi') ///
        nobs(`s_n_obs') nfail(`s_n_fail') nstrata(`s_n_strata') ///
        ncomp(`s_n_comp') ncens(`s_n_cens') ///
        ll(`s_ll') ll0(`s_ll0') ///
        chi2(`s_chi2') dfm(`s_df_m') pval(`s_p') ///
        chi2w(`s_chi2_wald') pwal(`s_p_wald') ///
        chi2s(`s_chi2_score') psco(`s_p_score') ///
        conc(`s_concordance') ic(`s_ic') conv(`s_converged') ///
        breps(`s_boot_reps') bconv(`s_boot_conv')

    * Display formatted Stata table (populates r(table)) and mirror scalars into r().
    _coxph_display_results, level(`level') `hr' `noheader'
    tempname rtab
    matrix `rtab' = r(table)
    _coxph_post_r, rtab(`rtab')
end

* ---------------------------------------------------------------------------
* eclass helper: posts e(b), e(V), auxiliary matrices, scalars, and macros
* ---------------------------------------------------------------------------
program define _coxph_post_e, eclass
    syntax , VARLIST(varlist) TOUSE(varname) MODEL(string) TIES(string) ///
        DEPVAR(string) TIMEVAR(string) [STRATA(string)] ///
        ROBUST(integer) HASBOOT(integer) LEVEL(real) ALPHA(real) ///
        CAUSE(integer) BIN(string) CMDLINE(string) ///
        BMAT(name) VMAT(name) SEMAT(name) RSEMAT(name) NSEMAT(name) ///
        HRMAT(name) LOMAT(name) HIMAT(name) ZMAT(name) PVMAT(name) ///
        BSEMAT(name) BLOMAT(name) BHIMAT(name) ///
        NOBS(string) NFAIL(string) NSTRATA(string) NCOMP(string) NCENS(string) ///
        LL(string) LL0(string) CHI2(string) DFM(string) PVAL(string) ///
        CHI2W(string) PWAL(string) CHI2S(string) PSCO(string) ///
        CONC(string) IC(string) CONV(string) BREPS(string) BCONV(string)

    local v_nobs    = round(real("`nobs'"))
    local v_nfail   = round(real("`nfail'"))
    local v_nstrata = real("`nstrata'")
    local v_ncomp   = real("`ncomp'")
    local v_ncens   = real("`ncens'")
    local v_ll      = real("`ll'")
    local v_ll0     = real("`ll0'")
    local v_chi2    = real("`chi2'")
    local v_dfm     = round(real("`dfm'"))
    local v_pval    = real("`pval'")
    local v_chi2w   = real("`chi2w'")
    local v_pwal    = real("`pwal'")
    local v_chi2s   = real("`chi2s'")
    local v_psco    = real("`psco'")
    local v_conc    = real("`conc'")
    local v_ic      = round(real("`ic'"))
    local v_conv    = round(real("`conv'"))
    local v_breps   = real("`breps'")
    local v_bconv   = real("`bconv'")

    matrix colnames `bmat' = `varlist'
    matrix rownames `vmat' = `varlist'
    matrix colnames `vmat' = `varlist'
    matrix colnames `semat' = `varlist'
    matrix colnames `hrmat' = `varlist'
    matrix colnames `lomat' = `varlist'
    matrix colnames `himat' = `varlist'
    matrix colnames `zmat' = `varlist'
    matrix colnames `pvmat' = `varlist'

    ereturn post `bmat' `vmat', esample(`touse') obs(`v_nobs')

    ereturn scalar N = `v_nobs'
    ereturn scalar N_fail = `v_nfail'
    ereturn scalar ll = `v_ll'
    ereturn scalar ll_0 = `v_ll0'
    ereturn scalar chi2 = `v_chi2'
    ereturn scalar df_m = `v_dfm'
    ereturn scalar p = `v_pval'
    ereturn scalar chi2_wald = `v_chi2w'
    ereturn scalar p_wald = `v_pwal'
    ereturn scalar ic = `v_ic'
    ereturn scalar converged = `v_conv'
    ereturn scalar level = `level'
    ereturn scalar alpha = `alpha'

    ereturn matrix se = `semat'
    ereturn matrix ci_lo = `lomat'
    ereturn matrix ci_hi = `himat'
    ereturn matrix z = `zmat'
    ereturn matrix pval = `pvmat'

    if `"`model'"' == "cox" {
        if !missing(`v_nstrata') ereturn scalar N_strata = `v_nstrata'
        if !missing(`v_chi2s') ereturn scalar chi2_score = `v_chi2s'
        if !missing(`v_psco') ereturn scalar p_score = `v_psco'
        if !missing(`v_conc') ereturn scalar concordance = `v_conc'
        ereturn matrix hr = `hrmat'
        if `robust' {
            matrix colnames `rsemat' = `varlist'
            ereturn matrix robust_se = `rsemat'
            ereturn local vce "robust"
            ereturn local vcetype "Robust"
        }
        else {
            ereturn local vce "oim"
        }
        if `hasboot' {
            matrix colnames `bsemat' = `varlist'
            matrix colnames `blomat' = `varlist'
            matrix colnames `bhimat' = `varlist'
            ereturn matrix boot_se = `bsemat'
            ereturn matrix boot_ci_lo = `blomat'
            ereturn matrix boot_ci_hi = `bhimat'
            if !missing(`v_breps') ereturn scalar bootstrap_reps = `v_breps'
            if !missing(`v_bconv') ereturn scalar bootstrap_conv = `v_bconv'
        }
        ereturn local chi2type "LR"
        if `"`strata'"' != "" ereturn local strata `"`strata'"'
    }
    else {
        if !missing(`v_ncomp') ereturn scalar N_comp = `v_ncomp'
        if !missing(`v_ncens') ereturn scalar N_cens = `v_ncens'
        ereturn scalar cause = `cause'
        ereturn matrix shr = `hrmat'
        matrix colnames `nsemat' = `varlist'
        ereturn matrix naive_se = `nsemat'
        ereturn local vce "fine-gray"
        ereturn local vcetype "FG Sandwich"
        ereturn local chi2type "Wald"
    }

    ereturn local depvar `"`depvar'"'
    ereturn local timevar `"`timevar'"'
    ereturn local ties `"`ties'"'
    ereturn local model `"`model'"'
    ereturn local properties "b V"
    ereturn local coxph_bin `"`bin'"'
    ereturn local cmdline `"`cmdline'"'
    ereturn local cmd "coxph"
end

* ---------------------------------------------------------------------------
* rclass helper: preserves r(table) and mirrors key summary scalars into r()
* ---------------------------------------------------------------------------
program define _coxph_post_r, rclass
    syntax , RTAB(name)

    return matrix table = `rtab'
    return scalar N = e(N)
    return scalar N_fail = e(N_fail)
    return scalar ll = e(ll)
    return scalar ll_0 = e(ll_0)
    return scalar chi2 = e(chi2)
    return scalar df_m = e(df_m)
    return scalar p = e(p)
    return scalar chi2_wald = e(chi2_wald)
    return scalar p_wald = e(p_wald)
    return scalar ic = e(ic)
    return scalar converged = e(converged)

    if `"`e(model)'"' == "cox" {
        return scalar N_strata = e(N_strata)
        return scalar chi2_score = e(chi2_score)
        return scalar p_score = e(p_score)
        if !missing(e(concordance)) return scalar concordance = e(concordance)
    }
    else {
        return scalar N_comp = e(N_comp)
        return scalar N_cens = e(N_cens)
        return scalar cause = e(cause)
    }

    return local cmd "coxph"
    return local model `"`e(model)'"'
    return local ties `"`e(ties)'"'
end

* ---------------------------------------------------------------------------
* Formatted header + Stata estimation table display
* ---------------------------------------------------------------------------
program define _coxph_display_results
    syntax [, Level(cilevel) HR NOHeader]

    if "`noheader'" == "" {
        di ""
        if `"`e(model)'"' == "cox" {
            di as txt "Cox Proportional Hazards Regression (coxph-rs, `e(ties)' ties)" ///
                _col(53) "Number of obs" _col(68) "=" as res %10.0fc e(N)
            di as txt "Strata: " as res %6.0f e(N_strata) ///
                as txt _col(53) "No. of failures" _col(68) "=" as res %10.0fc e(N_fail)
            di as txt "Log likelihood = " as res %12.4f e(ll) ///
                as txt _col(53) "LR chi2(" as res e(df_m) as txt ")" _col(68) "=" as res %10.2f e(chi2)
            if !missing(e(concordance)) {
                di as txt "Harrell's C    = " as res %12.4f e(concordance) ///
                    as txt _col(53) "Prob > chi2" _col(68) "=" as res %10.4f e(p)
            }
            else {
                di as txt _col(53) "Prob > chi2" _col(68) "=" as res %10.4f e(p)
            }
        }
        else {
            di as txt "Fine & Gray Competing Risks (coxph-rs, cause `e(cause)', `e(ties)' ties)" ///
                _col(53) "Number of obs" _col(68) "=" as res %10.0fc e(N)
            di as txt "Primary events = " as res %10.0fc e(N_fail) ///
                as txt _col(53) "Competing" _col(68) "=" as res %10.0fc e(N_comp)
            di as txt "Pseudo-logLik  = " as res %12.4f e(ll) ///
                as txt _col(53) "Wald chi2(" as res e(df_m) as txt ")" _col(68) "=" as res %10.2f e(chi2)
            di as txt "Censored       = " as res %10.0fc e(N_cens) ///
                as txt _col(53) "Prob > chi2" _col(68) "=" as res %10.4f e(p)
        }
        di ""
    }

    if "`hr'" != "" {
        local eform_lbl = cond(`"`e(model)'"' == "cox", "Haz. ratio", "SHR")
        ereturn display, eform("`eform_lbl'") level(`level')
    }
    else {
        ereturn display, level(`level')
    }
end

* ---------------------------------------------------------------------------
* Built-in Mata helpers: binary discovery + RFC 8259 JSON parser
* ---------------------------------------------------------------------------
version 16.0
mata:
mata set matastrict on

string scalar _coxph_join_path(string scalar a, string scalar b)
{
    string scalar last
    if (a == "") return(b)
    last = substr(a, strlen(a), 1)
    if (last == "/" || last == "\") return(a + b)
    return(a + "/" + b)
}

string scalar _coxph_parent_dir(string scalar p)
{
    string scalar dir, file
    dir = ""
    file = ""
    pathsplit(p, dir, file)
    if (strlen(dir) > 1 && (substr(dir, strlen(dir), 1) == "/" || substr(dir, strlen(dir), 1) == "\")) {
        dir = substr(dir, 1, strlen(dir) - 1)
    }
    return(dir)
}

string scalar _coxph_find_bin(string scalar user_bin, string scalar global_bin, string scalar ado_path)
{
    string scalar exe, env_bin, cargo_dir, root_dir, cand
    string colvector cands
    real scalar i

    exe = (c("os") == "Windows" ? "coxph-cli.exe" : "coxph-cli")

    if (user_bin != "") {
        if (fileexists(user_bin)) return(user_bin)
        return("")
    }
    if (global_bin != "" && fileexists(global_bin)) return(global_bin)

    env_bin = getenv("COXPH_CLI")
    if (env_bin != "" && fileexists(env_bin)) return(env_bin)

    cands = J(0, 1, "")
    cargo_dir = getenv("CARGO_TARGET_DIR")
    if (cargo_dir != "") {
        cands = cands \ _coxph_join_path(cargo_dir, "release/" + exe)
        cands = cands \ _coxph_join_path(cargo_dir, "debug/" + exe)
    }
    if (ado_path != "") {
        // wrappers/stata/coxph.ado -> repo root is two directories up.
        root_dir = _coxph_parent_dir(_coxph_parent_dir(_coxph_parent_dir(ado_path)))
        if (root_dir != "") {
            cands = cands \ _coxph_join_path(root_dir, "target/release/" + exe)
            cands = cands \ _coxph_join_path(root_dir, "target/debug/" + exe)
        }
    }
    cands = cands \ _coxph_join_path(pwd(), "target/release/" + exe)
    cands = cands \ _coxph_join_path(pwd(), "target/debug/" + exe)

    for (i = 1; i <= rows(cands); i++) {
        cand = cands[i]
        if (cand != "" && fileexists(cand)) return(cand)
    }
    return(exe)
}

real scalar _coxph_file_nonempty(string scalar path)
{
    string colvector lines
    if (!fileexists(path)) return(0)
    lines = cat(path)
    if (rows(lines) == 0) return(0)
    return(strlen(strtrim(invtokens(lines', " "))) > 0)
}

void _coxph_print_errlog(string scalar path)
{
    string colvector lines
    real scalar i
    if (!fileexists(path)) return
    lines = cat(path)
    for (i = 1; i <= rows(lines); i++) {
        if (strtrim(lines[i]) != "") {
            errprintf("  %s\n", lines[i])
        }
    }
}

real scalar _coxph_skip_ws(real rowvector b, real scalar pos, real scalar n)
{
    while (pos <= n && b[pos] <= 32) pos++
    return(pos)
}

string scalar _coxph_read_str(string scalar txt, real rowvector b, real scalar pos, real scalar n, real scalar next_pos)
{
    real scalar start, i
    string scalar raw, out
    // pos points at opening '"' (34)
    start = pos + 1
    i = start
    while (i <= n) {
        if (b[i] == 92) {
            i = i + 2
            continue
        }
        if (b[i] == 34) break
        i++
    }
    raw = substr(txt, start, i - start)
    next_pos = i + 1
    out = subinstr(raw, "\" + char(34), char(34), .)
    out = subinstr(out, "\\", "\", .)
    return(out)
}

real scalar _coxph_parse_object(
    string scalar txt,
    real rowvector b,
    real scalar pos,
    real scalar n,
    string scalar prefix,
    transmorphic scalar kv
)
{
    string scalar key, full_key, val_str
    real scalar next_p, v_start, depth, in_str, c

    // pos points at '{' (123)
    pos = _coxph_skip_ws(b, pos + 1, n)
    if (pos <= n && b[pos] == 125) return(pos + 1)

    while (pos <= n) {
        pos = _coxph_skip_ws(b, pos, n)
        if (pos > n || b[pos] == 125) {
            pos++
            break
        }
        if (b[pos] == 44) {
            pos++
            continue
        }
        if (b[pos] != 34) break
        next_p = pos
        key = _coxph_read_str(txt, b, pos, n, next_p)
        pos = _coxph_skip_ws(b, next_p, n)
        if (pos <= n && b[pos] == 58) pos++
        pos = _coxph_skip_ws(b, pos, n)
        if (pos > n) break

        full_key = (prefix == "" ? key : prefix + "." + key)
        c = b[pos]
        if (c == 123) {
            // Nested JSON object
            pos = _coxph_parse_object(txt, b, pos, n, full_key, kv)
        }
        else if (c == 91) {
            // JSON array: capture verbatim from '[' to matching ']'
            v_start = pos
            depth = 0
            in_str = 0
            while (pos <= n) {
                if (in_str) {
                    if (b[pos] == 92) {
                        pos = pos + 2
                        continue
                    }
                    if (b[pos] == 34) in_str = 0
                }
                else {
                    if (b[pos] == 34) in_str = 1
                    else if (b[pos] == 91) depth++
                    else if (b[pos] == 93) {
                        depth--
                        if (depth == 0) {
                            pos++
                            break
                        }
                    }
                }
                pos++
            }
            asarray(kv, full_key, substr(txt, v_start, pos - v_start))
        }
        else if (c == 34) {
            next_p = pos
            val_str = _coxph_read_str(txt, b, pos, n, next_p)
            pos = next_p
            asarray(kv, full_key, val_str)
        }
        else {
            v_start = pos
            while (pos <= n && b[pos] != 44 && b[pos] != 125 && b[pos] > 32) pos++
            asarray(kv, full_key, substr(txt, v_start, pos - v_start))
        }
    }
    return(pos)
}

real scalar _coxph_kv_num(transmorphic scalar kv, string scalar key)
{
    string scalar s
    if (!asarray_contains(kv, key)) return(.)
    s = strtrim(asarray(kv, key))
    if (s == "" || s == "null") return(.)
    if (s == "true") return(1)
    if (s == "false") return(0)
    return(strtoreal(s))
}

real rowvector _coxph_kv_vec(transmorphic scalar kv, string scalar key, real scalar p)
{
    string scalar raw, inner
    string rowvector parts
    real rowvector out
    real scalar j

    out = J(1, p, .)
    if (!asarray_contains(kv, key)) return(out)
    raw = strtrim(asarray(kv, key))
    if (strlen(raw) < 2) return(out)
    inner = strtrim(substr(raw, 2, strlen(raw) - 2))
    if (inner == "") return(out)
    parts = tokens(subinstr(inner, ",", " ", .))
    for (j = 1; j <= min((p, cols(parts))); j++) {
        if (parts[j] == "null") out[j] = .
        else out[j] = strtoreal(parts[j])
    }
    return(out)
}

void _coxph_set_local_int(string scalar name, real scalar val)
{
    if (missing(val)) st_local(name, ".")
    else st_local(name, strtrim(strofreal(round(val), "%21.0f")))
}

void _coxph_set_local_num(string scalar name, real scalar val)
{
    if (missing(val)) st_local(name, ".")
    else st_local(name, strtrim(strofreal(val, "%24.16g")))
}

void _coxph_load_results(
    string scalar json_path,
    string scalar model,
    real scalar p,
    real scalar is_robust,
    real scalar has_boot,
    string scalar b_name,
    string scalar v_name,
    string scalar se_name,
    string scalar rse_name,
    string scalar nse_name,
    string scalar hr_name,
    string scalar lo_name,
    string scalar hi_name,
    string scalar z_name,
    string scalar pv_name,
    string scalar bse_name,
    string scalar blo_name,
    string scalar bhi_name
)
{
    string scalar txt
    real rowvector b_bytes, beta, se_mod, se_active, rse, nse, hr, lo, hi, zs, pv, bse, blo, bhi
    real matrix V
    transmorphic scalar kv
    real scalar pos, n

    txt = invtokens(cat(json_path)', " ")
    b_bytes = ascii(txt)
    n = cols(b_bytes)
    kv = asarray_create("string")
    pos = _coxph_skip_ws(b_bytes, 1, n)
    if (pos <= n && b_bytes[pos] == 123) {
        (void) _coxph_parse_object(txt, b_bytes, pos, n, "", kv)
    }

    beta = _coxph_kv_vec(kv, "coefficients", p)
    se_mod = _coxph_kv_vec(kv, "std_errors", p)
    zs = _coxph_kv_vec(kv, "z_scores", p)
    pv = _coxph_kv_vec(kv, "p_values", p)

    if (model == "cox") {
        hr = _coxph_kv_vec(kv, "hazard_ratios", p)
        lo = _coxph_kv_vec(kv, "hr_lower_ci", p)
        hi = _coxph_kv_vec(kv, "hr_upper_ci", p)
        if (is_robust && asarray_contains(kv, "robust_std_errors")) {
            rse = _coxph_kv_vec(kv, "robust_std_errors", p)
            se_active = rse
            st_matrix(rse_name, rse)
        }
        else {
            se_active = se_mod
        }
        if (has_boot && asarray_contains(kv, "bootstrap.bootstrap_std_errors")) {
            bse = _coxph_kv_vec(kv, "bootstrap.bootstrap_std_errors", p)
            blo = _coxph_kv_vec(kv, "bootstrap.ci_lower", p)
            bhi = _coxph_kv_vec(kv, "bootstrap.ci_upper", p)
            st_matrix(bse_name, bse)
            st_matrix(blo_name, blo)
            st_matrix(bhi_name, bhi)
        }
        _coxph_set_local_int("s_n_obs", _coxph_kv_num(kv, "n_obs"))
        _coxph_set_local_int("s_n_fail", _coxph_kv_num(kv, "n_events"))
        _coxph_set_local_int("s_n_strata", _coxph_kv_num(kv, "n_strata"))
        _coxph_set_local_int("s_n_comp", .)
        _coxph_set_local_int("s_n_cens", .)
        _coxph_set_local_num("s_chi2", _coxph_kv_num(kv, "lrt.statistic"))
        _coxph_set_local_int("s_df_m", _coxph_kv_num(kv, "lrt.df"))
        _coxph_set_local_num("s_p", _coxph_kv_num(kv, "lrt.p_value"))
        _coxph_set_local_num("s_chi2_wald", _coxph_kv_num(kv, "wald.statistic"))
        _coxph_set_local_num("s_p_wald", _coxph_kv_num(kv, "wald.p_value"))
        _coxph_set_local_num("s_chi2_score", _coxph_kv_num(kv, "score.statistic"))
        _coxph_set_local_num("s_p_score", _coxph_kv_num(kv, "score.p_value"))
        _coxph_set_local_num("s_concordance", _coxph_kv_num(kv, "concordance"))
        _coxph_set_local_int("s_boot_reps", _coxph_kv_num(kv, "bootstrap.n_replicates"))
        _coxph_set_local_int("s_boot_conv", _coxph_kv_num(kv, "bootstrap.n_converged"))
    }
    else {
        hr = _coxph_kv_vec(kv, "sub_hazard_ratios", p)
        lo = _coxph_kv_vec(kv, "shr_lower_ci", p)
        hi = _coxph_kv_vec(kv, "shr_upper_ci", p)
        nse = _coxph_kv_vec(kv, "naive_std_errors", p)
        se_active = se_mod
        st_matrix(nse_name, nse)
        _coxph_set_local_int("s_n_obs", _coxph_kv_num(kv, "n_obs"))
        _coxph_set_local_int("s_n_fail", _coxph_kv_num(kv, "n_events_primary"))
        _coxph_set_local_int("s_n_strata", 1)
        _coxph_set_local_int("s_n_comp", _coxph_kv_num(kv, "n_events_competing"))
        _coxph_set_local_int("s_n_cens", _coxph_kv_num(kv, "n_censored"))
        _coxph_set_local_num("s_chi2", _coxph_kv_num(kv, "wald.statistic"))
        _coxph_set_local_int("s_df_m", _coxph_kv_num(kv, "wald.df"))
        _coxph_set_local_num("s_p", _coxph_kv_num(kv, "wald.p_value"))
        _coxph_set_local_num("s_chi2_wald", _coxph_kv_num(kv, "wald.statistic"))
        _coxph_set_local_num("s_p_wald", _coxph_kv_num(kv, "wald.p_value"))
        _coxph_set_local_num("s_chi2_score", .)
        _coxph_set_local_num("s_p_score", .)
        _coxph_set_local_num("s_concordance", .)
        _coxph_set_local_int("s_boot_reps", .)
        _coxph_set_local_int("s_boot_conv", .)
    }

    _coxph_set_local_num("s_ll", _coxph_kv_num(kv, "log_likelihood"))
    _coxph_set_local_num("s_ll0", _coxph_kv_num(kv, "log_likelihood_null"))
    _coxph_set_local_int("s_ic", _coxph_kv_num(kv, "iterations"))
    _coxph_set_local_int("s_converged", _coxph_kv_num(kv, "converged"))

    V = diag(se_active :^ 2)
    st_matrix(b_name, beta)
    st_matrix(v_name, V)
    st_matrix(se_name, se_mod)
    st_matrix(hr_name, hr)
    st_matrix(lo_name, lo)
    st_matrix(hi_name, hi)
    st_matrix(z_name, zs)
    st_matrix(pv_name, pv)
}
end
