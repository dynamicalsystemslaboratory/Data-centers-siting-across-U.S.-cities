
"""
Sensitivity analysis for city data-center counts.
Fits Poisson, NB with kappa fixed at 1, and NB with kappa estimated by
maximum likelihood for all cities and NB with kappa fixed at 1, and NB with kappa estimated
for cities with at least one data center.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


COUNTS_CSV = Path("nature_cities/DC_MSA_Micro_Final_REBUILT.csv")
REGRESSORS_CSV = Path("msa_regressors_totals_nh_area_eia_noprox_ret.csv")

PREDICTORS = [
    "water_sum",
    "bqs_mean",
    "events_per_area",
    "evi_mean",
    "benefit_flag",
    "msa_ret_coal",
    "elec_var_ind_all",
    "SAMI_energy_exp",
    "SAMI_energy_emp_it_total",
    "cap_total",
]

LABELS = {
    "const": "Constant",
    "water_sum": "Water-stress index",
    "bqs_mean": "Broadband quality",
    "events_per_area": "Natural-hazard events",
    "evi_mean": "Energy-grid stress",
    "benefit_flag": "State tax incentives",
    "msa_ret_coal": "Retired coal plants",
    "elec_var_ind_all": "Electricity-price variability",
    "SAMI_energy_exp": "Energy expenditure",
    "SAMI_energy_emp_it_total": "IT employment",
    "cap_total": "Nameplate capacity",
}

MODEL_ORDER = [
    "all_poisson",
    "all_nb",
    "all_nbmle",
    "positive_nb",
    "positive_nbmle",
]

def load_data():
    counts = pd.read_csv(COUNTS_CSV, dtype=str)
    regressors = pd.read_csv(REGRESSORS_CSV)

    counts = pd.DataFrame(
        {
            "MSA": counts["msa_code_c"].astype(str),
            "datacenter_count": pd.to_numeric(
                counts["dc_count"],
                errors="coerce",
            ),
        }
    )
    regressors["MSA"] = regressors["MSA"].astype(str)

    data = regressors.merge(counts, on="MSA", how="left")
    required = ["datacenter_count", *PREDICTORS]
    data[required] = data[required].replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=required).copy()

    X_raw = data[PREDICTORS].astype(float)
    X = sm.add_constant(
        (X_raw - X_raw.mean()) / X_raw.std(ddof=0),
        has_constant="add",
    )
    y = data["datacenter_count"].astype(float)

    return y, X


def fit_sample(y, X, prefix, fit_poisson=False):
    models = {}

    if fit_poisson:
        poisson = sm.GLM(
            y,
            X,
            family=sm.families.Poisson(),
        ).fit()

        models[f"{prefix}_poisson"] = (poisson, 0.0)

    nb = sm.GLM(
        y,
        X,
        family=sm.families.NegativeBinomial(alpha=1.0),
    ).fit()

    nbmle = sm.NegativeBinomial(
        y,
        X,
        loglike_method="nb2",
    ).fit(
        start_params=np.r_[np.asarray(nb.params), 1.0],
        method="bfgs",
        maxiter=2000,
        disp=False,
    )

    kappa_hat = float(nbmle.params["alpha"])

    models[f"{prefix}_nb"] = (nb, 1.0)
    models[f"{prefix}_nbmle"] = (nbmle, kappa_hat)

    return models


def stars(p_value):
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def collect_results(models):
    coefficients = []
    fit_rows = []

    for key in MODEL_ORDER:
        result, kappa = models[key]

        sample = (
            "All cities"
            if key.startswith("all_")
            else "Cities with at least one data center"
        )
        model = "Poisson" if key.endswith("poisson") else "NB2"
        kappa_method = "MLE" if key.endswith("nbmle") else "Fixed"

        confidence_intervals = result.conf_int()

        for term in ["const", *PREDICTORS]:
            coefficients.append(
                {
                    "model_key": key,
                    "sample": sample,
                    "model": model,
                    "kappa_method": kappa_method,
                    "term": term,
                    "label": LABELS[term],
                    "coefficient": float(result.params[term]),
                    "std_error": float(result.bse[term]),
                    "p_value": float(result.pvalues[term]),
                    "significance": stars(float(result.pvalues[term])),
                    "ci_lower_95": float(
                        confidence_intervals.loc[term, 0]
                    ),
                    "ci_upper_95": float(
                        confidence_intervals.loc[term, 1]
                    ),
                }
            )

        n = int(result.nobs)
        parameters = len(result.params)
        log_likelihood = float(result.llf)
        null_log_likelihood = float(result.llnull)

        fit_rows.append(
            {
                "model_key": key,
                "sample": sample,
                "model": model,
                "kappa_method": kappa_method,
                "kappa": kappa,
                "n": n,
                "AIC": -2.0 * log_likelihood + 2.0 * parameters,
                "BIC": (-2.0 * log_likelihood + np.log(n) * parameters),
                "Cox_Snell_R2": 1.0 - np.exp( (2.0 / n) * (null_log_likelihood - log_likelihood) ),
            }
        )

    return pd.DataFrame(coefficients), pd.DataFrame(fit_rows)


def format_number(value):
    return f"{value:.3f}"

def main():
    y, X = load_data()
    positive = y > 0

    models = {}

    # All cities: Poisson and two NB2 specifications
    models.update(
        fit_sample(
            y,
            X,
            prefix="all",
            fit_poisson=True,
        )
    )

    # Cities with at least one data center: only two NB2 specifications
    models.update(
        fit_sample(
            y.loc[positive],
            X.loc[positive],
            prefix="positive",
            fit_poisson=False,
        )
    )

    coefficients, fit = collect_results(models)

    print(
        fit[
            [
                "model_key",
                "kappa",
                "AIC",
                "BIC",
                "Cox_Snell_R2",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

if __name__ == "__main__":
    main()
