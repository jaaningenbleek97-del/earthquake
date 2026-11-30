"""Research waveform scorer primitives. No live forecast integration."""
from __future__ import annotations
import numpy as np
import pandas as pd


def asof_waveforms(records, days):
    """Attach only available night windows, expiring after 24h; preserve missingness."""
    result = pd.DataFrame({'issue_time': pd.DatetimeIndex(days)})
    if result.issue_time.dt.tz is None:
        raise ValueError('Issue times must be timezone-aware')
    rows = records.loc[(records.status == 'ok') & (records.period == 'night')].copy()
    rows['available'] = pd.to_datetime(rows.available_at_assumed, utc=True)
    rows['window_end'] = pd.to_datetime(rows.window_end, utc=True)
    if (rows['available'] < rows['window_end']).any():
        raise ValueError('Availability precedes observation end')
    for station in ['BFZ', 'PUZ']:
        selected = rows.loc[rows.station == station].copy()
        columns = [station+'_'+name for name in ['log_rms', 'log_low_mid', 'log_high_mid', 'kurtosis']]
        if selected.empty:
            for column in columns:
                result[column] = np.nan
            continue
        if selected.duplicated('available').any():
            raise ValueError('Duplicate successful station windows; reconcile provenance first')
        selected[columns[0]] = np.log(selected.rms_m_per_s.clip(lower=1e-20))
        selected[columns[1]] = np.log((selected.fraction_0p2_0p5+1e-8)/(selected.fraction_0p5_2+1e-8))
        selected[columns[2]] = np.log((selected.fraction_2_8+1e-8)/(selected.fraction_0p5_2+1e-8))
        selected[columns[3]] = selected.excess_kurtosis.clip(-20., 100.)
        result = pd.merge_asof(result.sort_values('issue_time'),
                               selected[['available']+columns].sort_values('available'),
                               left_on='issue_time', right_on='available', direction='backward',
                               tolerance=pd.Timedelta(days=1)).drop(columns='available')
    return result


def fit_offset(x, y, baseline):
    """L2 logistic correction to fixed catalog log odds; train-only preprocessing."""
    from scipy.optimize import minimize
    from scipy.special import expit, logit
    x, y, baseline = np.asarray(x, float), np.asarray(y, float), np.asarray(baseline, float)
    if len(np.unique(y)) != 2 or not np.isfinite(y).all() or not np.isfinite(baseline).all():
        raise ValueError('Require both finite outcome classes and finite baseline')
    medians = np.array([float(np.median(c[np.isfinite(c)])) if np.isfinite(c).any() else 0. for c in x.T])
    values = np.where(np.isfinite(x), x, medians)
    combined = np.column_stack([values, ~np.isfinite(x)]).astype(float)
    means = combined.mean(axis=0)
    scales = combined.std(axis=0)
    scales = np.where(scales > 1e-10, scales, 1.)
    z = np.column_stack([np.ones(len(x)), (combined-means)/scales])
    offset = logit(np.clip(baseline, 1e-6, 1-1e-6))
    penalty = np.ones(z.shape[1])
    penalty[0] = 0.
    def objective(beta):
        eta = offset+z@beta
        loss = float(np.sum(np.logaddexp(0., eta)-y*eta)+.5*np.sum(penalty*beta**2))
        gradient = z.T@(expit(eta)-y)+penalty*beta
        return loss, gradient
    fitted = minimize(objective, np.zeros(z.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 1000, 'ftol': 1e-12, 'gtol': 1e-7})
    if not fitted.success:
        raise RuntimeError('Logistic fit failed: '+str(fitted.message))
    return dict(medians=medians, means=means, scales=scales, beta=fitted.x)


def predict_offset(fitted, x, baseline):
    from scipy.special import expit, logit
    x = np.asarray(x, float)
    values = np.where(np.isfinite(x), x, fitted['medians'])
    combined = np.column_stack([values, ~np.isfinite(x)]).astype(float)
    z = np.column_stack([np.ones(len(x)), (combined-fitted['means'])/fitted['scales']])
    return expit(logit(np.clip(baseline, 1e-6, 1-1e-6))+z@fitted['beta'])


def paired_scores(y, probabilities, baseline):
    y, probabilities, baseline = map(lambda a: np.asarray(a, float), (y, probabilities, baseline))
    good = np.isfinite(y) & np.isfinite(probabilities) & np.isfinite(baseline)
    y, p, b = y[good], probabilities[good], baseline[good]
    if not len(y):
        return {'n': 0}
    p, b = np.clip(p, 1e-6, 1-1e-6), np.clip(b, 1e-6, 1-1e-6)
    candidate_brier, baseline_brier = float(np.mean((p-y)**2)), float(np.mean((b-y)**2))
    gain = y*np.log(p/b)+(1-y)*np.log((1-p)/(1-b))
    return dict(n=len(y), positive_windows=int(y.sum()), brier=candidate_brier,
                baseline_brier=baseline_brier, brier_skill=1-candidate_brier/baseline_brier,
                mean_log_gain=float(gain.mean()), mean_probability=float(p.mean()),
                observed_frequency=float(y.mean()))


def era_masks(days):
    days = pd.DatetimeIndex(days)
    return {name: np.asarray((days >= pd.Timestamp(start, tz='UTC')) &
                             (days+pd.Timedelta(days=30) < pd.Timestamp(end, tz='UTC')))
            for name, start, end in [('train', '2014-01-01', '2019-01-01'),
                                      ('development', '2019-01-01', '2022-01-01'),
                                      ('historical_check', '2022-01-01', '2025-01-01')]}


def self_test(out):
    from scipy.special import expit
    from pathlib import Path
    import json
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'self_test.json').exists():
        raise ValueError('Preserve existing self-test; use a fresh output directory')
    rng = np.random.default_rng(19)
    x = rng.normal(size=(4000, 1))
    y = rng.binomial(1, expit(3*x[:, 0]))
    base = np.full(len(y), .5)
    fitted = fit_offset(x[:2000], y[:2000], base[:2000])
    injected = predict_offset(fitted, x[2000:], base[2000:])
    injected_scores = paired_scores(y[2000:], injected, base[2000:])
    random_x = rng.normal(size=(4000, 1))
    random_fitted = fit_offset(random_x[:2000], y[:2000], base[:2000])
    random_p = predict_offset(random_fitted, random_x[2000:], base[2000:])
    random_scores = paired_scores(y[2000:], random_p, base[2000:])
    weather = rng.normal(size=(4000, 1))
    proxy = weather+.1*rng.normal(size=(4000, 1))
    weather_y = rng.binomial(1, expit(3*weather[:, 0]))
    weather_model = fit_offset(weather[:2000], weather_y[:2000], base[:2000])
    weather_p = predict_offset(weather_model, weather[2000:], base[2000:])
    joined = np.column_stack([weather, proxy])
    proxy_model = fit_offset(joined[:2000], weather_y[:2000], base[:2000])
    proxy_p = predict_offset(proxy_model, joined[2000:], base[2000:])
    weather_scores = paired_scores(weather_y[2000:], proxy_p, weather_p)
    passed = (injected_scores['brier_skill'] > .3 and abs(random_scores['brier_skill']) < .02
              and abs(weather_scores['brier_skill']) < .02)
    report = dict(status='passed' if passed else 'failed',
                  description='Synthetic classification oracle and nuisance controls; not a physical precursor or a brief-precursor detection-power estimate',
                  injected_signal=injected_scores, random_signal=random_scores,
                  weather_proxy_increment=weather_scores, real_earthquake_scores_computed=False)
    pd.DataFrame(dict(y_injected=y[2000:], planted_prediction=injected,
                      random_prediction=random_p, weather_y=weather_y[2000:],
                      weather_prediction=weather_p, proxy_prediction=proxy_p)).to_csv(out/'synthetic_predictions.csv', index=False)
    (out/'self_test.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    self_test(args.out)
