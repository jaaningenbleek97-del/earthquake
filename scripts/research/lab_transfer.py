"""Independent CPU lab-to-lab feasibility test. Never issues earthquake forecasts."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import subprocess


def download_ranges(url, target, expected_bytes, expected_md5, chunk_bytes=16*1024*1024):
    """Keep exact bounded HTTP ranges locally; append only confirmed 206 responses."""
    import urllib.request
    import time
    import os
    target = Path(target)
    if target.exists():
        return download_file(url, target, expected_bytes, expected_md5)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix+'.part')
    ranges = target.parent/(target.name+'.ranges')
    ranges.mkdir(exist_ok=True)
    if not partial.exists():
        partial.touch()
    while partial.stat().st_size < expected_bytes:
        start = partial.stat().st_size
        end = min(start+chunk_bytes-1, expected_bytes-1)
        success = False
        for attempt in range(3):
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            cache = ranges/f'{start}_{end}_{stamp}.bin'
            record = dict(url=url, local=str(cache.resolve()), requested_range=f'bytes={start}-{end}',
                          requested_at=datetime.now(timezone.utc).isoformat())
            raw = b''
            try:
                request = urllib.request.Request(url, headers={'Range': record['requested_range']})
                with urllib.request.urlopen(request, timeout=90) as response:
                    record.update(http_status=response.status, content_range=response.headers.get('Content-Range'))
                    while len(raw) < end-start+1:
                        part = response.read(min(1024*1024, end-start+1-len(raw)))
                        if not part:
                            break
                        raw += part
                cache.write_bytes(raw)
                if (record['http_status'] != 206 or record['content_range'] != f'bytes {start}-{end}/{expected_bytes}'
                        or len(raw) != end-start+1):
                    raise ValueError('Incomplete or mismatched HTTP range; bytes retained, not appended')
                if partial.stat().st_size != start:
                    raise RuntimeError('Partial-file owner changed during range transfer')
                with partial.open('ab') as fh:
                    fh.write(raw)
                    fh.flush()
                    os.fsync(fh.fileno())
                record['status'] = 'appended'
                success = True
            except Exception as exc:
                cache.write_bytes(raw)
                record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            finally:
                record.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                              completed_at=datetime.now(timezone.utc).isoformat())
                with (ranges/'manifest.jsonl').open('a', encoding='utf-8') as fh:
                    fh.write(json.dumps(record)+'\n')
            if success:
                print(f'{target.name}: {partial.stat().st_size}/{expected_bytes} bytes cached', flush=True)
                break
            time.sleep(2*(attempt+1))
        if not success:
            raise RuntimeError('Three range attempts failed; partial bytes and all responses retained')
    # Reuse the same whole-file expected-byte/MD5/SHA verification before promotion.
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with partial.open('rb') as fh:
        for chunk in iter(lambda: fh.read(4*1024*1024), b''):
            sha.update(chunk)
            md5.update(chunk)
    record = dict(url=url, local=str(target.resolve()), bytes=partial.stat().st_size,
                  md5=md5.hexdigest(), sha256=sha.hexdigest(), downloaded_at=datetime.now(timezone.utc).isoformat())
    if partial.stat().st_size != expected_bytes or md5.hexdigest() != expected_md5:
        record.update(status='checksum_failed', retained_path=str(partial.resolve()))
        with (target.parent/'downloads.jsonl').open('a') as fh:
            fh.write(json.dumps(record)+'\n')
        raise ValueError('Range-assembled file checksum differs; raw bytes retained')
    partial.replace(target)
    record['status'] = 'saved'
    with (target.parent/'downloads.jsonl').open('a') as fh:
        fh.write(json.dumps(record)+'\n')
    print(f'Verified range download {target.name}: {expected_bytes} bytes', flush=True)
    return target


def download_file(url, target, expected_bytes, expected_md5):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    record = dict(url=url, local=str(target.resolve()), requested_at=datetime.now(timezone.utc).isoformat())
    active = target
    try:
        if not target.exists():
            active = target.with_suffix(target.suffix+'.part')
            print(f'Downloading {target.name}: expected {expected_bytes} bytes', flush=True)
            with target.with_suffix(target.suffix+'.curl.log').open('ab') as log:
                status = subprocess.run(['curl.exe', '--fail', '--location', '--silent', '--show-error',
                    '--continue-at', '-', '--retry', '2', '--retry-delay', '3', '--connect-timeout', '30',
                    '--max-time', '1800', '--output', str(active.resolve()), url], stdout=log, stderr=log)
            if status.returncode:
                raise RuntimeError(f'curl exited {status.returncode}; partial file and curl log retained')
        sha, md5 = hashlib.sha256(), hashlib.md5()
        with active.open('rb') as fh:
            for chunk in iter(lambda: fh.read(4*1024*1024), b''):
                sha.update(chunk)
                md5.update(chunk)
        size = active.stat().st_size
        record.update(bytes=size, sha256=sha.hexdigest(), md5=md5.hexdigest())
        if size != expected_bytes or md5.hexdigest() != expected_md5:
            raise ValueError('Size/checksum differs from Zenodo metadata; bytes retained without promotion')
        if active != target:
            active.replace(target)
        record['status'] = 'saved'
        print(f'Verified {target.name}: {size} bytes', flush=True)
        return target
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}', retained_path=str(active.resolve()))
        raise
    finally:
        record['completed_at'] = datetime.now(timezone.utc).isoformat()
        with (target.parent/'downloads.jsonl').open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(record)+'\n')


def cycle_windows(failures, n_samples, start, end, history=256, stride=64, min_lead=8):
    import numpy as np
    import pandas as pd
    failures = np.asarray(failures, dtype=int)
    if len(failures) < 2 or np.any(np.diff(failures) <= 0) or failures[0] < 0 or failures[-1] >= n_samples:
        raise ValueError('Failure indices must be ordered unique in-range samples')
    index = np.arange(0, n_samples, stride)
    position = np.searchsorted(failures, index, side='right')
    safe = (position > 0) & (position < len(failures))
    index, position = index[safe], position[safe]
    previous, following = failures[position-1], failures[position]
    keep = ((previous >= start) & (following < end) & (index-previous >= history)
            & (following-index >= min_lead))
    return pd.DataFrame(dict(index=index[keep], previous_failure=previous[keep],
                              next_failure=following[keep], cycle_id=previous[keep],
                              elapsed_s=(index[keep]-previous[keep])/1000.,
                              ttf_s=(following[keep]-index[keep])/1000.))


def past_period(failures, previous, prior):
    import numpy as np
    failures = np.asarray(failures, int)
    periods = np.diff(failures)/1000.
    values = []
    for failure in previous:
        position = int(np.searchsorted(failures, failure))
        if position >= len(failures) or failures[position] != failure:
            raise ValueError('Previous failure identity not in supplied catalog')
        past = periods[max(0, position-5):position]
        values.append(float(np.median(past)) if len(past) else float(prior))
    return np.asarray(values)


def acoustic_features(path, indices, history=256):
    import h5py
    import numpy as np
    import pandas as pd
    indices = np.asarray(indices, int)
    if history < 4 or history % 4:
        raise ValueError('History must be a positive multiple of four')
    with h5py.File(path, 'r') as handle:
        wave = handle['wf_ae']
        n = wave.shape[0]
        if np.any(indices < history) or np.any(indices > n):
            raise ValueError('Acoustic query outside full history')
        moments = np.empty((n, 5), dtype=float)
        peaks = np.empty(n, dtype=float)
        for start in range(0, n, 2048):
            stop = min(start+2048, n)
            x = np.asarray(wave[start:stop], dtype=float).reshape(stop-start, -1)
            if not np.isfinite(x).all():
                raise ValueError('Nonfinite acoustic data')
            moments[start:stop] = np.column_stack([np.mean(x, axis=1), np.mean(x**2, axis=1),
                np.mean(x**3, axis=1), np.mean(x**4, axis=1), np.mean(np.abs(x), axis=1)])
            peaks[start:stop] = np.max(np.abs(x), axis=1)
    prefix = np.vstack([np.zeros((1, 5)), np.cumsum(moments, axis=0)])
    mean, second, third, fourth, absolute = ((prefix[indices]-prefix[indices-history])/history).T
    variance = np.maximum(second-mean**2, 1e-30)
    central_fourth = fourth-4*mean*third+6*mean**2*second-3*mean**4
    rms = np.sqrt(np.maximum(second, 1e-30))
    quarter = history//4
    recent = (prefix[indices, 1]-prefix[indices-quarter, 1])/quarter
    early = (prefix[indices-history+quarter, 1]-prefix[indices-history, 1])/quarter
    maximum = pd.Series(peaks).rolling(history, min_periods=history).max().to_numpy()[indices-1]
    return pd.DataFrame(dict(ae_log_mean_abs=np.log(np.maximum(absolute, 1e-30)),
        ae_log_rms=np.log(rms), ae_kurtosis=np.clip(central_fourth/variance**2-3., -10., 100.),
        ae_log_energy_change=np.log((np.maximum(recent, 0.)+1e-30)/(np.maximum(early, 0.)+1e-30)),
        ae_peak_rms=maximum/rms))


def mechanical_frame(mu, failures, windows, prior):
    import numpy as np
    frame = windows.copy()
    i, previous = frame['index'].to_numpy(int), frame.previous_failure.to_numpy(int)
    frame['mu'] = mu[i]
    frame['mu_slope'] = (mu[i]-mu[i-256])/.256
    frame['mu_change'] = mu[i]-mu[previous]
    frame['past_period_s'] = past_period(failures, previous, prior)
    frame['renewal_fixed'] = np.maximum(0., prior-frame.elapsed_s)
    frame['renewal_online'] = np.maximum(0., frame.past_period_s-frame.elapsed_s)
    return frame


def score_cycles(frame, predictions):
    import numpy as np
    import pandas as pd
    errors = pd.DataFrame({'cycle_id': frame.cycle_id.to_numpy()})
    for name, prediction in predictions.items():
        prediction = np.asarray(prediction, float)
        if not np.isfinite(prediction).all():
            raise ValueError('Missing predictions must not silently remove query windows')
        errors[name] = np.abs(prediction-frame.ttf_s.to_numpy(float))
    per_cycle = errors.groupby('cycle_id').mean()
    report = dict(windows=len(frame), cycles=len(per_cycle), model_mae_s=per_cycle.mean().to_dict())
    if 'loading' in per_cycle and 'joint' in per_cycle:
        differences = (per_cycle.loading-per_cycle.joint).to_numpy()
        rng = np.random.default_rng(0)
        samples = rng.integers(0, len(per_cycle), size=(10000, len(per_cycle)))
        interval = np.quantile(differences[samples].mean(axis=1), [.025, .975])
        report['joint_vs_loading'] = dict(mean_mae_improvement_s=float(differences.mean()),
            improvement_ci95_s=interval.tolist(),
            relative_mae_improvement=(1-float(per_cycle.joint.mean()/per_cycle.loading.mean())) if per_cycle.loading.mean() else None)
    return report, per_cycle


def benchmark_tables(train, validation, test, out, acoustic_included=True):
    import numpy as np
    import joblib
    from sklearn.ensemble import RandomForestRegressor
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'results.json').exists():
        raise ValueError('Preserve existing benchmark; choose a new directory')
    mechanical = ['elapsed_s', 'mu', 'mu_slope', 'mu_change', 'past_period_s']
    acoustic = ['ae_log_mean_abs', 'ae_log_rms', 'ae_kurtosis', 'ae_log_energy_change', 'ae_peak_rms']
    arms = dict(loading=mechanical)
    if acoustic_included:
        arms.update(acoustic=acoustic, joint=mechanical+acoustic)
    if not acoustic_included and set(acoustic) & set(train.columns):
        raise ValueError('Mechanical-only run received acoustic columns')
    models = {}
    for name, columns in arms.items():
        if not np.isfinite(train[columns].to_numpy()).all():
            raise ValueError('Missing training inputs')
        model = RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=25,
                                       max_features=1., random_state=0, n_jobs=1)
        model.fit(train[columns].to_numpy(float), train.ttf_s.to_numpy(float))
        models[name] = model
    joblib.dump(dict(models=models, columns=arms), out/'models.joblib')
    train.to_parquet(out/'training_features.parquet', index=False)
    report = dict(target='seconds to next annotated laboratory failure',
                  train_windows=len(train), train_cycles=int(train.cycle_id.nunique()),
                  acoustic_included=bool(acoustic_included),
                  natural_earthquake_prediction_tested=False,
                  note='Fixed cheap summaries and model; no test normalization or shuffled cycle splitting')
    for name, frame in [('validation', validation), ('cross_run_test', test)]:
        predictions = {key: np.maximum(0., models[key].predict(frame[columns].to_numpy(float))) for key, columns in arms.items()}
        predictions.update(renewal_fixed=frame.renewal_fixed.to_numpy(), renewal_online=frame.renewal_online.to_numpy())
        result, errors = score_cycles(frame, predictions)
        for reference in ['renewal_fixed', 'renewal_online']:
            if 'joint' not in errors:
                continue
            delta = (errors[reference]-errors['joint']).to_numpy()
            rng = np.random.default_rng(0)
            sampled = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
            result['joint_vs_'+reference] = dict(mean_mae_improvement_s=float(delta.mean()),
                improvement_ci95_s=np.quantile(sampled, [.025, .975]).tolist(),
                relative_mae_improvement=1-float(errors.joint.mean()/errors[reference].mean()))
        report[name] = result
        errors.to_csv(out/(name+'_cycle_errors.csv'))
        saved = frame.copy()
        for arm, prediction in predictions.items():
            saved['prediction_'+arm] = prediction
        saved.to_parquet(out/(name+'_predictions.parquet'), index=False)
    (out/'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return report


def prepare_tables(raw, out, include_acoustic=True, expected_ae_samples=512):
    import h5py
    import numpy as np
    import pandas as pd
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'frames_ready.json').exists():
        raise ValueError('Keep prepared frames immutable; use a fresh directory')
    mechanical = {}
    for exp, suffix in [('p4677', '2MPa'), ('p4581', '3mpa_stepup')]:
        with h5py.File(raw/f'{exp}_shear_data_{suffix}.hdf5', 'r') as handle:
            mu, time = handle['mu'][:], handle['time'][:]
        if not np.isfinite(mu).all() or not np.allclose(np.diff(time), .001, rtol=0., atol=1e-7):
            raise ValueError('Nonfinite friction or unexpected mechanical clock')
        mechanical[exp] = (mu, time)
    split = int(.6*len(mechanical['p4677'][0]))
    train_fail = np.load(raw/'p4677_train_fail_index.npy', allow_pickle=False)
    valid_fail = np.load(raw/'p4677_valid_fail_index.npy', allow_pickle=False)+split
    source_fail = np.r_[train_fail, valid_fail]
    test_fail = np.load(raw/'p4581_3mpa_stepup_fail_index.npy', allow_pickle=False)
    prior = float(np.median(np.diff(train_fail)/1000.))
    frames = {}
    info = dict(source_split_sample=split, source_prior_period_s=prior,
                natural_earthquake_prediction_tested=False, acoustic_included=include_acoustic)
    for name, exp, suffix, failures, start, end in [
        ('train','p4677','2MPa',source_fail,0,split),
        ('validation','p4677','2MPa',source_fail,split,len(mechanical['p4677'][0])),
        ('cross_run_test','p4581','3mpa_stepup',test_fail,0,len(mechanical['p4581'][0]))]:
        mu, time = mechanical[exp]
        if np.any(mu[failures]-mu[failures-1] >= 0):
            raise ValueError('Supplied failure indices are not aligned with negative friction steps')
        window = cycle_windows(failures, len(mu), start, end)
        frame = mechanical_frame(mu, failures, window, prior)
        frame['observed_time_s'] = time[frame['index'].to_numpy(int)]
        frame['experiment'] = exp
        frames[name] = frame
        info[name] = dict(windows=len(frame), complete_cycles=int(frame.cycle_id.nunique()))
    if include_acoustic:
        for exp, suffix, names in [('p4677','2MPa',['train','validation']), ('p4581','3mpa_stepup',['cross_run_test'])]:
            path = raw/f'{exp}_seismic_data_{suffix}.hdf5'
            with h5py.File(path,'r') as handle:
                shape = handle['wf_ae'].shape
                acoustic_time = handle['time'][:].reshape(-1)
                mu, time = mechanical[exp]
                if shape[0] != len(time) or np.prod(shape[1:]) != expected_ae_samples:
                    raise ValueError('AE/mechanical dimensions do not match published cadence')
                maximum_delta = float(np.max(np.abs(acoustic_time.astype(float)-time)))
                if maximum_delta > .0005:
                    raise ValueError(f'Acoustic and mechanical clocks differ by {maximum_delta} seconds')
                info[exp+'_ae'] = dict(shape=list(shape), maximum_clock_difference_s=maximum_delta,
                                      note='Times quantized in distributed float32; sync assumed at sample-index level')
            queries = np.concatenate([frames[name]['index'].to_numpy(int) for name in names])
            features = acoustic_features(path, queries)
            offset = 0
            for name in names:
                length = len(frames[name])
                frames[name] = pd.concat([frames[name].reset_index(drop=True), features.iloc[offset:offset+length].reset_index(drop=True)],axis=1)
                offset += length
    for name, frame in frames.items():
        frame.to_parquet(out/(name+'_features.parquet'),index=False)
    (out/'frames_ready.json').write_text(json.dumps(info,indent=2))
    return frames, info


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--raw', type=Path,
                        default=Path('data/eval/research/lab_transfer_stage0/raw'))
    parser.add_argument('--mechanical-only', action='store_true',
                        help='skip acoustic features and score loading/renewal controls alone')
    args = parser.parse_args()
    frames, info = prepare_tables(args.raw, args.out/'prepared',
                                  include_acoustic=not args.mechanical_only)
    print(json.dumps(info, indent=2), flush=True)
    benchmark_tables(frames['train'], frames['validation'],
                     frames['cross_run_test'], args.out/'benchmark',
                     acoustic_included=not args.mechanical_only)
