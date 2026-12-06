"""Replay available historical reference pairs against the published native calibration."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from subprocess import CalledProcessError

from restore_s19_pad_sources import PLANS, published
from run_s19_pad_history import mapped_reference
from run_s19_pad_physics import SUITE, digest, read, replay, save, wait_for_memory


def run(task, check, ready_only, minimum):
    phase = 'early_reference_replay'
    original = SUITE/'S19'/task/phase
    plan = published(task, phase)
    receipt = read(original/'coverage.json')['original_calibrations']
    output = original.with_name('early_reference_replay_handoff')
    outcomes, errors = {}, {}
    for name, case in plan['cases'].items():
        model, source = Path(case['model']), Path(case['source'])
        if not model.is_file() or not source.is_file():
            outcomes[name] = 'missing_source'
            continue
        model_hash, source_hash = digest(model), digest(source)
        if (model_hash, source_hash) != (case['model_sha256'], case['source_sha256']):
            raise ValueError(f'Frozen scene or reference differs at {name}')
        prior = original/name/'original_calibration.json'
        archival = read(prior)
        if (digest(prior) != receipt[name]['calibration_sha256']
                or archival['binding']['protocol_sha256'] != PLANS[task][phase]
                or archival['binding']['case'] != name or not archival['exact_archive_match']
                or archival['episodes'] != case['archival_episodes']):
            raise ValueError(f'Invalid historical calibration at {name}')
        key = sha256(f'{model_hash}:{source_hash}'.encode()).hexdigest()
        fit = original.parent/'development_history/mapping'/key/'fit/fit.json'
        if ready_only and not fit.is_file():
            outcomes[name] = 'mapping_pending'
            continue
        if check:
            outcomes[name] = 'available'
            continue
        try:
            mapped, fit_hash = mapped_reference(task, model, source, minimum)
            binding = dict(task=task, case=name, protocol_sha256=PLANS[task][phase], model_sha256=model_hash,
                           source_sha256=source_hash, mapped_sha256=digest(mapped), fit_sha256=fit_hash,
                           calibration_sha256=digest(prior))
            target = output/name/'comparison.json'
            if target.is_file():
                result = read(target)
                if result['binding'] != binding:
                    raise ValueError(f'Existing run uses different inputs at {target}')
            else:
                wait_for_memory(minimum, f'{task}/{name} paired reference playback')
                result = dict(binding=binding, **replay(task, case, mapped))
            arms = result['observations']
            if (arms['original']['episodes'] != archival['episodes'] or
                    any([row['seed'] for row in arms[arm]['episodes']] != case['seeds']
                        or set(arms[arm]['controls']) != set(case['controls']) for arm in ('original','recovery'))):
                raise ValueError(f'Native calibration or reset population differs at {target}')
            target.parent.mkdir(parents=True, exist_ok=True)
            save(target, result, freeze=True)
            outcomes[name] = 'verified'
            print(task, name, 'paired', len(case['seeds']), 'mean hold',
                  result['mean_hold_original'], result['mean_hold_recovery'], flush=True)
        except (CalledProcessError, OSError, ValueError, RuntimeError) as error:
            outcomes[name] = 'incomplete'
            errors[name] = str(error)
    if not check:
        output.mkdir(exist_ok=True)
        save(output/('ready_progress.json' if ready_only else 'progress.json'), dict(cases=outcomes, errors=errors))
    print(task, {status: list(outcomes.values()).count(status) for status in sorted(set(outcomes.values()))}, flush=True)
    return errors


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--ready-only', action='store_true', help='Use already fitted scene-specific mappings only')
    parser.add_argument('--minimum-memory-kib', type=int, default=6000000)
    args = parser.parse_args()
    if args.minimum_memory_kib < 1:
        parser.error('Positive memory threshold required')
    errors = {task: run(task, args.check_inputs, args.ready_only, args.minimum_memory_kib) for task in PLANS}
    if any(errors.values()):
        raise RuntimeError(f'Incomplete paired reference replays: {errors}')
