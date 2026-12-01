"""Explicit, recorded cache re-attestation for a training-entry-only transition."""
from pathlib import Path
from .runtime import (require, read_json, digest, verify_sources, software_versions,
                      validate_cpu_report, write_json, HOME)

CACHE_FILES = ('graphs.jsonl', 'split_manifest.json', 'prepared.json', 'source_record.json',
               'duplicate_jid_audit.json', 'duplicate_jid_diagnostics.json')


def inspect_transition(prepared, old_cpu_report, current_cpu_report):
    p = Path(prepared).resolve()
    require(p.parent == HOME and p.is_dir(), 'Existing Home prepared cache required')
    old_report = Path(old_cpu_report).resolve()
    require(HOME in old_report.parents, 'Old CPU report outside Home')
    current = verify_sources()
    validate_cpu_report(current_cpu_report)  # NEW full-source CPU report, never waived.
    old = read_json(p / 'source_record.json')
    report = read_json(old_report)
    require(old['protected'] == current['protected'], 'Protected/data provenance changed')
    require(report.get('status') == 'PASS' and report.get('cpu_only') is True
            and report['pilot_sources'] == old['pilot_sources'], 'Original cache CPU attestation invalid')
    require(report['software_versions'] == software_versions(), 'Original software environment changed')
    changed = sorted(name for name, sha in old['pilot_sources'].items()
                     if current['pilot_sources'].get(name) != sha)
    # This is a scoped provenance migration, not a general stale-cache exemption:
    # ALL old sources except the training driver must still have identical bytes.
    require(changed == ['run_pilot.py'], 'Cache migration permits ONLY a training-entry change')
    require(all(name in current['pilot_sources'] for name in old['pilot_sources']), 'Old source removed')
    require(set(current['pilot_sources']) - set(old['pilot_sources'])
            <= {'resume_state.py', 'training.py', 'prepared_audit.py'}, 'Unreviewed added source')
    from .data_protocol import load_prepared
    splits, meta, norm = load_prepared(p)  # Cache tensors only; NO graph construction.
    return dict(status='PASS_PREPARED_REATTESTATION', cpu_only=True, prepared_dir=str(p),
                pilot_sources=current['pilot_sources'], protected=current['protected'],
                previous_pilot_sources=old['pilot_sources'], changed_existing_sources=changed,
                old_cpu_report=str(old_report), old_cpu_report_sha256=digest(old_report),
                current_cpu_report=str(Path(current_cpu_report).resolve()),
                current_cpu_report_sha256=digest(current_cpu_report),
                software_versions=software_versions(),
                files={name: digest(p / name) for name in CACHE_FILES},
                train=len(splits['train']), validation=len(splits['validation']), normalization=norm,
                no_graph_construction=True, no_cache_rewrite=True)


def validate_prepared_sources(prepared, audit, current_cpu_report):
    p = Path(prepared).resolve()
    current = verify_sources()
    old = read_json(p / 'source_record.json')
    if old['pilot_sources'] == current['pilot_sources']:
        require(old['protected'] == current['protected'], 'Prepared protected provenance differs')
        return None
    require(audit, 'Stale prepared source record; explicit new prepared-audit required')
    path = Path(audit).resolve()
    require(HOME in path.parents, 'Prepared audit must be a saved Home result')
    saved = read_json(path)
    fresh = inspect_transition(p, saved['old_cpu_report'], current_cpu_report)
    require(saved == fresh, 'Prepared re-attestation stale or inconsistent; do not bypass')
    return dict(path=str(path), sha256=digest(path))


def create_audit(args, out):
    report = inspect_transition(args.prepared_dir, args.old_cpu_report, args.cpu_report)
    write_json(out / 'prepared_audit.json', report)
    print('PASS: immutable cache re-attested; no graph construction or cache writes')
