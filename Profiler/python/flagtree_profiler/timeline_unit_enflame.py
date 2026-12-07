"""Capture-bound empirical GCU global-timer units; no shared-epoch rights."""
import hashlib
import copy
import json
from pathlib import Path
import struct

from .timeline_calibration import frozen_window_scale
from .timeline_events import validate_raw_batch, _sha, stable_id
from .timeline_store import read_artifact
from .timeline_views import CounterUnitProof, document_sha256


def _need(value, message):
    if not value:
        raise ValueError(message)


def _anchor_executable_seals(evidence):
    """Validate every actual calibration variant, retaining schema-2 support."""
    import base64
    if evidence.get('schema_version') == 2:
        variants = [
            dict(binary_base64=evidence.get('anchor_binary_base64'),
                 binary_sha256=evidence.get('anchor_binary_sha256'))
        ]
    else:
        variants = evidence.get('anchor_variants')
        _need(
            type(variants) is list and 0 < len(variants) <= 8,
            'Invalid clock anchor executable variants')
        offset, warps = 0, set()
        for variant in variants:
            _need(
                type(variant) is dict and type(variant.get('num_warps')) is int
                and variant['num_warps'] > 0
                and variant['num_warps'] not in warps
                and type(variant.get('programs')) is int
                and variant['programs'] > 0
                and variant.get('program_offset') == offset,
                'Clock anchor variants overlap or have invalid launch configuration'
            )
            warps.add(variant['num_warps'])
            offset += variant['programs']
            _sha(variant.get('source_sha256'))
        _need(offset == evidence.get('anchor_programs') and offset <= 1024,
              'Clock anchor variant program extent changed')
    seals = []
    for variant in variants:
        encoded = variant.get('binary_base64')
        _need(
            type(encoded) is str and 0 < len(encoded) <= 1024 * 1024,
            'Clock anchor executable budget exceeded')
        binary = base64.b64decode(encoded, validate=True)
        digest = variant.get('binary_sha256')
        _need(binary and hashlib.sha256(binary).hexdigest() == digest,
              'Retained clock anchor executable seal changed')
        seals.append(digest)
    return seals


def load_counter_unit_proofs(directory, capture, batch):
    batch = validate_raw_batch(batch)
    owner, metadata = capture['owner'], capture['metadata']
    evidence = json.loads(
        read_artifact(directory, metadata['clock_calibration_file']))
    _need(
        type(evidence) is dict and type(evidence.get('schema_version')) is int
        and evidence['schema_version'] in (2, 3)
        and evidence.get('status') == 'window_closed',
        'No closed GCU clock anchor window')
    initial = copy.deepcopy(evidence)
    initial.pop('initial_snapshot_sha256', None)
    initial.pop('error', None)
    initial.pop('heldout_cost', None)
    initial.update(status='training_frozen', heldout=[])
    _need(
        document_sha256(initial) == evidence['initial_snapshot_sha256'] ==
        metadata['clock_calibration_initial_sha256'],
        'Frozen clock training snapshot changed')
    compiler = metadata['compiler_metadata']
    _need(
        type(compiler.get('debug_clock_identity_version')) is int
        and compiler['debug_clock_identity_version'] == 1
        and compiler.get('debug_clock_identity_primitive')
        == 'llvm.dtu.movs.sipinfo'
        and compiler.get('debug_clock_identity_library_sha256')
        == evidence['identity_library_sha256'],
        'Capture and clock anchors do not use the same full hardware identity getter'
    )
    _sha(evidence['sdk_library_sha256'])
    _need(
        compiler.get('debug_clock_library_sha256')
        == evidence['sdk_library_sha256']
        and compiler.get('debug_clock_primitive') == evidence['sdk_symbol'],
        'Capture compiler and calibration use different retained SDK getters')
    _need(
        compiler.get('debug_clock_domain') == 'enflame.sdk.global_timer'
        and compiler.get('debug_clock_bits') == 46
        and evidence.get('timer_bits') == 46
        and evidence.get('sdk_symbol') == '_ZN4tops12global_timerEv'
        and type(evidence.get('device')) is int
        and evidence['device'] == owner['device'],
        'Clock anchors and capture use different targets/devices/getters')
    _need(
        owner.get('host_window_clock') == 'python.monotonic_ns',
        'Missing capture host window')
    # GCU's canonical namespace binds the actual native launch scope/session;
    # the physical buffer owner's ID is deliberately a different namespace.
    association = capture['launch']
    invocation = stable_id((owner['capture_id'], ), 'enflame-invocation',
                           association['invocation_id'],
                           association['scope_id'],
                           sorted(association['session_ids']))
    _need(
        all(batch['identity'][key] == owner[key]
            for key in ('capture_id', 'binary_id'))
        and batch['identity']['invocation_id'] == invocation
        and association['binary_id'] == owner['binary_id']
        and association['evidence'] == 'same_launch_metadata_object'
        and batch['raw_artifact']['sha256'] == capture['raw_sha256'],
        'Clock inputs belong to different captures')
    raw = read_artifact(directory, capture['raw_file'])
    _need(
        hashlib.sha256(raw).hexdigest() == capture['raw_sha256'],
        'GCU unit raw bytes changed')
    _need(batch['records'], 'No counter records to convert')
    _need(all(row['timer_bits'] == 46 for row in batch['observers']),
          'GCU counter encoding differs from the calibrated getter')
    anchored = compiler.get('debug_record_layout') == 'gcu_execution_phase_v5'
    if anchored:
        from .timeline_events_enflame_native import reconstruct_low32
        capacity = compiler['debug_record_capacity']
        stride = 64 + 48 * capacity
        observers = {row['id']: row for row in batch['observers']}
    extent_sites = {
        site['id']
        for site in batch['sites']
        if site.get('attributes', {}).get('enflame.is_observer_extent') is True
    }
    for record in batch['records']:
        if anchored:
            observer = observers[record['observer_id']]
            slot = observer['attributes']['enflame.physical_slot']
            base = slot * stride
            _need(
                type(slot) is int and slot in (0, 1)
                and base + stride <= len(raw),
                'Invalid anchored physical slot')
            a, z = struct.unpack_from('<QQ', raw, base + 32)
            first_identity, last_identity, seal_low, seal_high = struct.unpack_from(
                '<4I', raw, base + 48)
            _need(
                first_identity == last_identity ==
                observer['physical_identity']['enflame.full_sipinfo']
                and (seal_low, seal_high) == (0x55543033, 0x46504743),
                'Anchored segment identity or seal differs')
            if record['site_id'] in extent_sites:
                expected_offset = base + (32 if record['phase'] == 'entry' else
                                          40)
                _need(
                    record['phase'] in ('entry', 'exit')
                    and record['length'] == 8
                    and record['offset'] == expected_offset
                    and struct.unpack_from(
                        '<Q', raw, expected_offset)[0] == record['tick'],
                    'Observer extent does not reference its actual full64 anchor'
                )
                continue
            _need(
                record['length'] == 4
                and base + 64 <= record['offset'] < base + stride
                and (record['offset'] - base - 64) % 48 in (16, 24),
                'Anchored record does not refer to its actual physical segment'
            )
            low = struct.unpack_from('<I', raw, record['offset'])[0]
            _need(
                reconstruct_low32(low, a, z) == record['tick'],
                'Reconstructed tick differs from its actual low32 and anchors')
        else:
            _need(
                0 <= record['offset'] <= len(raw) - 8 and struct.unpack_from(
                    '<Q', raw, record['offset'])[0] == record['tick'],
                'Counter unit canonical tick differs from raw bytes')
    import base64
    anchor_seals = _anchor_executable_seals(evidence)
    _need(
        type(evidence.get('identity_library_base64')) is str
        and 0 < len(evidence['identity_library_base64']) <= 1024 * 1024,
        'Clock identity library budget exceeded')
    identity_binary = base64.b64decode(evidence['identity_library_base64'],
                                       validate=True)
    _need(
        identity_binary[:4] == b'BC\xc0\xde'
        and hashlib.sha256(identity_binary).hexdigest()
        == evidence['identity_library_sha256'],
        'Retained actual clock identity library seal changed')

    def domain_rows(phase, identity):
        rows = []
        count = evidence['anchor_programs']
        _need(
            type(count) is int and 1 <= count <= 1024,
            'Clock anchor program budget invalid')
        for sample in evidence[phase]:
            raw_rows = sample['raw_rows']
            _need(
                type(raw_rows) is list and len(raw_rows) == count,
                'Clock anchor publication count changed')
            by_domain = {}
            for program, row in enumerate(raw_rows):
                words = row['raw_words']
                _need(
                    type(words) is list and len(words) == 5 and all(
                        type(word) is int and -0x80000000 <= word <= 0x7fffffff
                        for word in words)
                    and words[2] == program == row['program']
                    and words[4] == 1179665217
                    and words[3] & 0xffffffff == row['full_sipinfo']
                    and ((words[0] & 0xffffffff) |
                         ((words[1] & 0xffffffff) << 32)) == row['raw_tick'],
                    'Clock anchor identity/tick differs from actual raw words')
                by_domain.setdefault(row['full_sipinfo'], row)
            _need(
                list(by_domain.values()) == sample['domains'],
                'Clock domain selection differs from actual publications')
            _need(
                identity in by_domain,
                'No enclosing calibration for this actual physical counter identity'
            )
            rows.append(
                dict(raw_tick=by_domain[identity]['raw_tick'],
                     before_ns=sample['before_ns'],
                     after_ns=sample['after_ns']))
        return rows

    implementation = document_sha256({
        'provider':
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'arithmetic':
        hashlib.sha256(
            Path(__file__).with_name(
                'timeline_calibration.py').read_bytes()).hexdigest()
    })
    proofs = []
    for observer in batch['observers']:
        physical = observer['physical_identity']
        _need(
            type(physical) is dict
            and physical.get('enflame.kind') == 'dtu.full_sipinfo.v1',
            'Actual observer has no full physical counter identity')
        identity = physical['enflame.full_sipinfo']
        _need(
            type(identity) is int and 0 <= identity < 1 << 32,
            'Invalid full SIPINFO identity')
        offsets = physical['enflame.identity_word_offsets']
        _need(
            type(offsets) is list and offsets and all(
                type(offset) is int and 0 <= offset <= len(raw) -
                4 and struct.unpack_from('<I', raw, offset)[0] == identity
                for offset in offsets),
            'Observer physical identity differs from its actual record words')
        ticks = [
            row['tick'] for row in batch['records']
            if row['observer_id'] == observer['id']
        ]
        _need(ticks, 'Observer has no actual counter records')
        scale = frozen_window_scale(
            domain_rows('training', identity),
            domain_rows('heldout', identity),
            bits=46,
            admission_ns=owner['host_admission_ns'],
            completion_ns=owner['host_completion_observed_ns'],
            raw_min=min(ticks),
            raw_max=max(ticks))
        period, uncertainty = scale['nominal_period_ns'], scale[
            'period_uncertainty_ns']
        proofs.append(
            CounterUnitProof(
                **batch['identity'],
                raw_sha256=capture['raw_sha256'],
                observer_id=observer['id'],
                period_numerator_ns=period[0],
                period_denominator=period[1],
                period_uncertainty_numerator_ns=uncertainty[0],
                period_uncertainty_denominator=uncertainty[1],
                max_elapsed_ns=owner['host_completion_observed_ns'] -
                owner['host_admission_ns'],
                provider=
                'enflame.sdk.global_timer.empirical_physical_scope_window.v' +
                str(evidence['schema_version']),
                evidence_ids=('retained_clock_anchors:' +
                              document_sha256(evidence),
                              'retained_anchor_executables:' +
                              document_sha256(anchor_seals),
                              'sdk_library:' + evidence['sdk_library_sha256'],
                              'full_physical_sipinfo:' + str(identity),
                              'frozen_scale:' + document_sha256(scale)),
                implementation_sha256=implementation))
    return proofs
