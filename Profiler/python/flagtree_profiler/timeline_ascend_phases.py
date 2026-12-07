"""Static source phase associations shared by Ascend overview and detail.

This module only associates retained compiler members. It does not synthesize
measurements or assign exclusive cost to a detailed member/native control.
"""
from .timeline_events import stable_id


def phase_class(operation):
    if not isinstance(operation, str) or not operation:
        return 'unclassified_source_fragment'
    for token, category in (('store', 'writeback'), ('load', 'memory_read'),
                            ('atomic', 'atomic_memory'),
                            ('copy', 'memory_copy'), ('dot', 'matrix_compute'),
                            ('reduce', 'reduction'), ('scan', 'scan')):
        if token in operation:
            return category
    return 'elementwise_and_address_compute'


def associate_phases(sites, *, origins, actor_kind, function, specialization):
    """Associate exact overview containers and detailed source fragments.

    Detailed fragments are emitted in original block order. Consecutive
    nonempty fragments in that block have only empty carriers between them,
    so the same class grouping reconstructs the level-1 v2 phase plan.
    """
    groups = []
    for site in sites.values():
        site.pop('overview_phase', None)
    for sid, site in sites.items():
        if site['semantic_code'] != 1:
            continue
        explicit = site.get('phase_members')
        category = site.get('phase_class') or phase_class(
            origins[site['source_op_id']].get('mlirOpName', ''))
        block = site['original_block']
        coordinates = site.get('source_coordinates')
        members = list(explicit) if explicit is not None else [
            site['source_op_id']
        ]
        if (explicit is None and groups and groups[-1]['block'] == block
                and groups[-1]['category'] == category
                and coordinates is not None
                and groups[-1]['coordinates'] == coordinates
                and not groups[-1]['explicit']):
            groups[-1]['members'].extend(members)
            groups[-1]['sites'].append(sid)
        else:
            groups.append(
                dict(block=block,
                     category=category,
                     members=members,
                     sites=[sid],
                     explicit=explicit is not None,
                     coordinates=coordinates,
                     version=site.get('phase_policy_version', 2)))
    membership = {}
    by_site = {}
    for group in groups:
        positions = [[source, origins[source].get('sourceLoc')]
                     for source in group['members']]
        phase_id = stable_id(('ascend.source-phase', specialization), 'phase',
                             group['version'], actor_kind, function,
                             group['block'], group['category'], positions)
        descriptor = dict(id=phase_id,
                          category=group['category'],
                          source_members=group['members'],
                          policy_version=group['version'],
                          source_specialization=specialization)
        for sid in group['sites']:
            by_site[sid] = descriptor
        for source in group['members']:
            membership.setdefault((group['block'], source),
                                  {})[phase_id] = descriptor
    for sid, site in sites.items():
        descriptor = by_site.get(sid)
        if (descriptor is None and site.get('source_binding')
                == 'containing_original_block_fragment_navigation'):
            candidates = membership.get(
                (site['original_block'], site['source_op_id']), {})
            if len(candidates) == 1:
                descriptor = next(iter(candidates.values()))
        if descriptor is not None:
            site['overview_phase'] = descriptor
