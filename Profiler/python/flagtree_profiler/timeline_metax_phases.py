"""Static navigation between MetaX overview phases and detailed native sites.

Binary-local site numbers are intentionally not equated. This helper only joins
identical compiler input and complete instruction inventories; it grants no
cross-binary dynamic correspondence, exclusive cost, or clock relationship.
"""


def _inventory(plan, level):
    if (type(plan) is not dict or plan.get('recorder_backend') != 'metax'
            or plan.get('detail_level') != level):
        raise ValueError('Expected the corresponding MetaX detail-level plan')
    binding = plan.get('compiler_binding') or {}
    digest = binding.get('input_sha256')
    if (type(digest) is not str or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('Missing actual ordinary LLVM identity')
    rows = plan.get('source_execution_inventory')
    if type(rows) is not list or not rows:
        raise ValueError('Missing complete source execution inventory')
    indexed = {}
    for row in rows:
        if type(row) is not dict:
            raise ValueError('Malformed source execution inventory')
        key = row.get('instruction_id')
        if type(key) is not int or key < 1 or key in indexed:
            raise ValueError('Missing or duplicated instruction identity')
        indexed[key] = row
    return digest, indexed


def _common_links(overview, detailed):
    from flagtree.debugger.observation_plan import validate_event_plan
    inventories = []
    for plan in (overview, detailed):
        inventory = plan.get('observation_inventory')
        if not isinstance(inventory, dict):
            raise ValueError('Missing common observation inventory')
        validate_event_plan(inventory, plan.get('event_plan'))
        if (plan.get('compiler_binding')
                or {}).get('input_sha256') != inventory['input_sha256']:
            raise ValueError(
                'Common inventory differs from retained compiler binding')
        inventories.append(inventory)
    a, b = inventories
    if a['input_sha256'] != b['input_sha256']:
        normalization = overview.get('navigation_input_normalization')
        if (normalization != 'llvm-module-id-comment-v1' or
                detailed.get('navigation_input_normalization') != normalization
                or type(overview.get('navigation_input_sha256')) is not str
                or len(overview['navigation_input_sha256']) != 64
                or any(c not in '0123456789abcdef'
                       for c in overview['navigation_input_sha256'])
                or overview['navigation_input_sha256']
                != detailed.get('navigation_input_sha256')):
            raise ValueError(
                'Common plans lack verified ordinary input navigation identity'
            )
    if ({
            k: v
            for k, v in a.items() if k != 'input_sha256'
    } != {
            k: v
            for k, v in b.items() if k != 'input_sha256'
    }):
        raise ValueError('Complete common inventories disagree')
    right = {row['site_id']: row for row in detailed['event_plan']['coverage']}
    links = []
    for event in overview['event_plan']['events']:
        selected, omitted = {}, []
        for member in event['members']:
            row = right[member]
            if 'event_id' in row:
                selected.setdefault(row['event_id'], []).append(member)
            else:
                omitted.append(
                    dict(site_id=member, disposition=row['disposition']))
        links.append(
            dict(overview_event_id=event['event_id'],
                 member_inventory_site_ids=event['members'],
                 detailed_events=[
                     dict(event_id=k, member_inventory_site_ids=v)
                     for k, v in sorted(selected.items())
                 ],
                 detailed_unobserved=omitted))
    return dict(
        schema_version=1,
        recorder_backend='metax',
        relation='navigation_only',
        dynamic_join=False,
        clock_relationship='unqualified',
        overview_raw_input_sha256=a['input_sha256'],
        detailed_raw_input_sha256=b['input_sha256'],
        navigation_input_sha256=overview.get('navigation_input_sha256'),
        overview_binary_id=overview.get('binary_id'),
        detailed_binary_id=detailed.get('binary_id'),
        events=links)


def link_detail_level_plans(overview, detailed):
    """Return navigation-only phase/member links for one unchanged ordinary IR.

    Plans come from retained capture-owner metadata, including compiler_binding.
    A detailed budget omission remains an omission; it is not upgraded into a
    measured member by belonging to an observed overview phase.
    """
    if overview.get('event_plan') is not None or detailed.get(
            'event_plan') is not None:
        return _common_links(overview, detailed)
    identity, left = _inventory(overview, 1)
    other, right = _inventory(detailed, 2)
    navigation = None
    if identity != other:
        normalization = overview.get('navigation_input_normalization')
        navigation = overview.get('navigation_input_sha256')
        if (normalization != 'llvm-module-id-comment-v1' or
                detailed.get('navigation_input_normalization') != normalization
                or type(navigation) is not str or len(navigation) != 64
                or any(c not in '0123456789abcdef' for c in navigation)
                or detailed.get('navigation_input_sha256') != navigation):
            raise ValueError(
                'Detail levels do not share verified ordinary LLVM navigation identity'
            )
    if left.keys() != right.keys():
        raise ValueError(
            'Detail levels do not share complete instruction identities')
    relationship = {'phase_id', 'coverage', 'deferred_publication'}
    for key in left:
        a = {k: v for k, v in left[key].items() if k not in relationship}
        b = {k: v for k, v in right[key].items() if k not in relationship}
        if a != b:
            raise ValueError('Source execution inventories disagree')
    selected = {site['site_id']: site for site in detailed.get('sites', [])}
    omitted = {
        site['site_id']
        for site in detailed.get('unselected_sites', [])
    }
    phases = []
    for phase in overview.get('sites', []):
        members = sorted(key for key, row in left.items()
                         if row.get('phase_id') == phase['site_id'])
        links, budget, structure = {}, [], []
        for key in members:
            row = right[key]
            native = row.get('phase_id')
            if native in selected:
                links.setdefault(native, []).append(key)
            elif native in omitted and row.get(
                    'coverage') == 'unobserved_logical_site_budget':
                budget.append(key)
            elif native is None and row.get(
                    'coverage') == 'unobserved_structure':
                structure.append(key)
            else:
                raise ValueError(
                    'Detailed source membership has an unknown disposition')
        phases.append(
            dict(overview_phase_id=phase['site_id'],
                 member_instruction_ids=members,
                 detailed_sites=[
                     dict(site_id=site, member_instruction_ids=ids)
                     for site, ids in sorted(links.items())
                 ],
                 detailed_budget_unobserved_instruction_ids=budget,
                 detailed_unobserved_structure_instruction_ids=structure))
    return dict(schema_version=1,
                recorder_backend='metax',
                relation='navigation_only',
                ordinary_input_sha256=identity if identity == other else None,
                overview_raw_input_sha256=identity,
                detailed_raw_input_sha256=other,
                navigation_input_sha256=navigation,
                navigation_input_normalization='llvm-module-id-comment-v1'
                if navigation else None,
                dynamic_join=False,
                clock_relationship='unqualified',
                overview_binary_id=overview.get('binary_id'),
                detailed_binary_id=detailed.get('binary_id'),
                phases=phases)
