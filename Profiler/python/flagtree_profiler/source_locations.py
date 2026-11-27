"""Read canonical compiler locations without loading the report renderer."""

import posixpath


def location_candidates(value):
    found = {}

    def visit(node, role='compiler_primary'):
        if isinstance(node, dict):
            file = node.get('source_file', node.get('file'))
            directory = node.get('directory', node.get('debug_directory'))
            if isinstance(file, str) and isinstance(
                    directory, str) and not posixpath.isabs(file):
                # The compiler supplied the directory explicitly. No basename
                # or neighboring-file inference is used for an inline frame.
                file = posixpath.join(directory, file)
            line = node.get('line')
            column = node.get('column', 0)
            if isinstance(file,
                          str) and file and type(line) is int and line > 0:
                location = dict(file=file, line=line, column=column, role=role)
                found[(file, line, column, role)] = location
            for key, child in node.items():
                if key in ('source_loc', 'sourceLoc') and isinstance(
                        child, str):
                    # Preserve every actual MLIR location atom, including the
                    # caller of an inlined library operation. A candidate is
                    # not an assertion of exclusive source ownership.
                    from .execution_enflame import _location_evidence
                    evidence, _ = _location_evidence(child, {})
                    for item in evidence['locations']:
                        candidate = dict(item,
                                         role='compiler_location_candidate')
                        found[(item['file'], item['line'], item['column'],
                               candidate['role'])] = candidate
                child_role = {
                    'inline_chain': 'inline_callsite',
                    'inlined_at': 'inline_callsite',
                    'caller': 'inline_callsite',
                    'callee': 'compiler_callee',
                    'entry': 'interval_entry',
                    'exit': 'interval_exit',
                    'source_capture': 'captured_location_reference',
                }.get(key, role)
                if isinstance(child, (dict, list)):
                    visit(child, child_role)
        elif isinstance(node, list):
            for child in node:
                visit(child, role)

    visit(value)
    return list(found.values())
