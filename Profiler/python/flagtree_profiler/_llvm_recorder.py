"""Shared process ownership and record layout checks for late LLVM recorders."""
import hashlib
from pathlib import Path
import subprocess
import sys
import time

from ._deadline import _stop_worker
from .timeline_nvidia_late_raw import late_raw_byte_budget


class LateCompileError(RuntimeError):
    pass


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bounded_integer(value, name, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise LateCompileError('Invalid ' + name)
    return value


def retain_failure_receipt(save, primary):
    try:
        save()
    except BaseException as secondary:
        message = f'Compiler failure receipt could not be retained: {secondary}'
        if hasattr(primary, 'add_note'):
            primary.add_note(message)
        else:
            print(message, file=sys.stderr)


def run_recorder(command, directory, timeout, receipt, save, *, inventory,
                 started):
    prefix = 'inventory.' if inventory else ''
    with (directory / f'{prefix}stdout.log').open('xb') as stdout, (
            directory / f'{prefix}stderr.log').open('xb') as stderr:
        child = subprocess.Popen(command,
                                 stdout=stdout,
                                 stderr=stderr,
                                 start_new_session=True)
        try:
            if inventory:
                receipt['inventory_pid'] = child.pid
            else:
                fields = Path(f'/proc/{child.pid}/stat').read_text().rsplit(
                    ')', 1)[1].split()
                receipt.update(state='running',
                               pid=child.pid,
                               startticks=int(fields[19]),
                               pgid=int(fields[2]))
            save()
            return child.wait(timeout=timeout)
        except BaseException as error:
            try:
                try:
                    if child.poll() is None:
                        _stop_worker(child)
                finally:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=10)
            except BaseException as cleanup_error:
                if hasattr(error, 'add_note'):
                    error.add_note(f'Recorder cleanup failed: {cleanup_error}')
            raise
        finally:
            if not inventory:
                receipt.update(returncode=child.returncode,
                               wall_ns=time.monotonic_ns() - started)
                primary = sys.exc_info()[1]
                if primary is None:
                    save()
                else:
                    retain_failure_receipt(save, primary)


def _automatic_pair_budget(actors, full):
    if full:
        target = min(8 * 1024 * 1024,
                     max(2 * 1024 * 1024, 2 * actors * (6 + 4 * 512) * 8))
        return (1 << (target.bit_length() - 1)) - 128
    return min(8 * 1024 * 1024 - 128, 2 * actors * (6 + 4 * 4096) * 8)


def validate_record_layout(plan, actors, capacity):
    if capacity is None:
        full = plan.get('requires_full_footprint')
        if type(full) is not bool or plan.get(
                'capacity_policy') != 'bounded-actor-bytes-v4':
            raise LateCompileError('Native automatic record policy differs')
        budget = _automatic_pair_budget(actors, full)
        if plan.get('automatic_pair_budget_bytes') != budget:
            raise LateCompileError('Native automatic raw byte budget differs')
        words = budget // (2 * actors * 8)
        if words < 10:
            raise LateCompileError(
                'Automatic record budget lacks room for its header')
        capacity = min(4096, (words - 6) // 4)
    if plan.get('header_words') != 6 or plan.get(
            'capacity_per_program') != capacity:
        raise LateCompileError('Native record capacity/header differs')
    stride = actors * (6 + 4 * capacity) * 8
    if plan.get('segment_words') != stride // 8:
        raise LateCompileError('Native physical layout differs')
    if 2 * stride > late_raw_byte_budget(plan):
        raise LateCompileError('Compact allocation exceeds raw budget')
    sites = plan.get('sites')
    if not isinstance(sites, list) or not 1 <= len(sites) <= 4096:
        raise LateCompileError('Native manifest lacks bounded site inventory')
    ids = [
        bounded_integer(site.get('site_id'), 'native site ID', 1, 4096)
        for site in sites if isinstance(site, dict)
    ]
    if len(ids) != len(sites) or len(set(ids)) != len(ids):
        raise LateCompileError('Native site IDs are missing or duplicated')
    return stride, sites
