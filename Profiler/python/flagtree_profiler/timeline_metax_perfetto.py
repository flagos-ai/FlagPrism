"""MetaX compatibility entry for the common raw-counter Perfetto exporter.

Raw local ticks remain synthetic presentation coordinates, not calibrated ns.
The common exporter registers receipts and public links for every backend.
"""
from .timeline_raw_perfetto import write_counter_tick_exports

__all__ = ['write_counter_tick_exports']
