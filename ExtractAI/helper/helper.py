import logging
import os
from datetime import datetime
import pandas as pd
import re


FILENAME_PATTERN = re.compile(
    r'^(?:(?P<vm1>[^_]+_ps_\d+_s_\d+)'  # optional VM spec
    r'_ev_(?P<event_code>0x[0-9A-Fa-f]+-0x[0-9A-Fa-f]+)'
    r'(?:_(?P<interf>interf_[^_]+_[^_]+_[^_]+))?'
    r'_(?P<workload>[^_]+(?:_[^_]+)*)_)?'
    r'(?P<interf_type>(?:interf(?:_cc_(?P<cc_interf>\d+)_(?P<cc_solo>\d+))?|[a-z]+(?:_[A-Za-z0-9-]+)*))_'
    r'(?P<cpu_count>\d+)cpu_'
    r'(?P<monitor_type>pm|bm)_(?:counts|median)\.csv$'
    r'|^(?P<barefile>(interf(?:_cc_(?P<cc_interf_b>\d+)_(?P<cc_solo_b>\d+))?|interf|solo))\.csv$'
)



def parse_filename(fname: str) -> dict:
    fname = os.path.basename(fname)
    m = FILENAME_PATTERN.match(fname)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fname}")
    gd = m.groupdict()

    # If it's a minimal file
    if gd.get("barefile"):
        return {
            'interf_type': gd['barefile'],
            'cc_interf': int(gd['cc_interf_b']) if gd.get('cc_interf_b') else None,
            'cc_solo': int(gd['cc_solo_b']) if gd.get('cc_solo_b') else None,
            'cpu_count': None,
            'monitor_type': None,
            'guest1': None,
            'guest2': None,
            'period': None,
            'samples': None,
            'event_code': None,
            'workload': None,
        }

    # Standard case
    result = {
        'guest1': None,
        'period': None,
        'samples': None,
        'event_code': gd.get('event_code'),
        'guest2': None,
        'interf_type': gd.get('interf_type'),
        'workload': gd.get('workload'),
        'monitor_type': gd.get('monitor_type'),
        'cpu_count': int(gd['cpu_count']) if gd.get('cpu_count') else None,
        'cc_interf': int(gd['cc_interf']) if gd.get('cc_interf') else None,
        'cc_solo': int(gd['cc_solo']) if gd.get('cc_solo') else None,
    }

    if gd.get("vm1"):
        vm1 = gd['vm1']
        guest1, rest = vm1.split('_ps_')
        period, samples = rest.split('_s_')
        result.update({
            'guest1': guest1,
            'period': period,
            'samples': samples,
        })

    if gd.get("interf"):
        segs = gd['interf'].split('_', 3)
        result['guest2'] = segs[1]

    return result


def setup_logging(log_dir, log_filename=None):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if log_filename is None:
        log_filename = f"feature_extraction_{timestamp}.log"
    else:
        log_filename = f"{log_filename}_{timestamp}.log"
    log_path = os.path.join(log_dir, log_filename)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode='a', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logging.info("Logging initialized.")
    logging.info(f"Log file: {log_path}")
    logging.info(f"Current working directory: {os.path.abspath(os.getcwd())}")
    return logging