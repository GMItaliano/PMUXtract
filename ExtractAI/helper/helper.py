import logging
import os
from datetime import datetime
import pandas as pd
import re


FILENAME_PATTERN = re.compile(
    r'^(?:(?P<vm1>[^_]+_ps_\d+_s_\d+)'  # optional VM spec
    r'_ev_(?P<event_code>0x[0-9A-Fa-f]+-0x[0-9A-Fa-f]+)'
    r'(?:_(?P<interf>interf_[^_]+_[^_]+_[^_]+))?'
    r'_(?P<workload>[^_]+(?:_[^_]+)*)'  # workload
    r'_)?(?P<interf_type>[a-z]+(?:_[A-Za-z0-9-]+)*)_'  # e.g. 'cache_w-C3-W256K'
    r'(?P<cpu_count>\d+)cpu_'
    r'(?P<monitor_type>pm|bm)_(?:counts|median)\.csv$'
)


def parse_filename(fname: str) -> dict:
    """
    Parse a PM/BM CSV filename into its components.
    Returns all metadata parts.
    """
    fname = os.path.basename(fname)
    m = FILENAME_PATTERN.match(fname)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fname}")
    gd = m.groupdict()

    result = {
        'guest1': None,
        'period': None,
        'samples': None,
        'event_code': gd.get('event_code'),
        'guest2': None,
        'interf_type': gd.get('interf_type'),
        'workload': gd.get('workload'),
        'monitor_type': gd.get('monitor_type'),
        'cpu_count': int(gd.get('cpu_count')),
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