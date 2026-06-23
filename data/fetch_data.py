"""Download and verify every real dataset used in the SEFT catalogue paper.

All files are public and hosted on GitHub, so this script works behind
restrictive firewalls that allow github.com / raw.githubusercontent.com.
Each download is verified against a pinned SHA-256 before use; the moored
ADCP binary is then parsed with dolfyn and written to a CF-style netCDF.

Usage:  python data/fetch_data.py
"""
import hashlib
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

RAW = 'https://raw.githubusercontent.com'
FILES = {
    # 132-day hourly upward-looking RDI Workhorse mooring record
    # (reference dataset of the pyadps processing package, CSIR-NIO, India)
    'demo.000': (
        f'{RAW}/p-amol/pyadps/main/docs/source/demo.000',
        '0a203cc725b7aaecb960a6431bef638efbd6d7bd46da09bd3eefc17601cda712'),
    # NCEP/NCAR reanalysis 4x-daily air temperature, 2013-2014, N. America
    'air_temperature.nc': (
        f'{RAW}/pydata/xarray-data/master/air_temperature.nc',
        'c606b89c35970a2983b914b76df4adbb409003ef34aa7cfd7f582e41f307482b'),
    # ERA-Interim monthly u, v, z at 200/500/850 hPa (Jan & Jul)
    'eraint_uvz.nc': (
        f'{RAW}/pydata/xarray-data/master/eraint_uvz.nc',
        '8f4cd0f75418a8e8f8f957c3b007f49e68a58d1bdd0e028adeeb057889f635d2'),
    # NOAA ERSSTv5 monthly sea-surface temperature, 1970-2021, 2 deg
    'ersstv5.nc': (
        f'{RAW}/pydata/xarray-data/master/ersstv5.nc',
        '2ae53611d00069440641ad8ec36b216c9f543462161ae86589723c9d19ff90c6'),
    # Deep SeaBird-911 CTD cast, Gulf of Mexico (28d15'N 89d15'W, 2012-07-11)
    'cast.cnv.gz': (
        f'{RAW}/pyoceans/python-ctd/main/tests/data/CTD/g01l01s01.cnv.gz',
        '697f4d5a0af7dbe654ca93a5104055a65c91983681faf840aaae4ed48e22e120'),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch_all():
    for name, (url, want) in FILES.items():
        dest = os.path.join(HERE, name)
        if not os.path.exists(dest):
            print(f'downloading {name} ...')
            urllib.request.urlretrieve(url, dest)
        got = sha256(dest)
        status = 'OK' if got == want else 'CHECKSUM MISMATCH'
        print(f'  {name:22s} sha256={got[:16]}...  [{status}]')
        if got != want:
            sys.exit(f'verification failed for {name}')


def numpy2_shims():
    """dolfyn 1.3.0 predates numpy 2 / scipy 1.14; restore removed aliases."""
    import numpy as np
    import scipy.integrate as si
    for old, new in [('NaN', np.nan), ('Inf', np.inf), ('NINF', -np.inf),
                     ('PINF', np.inf), ('float_', np.float64),
                     ('int_', np.int64), ('complex_', np.complex128),
                     ('RankWarning', RuntimeWarning)]:
        if not hasattr(np, old):
            setattr(np, old, new)
    if not hasattr(si, 'cumtrapz'):
        si.cumtrapz = si.cumulative_trapezoid


def convert_adcp():
    """Parse the RDI binary and write demo_adcp.nc (earth-coordinate u,v,w,
    err on 30 bins x 3169 hourly ensembles, 2017-10-11 to 2018-02-20)."""
    out = os.path.join(HERE, 'demo_adcp.nc')
    if os.path.exists(out):
        print('demo_adcp.nc already present')
        return
    numpy2_shims()
    import warnings
    warnings.filterwarnings('ignore')
    import dolfyn
    d = dolfyn.read(os.path.join(HERE, 'demo.000'))
    d.time.attrs.pop('units', None)
    d.to_netcdf(out)
    print('wrote demo_adcp.nc')


if __name__ == '__main__':
    fetch_all()
    convert_adcp()
