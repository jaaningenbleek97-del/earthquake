"""Archive public inputs and download receipts for the wider gravity experiment."""
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

URLS = {
    'bird.json': 'https://raw.githubusercontent.com/fraxen/tectonicplates/master/GeoJSON/PB2002_boundaries.json',
    'aiub_fo_rl02.zip': 'https://icgem.gfz.de/getseries/03_other/AIUB/AIUB-GRACE-FO_rl02op',
    'aiub_fo_rl02.html': 'https://icgem.gfz.de/series/10.5880/icgem.2023.004',
    'icgem_series.html': 'https://icgem.gfz.de/tom_longtime',
    'gfz_isdc.html': 'https://isdc.gfz.de/grace-fo-isdc/',
    'csr_granules.json': 'https://cmr.earthdata.nasa.gov/search/granules.umm_json?short_name=GRACEFO_L2_CSR_MONTHLY_0063&page_size=200',
    'gfz_granules.json': 'https://cmr.earthdata.nasa.gov/search/granules.umm_json?short_name=GRACEFO_L2_GFZ_MONTHLY_0063&page_size=200',
}


EXTRA = {
    'gfz_level2.html': 'https://isdc-data.gfz.de/grace-fo/Level-2/GFZ/',
    'csr_level2.html': 'https://isdc-data.gfz.de/grace-fo/Level-2/CSR/',
    'aiub_direct.html': 'https://icgem.gfz.de/sp/03_other/AIUB/AIUB-GRACE-FO_rl02op/',
    'icgem_periodic.html': 'https://icgem.gfz.de/sp',
    'cpc_soilw.nc': 'https://psl.noaa.gov/thredds/ncss/grid/Datasets/cpcsoil/soilw.mon.mean.v2.nc?var=soilw&north=90&south=-90&west=0&east=359.75&horizStride=10&time_start=2003-01-01T00%3A00%3A00Z&time_end=2026-01-01T00%3A00%3A00Z&accept=netcdf3',
    'usgs_m6.json': 'https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&starttime=1973-01-01&endtime=2026-02-01&minmagnitude=6&orderby=time-asc',
}


def main(out, urls=URLS, workers=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    def fetch(item):
        name, url = item
        file = out/name
        cmd = ['curl.exe', '-L', '-sS', '--connect-timeout', '12', '--max-time', '85',
               '--max-filesize', '350000000', '-D', str(out/(name+'.headers')), '-o', str(file),
               '-w', '%{http_code} %{url_effective}', url]
        t = datetime.now(timezone.utc).isoformat()
        r = subprocess.run(cmd, capture_output=True, text=True)
        record = dict(url=url, started_at=t, finished_at=datetime.now(timezone.utc).isoformat(),
                      command=cmd, returncode=r.returncode, local=str(file), response=r.stdout, stderr=r.stderr)
        if file.is_file():
            with file.open('rb') as fh:
                record.update(bytes=file.stat().st_size, sha256=hashlib.file_digest(fh, 'sha256').hexdigest())
        print(name, r.returncode, r.stdout, r.stderr, record.get('bytes'), flush=True)
        return record

    with ThreadPoolExecutor(max_workers=workers) as pool, (out/'download_manifest.jsonl').open('x', encoding='utf-8') as fh:
        for row in pool.map(fetch, urls.items()):
            fh.write(json.dumps(row)+'\n')
            fh.flush()


def isdc_downloads(index_dir):
    urls = {'cpc_soilw_full.nc': 'https://downloads.psl.noaa.gov/Datasets/cpcsoil/soilw.mon.mean.v2.nc'}
    for centre in ('CSR', 'GFZ'):
        listing = (Path(index_dir)/(centre+'_rl063.html')).read_text(encoding='utf-8')
        prefix = f'https://isdc-data.gfz.de/grace-fo/Level-2/{centre}/RL06.3/'
        members = sorted(set(re.findall(r'href="((?:GSM-2_[^"]+_BB01|GAD-2_[^"]+_BC01)_0603\.gz)"', listing)))
        if len(members) < 100:
            raise ValueError(f'Unexpectedly incomplete archive listing: {centre}')
        urls.update({n: prefix+n for n in members})
    return urls


if __name__ == '__main__':
    if sys.argv[2:3] == ['--isdc']:
        main(sys.argv[1], isdc_downloads(sys.argv[3]), workers=3)
    else:
        main(sys.argv[1], EXTRA if sys.argv[2:] == ['--extra'] else URLS)
