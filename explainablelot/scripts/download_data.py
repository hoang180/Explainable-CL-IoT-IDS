"""Download the official CSV ZIP and reuse the project's verified extractor."""
import argparse
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import json
import subprocess
import sys
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'https://www.unb.ca/cic/datasets/iotdataset-2023.html'
DOWNLOAD = 'https://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/'


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.links.extend(value for key, value in attrs if key == 'href' and value)


def find_zip():
    with urlopen(Request(DOWNLOAD, headers={'User-Agent': 'IoT-Project-Setup/1.0'}), timeout=60) as response:
        parser = Links()
        parser.feed(response.read(2 * 1024 * 1024).decode('utf-8', errors='replace'))
    for link in parser.links:
        url = urljoin(DOWNLOAD, link)
        if urlparse(url).path.lower().endswith('/csv.zip'):
            return url
    raise RuntimeError(
        'CIC requires registration or its server is unavailable. Open ' + DOWNLOAD +
        ' in your browser, complete the form, then copy the CSV.zip download link. '
        'Run: powershell -ExecutionPolicy Bypass -File .\\setup_auto.ps1 -DataUrl "YOUR_DIRECT_ZIP_LINK" '
        'or save CSV.zip in data/downloads/ and run CAI_DAT_TU_DONG.cmd again. '
        'No data was reported as downloaded.')


def existing_data_ok():
    manifest = ROOT / 'data/archive_import.json'
    if not manifest.exists():
        return False
    records = json.loads(manifest.read_text(encoding='utf-8-sig')).get('files', [])
    if not records:
        return False
    for record in records:
        path = ROOT / 'data/raw' / record['path'].replace('\\', '/')
        if not path.is_file() or path.stat().st_size != record['bytes']:
            return False
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != record['sha256']:
            raise RuntimeError(f'Existing data changed: {path}. Preserve it and inspect before retrying.')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', help='Direct HTTP(S) download URL for the official CSV.zip')
    parser.add_argument('--local-zip', type=Path)
    parser.add_argument('--register', action='store_true', help='Fill the official registration form in a browser if needed')
    args = parser.parse_args()
    print('Official dataset: ' + SOURCE, flush=True)
    if existing_data_ok():
        print('Existing raw data: all manifest sizes and SHA-256 hashes verified. Download skipped.')
        return
    raw = ROOT / 'data/raw'
    if raw.exists() and any(raw.rglob('*.csv')):
        raise RuntimeError('Partial/unverified data/raw exists. Preserve or move it before a new import; nothing overwritten.')
    archive = args.local_zip or ROOT / 'data/downloads/CSV.zip'
    if not archive.exists():
        if args.local_zip:
            raise FileNotFoundError(archive)
        try:
            url = args.url or find_zip()
        except Exception:
            if not args.register:
                raise
            subprocess.run([sys.executable, str(ROOT / 'scripts/register_download.py'),
                            '--out', str(archive)], check=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()),
                            '--local-zip', str(archive)], check=True)
            return
        if urlparse(url).scheme not in ('https', 'http'):
            raise ValueError('Expected an HTTP(S) ZIP download URL')
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix('.zip.part')
        print('Downloading CSV.zip (about 1.4 GB); interrupted downloads restart on retry.', flush=True)
        with urlopen(Request(url, headers={'User-Agent': 'IoT-Project-Setup/1.0'}), timeout=120) as response:
            if 'text/html' in response.headers.get('Content-Type', '').lower():
                raise RuntimeError('The URL returned a web page, not CSV.zip. Supply a direct file download URL.')
            total = int(response.headers.get('Content-Length', 0))
            received = 0
            last = 0
            with partial.open('wb') as output:
                for block in iter(lambda: response.read(4 * 1024 * 1024), b''):
                    output.write(block)
                    received += len(block)
                    if received - last >= 64 * 1024 * 1024:
                        print(f'{received / 1024**2:.0f} MiB downloaded', flush=True)
                        last = received
            if total and received != total:
                raise RuntimeError('Incomplete download; rerun setup to retry.')
        if not zipfile.is_zipfile(partial):
            raise RuntimeError('Downloaded content is not a valid ZIP file.')
        partial.replace(archive)
    if not zipfile.is_zipfile(archive):
        raise RuntimeError(f'Not a ZIP archive: {archive}')
    # An old manifest without any CSV files can occur in the lightweight share.
    manifest = ROOT / 'data/archive_import.json'
    if manifest.exists():
        backup = manifest.with_name('archive_import.previous.json')
        if backup.exists():
            raise RuntimeError('Previous import backup exists; inspect data/archive_import.previous.json first.')
        manifest.rename(backup)
    subprocess.run([sys.executable, str(ROOT / 'scripts/extract_required.py'),
                    '--zip', str(archive), '--out', str(raw)], check=True)
    print('Raw data downloaded and verified. Original ZIP retained in data/downloads/.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(1)
