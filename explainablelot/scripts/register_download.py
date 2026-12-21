"""Fill CIC's download form in a visible browser using the user's own details."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PORTAL = 'https://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/'
FIELDS = [
    ('first_name', 'First Name', r'first.?name|fname'),
    ('last_name', 'Last Name', r'last.?name|lname|surname'),
    ('email', 'Email', r'e.?mail'),
    ('organization', 'Organization/Company', r'organiz|company|institution'),
    ('job_title', 'Job Title', r'job|title|position'),
]


def profile(path):
    values = json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {}
    for key, label, _ in FIELDS:
        if not str(values.get(key, '')).strip():
            values[key] = input(f'{label} (your real information): ').strip()
        if not values[key]:
            raise ValueError(f'{label} is required')
    if not str(values.get('country', '')).strip():
        values['country'] = input('Country (for example Vietnam): ').strip()
    if not values['country'] or not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', values['email']):
        raise ValueError('Enter a country and a valid email address')
    return values


def fill_form(page, values):
    # Prefer accessible labels. Older CIC forms may only expose name/id attributes.
    visible = page.locator('input:not([type=hidden]):not([type=submit]):not([type=button]):not([type=checkbox]):not([type=radio])').filter(visible=True)
    for index, (key, label, pattern) in enumerate(FIELDS):
        target = page.get_by_label(re.compile(re.escape(label), re.I))
        if target.count() != 1:
            matches = []
            for candidate in visible.all():
                identity = ' '.join(candidate.get_attribute(attr) or '' for attr in ('name', 'id', 'placeholder'))
                if re.search(pattern, identity, re.I):
                    matches.append(candidate)
            if len(matches) == 1:
                target = matches[0]
            elif visible.count() == len(FIELDS):
                target = visible.nth(index)
            else:
                raise RuntimeError(f'Cannot identify {label}; complete the visible browser form manually.')
        target.fill(values[key])
    country = page.get_by_label(re.compile('Country', re.I))
    if country.count() != 1:
        country = page.locator('select:visible')
    if country.count() != 1:
        raise RuntimeError('Cannot identify Country; complete the visible form manually.')
    options = country.locator('option').all()
    normalized = re.sub(r'[^a-z]', '', values['country'].lower())
    matches = [o for o in options if re.sub(r'[^a-z]', '', o.inner_text().lower()) == normalized
               or (o.get_attribute('value') or '').lower() == values['country'].lower()]
    if len(matches) != 1:
        raise ValueError('Country did not match a unique option in the CIC form')
    country.select_option(value=matches[0].get_attribute('value'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, default=ROOT / 'download_profile.local.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/downloads/CSV.zip')
    args = parser.parse_args()
    values = profile(args.profile)
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(ROOT / '.browser-cache'))
    subprocess.run([sys.executable, '-m', 'playwright', 'install', 'chromium'], check=True)
    from playwright.sync_api import sync_playwright
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        context = browser.new_context(accept_downloads=True)
        page = context.new_page()
        page.goto(PORTAL, wait_until='domcontentloaded', timeout=90000)
        print('Your information will be filled and submitted only to the official CIC portal.', flush=True)
        try:
            fill_form(page, values)
            submit = page.locator('input[type=submit]:visible, button[type=submit]:visible')
            if submit.count() != 1:
                submit = page.get_by_role('button', name=re.compile(r'^(submit|download|register|continue)$', re.I))
            if submit.count() != 1:
                raise RuntimeError('Cannot identify the form submit button.')
            submit.click()
        except Exception as error:
            print(f'Automatic form entry stopped: {error}', flush=True)
            print('Complete the form in the browser. Waiting up to 10 minutes for the CSV.zip link.', flush=True)
        deadline = time.monotonic() + 600
        visited = set()
        while time.monotonic() < deadline:
            if page.is_closed():
                raise RuntimeError('Browser closed before CSV.zip was downloaded.')
            links = page.locator('a:visible')
            zip_link = None
            next_link = None
            for link in links.all():
                href = link.get_attribute('href') or ''
                label = link.inner_text().strip()
                if re.search(r'CSV\.zip(?:[?#]|$)', href, re.I) or re.fullmatch(r'CSV\.zip', label, re.I):
                    zip_link = link
                    break
                if re.fullmatch(r'(Open browse page again|CSV|CSV/)', label, re.I) and href not in visited:
                    next_link = (link, href)
            if zip_link is not None:
                print('Downloading CSV.zip in the registered browser session...', flush=True)
                with page.expect_download(timeout=0) as pending:
                    zip_link.click()
                download = pending.value
                partial = args.out.with_suffix('.zip.part')
                download.save_as(partial)
                import zipfile
                if not zipfile.is_zipfile(partial):
                    raise RuntimeError('Server did not return a valid CSV ZIP.')
                partial.replace(args.out)
                browser.close()
                print('CSV.zip downloaded; continuing dataset extraction.', flush=True)
                return
            if next_link is not None:
                link, href = next_link
                visited.add(href)
                link.click()
            page.wait_for_timeout(1500)
        browser.close()
        raise RuntimeError('CIC did not expose CSV.zip within 10 minutes. Check its server or download manually.')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(1)
