"""Give arXiv-numbered PDFs readable names and write a corpus manifest.

Run:  uv run python scripts/arxiv_titles.py data/corpus            # dry run, changes nothing
      uv run python scripts/arxiv_titles.py data/corpus --apply    # rename and write the manifest

A file called 2611.34511v1.pdf becomes 'Short_Title_Words__2611.34511v1.pdf'. The new name is
what `ttd ingest` shows as the document title, so search results and citations become readable.

Titles come from the public arXiv API (export.arxiv.org). The manifest `corpus_manifest.csv`
lists file, arXiv id, title, authors, published date and URL. Check the licence of each paper
yourself before anyone redistributes it; the corpus is never committed.

Already-ingested documents keep their old title (ingest identifies files by content hash, so a
renamed file counts as a duplicate). Re-ingest into a clean database after renaming.
"""

import argparse
import csv
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

API = 'https://export.arxiv.org/api/query'
NS = {'a': 'http://www.w3.org/2005/Atom'}
ARXIV_FILE = re.compile(r'^(\d{4}\.\d{4,5})(v\d+)?$')
MAX_TITLE_CHARS = 70


def slugify(title: str) -> str:
    words = re.findall(r'[A-Za-z0-9]+', title)
    slug, length = [], 0
    for word in words:
        if length + len(word) > MAX_TITLE_CHARS and slug:
            break
        slug.append(word)
        length += len(word) + 1
    return '_'.join(slug) or 'untitled'


def parse_feed(xml_text: str) -> dict[str, dict[str, str]]:
    """Map arXiv id (without version) to title, authors, published date and URL."""
    found: dict[str, dict[str, str]] = {}
    for entry in ET.fromstring(xml_text).findall('a:entry', NS):
        url = (entry.findtext('a:id', '', NS) or '').strip()
        match = re.search(r'arxiv\.org/abs/(\d{4}\.\d{4,5})', url)
        title = ' '.join((entry.findtext('a:title', '', NS) or '').split())
        if not match or not title or title.lower() == 'error':
            continue
        authors = '; '.join(
            (a.findtext('a:name', '', NS) or '').strip() for a in entry.findall('a:author', NS)
        )
        found[match.group(1)] = {
            'title': title,
            'authors': authors,
            'published': (entry.findtext('a:published', '', NS) or '')[:10],
            'url': url,
        }
    return found


def fetch(ids: list[str]) -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    for start in range(0, len(ids), 20):
        batch = ids[start : start + 20]
        query = urllib.parse.urlencode({'id_list': ','.join(batch), 'max_results': len(batch)})
        with urllib.request.urlopen(f'{API}?{query}', timeout=30) as response:
            found.update(parse_feed(response.read().decode('utf-8')))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('folder', type=Path)
    parser.add_argument('--apply', action='store_true', help='rename files and write the manifest')
    args = parser.parse_args()

    files = {}
    for path in sorted(args.folder.glob('*.pdf')):
        match = ARXIV_FILE.match(path.stem)
        if match:
            files[path] = match.group(1) + (match.group(2) or '')
    if not files:
        print('No arXiv-numbered PDFs found (names like 2611.34511v1.pdf).')
        return 0

    meta = fetch(sorted({name.split('v')[0] for name in files.values()}))
    rows, missing = [], []
    for path, arxiv_name in files.items():
        info = meta.get(arxiv_name.split('v')[0])
        if info is None:
            missing.append(path.name)
            continue
        new_name = f'{slugify(info["title"])}__{arxiv_name}.pdf'
        print(f'{path.name:24} -> {new_name}')
        rows.append((path, new_name, arxiv_name, info))

    for name in missing:
        print(f'{name:24} -> (no title found, left unchanged)')
    if not args.apply:
        print('\nDry run. Add --apply to rename the files and write the manifest.')
        return 0

    manifest = args.folder / 'corpus_manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['file', 'arxiv_id', 'title', 'authors', 'published', 'url', 'licence'])
        for path, new_name, arxiv_name, info in rows:
            target = path.with_name(new_name)
            if target.exists():
                print(f'skipped (target exists): {new_name}')
                continue
            path.rename(target)
            writer.writerow(
                [
                    new_name,
                    arxiv_name,
                    info['title'],
                    info['authors'],
                    info['published'],
                    info['url'],
                    'check on arXiv',
                ]
            )
    print(f'\nRenamed {len(rows)} file(s). Manifest: {manifest}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
