"""Read pinned narrative chapters, excluding protected prose before pretraining."""
import hashlib
import json
import re
import tarfile
import xml.etree.ElementTree as ET

from fetch_sources import fetch
from go_votes_data import ROOT
from literary_segments import shingles

DIRECTORY = ROOT/'data/narrative-pretraining'
AUTHORS = {'edgar-rice-burroughs':'burroughs', 'frances-hodgson-burnett':'burnett',
           'jack-london':'london', 'l-frank-baum':'baum', 'jane-austen':'austen',
           'charles-dickens':'dickens', 'charlotte-bronte':'bront', 'mary-shelley':'shelley'}


def training_paragraphs(held, *, extended=False):
    protected = {r['text'].casefold() for r in held}
    # Use the sentence column across the entire Grimm source; keep its annotations sealed.
    with tarfile.open(ROOT/'data/literary-tales/raw/Grimms-other.tar.gz') as archive:
        for member in archive:
            if member.isfile():
                for line in archive.extractfile(member):
                    fields = line.decode('cp1252',errors='replace').split('\t',14)
                    if len(fields)>=14:
                        protected.add(fields[13].strip().casefold())
    blocked = set().union(*(shingles(t) for t in protected))
    authors = {r['author'].casefold() for r in held}
    books = json.loads((DIRECTORY/'books.json').read_text())
    if extended:
        books.extend(json.loads((DIRECTORY/'extended-books.json').read_text()))
    for source in books:
        book = source['book']
        author = AUTHORS[book.split('_')[0]]
        if any(name.split(',')[0].startswith(author) or re.search(r'\b'+author+r'\b',name) for name in authors):
            raise ValueError(f'Reserved author: {author}')
        fetch(book, root=DIRECTORY/'raw', revision=source['revision'])
        for name,digest in source['files'].items():
            raw = (DIRECTORY/'raw'/book/name).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=digest:
                raise ValueError(f'Source changed: {book}/{name}')
            if name.endswith('.xhtml'):
                for node in ET.fromstring(raw).iter('{http://www.w3.org/1999/xhtml}p'):
                    text = ' '.join(''.join(node.itertext()).split()).casefold()
                    if text and text not in protected and blocked.isdisjoint(shingles(text)):
                        yield text
