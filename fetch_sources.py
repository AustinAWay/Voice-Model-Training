"""Keep literary source files, their licenses and checksums beside the dataset."""

import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import tarfile
import requests

ROOT = Path(__file__).resolve().parent / "sources"
GROUPS = {
    "george-bernard-shaw": "pygmalion man-and-superman back-to-methuselah the-man-of-destiny candida misalliance saint-joan getting-married major-barbara heartbreak-house fannys-first-play the-doctors-dilemma mrs-warrens-profession you-never-can-tell arms-and-the-man",
    "henrik-ibsen": "a-dolls-house_r-farquharson-sharp ghosts_william-archer hedda-gabler_edmund-gosse_william-archer",
    "oscar-wilde": "the-importance-of-being-earnest an-ideal-husband lady-windermeres-fan a-woman-of-no-importance",
}


def fetch(repo, *, root=ROOT, revision=None):
    dest = root / repo
    manifest = dest / "manifest.json"
    if manifest.exists():
        return
    url = f"https://api.github.com/repos/standardebooks/{repo}/tarball"
    if revision:
        url += "/" + revision
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    dest.mkdir(exist_ok=True, parents=True)
    entries = {}
    with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as archive:
        for item in archive:
            prefix, _, path = item.name.partition("/")
            if not item.isfile() or not (
                path.startswith("src/epub/text/")
                and path.endswith(".xhtml")
                or path in {"LICENSE.md", "LICENSE", "src/epub/content.opf"}
            ):
                continue
            data = archive.extractfile(item).read()
            name = Path(path).name
            (dest / name).write_bytes(data)
            entries[name] = hashlib.sha256(data).hexdigest()
    assert "content.opf" in entries and any("copyright" in x for x in entries)
    manifest.write_text(
        json.dumps(
            dict(
                repository=repo,
                archive_url=r.url,
                revision=prefix.rsplit("-", 1)[1],
                sha256=entries,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    repos = [a + "_" + b for a, books in GROUPS.items() for b in books.split()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for repo, job in zip(repos, [pool.submit(fetch, r) for r in repos]):
            try:
                job.result()
                print(repo, flush=True)
            except Exception as e:
                print(repo, str(e), flush=True)
