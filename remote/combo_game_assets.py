"""Prefetch official TDW-Game bundles into COMBO's URL-keyed cache."""
import hashlib
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from tdw.librarian import HumanoidLibrarian, MaterialLibrarian, ModelLibrarian

cache = Path("rgb-task/tdw_asset_cache")
people = HumanoidLibrarian("replicants.json")
urls = [MaterialLibrarian().get_record("rubber_floor_speckles").get_url(),
        ModelLibrarian().get_record("b05_table_new").get_url()]
urls.extend(people.get_record(name).get_url() for name in ("woman_casual", "man_casual"))


def fetch(url):
    dest = cache / hashlib.md5(url.encode()).hexdigest()
    temp = dest.with_suffix(f".{os.getpid()}.part")
    try:
        with urlopen(url, timeout=90) as response:
            size = int(response.headers["Content-Length"])
            if dest.is_file() and dest.stat().st_size == size:
                return
            with temp.open("wb") as output:
                shutil.copyfileobj(response, output)
        if temp.stat().st_size != size or temp.open("rb").read(7) != b"UnityFS":
            raise ValueError(f"Invalid Unity bundle: {url}")
        temp.replace(dest)
        print(url.rsplit("/", 1)[1], size, flush=True)
    finally:
        temp.unlink(missing_ok=True)


with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(fetch, urls))
