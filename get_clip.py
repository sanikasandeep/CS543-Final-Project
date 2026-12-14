"""Fetch one SoccerNet GSR validation clip from the public Hugging Face copy, reading only its files out of the 11 GB zip."""
import shutil, sys, zipfile
from pathlib import Path
from huggingface_hub import HfFileSystem

clip = sys.argv[1]
zf = zipfile.ZipFile(HfFileSystem().open("datasets/SoccerNet/SN-GSR-2024/valid.zip", "rb", block_size=8 * 2**20))
for m in zf.infolist():
    if f"{clip}/" in m.filename and not m.is_dir():
        d = Path("data/SoccerNetGS/valid", clip, m.filename.split(f"{clip}/", 1)[1])
        d.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(m) as s, open(d, "wb") as o:
            shutil.copyfileobj(s, o)
