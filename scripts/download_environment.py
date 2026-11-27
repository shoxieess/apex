"""Install an official UAV-ON test environment (CabinLake by default)."""
import argparse
import os
from pathlib import Path
import zipfile

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--scene', default='CabinLake', choices=[
    'Barnyard', 'BrushifyRoad', 'BrushifyUrban', 'CabinLake', 'CityPark',
    'CityStreet', 'DownTown', 'NYC', 'Neighborhood', 'Slum', 'UrbanJapan',
    'Venice', 'WesternTown', 'WinterTown'])
args = parser.parse_args()
destination = ROOT / "environments"
destination.mkdir(exist_ok=True)
archive = destination / f"{args.scene}.zip"
if not archive.exists() or not zipfile.is_zipfile(archive):
    archive = Path(hf_hub_download("Kyaren/UAV-ON-envs-test", f"{args.scene}.zip", repo_type="dataset",
                                   local_dir=destination))
with zipfile.ZipFile(archive) as bundle:
    for member in bundle.infolist():
        target = (destination / member.filename).resolve()
        if not target.is_relative_to(destination.resolve()):
            raise ValueError("Archive contains a path outside environments/")
    bundle.extractall(destination)
    for member in bundle.infolist():
        permissions = member.external_attr >> 16
        if permissions:
            os.chmod(destination / member.filename, permissions & 0o777)
print("Installed:", destination / args.scene)
