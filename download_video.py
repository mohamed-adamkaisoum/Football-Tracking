"""Liens d'exemples provenant du notebook public de Roboflow.
Ces videos sont issues du DFL Bundesliga Data Shootout : respecter ses conditions.
Aucune annotation de suivi n'est incluse par ce script.
"""
import argparse
from pathlib import Path
import gdown
VIDEOS = {
 '08fd33_0': '1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-',
 '0bfacc_0': '12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF',
 '2e57b9_0': '19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf',
}
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name', choices=VIDEOS, nargs='?', default='08fd33_0')
    a = p.parse_args()
    target = Path(__file__).resolve().parent / 'data' / (a.name + '.mp4')
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        raise SystemExit(f'Existe deja : {target}')
    gdown.download(id=VIDEOS[a.name], output=str(target), quiet=False)
