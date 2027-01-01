"""Build ../data/btc_4h.csv (time the bar closes, UTC; close) from one-minute Bitstamp prices since 2012.

Source: github.com/ff137/bitstamp-btcusd-minute-data. Rows to 7 January 2025 derive from Zielak (mczielinski), Bitcoin Historical
Data, Kaggle, CC BY-SA 4.0. The file is not stored in this repository. About 90 MB to download. `python fetch_4h.py 2` closes the
bars two hours later. Standard library only.
"""
import csv
import datetime as dt
import gzip
import io
import os
import sys
import urllib.request

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
URL = 'https://raw.githubusercontent.com/ff137/bitstamp-btcusd-minute-data/main/data/'
FILES = ('historical/btcusd_bitstamp_1min_2012-2025.csv.gz', 'updates/btcusd_bitstamp_1min_latest.csv')


def minutes(src=URL):
    for name in FILES:
        path = src + name
        raw = (urllib.request.urlopen(path) if path.startswith('http') else open(path, 'rb')).read()
        text = gzip.decompress(raw) if name.endswith('.gz') else raw
        for r in csv.DictReader(io.StringIO(text.decode())):
            yield int(float(r['timestamp'])), float(r['close'])


def build(shift=0, src=URL, size=14400):
    last, off = {}, shift * 3600
    for t, c in minutes(src):
        last[(t - off) // size] = (t, c) if (t - off) // size not in last or t >= last[(t - off) // size][0] else last[(t - off) // size]
    return [(k * size + size + off, last[k][1]) for k in sorted(last)][:-1]                    # the last bar is not complete


if __name__ == '__main__':
    shift = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    out = build(shift, sys.argv[2] if len(sys.argv) > 2 else URL)
    name = 'btc_4h%s.csv' % ('_%dh' % shift if shift else '')
    with open(os.path.join(DATA, name), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time', 'close'])
        w.writerows([dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%Y-%m-%dT%H:%M'), c] for t, c in out)
    print(name, len(out), 'bars')
