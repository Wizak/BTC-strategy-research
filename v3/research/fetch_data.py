"""Build ../data/btc.csv (time,PriceUSD: daily closes, UTC).

Coin Metrics community data, extended with btc_tail.csv where Coin Metrics has no price yet.
Standard library only.
"""
import csv
import os
import urllib.request

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
URL = 'https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv'
raw = os.path.join(DATA, 'btc_coinmetrics.csv')
print('downloading', URL)
urllib.request.urlretrieve(URL, raw)
price = {r['time'][:10]: r['PriceUSD'] for r in csv.DictReader(open(raw)) if r.get('PriceUSD')}
last = max(price)
tail = {r['time']: r['PriceUSD'] for r in csv.DictReader(open(os.path.join(DATA, 'btc_tail.csv'))) if r['time'] > last}
price.update(tail)
with open(os.path.join(DATA, 'btc.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['time', 'PriceUSD'])
    w.writerows([t, price[t]] for t in sorted(price))
print('btc.csv: %s .. %s, %d days; Coin Metrics to %s, %d days from the tail file' % (min(price), max(price), len(price), last, len(tail)))
