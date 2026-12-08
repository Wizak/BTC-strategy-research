"""Download the input data into ../data and build the price file the other scripts read.

  btc_coinmetrics.csv  Coin Metrics community data, daily, all columns (price and on-chain)
  cpiai.csv            US CPI, monthly
  btc.csv              time,PriceUSD: Coin Metrics closes, extended with btc_tail_2026.csv
                       (daily closes of the TradingView BTC index) where Coin Metrics has no price yet

Only the standard library is used.
"""
import csv
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
SOURCES = {
    'btc_coinmetrics.csv': 'https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv',
    'cpiai.csv': 'https://raw.githubusercontent.com/datasets/cpi-us/main/data/cpiai.csv',
}

for name, url in SOURCES.items():
    path = os.path.join(DATA, name)
    print('downloading', url)
    urllib.request.urlretrieve(url, path)

price = {}
for r in csv.DictReader(open(os.path.join(DATA, 'btc_coinmetrics.csv'))):
    if r.get('PriceUSD'):
        price[r['time'][:10]] = r['PriceUSD']
last_cm = max(price)
tail = os.path.join(DATA, 'btc_tail_2026.csv')
added = 0
if os.path.exists(tail):
    for r in csv.DictReader(open(tail)):
        if r['time'] > last_cm:
            price[r['time']] = r['PriceUSD']
            added += 1
with open(os.path.join(DATA, 'btc.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['time', 'PriceUSD'])
    for t in sorted(price):
        w.writerow([t, price[t]])
print('btc.csv: %s .. %s (%d days; Coin Metrics to %s, %d days from the tail file)'
      % (min(price), max(price), len(price), last_cm, added))
