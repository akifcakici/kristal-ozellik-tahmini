"""One read-only request to the stopped AFLUX page; never selects or saves rows."""
import re
from urllib.parse import quote

import requests

from safe_router_followup.aflow_acquire import API, BLIND, FIELDS, OUT, PAGE_SIZE
from v9_pure_equal_router.common import read


def main():
    stopped = read(OUT / 'transport_stop.json')
    page = int(stopped['page'])
    query = f'{BLIND},paging({page},{PAGE_SIZE})'
    if stopped['request'] != query or page < 2:
        raise ValueError('Bekleyen sayfa kayıtlı kör sorguyla uyuşmuyor.')
    expected = read(OUT / 'pages/00001.json')['total']
    offset = (page-1)*PAGE_SIZE
    try:
        r = requests.get(API+quote(query,safe="(),*:$'_-"),timeout=(5,12))
        r.raise_for_status()
        try:
            data = r.json()
        except ValueError:
            detail = 'DB Fail!null' if r.text.strip() == 'DB Fail!null' else 'geçersiz JSON'
            print(f'AFLOW hazır değil: sayfa {page}, HTTP {r.status_code}: {detail}')
            return 2
    except requests.RequestException as exc:
        print(f'AFLOW hazır değil: sayfa {page}, {type(exc).__name__}.')
        return 2
    ranks = []
    if isinstance(data,dict):
        for k, row in data.items():
            match = re.fullmatch(r'(\d+) of (\d+)',k)
            if not match or int(match[2])!=expected or not isinstance(row,dict) or set(row)-FIELDS:
                print('AFLOW yanıtı kayıtlı envanter veya kör girdi şemasıyla uyuşmuyor.')
                return 2
            ranks.append(int(match[1]))
    if not ranks or sorted(ranks)!=list(range(offset+1,min(offset+PAGE_SIZE,expected)+1)):
        print('AFLOW beklenen sayfa sırasını döndürmedi.')
        return 2
    print(f'AFLOW sayfa {page} hazır: {len(ranks)} kör aday. Ana komutla devam edilebilir.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
