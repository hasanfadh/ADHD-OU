OU = (
    'B00 B01 B10 B11 '
    'sB00 sB01 sB10 sB11 '
    'S00 S01 S11 '
    'sS00 sS01 sS11'
).split()

TRAD = ['FC_rate', 'OL_ratio', 'Radius_50', 'Dist_CM'] + [
    f'{kind}_{r}'
    for kind in ('FC_rate', 'OL_ratio')
    for r in ('10', '25', '50')
]

GROUPS = {'traditional': TRAD, 'ou': OU, 'hybrid': TRAD + OU}

FS = 1000
MIN_FIX = 50
AOI_MAX_DEG = 2.0
