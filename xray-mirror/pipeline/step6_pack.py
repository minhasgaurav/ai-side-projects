"""Gzip the exported files. The page unpacks them in the browser."""
import gzip
for n in ['skull','brain','matte','volume']:
    raw=open(f'assets_raw/{n}.bin','rb').read(); open(f'../assets/{n}.pack','wb').write(gzip.compress(raw,9,mtime=0))
