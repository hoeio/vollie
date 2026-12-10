"""memo-20 T15, Tom: Ebony's ebony_att20.py (unchanged on disk) run on wikitext-2 TRAIN chunks, to choose E3's layers on train text.
Her script asserts that the dense pass reproduces llama-perplexity's chunk 1 of the wikitext-2 TEST set; on train text that
reference does not exist, so this wrapper runs her source with that one assertion replaced by a check against the value
given in T15_REF (the dense chunk-1 PPL of the same train ids from llama-perplexity, or 0 to skip). Nothing else changes.
usage: T15_REF=<ppl or 0> <python with torch> -I -B tom_t15_att.py <same arguments as ebony_att20.py>. Output *host*."""
import os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ebony_att20.py')).read()
old = "assert ref and abs(np.exp(dn[0]) / ref[0] - 1) < 0.01, ('the forward pass is not the model', np.exp(dn[0]), ref)"
assert src.count(old) == 1
new = ("ref = [float(os.environ.get('T15_REF', '0'))]\n"
       "print('T15: train-text run; dense chunk-1 PPL', float(np.exp(dn[0])), 'reference', ref[0])\n"
       "assert ref[0] == 0 or abs(np.exp(dn[0]) / ref[0] - 1) < 0.01, ('the forward pass is not the model', np.exp(dn[0]), ref)")
sys.argv[0] = 'ebony_att20.py'
exec(compile(src.replace(old, new), 'ebony_att20.py (T15 wrapper)', 'exec'), {'__name__': '__main__'})
