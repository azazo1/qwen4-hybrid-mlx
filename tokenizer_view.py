"""Use the authenticated fast tokenizer with Splash after checking it against Qwen4's official BPE."""
import ast,base64,hashlib,json,os,sys
from pathlib import Path
from tokenizers import Tokenizer
import tiktoken
from download import root,dst
# Each weight directory needs its own links, including when switching back to it.
view=root/('splash-weights-'+hashlib.sha256(os.fsencode(dst)).hexdigest())
def main():
 cfg=json.loads((dst/'tokenizer_config.json').read_text())
 specials={v['content']:int(k) for k,v in cfg['added_tokens_decoder'].items()}
 token_class=next(t for t in ast.parse((dst/'tokenization_qwen4.py').read_text()).body if isinstance(t,ast.ClassDef) and t.name=='Qwen4Tokenizer')
 pat=next(ast.literal_eval(n.value) for n in token_class.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str) and '\\p{L}' in n.value.value)
 rank={base64.b64decode(w):int(r) for line in (dst/'tiktoken.model').read_bytes().splitlines() if line for w,r in [line.split()]}
 oracle=tiktoken.Encoding(name='hybrid-reference',pat_str=pat,mergeable_ranks=rank,special_tokens=specials)
 fast=Tokenizer.from_file(str(dst/'tokenizer.json'));probes=['千问视觉\n新加坡🇸🇬','x = 1.2\r\n\tprint(x)','<|vision_start|><|image_pad|><|vision_end|>']+list(specials)
 for i,s in enumerate(probes):
  a=fast.encode(s,add_special_tokens=False).ids;b=oracle.encode(s,allowed_special='all')
  if a!=b:raise ValueError((i,a[:12],b[:12],len(a),len(b)))
 view.mkdir(exist_ok=True)
 for p in dst.iterdir():
  if p.is_file() and p.name!='tokenizer_config.json' and not (view/p.name).exists():(view/p.name).symlink_to(p)
 cfg.pop('auto_map',None);cfg['tokenizer_class']='TokenizersBackend'
 (view/'tokenizer_config.json').write_text(json.dumps(cfg,indent=2))
 print(len(probes),'probes match the official BPE, including all special tokens',file=sys.stderr)
 print(view)
if __name__=='__main__':main()
