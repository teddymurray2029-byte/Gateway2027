import json, math, random, re
from pathlib import Path
from tasks import LABELS, prompt

class Tiny:
    """A CPU fixture: frozen zero classifier plus a rank-two trainable delta BA."""
    def __init__(self, parent):
        if parent:
            self.a,self.b=json.loads((parent/'tiny.json').read_text())
        else:
            self.a={}
            self.b=[[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]
    def forward(self,q):
        words=set(re.findall('[a-z]+',q.lower()))-set('a the my of for from in is what to on and me'.split())
        h=[sum(self.a.get(w,[0.,0.])[j] for w in sorted(words)) for j in range(2)]
        z=[sum(x*y for x,y in zip(h,row)) for row in self.b]
        return words,h,z
    def predict(self,q,control=False):
        z=self.forward(q)[2]
        return LABELS[z.index(max(z))]
    def fit(self,data,path):
        for _ in range(6):
            for q,y in data:
                words,h,z=self.forward(q)
                e=[math.exp(v-max(z)) for v in z]
                g=[v/sum(e)-(c==y) for v,c in zip(e,LABELS)]
                dh=[sum(t*row[j] for t,row in zip(g,self.b)) for j in range(2)]
                for w in words:
                    a=self.a.setdefault(w,[0.,0.])
                    for j in range(2): a[j]-=.13*dh[j]
                for row,t in zip(self.b,g):
                    for j in range(2): row[j]-=.13*t*h[j]
        (path/'tiny.json').write_text(json.dumps([self.a,self.b],sort_keys=True))

class Student:
    """Local Qwen3.5 student. Only the language attention adapters are trainable."""
    def __init__(self,base,parent):
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        from peft import LoraConfig, PeftModel, get_peft_model
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Use the CUDA BF16 WSL training environment")
        self.t=torch
        torch.manual_seed(42)
        self.tok=AutoTokenizer.from_pretrained(str(base),local_files_only=True)
        m=Qwen3_5ForConditionalGeneration.from_pretrained(str(base),local_files_only=True,
            dtype=torch.bfloat16,device_map={"":0},use_safetensors=True,attn_implementation="sdpa")
        names=[n for n,_ in m.named_modules() if n.endswith(('.self_attn.q_proj','.self_attn.v_proj')) and 'visual' not in n]
        if not names: raise RuntimeError('No text q/v projections found')
        if parent:
            m=PeftModel.from_pretrained(m,str(parent),is_trainable=True,local_files_only=True)
        else:
            m=get_peft_model(m,LoraConfig(r=4,lora_alpha=8,lora_dropout=0.,target_modules=names,bias='none'))
        self.params=[p for p in m.parameters() if p.requires_grad]
        assert self.params and all('lora_' in n for n,p in m.named_parameters() if p.requires_grad)
        self.m=m.eval()
        ids=[self.tok.encode(x,add_special_tokens=False) for x in LABELS]
        if any(len(i)!=1 for i in ids) or len(set(i[0] for i in ids))!=4:
            raise ValueError("Expected four distinct single-token labels")
        self.ids=[i[0] for i in ids]
        print('Trainable parameters',sum(p.numel() for p in self.params),flush=True)

    def logits(self,q,control=False):
        text=self.tok.apply_chat_template([dict(role='user',content=q if control else prompt(q))],
             tokenize=False,add_generation_prompt=True,enable_thinking=False)
        x=self.tok.encode(text,add_special_tokens=False,return_tensors='pt').to('cuda')
        if x.shape[1]>256: raise ValueError('Prompt exceeds 256 tokens')
        return self.m(input_ids=x,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()

    def predict(self,q,control=False):
        with self.t.inference_mode():
            return LABELS[self.logits(q,control)[0,self.ids].argmax().item()]

    def fit(self,data,path):
        t=self.t
        before=[p.detach().cpu().clone() for p in self.params]
        opt=t.optim.AdamW(self.params,lr=0.00015,weight_decay=0)
        self.m.train()
        for step,(q,y) in enumerate(data*2):
            opt.zero_grad(set_to_none=True)
            target=t.tensor([self.ids[LABELS.index(y)]],device='cuda')
            loss=t.nn.functional.cross_entropy(self.logits(q),target)
            if not t.isfinite(loss): raise ArithmeticError('Nonfinite loss')
            loss.backward()
            t.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
            opt.step()
            if step%16==0: print('Step',step+1,'loss',round(loss.item(),4),flush=True)
        self.m.eval()
        delta=sum((p.detach().cpu()-b).float().square().sum().item() for p,b in zip(self.params,before))
        if not math.isfinite(delta) or delta<=0: raise ArithmeticError("No valid update")
        print('Adapter parameter L2 change',math.sqrt(delta),'peak CUDA allocated MiB',
              round(t.cuda.max_memory_allocated()/2**20),flush=True)
        self.m.save_pretrained(str(path),safe_serialization=True,save_embedding_layers=False)
