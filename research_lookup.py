import json,re
import requests

if __name__=='__main__':
    queries=[('releases','https://api.github.com/repos/vertaix/LLM-Prop/releases'),
             ('paper','https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1038/s41524-025-01536-2&format=json'),
             ('hf','https://huggingface.co/api/models?search=LLM-Prop')]
    for name,url in queries:
        try:
            r=requests.get(url,timeout=35);print(name,r.status_code,r.text[:16000],flush=True)
        except Exception as exc:print(name,str(exc),flush=True)
