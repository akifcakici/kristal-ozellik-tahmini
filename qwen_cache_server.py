"""OpenAI-compatible GraphRAG endpoint backed only by cached, real qwen3:4b."""
import argparse,json,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import requests
from qwen_research_cache import connect,key,model_digest,MODEL,URL,_clean_text

PROTOCOL='qwen-reader-v2'

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.reply({'object':'list','protocol':PROTOCOL,'data':[{'id':MODEL,'object':'model'}]})
    def reply(self,body,status=200):
        payload=json.dumps(body).encode();self.send_response(status)
        self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)))
        self.end_headers();self.wfile.write(payload)
    def do_POST(self):
        try:
            incoming=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if incoming.get('model')!=MODEL:raise ValueError('Only the required real qwen3:4b is allowed')
            messages=[{'role':'system','content':'Answer the user question from the supplied evidence. '
                       'Return the final answer with evidence citations. Do not output reasoning. /no_think'},
                      *incoming['messages']]
            digest=model_digest();content='';attempts=[]
            with connect() as db:
                for transport,budget in [('chat',2048),('generate',4096)]:
                    options={'temperature':incoming.get('temperature',0),'seed':2718,
                             'num_predict':budget,'num_ctx':8192,'num_thread':8}
                    native={'model':MODEL,'stream':False,'think':False,'keep_alive':'30m','options':options}
                    if transport=='chat':native['messages']=messages
                    else:
                        # Real Qwen retry with an explicitly completed reasoning
                        # prefix, for aliases that ignore think=False in chat.
                        prompt=''
                        for message in messages:
                            text=message.get('content','')
                            if not isinstance(text,str):text=json.dumps(text,ensure_ascii=False)
                            prompt+=f"<|im_start|>{message['role']}\n{text}<|im_end|>\n"
                        native.update(raw=True,prompt=prompt+'<|im_start|>assistant\n<think>\n</think>\n')
                    identity=key({'protocol':PROTOCOL,'model_digest':digest,'transport':transport,'native':native})
                    found=db.execute('select response from responses where key=?',(identity,)).fetchone()
                    if found:response=json.loads(found[0])
                    else:
                        http=requests.post(URL+'/api/'+transport,json=native,timeout=1200)
                        response=http.json()
                        audit={'endpoint':'/api/'+transport,'native':native}
                        db.execute('insert or ignore into responses values (?,?,?,?)',(identity,json.dumps(audit),json.dumps(response),time.time()));db.commit()
                        http.raise_for_status()
                    if response.get('error'):raise RuntimeError(str(response['error']))
                    content=_clean_text(response.get('message',{}).get('content','') if transport=='chat' else response.get('response',''))
                    attempts.append({'response_key':identity,'transport':transport,'budget':budget,'empty':not bool(content)})
                    if content:break
            # Preserve an actual empty reader result for the narrowly scoped,
            # graph-evidence completion in GraphRAGAssistant; never invent LLM text.
            self.reply({'id':identity,'object':'chat.completion','created':int(time.time()),'model':MODEL,
                'reader_attempts':attempts,'reader_empty':not bool(content),
                'choices':[{'index':0,'message':{'role':'assistant','content':content},'finish_reason':'stop' if content else 'length'}],
                'usage':{'prompt_tokens':response.get('prompt_eval_count',0),'completion_tokens':response.get('eval_count',0),
                         'total_tokens':response.get('prompt_eval_count',0)+response.get('eval_count',0)}})
        except Exception as exc:self.reply({'error':{'message':str(exc),'type':'real_qwen_failure'}},502)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=11438);args=parser.parse_args()
    print(f'Strict cached qwen3:4b endpoint ({PROTOCOL}): 127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
