"""Isolated local tester for the vote-share experiment."""
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from go_votes_data import ROOT
from predict_go_votes import predict

class Handler(BaseHTTPRequestHandler):
    def reply(self,body,mime):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path!='/':return self.send_error(404)
        self.reply((ROOT/'go-votes.html').read_bytes(),'text/html; charset=utf-8')

    def do_POST(self):
        if self.path!='/predict':return self.send_error(404)
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=500000:return self.send_error(413)
            t=json.loads(self.rfile.read(n))['text']
            if not isinstance(t,str) or not t.strip():return self.send_error(400)
        except (KeyError,ValueError,TypeError):return self.send_error(400)
        self.reply(json.dumps(predict(t)).encode(),'application/json')

if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',18773),Handler).serve_forever()
