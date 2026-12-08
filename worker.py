from http.server import HTTPServer, BaseHTTPRequestHandler
import hashlib,zlib,tempfile,time,json,os
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a): pass
 def do_GET(self): self.send_response(200); self.end_headers()
 def do_POST(self):
  t=time.perf_counter(); data=self.rfile.read(int(self.headers['Content-Length'])); kind=self.headers['X-Kind']
  if kind in ('cpu','mixed'):
   for _ in range(2): hashlib.sha256(zlib.compress(data,1)).digest()
  if kind in ('io','mixed'):
   with tempfile.TemporaryFile() as f: f.write(data); f.flush(); f.seek(0); hashlib.sha256(f.read()).digest()
  body=json.dumps({'service_ms':(time.perf_counter()-t)*1000}).encode(); self.send_response(200); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
HTTPServer(('0.0.0.0',8080),Handler).serve_forever()
