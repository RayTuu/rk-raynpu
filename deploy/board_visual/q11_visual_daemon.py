#!/usr/bin/env python3
"""Q11 2B experimental visual resident service, board-local AF_UNIX protocol."""
import argparse,base64,fcntl,hashlib,json,os,signal,socket,struct,subprocess,sys,time
from pathlib import Path
import board_control as bc
DEPLOY=Path(__file__).resolve().parent
ROOT=DEPLOY.parents[1]
CFG=bc.load(DEPLOY/'event_config.json')
PRIVATE=ROOT/'daemon'; SOCK=PRIVATE/'service.sock'; FIFO=PRIVATE/'engine.fifo'; READY=PRIVATE/'DAEMON_READY.json'; EVENTS=ROOT/'events'
LOCK=Path(CFG['q11_device_lock']); MAX_FRAME=12*1024*1024; stopping=False

def sig(_a,_b):
 global stopping
 stopping=True

def send(c,obj):c.sendall((json.dumps(obj,separators=(',',':'))+'\n').encode())
def receive(c):
 c.settimeout(30); data=b''
 while b'\n' not in data:
  b=c.recv(min(65536,MAX_FRAME+1-len(data)))
  if not b: raise ValueError('incomplete frame')
  data+=b
  if len(data)>MAX_FRAME:raise ValueError('frame too large')
 if not data.endswith(b'\n') or data.count(b'\n')!=1:raise ValueError('one frame required')
 def unique(pairs):
  out={}
  for k,v in pairs:
   if k in out:raise ValueError('duplicate JSON field')
   out[k]=v
  return out
 x=json.loads(data,object_pairs_hook=unique)
 if not isinstance(x,dict) or type(x.get('version')) is not int or x.get('version')!=1:raise ValueError('invalid protocol')
 return x

def cmd(req,writer,child,instance):
 global stopping
 op=req.get('command')
 if op in ('ping','shutdown'):
  if set(req)!={'version','command'}:raise ValueError('unexpected fields')
  if op=='shutdown':stopping=True;return {'state':'DRAINING','instance':instance}
  if bc.identity(child.pid)!=instance['identity']:raise RuntimeError('identity mismatch')
  return {'state':'READY' if READY.exists() else 'STARTING','instance':instance}
 if op!='infer' or set(req)!={'version','command','event','input_sha256','jpeg_base64'}:raise ValueError('unexpected command or fields')
 event=req['event']
 if not isinstance(event,str) or not event or len(event)>100 or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in event):raise ValueError('invalid event')
 data=base64.b64decode(req['jpeg_base64'],validate=True)
 if len(data)>8*1024*1024:raise ValueError('JPEG byte budget exceeded')
 digest=hashlib.sha256(data).hexdigest()
 if digest!=req['input_sha256']:raise ValueError('JPEG SHA mismatch')
 root=EVENTS/event;root.mkdir(mode=0o700);(root/'input.jpg').write_bytes(data)
 bc.atomic(root/'RUNNING.json',{'schema':'Q11_VIS_RUNNING_V1','event':event,'instance':instance,'input_sha256':digest,'bytes':len(data)})
 os.write(writer,(event+'\n').encode());marker=root/'ENGINE_DONE.json'
 while not marker.exists():
  if child.poll() is not None:raise RuntimeError('engine exited before completion')
  time.sleep(.1)
 engine=bc.load(marker); records=root/'run/requests.jsonl'; record=json.loads(records.read_text().splitlines()[-1]) if records.exists() else None
 state='PASS' if engine['state']=='DONE' and record and record['status']=='ok' else ('BAD_JPEG' if record and record['status']=='bad_jpeg' else 'FAIL')
 done={'schema':'Q11_VIS_DONE_V1','event':event,'state':state,'instance':instance,'input_sha256':digest,'input_size':len(data),'engine':engine,'record':record,'error':engine.get('error')}
 done['sha256']={p.relative_to(root).as_posix():bc.sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='DONE.json'};bc.atomic(root/'DONE.json',done)
 if state=='FAIL':stopping=True
 return done

def serve(binary_sha,idle,lock):
 global stopping
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 before=bc.board_snapshot(CFG);bc.require_idle(before)
 if before['mem_available_kib']<6*1024**2:raise RuntimeError('memory floor before 2B init')
 if bc.sha(Path(CFG['candidate']))!=binary_sha:raise RuntimeError('ELF SHA mismatch')
 PRIVATE.mkdir(mode=0o700,parents=True,exist_ok=True);os.chmod(PRIVATE,0o700)
 for p in (SOCK,FIFO,READY,PRIVATE/'engine/Q11_ENGINE_READY.json',PRIVATE/'engine/Q11_ENGINE_CLOSED.json'):
  try:p.unlink()
  except FileNotFoundError:pass
 os.mkfifo(FIFO,0o600); listener=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);listener.bind(str(SOCK));os.chmod(SOCK,0o600);listener.listen(8);listener.settimeout(.5)
 out=PRIVATE/'engine';out.mkdir(exist_ok=True)
 argv,env=bc.argv_env(CFG,'TEXT_CANDIDATE',out);env.update(QWEN_RUNTIME_PATH=CFG['runtime'],BQ63_PREFILL_HEAD='OFF',BQ62_VALIDATE_HEAD='SERIAL',Q72_MODE='DAEMON',Q72_INPUT=str(EVENTS),Q72_FIXTURE=CFG['fixture'],Q72_VISION=CFG['vision_model'],Q11_COMMAND_FIFO=str(FIFO),Q11_DAEMON_EVENTS=str(EVENTS))
 if os.environ.get('Q11_VISION_DIAG_EVENTS'):env['Q11_VISION_DIAG_EVENTS']=os.environ['Q11_VISION_DIAG_EVENTS']
 log=(PRIVATE/'engine.stdout').open('ab');err=(PRIVATE/'engine.stderr').open('ab')
 def limit():
  import resource
  resource.setrlimit(resource.RLIMIT_NOFILE,(8192,8192));os.sched_setaffinity(0,{4,5,6,7})
 child=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=err,pass_fds=(lock,),preexec_fn=limit)
 writer=os.open(FIFO,os.O_RDWR|os.O_NONBLOCK); ident=bc.identity(child.pid); instance={'identity':ident,'boot_id':bc.read(bc.BOOT),'binary_sha256':binary_sha,'binary_path':str(Path(CFG['candidate']).resolve()),'runtime_sha256':bc.sha(Path(CFG['runtime'])),'runtime_path':str(Path(CFG['runtime']).resolve()),'mode':'2B'}
 instance_dir=PRIVATE/'instances'/(instance['boot_id']+'-'+str(child.pid)+'-'+str(ident['starttime']));instance_dir.mkdir(parents=True,mode=0o700);bc.atomic(instance_dir/'STARTING.json',{'instance':instance,'before':before,'idle_timeout_s':idle})
 for n in (signal.SIGINT,signal.SIGTERM):signal.signal(n,sig)
 published=False;started=time.monotonic();last=started; error=None
 try:
  while not stopping:
   if child.poll() is not None:raise RuntimeError('engine exited: '+str(child.returncode))
   if not published and (out/'Q11_ENGINE_READY.json').exists():
    mem=bc.board_snapshot(CFG)
    if mem['mem_available_kib']<2*1024**2:raise RuntimeError('READY memory floor below 2GiB')
    maps=(Path('/proc')/str(child.pid)/'maps').read_text(); lines=[x for x in maps.splitlines() if 'librknnrt.so' in x]
    if not lines or any(str(Path(CFG['runtime']).resolve()) not in x for x in lines):raise RuntimeError('Runtime mapping mismatch')
    ready={'schema':'Q11_VIS_READY_V1','instance':instance,'socket':str(SOCK),'idle_timeout_s':idle,'maps':lines,'resources':mem,'ready_elapsed_s':time.monotonic()-started,'vision_init':bc.load(out/'Q11_VISION_INIT.json')};bc.atomic(READY,ready);bc.atomic(instance_dir/'READY.json',ready);published=True;last=time.monotonic()
   if published and time.monotonic()-last>=idle:break
   try:c,_=listener.accept()
   except socket.timeout:continue
   with c:
    try:
     peer=struct.unpack('3i',c.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
     if peer[1]!=os.getuid():raise ValueError('peer UID mismatch')
     req=receive(c)
     if req.get('command')=='infer' and not published:raise ValueError('instance STARTING')
     result=cmd(req,writer,child,instance)
     if req.get('command')=='infer':last=time.monotonic()
     send(c,result)
    except Exception as e:
     try:send(c,{'state':'REJECTED','error':str(e)})
     except OSError:pass
 except Exception as e:error=repr(e);raise
 finally:
  try:os.write(writer,b'STOP\n')
  except OSError:pass
  try:child.wait(timeout=120)
  except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=30)
  close=bc.load(out/'resources_closed.json') if (out/'resources_closed.json').exists() else None
  result={'instance':instance,'error':error,'exit_code':child.returncode,'engine_closed':(out/'Q11_ENGINE_CLOSED.json').exists(),'resources_closed':close,'end':bc.board_snapshot(CFG)};bc.atomic(instance_dir/'EXIT.json',result);bc.atomic(PRIVATE/'DAEMON_EXIT.json',result)
  os.close(writer);listener.close();log.close();err.close()
  for p in (READY,SOCK,FIFO):
   try:p.unlink()
   except FileNotFoundError:pass
  os.close(lock)

def request(obj):
 with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
  s.settimeout(1800);s.connect(str(SOCK));send(s,obj);data=b''
  while b'\n' not in data:
   b=s.recv(65536)
   if not b:raise RuntimeError('disconnect: inspect original event')
   data+=b
  return json.loads(data)

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=('serve','start','status','stop','infer'));p.add_argument('--binary-sha');p.add_argument('--idle',type=int,default=600);p.add_argument('--lock-fd',type=int);p.add_argument('--event');p.add_argument('--input');a=p.parse_args()
 if a.action=='serve':serve(a.binary_sha,a.idle,a.lock_fd);return
 if a.action=='start':
  if not a.binary_sha or not 30<=a.idle<=86400:p.error('binary sha and idle 30..86400 required')
  PRIVATE.mkdir(parents=True,exist_ok=True,mode=0o700);LOCK.parent.mkdir(parents=True,exist_ok=True);lock=os.open(LOCK,os.O_CREAT|os.O_RDWR,0o600)
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise SystemExit('device already owned')
  with (PRIVATE/'daemon.log').open('ab') as log:child=subprocess.Popen([sys.executable,__file__,'serve','--binary-sha',a.binary_sha,'--idle',str(a.idle),'--lock-fd',str(lock)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,pass_fds=(lock,))
  bc.atomic(PRIVATE/'STARTING.json',{'boot_id':bc.read(bc.BOOT),'controller':bc.identity(child.pid)})
  os.close(lock);print(json.dumps({'state':'STARTING','pid':child.pid}));return
 if a.action=='status' and not SOCK.exists():
  try:
   marker=bc.load(PRIVATE/'STARTING.json');controller=marker.get('controller');active=controller is not None and marker.get('boot_id')==bc.read(bc.BOOT) and bc.identity(controller['pid'])==controller
  except (OSError,ValueError,KeyError):active=False;controller=None
  print(json.dumps({'state':'STARTING' if active else 'STOPPED','controller':controller if active else None}));sys.exit(0 if active else 1)
 if a.action in ('status','stop'):value={'version':1,'command':'ping' if a.action=='status' else 'shutdown'}
 else:
  raw=Path(a.input).read_bytes();value={'version':1,'command':'infer','event':a.event,'input_sha256':hashlib.sha256(raw).hexdigest(),'jpeg_base64':base64.b64encode(raw).decode()}
 result=request(value);print(json.dumps(result,ensure_ascii=False));sys.exit(0 if result.get('state') in ('READY','STARTING','DRAINING','PASS') else 3)
if __name__=='__main__':main()
