#!/usr/bin/env python3
"""Q11 experimental text daemon; Unix socket is local and owned by the board user."""
import argparse, base64, fcntl, hashlib, json, os, select, signal, socket, struct, subprocess, sys, time
from pathlib import Path
import board_control as bc

ROOT=bc.BOARD_ROOT
PRIVATE=ROOT/'daemon'
SOCKET=PRIVATE/'service.sock'
FIFO=PRIVATE/'engine.fifo'
READY=PRIVATE/'DAEMON_READY.json'
EVENTS=ROOT/'events'
LOCK=Path(os.environ.get('Q11_DEVICE_LOCK',bc._config.get('q11_device_lock',str(ROOT.parent/'npu_owner.lock'))))
MAX_FRAME=8192
stopping=False

def sig(_signum,_frame):
    global stopping
    stopping=True

def send(conn,obj):
    conn.sendall((json.dumps(obj,separators=(',',':'))+'\n').encode())

def receive(conn):
    conn.settimeout(15)
    data=b''
    while b'\n' not in data:
        part=conn.recv(min(4096,MAX_FRAME+1-len(data)))
        if not part: raise ValueError('incomplete frame')
        data+=part
        if len(data)>MAX_FRAME: raise ValueError('frame too large')
    if not data.endswith(b'\n') or data.count(b'\n')!=1: raise ValueError('one frame required')
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result: raise ValueError('duplicate JSON field')
            result[key]=value
        return result
    value=json.loads(data,object_pairs_hook=unique)
    if not isinstance(value,dict) or type(value.get('version')) is not int or value.get('version') != 1: raise ValueError('invalid protocol')
    return value

def exact(req,keys):
    if set(req)!=set(keys): raise ValueError('unexpected or missing fields')

def command(req,writer,child,instance):
    global stopping
    op=req.get('command')
    if op=='ping':
        exact(req,['version','command'])
        ident=bc.identity(child.pid)
        if child.poll() is not None or not ident or ident['starttime']!=instance['starttime']:
            raise RuntimeError('instance identity mismatch')
        return {'state':'READY' if READY.exists() else 'STARTING','instance':instance}
    if op=='shutdown':
        exact(req,['version','command']); stopping=True
        return {'state':'DRAINING'}
    if op!='infer': raise ValueError('unknown command')
    exact(req,['version','command','event','input_sha256','ids_base64','cap','capacity','cap_only'])
    event=req['event']
    if not isinstance(event,str) or not event or len(event)>100 or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in event): raise ValueError('invalid event')
    cap=req['cap']; capacity=req['capacity']; cap_only=req['cap_only']
    if type(cap) is not int or not 1<=cap<=255 or type(capacity) is not int or capacity not in (64,128,256) or type(cap_only) is not bool: raise ValueError('invalid parameters')
    if not isinstance(req['ids_base64'],str): raise ValueError('invalid input')
    raw=base64.b64decode(req['ids_base64'],validate=True)
    if not raw or len(raw)%8 or len(raw)//8>255: raise ValueError('invalid input length')
    ids=struct.unpack('<%dq'%(len(raw)//8),raw)
    if any(i<0 or i>=248320 for i in ids) or len(ids)+cap-1>capacity: raise ValueError('invalid token or capacity')
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=req['input_sha256']: raise ValueError('input SHA mismatch')
    eventroot=EVENTS/event
    eventroot.mkdir(mode=0o700)
    (eventroot/'input_ids.i64le.bin').write_bytes(raw)
    bc.atomic(eventroot/'RUNNING.json',{'schema':'Q11_DAEMON_RUNNING_V1','event':event,'instance':instance,'input_sha256':digest,'logical_capacity':capacity,'physical_capacity':256,'cap':cap})
    os.write(writer,('%s %d %d %s\n'%(event,cap,capacity,'CAP_ONLY' if cap_only else 'NATURAL')).encode())
    marker=eventroot/'ENGINE_DONE.json'
    while not marker.exists():
        if child.poll() is not None: raise RuntimeError('engine exited before request completion')
        time.sleep(.1)
    engine=json.loads(marker.read_text())
    report_path=eventroot/'run'/'route_report.json'
    report=json.loads(report_path.read_text()) if report_path.exists() else None
    done={'schema':'Q11_DAEMON_DONE_V1','event':event,'instance':instance,'state':engine['state'],'input_sha256':digest,'logical_capacity':capacity,'physical_capacity':256,'cap':cap,'binary_sha256':instance['binary_sha256'],'runtime_sha256':instance['runtime_sha256'],'report':report,'engine':engine}
    done['sha256']={p.relative_to(eventroot).as_posix():bc.sha(p) for p in sorted(eventroot.rglob('*')) if p.is_file() and p.name!='DONE.json'}
    bc.atomic(eventroot/'DONE.json',done)
    return done

def serve(binary_sha,runtime_sha,idle,lock_fd=None):
    global stopping
    if not 30<=idle<=86400: raise ValueError('idle out of range')
    PRIVATE.mkdir(parents=True,exist_ok=True,mode=0o700); os.chmod(PRIVATE,0o700)
    LOCK.parent.mkdir(parents=True,exist_ok=True)
    lock=lock_fd if lock_fd is not None else os.open(LOCK,os.O_CREAT|os.O_RDWR,0o600)
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    external=bc.external_model_processes()
    if external: raise RuntimeError('external model process detected: '+json.dumps(external))
    binary=ROOT/'bin/qwen35-text-rk3588-aarch64'
    if bc.sha(binary)!=binary_sha or bc.sha(bc.RUNTIME)!=runtime_sha: raise RuntimeError('binary or Runtime SHA mismatch')
    cache={}
    for name,expected in bc._config['asset_sha256'].items():
        path=Path(name)
        if not path.resolve(strict=True).is_relative_to(Path(bc._config['shared_root']).resolve()): raise RuntimeError('asset escaped shared root')
        st=path.stat(); key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
        if key not in cache: cache[key]=bc.sha(path)
        if cache[key]!=expected: raise RuntimeError('asset SHA mismatch: '+name)
    for p in (SOCKET,FIFO,READY,PRIVATE/'engine/Q11_ENGINE_READY.json',PRIVATE/'engine/Q11_ENGINE_CLOSED.json'):
        try:p.unlink()
        except FileNotFoundError:pass
    os.mkfifo(FIFO,0o600)
    listener=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); listener.bind(str(SOCKET)); os.chmod(SOCKET,0o600); listener.listen(8); listener.settimeout(.5)
    env=bc.read_env(bc.RUNTIME_ENV); env.update({'BQ62_VALIDATE_HEAD':'OVERLAP_D','BQ58_HEAD_POLICY':'VOCAB3_PAR','BQ63_PREFILL_HEAD':'OFF','Q10_MODE':'DAEMON','Q10_REQUEST_CAPACITY':'256','Q10_PREFILL_WIDTH':'AUTO20','Q10_PREFILL_VALIDATE_HEAD':'SERIAL','QWEN_RUNTIME_PATH':str(bc.RUNTIME),'LD_LIBRARY_PATH':str(bc.RUNTIME.parent),'Q11_COMMAND_FIFO':str(FIFO),'Q11_DAEMON_EVENTS':str(EVENTS)})
    if os.environ.get('Q11_DIAG_TIMING')=='1': env['Q11_DIAG_TIMING']='1'
    if os.environ.get('Q11_ACCEPTANCE_FAIL_EVENT'):
        env['Q11_ACCEPTANCE_FAIL_EVENT']=os.environ['Q11_ACCEPTANCE_FAIL_EVENT']
    (PRIVATE/'engine').mkdir(exist_ok=True)
    log=(PRIVATE/'engine.stdout').open('ab'); err=(PRIVATE/'engine.stderr').open('ab')
    def limits():
        import resource
        resource.setrlimit(resource.RLIMIT_NOFILE,(8192,8192)); os.sched_setaffinity(0,{4,5,6,7})
    args=[str(binary),str(bc.PACKAGE),str(bc.PACKAGE/'inputs/CASE_H04_D32'),str(PRIVATE/'engine'),'H24_GREEDY_MM','q5-sequence','0','resident']
    child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=err,pass_fds=(lock,),preexec_fn=limits)
    writer=os.open(FIFO,os.O_RDWR|os.O_NONBLOCK)
    identity=bc.identity(child.pid); instance={'pid':child.pid,'starttime':identity['starttime'],'boot_id':bc.BOOT.read_text().strip(),'binary_sha256':binary_sha,'runtime_sha256':runtime_sha,'binary_path':str(binary.resolve()),'runtime_path':str(bc.RUNTIME.resolve())}
    if Path(os.readlink('/proc/%d/exe'%child.pid)).resolve()!=binary.resolve(): raise RuntimeError('engine executable mismatch')
    instance_dir=PRIVATE/'instances'/(instance['boot_id']+'-'+str(child.pid)+'-'+str(instance['starttime']))
    instance_dir.mkdir(parents=True,mode=0o700)
    bc.atomic(instance_dir/'STARTING.json',{'schema':'Q11_DAEMON_START_V1',**instance,'socket':str(SOCKET),'idle_timeout_s':idle})
    for n in (signal.SIGTERM,signal.SIGINT): signal.signal(n,sig)
    initial=time.monotonic(); last=initial; published=False
    try:
        while not stopping:
            if child.poll() is not None: raise RuntimeError('engine exited during service: '+str(child.returncode))
            if not published and (PRIVATE/'engine/Q11_ENGINE_READY.json').exists():
                maps=(Path('/proc')/str(child.pid)/'maps').read_text()
                actual=[line for line in maps.splitlines() if 'librknnrt.so' in line]
                if not actual or any(str(bc.RUNTIME) not in line for line in actual): raise RuntimeError('Runtime mapping mismatch')
                bc.atomic(READY,{'schema':'Q11_DAEMON_READY_V1',**instance,'socket':str(SOCKET),'mode':'TEXT','idle_timeout_s':idle,'maps':actual,'ready_elapsed_s':time.monotonic()-initial})
                bc.atomic(instance_dir/'READY.json',json.loads(READY.read_text()))
                published=True; last=time.monotonic()
            if published and time.monotonic()-last>=idle: break
            try: conn,_=listener.accept()
            except socket.timeout: continue
            with conn:
                try:
                    peer=struct.unpack('3i',conn.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                    if peer[1]!=os.getuid(): raise ValueError('peer UID mismatch')
                    req=receive(conn)
                    if req.get('command')=='infer' and not published: raise ValueError('instance STARTING')
                    result=command(req,writer,child,instance)
                    if req.get('command')=='infer': last=time.monotonic()
                    send(conn,result)
                except Exception as exc:
                    try:send(conn,{'state':'REJECTED','error':str(exc)})
                    except OSError:pass
    finally:
        try:os.write(writer,b'STOP\n')
        except OSError:pass
        try:child.wait(timeout=120)
        except subprocess.TimeoutExpired:child.terminate(); child.wait(timeout=30)
        exit_record={'instance':instance,'exit_code':child.returncode,'engine_closed':(PRIVATE/'engine/Q11_ENGINE_CLOSED.json').is_file(),'after':bc.snapshot()}
        bc.atomic(instance_dir/'EXIT.json',exit_record)
        bc.atomic(PRIVATE/'DAEMON_EXIT.json',exit_record)
        os.close(writer); listener.close(); log.close();err.close()
        for p in (READY,SOCKET,FIFO):
            try:p.unlink()
            except FileNotFoundError:pass
        os.close(lock)

def request(value):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(1800);s.connect(str(SOCKET));send(s,value)
        data=b''
        while b'\n' not in data:
            b=s.recv(65536)
            if not b: raise RuntimeError('server disconnected: check original event')
            data+=b
        return json.loads(data)

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=('serve','start','status','stop','infer'));p.add_argument('--binary-sha');p.add_argument('--runtime-sha',default='d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8');p.add_argument('--idle',type=int,default=600);p.add_argument('--event');p.add_argument('--input');p.add_argument('--cap',type=int,default=64);p.add_argument('--capacity',type=int,default=128);p.add_argument('--cap-only',action='store_true');p.add_argument('--lock-fd',type=int);a=p.parse_args()
    if a.action=='serve': serve(a.binary_sha,a.runtime_sha,a.idle,a.lock_fd);return
    if a.action=='start':
        if not a.binary_sha: p.error('--binary-sha required')
        if not 30<=a.idle<=86400: p.error('idle must be 30..86400')
        PRIVATE.mkdir(parents=True,exist_ok=True,mode=0o700)
        LOCK.parent.mkdir(parents=True,exist_ok=True)
        lock=os.open(LOCK,os.O_CREAT|os.O_RDWR,0o600)
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('device already owned')
        with (PRIVATE/'daemon.log').open('ab') as log:
            child=subprocess.Popen([sys.executable,__file__,'serve','--binary-sha',a.binary_sha,'--runtime-sha',a.runtime_sha,'--idle',str(a.idle),'--lock-fd',str(lock)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,pass_fds=(lock,))
        starter=bc.identity(child.pid)
        bc.atomic(PRIVATE/'STARTING.json',{'boot_id':bc.BOOT.read_text().strip(),'controller':starter})
        os.close(lock)
        print(json.dumps({'state':'STARTING','pid':child.pid}));return
    if a.action=='status' and not SOCKET.exists():
        try:
            marker=json.loads((PRIVATE/'STARTING.json').read_text());controller=marker.get('controller')
            active=controller is not None and marker.get('boot_id')==bc.BOOT.read_text().strip() and bc.identity(controller['pid'])==controller
        except (OSError,ValueError,KeyError): active=False;controller=None
        print(json.dumps({'state':'STARTING' if active else 'STOPPED','controller':controller if active else None}))
        sys.exit(0 if active else 1)
    if a.action in ('status','stop'): obj={'version':1,'command':'ping' if a.action=='status' else 'shutdown'}
    else:
        raw=Path(a.input).read_bytes();obj={'version':1,'command':'infer','event':a.event,'input_sha256':hashlib.sha256(raw).hexdigest(),'ids_base64':base64.b64encode(raw).decode(),'cap':a.cap,'capacity':a.capacity,'cap_only':a.cap_only}
    result=request(obj);print(json.dumps(result,ensure_ascii=False));sys.exit(0 if result.get('state') in ('READY','STARTING','DRAINING','PASS') else 1)
if __name__=='__main__': main()
