"""N2-style Python open audit, strengthened to an exact stage input allowlist.

This is a cooperative provenance guard, not an OS sandbox against malicious code.
New stages are separate processes; hooks cannot be disabled through this API.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def install(out, stage, allowed, source_files):
    """Workspace reads outside exact allowed files/own output fail, even symlinks.
    No child processes/network; writes only in this unique run directory.
    Log every distinct open including blocked attempts, flush before returning.
    """
    out = Path(out).resolve()
    if not out.is_relative_to(HERE) or out == HERE:
        raise ValueError('output must be a child of baseline3')
    allowed=[Path(p).absolute() for p in allowed]
    if any(p.resolve()!=p for p in allowed):
        raise ValueError('input allowlist must not contain symlinks or noncanonical paths')
    permitted = {str(p) for p in allowed}
    if any(Path(p).absolute()!=Path(p).resolve() for p in source_files):
        raise ValueError('source symlinks are forbidden')
    sources = {str(Path(p).resolve()) for p in source_files}
    runtime_dirs=[Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve(),Path('/usr/lib'),Path('/usr/local/lib'),
                  Path('/lib').resolve(),Path('/usr/share/zoneinfo'),Path('/proc'),Path('/sys/devices')]
    runtime_files={Path('/dev/null'),Path('/dev/urandom'),Path('/dev/random'),Path('/etc/ld.so.cache'),
                   Path('/etc/localtime').resolve()}
    logpath = out/f'access_{stage}.log'
    log = open(logpath,'x',buffering=1)
    seen = set()
    protected={'fit.json','FIT_LOCK.json','RUN_IDENTITY.json','cfg_effective.json','input_manifest.json',
               'IDENTITY.json','COMPLETE.json','STAGE_LOCK.json','STAGE_LEDGER.txt'}

    def deny_event(event,args):
        log.write(json.dumps(dict(event=event,args=[str(a) for a in args],allowed=False))+'\n')
        raise PermissionError(f'b3 blocked event {event}')

    def hook(event,args):
        if event=='ctypes.dlopen' and args and args[0]:
            p=Path(os.fsdecode(args[0])).resolve()
            if str(p) not in sources and not any(p.is_relative_to(d) for d in runtime_dirs):
                deny_event(event,args)
        if event in ('subprocess.Popen','os.system','os.exec','os.posix_spawn','socket.connect'):
            deny_event(event,args)
        if event in ('os.remove','os.rmdir','os.mkdir','os.chmod','os.chown','os.truncate','os.utime','os.rename','os.link','os.symlink'):
            dirfd_indices={'os.remove':(1,),'os.rmdir':(1,),'os.mkdir':(2,),'os.chmod':(2,),
                           'os.chown':(3,),'os.utime':(3,),'os.rename':(2,3),'os.link':(2,3),'os.symlink':(2,)}
            if any(len(args)>i and args[i] not in (-1,None) for i in dirfd_indices.get(event,())):
                deny_event(event,args)
            count=2 if event in ('os.rename','os.link','os.symlink') else 1
            paths=args[:count]
            # dir_fd-relative and integer fd mutation are not supported.
            if any(not isinstance(p,(str,bytes,os.PathLike)) for p in paths):
                deny_event(event,args)
            for raw in paths:
                p=Path(os.fsdecode(raw)).resolve()
                if not p.is_relative_to(out) or p.name in protected:
                    deny_event(event,args)
        if event != 'open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        mode,flags = args[1:3]
        writing = bool((isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
        own = p.is_relative_to(out)
        runtime=p in runtime_files or any(p.is_relative_to(d) for d in runtime_dirs)
        ok = own if writing else (own or str(p) in permitted or str(p) in sources or runtime)
        if writing and p.exists() and p.name in protected:
            ok=False
        key = (str(p),writing,ok)
        if key not in seen:
            seen.add(key)
            log.write(json.dumps(dict(path=str(p),write=writing,allowed=ok,stage=stage,mode=mode,flags=flags))+'\n')
        if not ok:
            raise PermissionError(f'b3 {stage} access denied: {p}')
    sys.addaudithook(hook)
    return log
