"""Start/resume all five local experiments without duplicating active jobs."""
import json,os,subprocess,sys
from .experiment5_common import ROOT,RUN,initialize
from .full_ffpp import write_json


def running(pid,module):
    if not pid:return False
    try:command=subprocess.check_output(['ps','-p',str(pid),'-o','command='],text=True,stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:return False
    return '-m '+module in command


def main():
    initialize();status=RUN/'status.json'
    if status.exists() and json.loads(status.read_text()).get('stage')=='complete':
        print('All five experiments are already complete:',RUN/'summary.md');return
    jobs=json.loads((RUN/'jobs.json').read_text()) if (RUN/'jobs.json').exists() else {}
    tasks=[('encoder','src.experiment5_encoder',[],RUN/'encoders/selection.json'),
           ('dense','src.experiment5_dense',['--workers','4'],RUN/'dense/complete.json'),
           ('coordinator','src.finish_experiments5',[],RUN/'completion.json')]
    for name,module,args,complete in tasks:
        key=name+'_pid'
        if complete.exists() or running(jobs.get(key),module):continue
        env={**os.environ,'MPLCONFIGDIR':str(RUN/'matplotlib'),'PYTHONUNBUFFERED':'1',
            'OMP_NUM_THREADS':'1' if name=='dense' else '2','VECLIB_MAXIMUM_THREADS':'1' if name=='dense' else '2','OPENCV_FFMPEG_THREADS':'1'}
        log=RUN/('progress.log' if name=='coordinator' else name+'-progress.log')
        warning=RUN/('warnings.log' if name=='coordinator' else name+'-warnings.log')
        with log.open('a') as output,warning.open('a') as error:
            process=subprocess.Popen(['/usr/bin/caffeinate','-i',sys.executable,'-u','-m',module,*args],
                cwd=ROOT,stdout=output,stderr=error,env=env,start_new_session=True)
        jobs[key]=process.pid;write_json(RUN/'jobs.json',jobs);print('Started/resumed',name,process.pid)
    print('Progress:',RUN/'progress.log')


if __name__=='__main__':main()
