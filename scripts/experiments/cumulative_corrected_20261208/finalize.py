"""Produce the presentation release from validated tables and pin both the workstation and D copies."""
import argparse,csv,hashlib,json,shutil,sys
from pathlib import Path
from statistics import mean
from final_checks import main as validate
from publish import SRC,BANK,IND,OUT,ARMS,main as publish,write,write_csv,read,js,digest
def finish():
    validate();publish()
    pts=read(OUT/'cumulative.csv')
    allr=[];cases=[]
    for n in (1,2,3):
        if n==1:
            source=IND/'round1/selection/complete.json';d=js(source)['arms']
        else:
            source=BANK/'post_selection_audit'/f'round{n}'/'report.json'
            if not source.exists():continue
            d=js(source)['arms']
        for a in ARMS:
            raw=d[a];s=next(v for v in pts if v['arm']==a and v['round']==str(n))
            if n!=1:
                assert raw['parent']==next(v for v in pts if v['arm']==a and v['round']==str(n-1))['checkpoint_sha256']
            found=raw['critical_found' if n==1 else 'found'];total=raw['critical_total' if n==1 else 'total']
            allr.append(dict(round=n,arm=a,selected=4096,critical_found=found,parent_critical_total=total,recall=found/total,precision=found/4096,quality_mae=raw.get('quality_mae'),source=str(source)))
    write_csv(OUT/'cumulative_selection.csv',allr)
    lines=['','## 누적 선별 당시 각 부모에서 실제 발견한 오류','',
           '아래 분모는 각 방식의 직전 모델이 그 후보 묶음에서 범한 오류 수다. 1회차 이후에는 부모 모델이 달라지므로 분모가 방식별로 다르다. 동일한 독립 오류 모집단의 직접 비교는 독립 실험 표를 사용한다.','',
           '| 회차 | 방식 | 선택한 4,096장 중 실제 오류 | 해당 부모의 전체 오류 | 회수율 |','|---:|---|---:|---:|---:|']
    for v in allr:lines.append(f"| {v['round']} | {v['arm']} | {v['critical_found']:,} | {v['parent_critical_total']:,} | {v['recall']:.1%} |")
    lines+=['','[누적 선별 원수치](cumulative_selection.csv) · [부모·선별·평가 검증 원장](final_audit.json)']
    path=OUT/'발표요약.md';write(path,path.read_text().rstrip()+'\n'+'\n'.join(lines)+'\n')
    names=['발표요약.md','independent.csv','independent_table.png','cumulative.csv','cumulative_curve.png','checkpoints.csv','final_audit.json','cumulative_selection.csv','status.json']
    release=dict(independent=12,cumulative=12,additional_training=8,round1_reused=4,selection_audit_rows=len(allr),policy_sha256=digest(SRC/'locked/experiment.json'),sources_sha256=digest(SRC/'locked/execution_sources.json'),artifacts={name:digest(OUT/name) for name in names})
    write(OUT/'release.json',json.dumps(release,ensure_ascii=False,indent=2)+'\n');write(OUT/'_SUCCESS',digest(OUT/'release.json')+'\n')
    if '--mirror' in sys.argv:
        destination=BANK/'reports';destination.mkdir(exist_ok=True)
        for name in [*names,'release.json','_SUCCESS']:
            dst=destination/name
            temp=dst.with_suffix(dst.suffix+'.partial')
            shutil.copyfile(OUT/name,temp)
            assert digest(temp)==digest(OUT/name);temp.replace(dst)
        for sub in ('locked','snapshot_1000KST'):
            target=destination/sub;target.mkdir(exist_ok=True)
            for p in sorted((SRC/sub).glob('*')):
                if p.is_file():
                    shutil.copyfile(p,target/p.name);assert digest(p)==digest(target/p.name)
    print('verified and released',len(allr),'cumulative selection rows',release['artifacts']['cumulative_curve.png'])
if __name__=='__main__':finish()
