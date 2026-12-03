"""The actual waiting editor on the Skills sheet, with the two competing translations and a synthetic sign-in receipt."""
from pathlib import Path
import hashlib, json, subprocess, sys
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
repo, tree, dest = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve()
dest.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(repo))
from tests._skills_page_harness import open_skills
from tests.test_skill_sign_in_browser import CALENDAR, STATUS, SIGN_IN, ISSUER, RETURN, status, _open_sheet

def git(*args): return subprocess.check_output(['git','-C',str(repo),*args]).decode().strip()
assert git('write-tree') == tree and not git('diff','--name-only')
blobs={l.split('\t',1)[1]:l.split('\t',1)[0].split()[2] for l in git('ls-tree','-r',tree,'web').splitlines()}
current='code:skills.sign_in.open_link'; legacy='Open the sign-in page ↗'; base_text='Open the sign-in page'; imported='Ouvrir la page de connexion'; owner_text='Mon choix'; href=ISSUER+'/authorize?state=synthetic'; report={}
with sync_playwright() as pw:
    for name in ('chromium','webkit'):
        browser=getattr(pw,name).launch(headless=True,**({'chromium_sandbox':True} if name=='chromium' else {})); version=browser.version
        try:
            with browser.new_context(viewport={'width':980,'height':740},device_scale_factor=1,reduced_motion='reduce',service_workers='block') as ctx:
                served={}; errors=[]; blocked=[]; result={}; page=ctx.new_page();page.set_default_timeout(12000)
                page.on('pageerror',lambda err:errors.append(str(err))); page.add_init_script("window.open = (...args) => {window.testOpened = args[0]; return null;};")
                skills=open_skills(page,extensions=[CALENDAR]); skills.answers[STATUS]=status(); receipt={'ok':True, 'url':href,'redirect_uri':RETURN,'client':{'id':'c-1','label':'Personal'},'scope':'openid email','attempt_id':'ordinary-fixture'};skills.answers[SIGN_IN]=lambda req:(200,receipt)
                def guard(route):
                    url=urlsplit(route.request.url)
                    if url.netloc!='skills.test': blocked.append(url.netloc); return route.abort()
                    if url.path.startswith('/static/'):
                        f=(repo/'web'/url.path.removeprefix('/static/')).resolve()
                        if repo/'web' in f.parents and f.is_file():
                            data=f.read_bytes(); rel=f.relative_to(repo).as_posix(); h=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest(); assert blobs.get(rel)==h,rel; served[rel]=h
                    return route.fallback()
                page.route('**/*',guard)
                _,group=_open_sheet(page); group.locator('[data-sign-in-act="begin"]').first.click()
                js="""async payload => {const i=await import('/static/modules/i18n.js');i.setMissTransport(async()=>{});i.applyPayload(payload);i.translateNow(document.body);await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));}"""
                pin=lambda s:{'provenance':'owner','text':s}; old={'provenance':'imported','text':imported+' ↗'}
                payload=lambda entries,rev:{'language':'fr','english':False,'revision':rev,'entries':entries}
                scoped_words='Ouvrir pour ce service'; records={legacy:old, legacy+'\x1f.skills-tray-text > a':pin(scoped_words+' ↗')}
                page.evaluate(js,payload({current:pin('↗ '+base_text),**records},1))
                skills.answers[STATUS]=status(pending={'started':'2026-11-22T10:00:00+00:00','client':'Personal','attempt_id':'ordinary-fixture'})
                group.locator('[data-sign-in-act="open"]').click(); wait=group.locator('[data-sign-in-editor="waiting"]'); a=wait.locator('a[data-sign-in-link]');a.wait_for()
                page.evaluate("""async ()=>{const i=await import('/static/modules/i18n.js');i.translateNow(document.body);await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));}""")
                field=wait.locator('[data-sign-in-field="returned"]');field.fill('draft still here');a.evaluate('(a)=>{window.witness={anchor:a,mark:a.querySelector("svg"),field:document.activeElement}}')
                def view():return a.evaluate('''a=>({text:a.innerText.trim(), svg:a.querySelectorAll('svg').length, typed:a.textContent.includes('↗'), href:a.href,target:a.target,rel:a.rel, direct:a.matches('.skills-tray-text > a'),sameAnchor:a===window.witness.anchor,sameSvg:a.querySelector('svg')===window.witness.mark, sameFocus:document.activeElement===window.witness.field,field:window.witness.field.value})''')
                result['initial_code_vs_import']=view(); wait.locator('p.skills-tray-text').screenshot(path=dest/(name+'-code-vs-import.png'))
                page.evaluate(js,payload({current:pin(owner_text+' ↗️'),**records},2));result['new_code']=view()
                page.evaluate(js,payload(records,3));result['unpin_direct_scope']=view();wait.locator('p.skills-tray-text').screenshot(path=dest/(name+'-scoped.png'))
                page.evaluate(js,payload({legacy:old},4));result['no_code_legacy_import']=view();wait.locator('p.skills-tray-text').screenshot(path=dest/(name+'-legacy-only.png'))
                page.evaluate(js,payload({current:pin(owner_text),**records},5));result['repinned']=view()
                page.evaluate(js,{'language':'en','english':True,'revision':6,'entries':{}});result['english']=view(); page.screenshot(path=dest/(name+'-actual-sheet.png'))
                checks={k:v['text']==expect for (k,expect),v in zip([('initial_code_vs_import',base_text),('new_code',owner_text),('unpin_direct_scope',scoped_words),('no_code_legacy_import',imported),('repinned',owner_text),('english',base_text)],result.values())}; checks['one intact visible mark']=all(v['svg']==1 and not v['typed'] and v['sameSvg'] for v in result.values()) and a.locator('svg').is_visible();checks['link and draft unchanged']=all(v['direct'] and v['sameAnchor'] and v['sameFocus'] and v['field']=='draft still here' and v['href']==href and v['target']=='_blank' and set(v['rel'].split())>={'noopener','noreferrer'} for v in result.values());checks['one stubbed action']=len(skills.posted(SIGN_IN))==1 and skills.posted(SIGN_IN)[0].get('action')=='begin' and page.evaluate('window.testOpened')==href;checks['local exact files']=not blocked and not errors and all('web/modules/'+x+'.js' in served for x in ('i18n','skill_sign_in','skills','page_icons'))
                report[name]={'engine':version,'observed':result,'checks':checks,'served':served,'pageErrors':errors,'blocked':blocked};print(name,version,checks,flush=True)
        finally:browser.close()
(dest/'report.json').write_text(json.dumps({'testedTree':tree,'reports':report},ensure_ascii=False,indent=2)+'\n')
assert all(all(r['checks'].values()) for r in report.values()) and len(report)==2
print('4706_MOUNTED_SKILL_CHECK_PASS')
