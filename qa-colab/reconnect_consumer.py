"""Run the shipped Updates controller in a real browser; simulate the service, not the controller's decision.
Each API response and socket notification comes from the fixture; it sends no real restart.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit, unquote
import hashlib
import json
import mimetypes
import sys
from time import monotonic
from playwright.sync_api import sync_playwright, expect
from updates_consumer import HTML, ROOT, URI, WEB

WAITING = 'Restarting the server…'
DEFERRED = 'An update transaction is still active.'
HEALTHY = 'Up to date · 7.13.2'

def observe(browser, engine, timing, out):
    context = browser.new_context(viewport={'width': 1050, 'height': 679}, color_scheme='light', service_workers='block')
    page = context.new_page()
    errors, calls, actions, external, sources, stages = [], [], [], [], {}, []
    fail_next, outcomes, hold_next, held = [], [], [], []
    status = {'managed': True, 'check_ok': True, 'available': False, 'update_channel':'stable', 'current_version':'7.13.2', 'current_short_sha':'aaaa1111', 'warnings':[], 'update_tx':{'active':False}, 'update_progress':{'active':False, 'current_generation':True, 'operation_id':'fixture', 'result':'restart_required'}}
    page.on('pageerror', lambda e: errors.append(str(e)))
    def serve(r):
        req=r.request; u=urlsplit(req.url); p=unquote(u.path)
        if u.scheme != 'http' or u.netloc != 'colab-fixture.invalid':
            external.append((u.scheme, u.netloc)); return r.abort()
        if p.startswith('/api/'):
            calls.append((req.method,p))
            if p == '/api/update/status':
                if hold_next:
                    hold_next.pop(); outcomes.append('held'); held.append(r); return
                if fail_next:
                    failure=fail_next.pop(); outcomes.append(failure)
                    if failure=='transport-error': return r.abort('connectionfailed')
                    return r.fulfill(json={**status,'warnings':['status_error:temporary fixture failure']})
                outcomes.append('readable'); return r.fulfill(json=dict(status))
            if p == '/api/command': actions.append(req.post_data_json); return r.fulfill(json={'ok':True})
            return r.fulfill(json={'commits':[], 'releases':[], 'tags':[]} if 'version' in p or 'commit' in p else {})
        if p == '/': return r.fulfill(content_type='text/html',body=HTML)
        f=(WEB/p.lstrip('/')).resolve()
        if req.method=='GET' and WEB in f.parents and f.is_file():
            data=f.read_bytes(); sources[p]=hashlib.sha256(data).hexdigest()
            return r.fulfill(content_type=mimetypes.guess_type(f.name)[0] or 'application/octet-stream',body=data)
        return r.fulfill(status=404,body='not found')
    context.route('**/*',serve)
    def cue(event, payload=None):
        with page.expect_response('**/api/update/status'):
            page.evaluate('([name,payload]) => cue(name,payload)', [event, payload or {}])
    try:
        page.set_default_timeout(5000); page.goto(URI+'/',wait_until='networkidle')
        summary=page.locator('#updates-summary'); primary=page.locator('#btn-update-primary')
        expect(primary).to_have_text('Restart now'); primary.click(); expect(summary).to_have_text(WAITING); stages.append(summary.inner_text())
        status.pop('update_progress'); status['update_tx']={'active':True,'phase':'pending_boot_smoke'}
        if timing=='after-reconnect':
            # Positive control for the hold: the server is reachable, but an active boot still owns this attempt.
            cue('open',{'previouslyConnected':True}); expect(summary).to_have_text(WAITING); stages.append(summary.inner_text())
            status['boot_deferred']=True; cue('update_progress_changed')
        elif timing=='before-reconnect':
            # Deliberately deliver no completion or invalidation frame: the new generation finished before the socket returned.
            status['boot_deferred']=True; cue('open',{'previouslyConnected':True})
        elif timing=='ready-then-close':
            # A boot-ready notice queued while a GET was in flight belongs to the old socket.
            hold_next.append(True); begin=len(outcomes)
            page.evaluate("cue('open',{previouslyConnected:true})")
            until=monotonic()+5
            while not held and monotonic()<until: page.wait_for_timeout(10)
            assert len(held)==1, outcomes
            page.evaluate("()=>{cue('update_status_ready',{});cue('close',{});}")
            with page.expect_response('**/api/update/status') as response:
                held.pop().abort('connectionfailed')
            response.value.finished()
            page.evaluate('()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))')
            assert outcomes[begin:]==['held','readable'],outcomes
            expect(summary).to_have_text(WAITING); stages.append(summary.inner_text())
            status['boot_deferred']=True; cue('open',{'previouslyConnected':True})
        else:
            assert timing in ('transport-error','status_error')
            # No new WS frame and no second click after this open: only the panel's own passive read can recover it.
            status['boot_deferred']=True; fail_next.append(timing); before=len(outcomes)
            page.evaluate("cue('open',{previouslyConnected:true})")
            expect(summary).to_have_text(DEFERRED,timeout=20000)
            assert outcomes[before:]==[timing,'readable'],(timing,outcomes,before)
        expect(summary).to_have_text(DEFERRED); stages.append(summary.inner_text())
        card=page.locator('#updates-status-card'); expect(card).to_contain_text('pending_boot_smoke')
        card.screenshot(path=str(out/f'{engine}-{timing}.png'))
        # A later ordinary generation has neither fact; full acceptance is reported by the existing producer.
        status.pop('boot_deferred'); status['update_tx']={'active':False}; status['checked_at']='2026-12-03T00:00:00Z'
        cue('update_status_ready',{'check_ok':True}); expect(summary).to_have_text(HEALTHY); stages.append(summary.inner_text())
        if timing=='after-reconnect': card.screenshot(path=str(out/f'{engine}-healthy.png'))
        assert [a.get('cmd') for a in actions]==['/restart'] and not errors and not external,(actions,errors,external)
        return {'engine':engine,'engine_version':browser.version,'order':timing,'visible_sequence':stages,'status_reads':sum(p=='/api/update/status' for _,p in calls),'read_outcomes':outcomes,'intercepted_commands':len(actions),'outside_requests':external,'page_errors':errors,'client_sha256':sources['/modules/updates.js'],'stylesheet_sha256':sources.get('/ui.css')}
    finally:
        context.close()

if __name__=='__main__':
    out=Path(sys.argv[1]).resolve(); assert (ROOT/'qa-colab') in out.parents
    out.mkdir(parents=True,exist_ok=False); observations=[]
    with TemporaryDirectory(dir=out,prefix='test-home-') as home, sync_playwright() as pw:
        for engine in ('chromium','webkit'):
            opts={'env':{'HOME':home,'TMPDIR':home,'PATH':'/usr/bin:/bin','LANG':'en_US.UTF-8'},'headless':True}
            if engine=='chromium': opts['args']=['--use-mock-keychain','--password-store=basic']
            browser=getattr(pw,engine).launch(**opts)
            try:
                for timing in ('after-reconnect','before-reconnect','transport-error','status_error','ready-then-close'):
                    observations.append(observe(browser,engine,timing,out))
                    (out/'observations.json').write_text(json.dumps(observations,indent=2)+'\n')
            finally: browser.close()
    assert len({x['client_sha256'] for x in observations})==1
    print(json.dumps(observations,ensure_ascii=False))
