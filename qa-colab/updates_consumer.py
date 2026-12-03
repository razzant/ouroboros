from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = (ROOT / 'development/web').resolve()
URI = 'http://colab-fixture.invalid'
HTML = '''<!doctype html><html lang="en" data-theme="light"><head><meta charset="utf-8">
<link href="/ui.css" rel="stylesheet"><link href="/style.css" rel="stylesheet"></head>
<body><main id="mount" style="position:fixed;inset:0;overflow:auto;background:var(--bg)"></main>
<script type="module">import {initUpdates} from './modules/updates.js';
let connected = true; const handlers = new Map(); const ws={isConnected:()=>connected,on(name,f){const a=handlers.get(name)||[];a.push(f);handlers.set(name,a);return ()=>{};}};
window.cue=(name,val={})=>{if(name==='close'||name==='open')connected=name==='open';(handlers.get(name)||[]).forEach(f=>f(val));};
initUpdates({mount:document.getElementById('mount'),ws,state:{activePage:'dashboard',dashboardActiveSubtab:'updates'}});
window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown',{detail:{tab:'updates'}}));
</script></body></html>'''
