// What the page itself posts to Start for a served bootstrap (JSON on stdin) when nothing was touched: the real core and
// limits step over the document of setup_page.js. The Python tests of the server hand this body to the endpoint.
import { createLimitsStep } from '../../modules/onboarding_limits.js';
import { openSetup } from './setup_page.js';

let text = '';
for await (const chunk of process.stdin) text += chunk;
const bootstrap = JSON.parse(text);
const page = await openSetup({ bootstrap, fresh: bootstrap.freshInstall, state: bootstrap.initialState, bodies: { limits: createLimitsStep } });
await page.press('skip-btn');
await page.press('next-btn');
console.log(JSON.stringify({ step: page.step(), said: page.said(), body: page.posted[0] ?? null }));
page.close();
