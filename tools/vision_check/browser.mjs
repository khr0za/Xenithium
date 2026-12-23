// Headless Chrome for the image checks. Modes:
//   images  the made-up test pages (small_text, chart, wide, phone) as PNG
//   coords  pages with named targets, each as PNG + JSON with the target rectangles (--all 1: about 100 in place of 40)
//   drive   runs backoffice.html for loop.py: one JSON command per line in, one JSON answer per line out
//
// node browser.mjs images --playwright DIR --out DIR
// node browser.mjs coords --playwright DIR --out DIR
// node browser.mjs drive  --playwright DIR
//
// DIR of --playwright is a playwright-core package. --chrome names the browser (default: google-chrome).
// All names, numbers and companies on the pages are made up.
import { createRequire } from 'node:module';
import { mkdirSync, writeFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const mode = process.argv[2];
const opt = (name, fallback) => {
  const i = process.argv.indexOf('--' + name);
  return i > 0 ? process.argv[i + 1] : fallback;
};

const { chromium } = createRequire(import.meta.url)(path.resolve(opt('playwright', 'playwright-core')));
const browser = await chromium.launch({
  executablePath: opt('chrome', '/usr/bin/google-chrome'),
  args: ['--disable-gpu', '--disable-accelerated-video-decode', '--hide-scrollbars'],
});

function random(seed) { // mulberry32
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const range = n => [...Array(n).keys()];
const document_ = (css, body) => `<!doctype html><meta charset=utf-8><style>
*{box-sizing:border-box;margin:0} body{font-family:"Liberation Sans",Arial,sans-serif;color:#1d2733}
table{border-collapse:collapse;width:100%} th{text-align:left} ${css}</style><body>${body}`;

async function shoot(html, width, height, file, scale = 1) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: scale });
  await page.setContent(html);
  await page.screenshot({ path: file });
  return page;
}

// ---------------------------------------------------------------- images

const ports = ['Vessby', 'Almarhavn', 'Port Tessaly', 'Quillmouth', 'Dunmarrow', 'Sorrel Bay', 'Ostrava Quay', 'Lindholm', 'Carrow Point', 'Highmere'];
const goods = ['Green tea', 'Roof slate', 'Cork board', 'Bicycle parts', 'Glass jars', 'Rye flour', 'Wool yarn', 'Copper pipe', 'Paper rolls', 'Ceramic tile', 'Beeswax', 'Oak planks'];

function smallText() {
  const r = random(11), pick = a => a[Math.floor(r() * a.length)];
  const nav = {
    Registry: ['Arrivals', 'Departures', 'Berth plan', 'Pilots on duty', 'Tide table', 'Late vessels'],
    Cargo: ['Manifests', 'Cold storage', 'Customs holds', 'Weighbridge', 'Damaged goods', 'Lost seals'],
    Finance: ['Harbour dues', 'Open invoices', 'Refunds', 'Exchange rates', 'Tariff 2031'],
    People: ['Shift roster', 'Gate passes', 'Contractors', 'Training log'],
    System: ['Audit trail', 'Print queue', 'Scheduled jobs', 'About this registry'],
  };
  const counts = () => Math.floor(r() * 90);
  const rows = range(28).map(i => `<tr><td>HB-${20410 + i * 7}</td><td>${pick(['MV', 'SS', 'MS'])} ${pick(['Heron', 'Calluna', 'Brisling', 'Tamarind', 'Osprey', 'Marigold', 'Kestrel', 'Juniper'])}</td>
    <td>${pick(ports)}</td><td>${pick(goods)}</td><td class=n>${(r() * 900 + 20).toFixed(1)}</td><td class=n>${Math.floor(r() * 60) + 1}</td>
    <td>${String(Math.floor(r() * 24)).padStart(2, '0')}:${String(Math.floor(r() * 60)).padStart(2, '0')}</td><td><i class="s${i % 4}"></i>${['Cleared', 'Waiting', 'On hold', 'Unloading'][i % 4]}</td><td class=n>${(r() * 9000 + 300).toFixed(2)}</td></tr>`).join('');
  const dues = range(12).map(i => `<tr><td>Berth ${i + 1}</td><td class=n>${(r() * 400 + 90).toFixed(2)}</td><td class=n>${Math.floor(r() * 30)}</td></tr>`).join('');
  return document_(`body{font-size:11px;line-height:15px;background:#f3f5f7} header{height:34px;background:#17324d;color:#fff;display:flex;align-items:center;gap:18px;padding:0 12px;font-size:12px}
    .g{display:grid;grid-template-columns:168px 1fr 236px;height:744px} nav{background:#fff;border-right:1px solid #cfd6dd;padding:8px 10px} nav b{display:block;margin:7px 0 2px;color:#5b6b7b;font-size:11px}
    nav a{display:flex;justify-content:space-between;color:#1a5fa0;line-height:16px} main{padding:8px 12px} td,th{padding:3px 6px;border-bottom:1px solid #dde3e9;white-space:nowrap} table{background:#fff}
    th{background:#e8edf2;font-size:11px} .n{text-align:right} h1{font-size:14px;margin:2px 0 4px} h2{font-size:12px;margin:8px 0 4px} i{display:inline-block;width:7px;height:7px;border-radius:4px;margin-right:5px;background:#2c9a55}
    .s1{background:#d9a21b}.s2{background:#c53b3b}.s3{background:#3a78c9} aside{padding:8px 10px;border-left:1px solid #cfd6dd;background:#fafbfc} footer{height:22px;border-top:1px solid #cfd6dd;padding:3px 12px;color:#5b6b7b;background:#fff}`,
    `<header><b>Vessby Harbour Registry</b><span>Day sheet 14 March 2031</span><span>Shift B</span><span style="margin-left:auto">Clerk: Ina Korsmo &nbsp;|&nbsp; Terminal 07</span></header>
    <div class=g><nav>${Object.entries(nav).map(([k, v]) => `<b>${k}</b>${v.map(x => `<a>${x}<span>${counts()}</span></a>`).join('')}`).join('')}</nav>
    <main><h1>Arrivals and cargo, 14 March 2031</h1><p>28 vessels, sorted by registry number. Weights in tonnes, dues in crowns. Seal check is at gate 4 until 18:30.</p>
    <table style="margin-top:6px"><tr><th>Registry</th><th>Vessel</th><th>From</th><th>Cargo</th><th class=n>Tonnes</th><th class=n>Pallets</th><th>Berthed</th><th>Status</th><th class=n>Dues</th></tr>${rows}</table>
    <p style="margin-top:8px">Rows on hold need a signed form C-118 before the crane is booked. The night crane is out of order until 16 March; use crane 2.</p></main>
    <aside><h2>Berth dues today</h2><table><tr><th>Berth</th><th class=n>Crowns</th><th class=n>Hours</th></tr>${dues}</table>
    <h2>Notes from shift A</h2><p>Gate 4 scanner restarted at 05:52. Two seals missing on HB-20452, reported to customs. Tug "Little Auk" returns at 15:10.</p>
    <h2>Tides</h2><p>High 04:37 (3.2 m), low 10:51 (0.6 m), high 17:04 (3.4 m), low 23:18 (0.5 m)</p><h2>Contacts</h2><p>Harbour master: ext. 2204<br>Customs desk: ext. 2217<br>Crane office: ext. 2239</p></aside></div>
    <footer>Registry build 6.14.2 &nbsp; Last sync 14:26:09 &nbsp; 28 of 28 rows shown</footer>`);
}

const chartData = { months: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
  units: [310, 285, 402, 466, 518, 640, 725, 690, 540, 455, 380, 610], returns: [4.1, 3.8, 3.5, 5.9, 4.7, 3.1, 2.6, 2.9, 3.3, 4.4, 6.0, 5.1] };

function chart() {
  const x = i => 90 + i * 69, y = u => 600 - u * 0.6, y2 = p => 600 - p * 60;
  const text = (tx, ty, s, more = '') => `<text x=${tx} y=${ty} ${more}>${s}</text>`;
  return document_('body{background:#fff} text{font-size:14px;fill:#333}', `<svg width=1000 height=700>
    ${text(500, 34, 'Tealight lantern sales and returns, 2030', 'text-anchor=middle style="font-size:22px;font-weight:bold"')}
    ${range(9).map(i => `<line x1=80 x2=920 y1=${600 - i * 60} y2=${600 - i * 60} stroke=#ddd />${text(72, 605 - i * 60, i * 100, 'text-anchor=end')}${text(928, 605 - i * 60, i + '%')}`).join('')}
    ${chartData.units.map((u, i) => `<rect x=${x(i)} y=${y(u)} width=46 height=${u * 0.6} fill=#4c86c6 />${text(x(i) + 23, y(u) - 6, u, 'text-anchor=middle style="font-size:12px"')}${text(x(i) + 23, 622, chartData.months[i], 'text-anchor=middle')}`).join('')}
    <polyline fill=none stroke=#d9622b stroke-width=3 points="${chartData.returns.map((p, i) => `${x(i) + 23},${y2(p)}`).join(' ')}" />
    ${chartData.returns.map((p, i) => `<circle cx=${x(i) + 23} cy=${y2(p)} r=5 fill=#d9622b />${text(x(i) + 23, y2(p) + 20, p.toFixed(1) + '%', 'text-anchor=middle style="font-size:12px;fill:#8a2f08;font-weight:bold;paint-order:stroke;stroke:#fff;stroke-width:3px"')}`).join('')}
    ${text(500, 652, 'Month', 'text-anchor=middle')}${text(24, 360, 'Units sold', 'text-anchor=middle transform="rotate(-90 24 360)"')}${text(980, 360, 'Return rate', 'text-anchor=middle transform="rotate(90 980 360)"')}
    <rect x=360 y=670 width=16 height=16 fill=#4c86c6 />${text(382, 683, 'Units sold')}<line x1=500 x2=530 y1=678 y2=678 stroke=#d9622b stroke-width=3 />${text(538, 683, 'Return rate')}</svg>`);
}

function wide() {
  const r = random(5);
  const line = (w, h, color, n = 40) => { let v = 0.5; return `<svg width=${w} height=${h} viewBox="0 0 ${w} ${h}">${range(5).map(i => `<line x1=0 x2=${w} y1=${i * h / 4} y2=${i * h / 4} stroke=#26364a />`).join('')}<polyline fill=none stroke=${color} stroke-width=3 points="${range(n).map(i => { v = Math.min(.95, Math.max(.05, v + (r() - .5) * .25)); return `${(i * w / (n - 1)).toFixed(1)},${(h - v * h).toFixed(1)}`; }).join(' ')}"/></svg>`; };
  const kpi = [['Requests per second', '48,213', '+3.1%'], ['Error rate', '0.17%', '-0.04%'], ['Median latency', '38 ms', '-2 ms'], ['Active turbines', '127 of 131', '4 in service'], ['Grid output', '312.6 MW', '+11.8 MW'], ['Battery level', '74%', 'charging'], ['Open alarms', '6', '2 new']];
  const sites = ['Kestrel Ridge', 'Mossfell', 'Long Shoal', 'Tarn Head', 'Saltby', 'Ember Flats', 'Northwick', 'Grey Skerry', 'Whinmoor', 'Pine Barrow', 'Old Quarry', 'Farrow Hill'];
  const alarms = ['14:22 Mossfell T-08 gearbox oil 81 °C', '14:09 Saltby T-31 pitch sensor silent', '13:47 Long Shoal export cable 2 at 96%', '13:15 Tarn Head T-02 brake wear 88%', '12:58 Whinmoor mast camera offline', '11:40 Pine Barrow T-17 yaw misaligned 6°'];
  return document_(`body{background:#0f1823;color:#dbe6f2;padding:20px 24px;font-size:16px} header{display:flex;align-items:center;gap:30px;height:44px;font-size:17px;color:#9db1c7} h1{font-size:26px;color:#fff}
    .k{display:grid;grid-template-columns:repeat(7,1fr);gap:16px;margin:16px 0} .c{background:#182536;border:1px solid #26364a;border-radius:8px;padding:14px 18px} .c b{display:block;font-size:30px;margin:4px 0;color:#fff} .c small{color:#7fd6a3;font-size:15px}
    .m{display:grid;grid-template-columns:1fr 1fr 760px;gap:16px} h2{font-size:18px;margin-bottom:12px;color:#fff} td,th{padding:14px 8px;border-bottom:1px solid #26364a} .n{text-align:right} li{list-style:none;padding:12px 0;border-bottom:1px solid #26364a}`,
    `<header><h1>Windward Control Room</h1><span>Region North</span><span>Tuesday 8 April 2031, 14:26</span><span style="margin-left:auto">Operator: Tomas Reil</span></header>
    <div class=k>${kpi.map(k => `<div class=c>${k[0]}<b>${k[1]}</b><small>${k[2]}</small></div>`).join('')}</div>
    <div class=m><div class=c><h2>Grid output, last 24 hours (MW)</h2>${line(820, 380, '#5bb3ff')}</div><div class=c><h2>Wind speed at hub height (m/s)</h2>${line(820, 380, '#ffc35b')}</div>
    <div class=c style="grid-row:span 2"><h2>Sites</h2><table><tr><th>Site</th><th class=n>Turbines</th><th class=n>MW</th><th class=n>Wind m/s</th><th>State</th></tr>${sites.map((s, i) => `<tr><td>${s}</td><td class=n>${6 + Math.floor(r() * 12)}</td><td class=n>${(r() * 40 + 5).toFixed(1)}</td><td class=n>${(r() * 9 + 5).toFixed(1)}</td><td>${['Normal', 'Normal', 'Limited', 'Normal', 'Service'][i % 5]}</td></tr>`).join('')}</table></div>
    <div class=c><h2>Open alarms</h2>${alarms.map(a => `<li>${a}</li>`).join('')}</div><div class=c><h2>Battery charge, last 24 hours (%)</h2>${line(820, 300, '#7fd6a3')}</div></div>`);
}

function phone() {
  const row = (icon, color, name, value, toggle) => `<div class=r><span class=i style="background:${color}">${icon}</span>${name}<span class=v>${toggle === undefined ? value + ' &#8250;' : `<span class="t ${toggle ? 'on' : ''}"></span>`}</span></div>`;
  return document_(`body{background:#f1f2f6;font-size:16px} .bar{height:44px;display:flex;justify-content:space-between;align-items:center;padding:0 24px;font-weight:bold;font-size:15px} h1{font-size:30px;padding:4px 20px 10px} .s{margin:0 16px 10px;background:#fff;border-radius:10px;height:36px;padding:8px 12px;color:#8a8f98;font-size:15px}
    .b{background:#fff;margin:0 16px 16px;border-radius:12px} .r{height:46px;display:flex;align-items:center;gap:12px;padding:0 14px;border-bottom:1px solid #eceef2} .i{width:28px;height:28px;border-radius:7px;color:#fff;text-align:center;line-height:28px;font-size:14px;font-weight:bold} .v{margin-left:auto;color:#8a8f98;font-size:15px}
    .t{display:block;width:46px;height:27px;border-radius:14px;background:#d5d8de;position:relative}.t:after{content:"";position:absolute;width:23px;height:23px;border-radius:12px;background:#fff;top:2px;left:2px}.on{background:#35b558}.on:after{left:21px} .p{display:flex;gap:12px;align-items:center;padding:12px 14px}`,
    `<div class=bar><span>9:41</span><span>5G &nbsp; 63%</span></div><h1>Settings</h1><div class=s>Search settings</div>
    <div class="b p"><span class=i style="background:#7a5bc7;width:48px;height:48px;border-radius:24px;line-height:48px;font-size:19px">MO</span><div><b>Mira Oakland</b><br><span style="color:#8a8f98;font-size:14px">Account, storage 41.7 of 64 GB</span></div></div>
    <div class=b>${row('A', '#f0932b', 'Airplane mode', '', false)}${row('W', '#2f7fe0', 'Wi-Fi', 'Lantern-5G')}${row('B', '#2f7fe0', 'Bluetooth', 'Off')}${row('M', '#35b558', 'Mobile data', '', true)}${row('H', '#35b558', 'Hotspot', 'Off')}</div>
    <div class=b>${row('N', '#e0453a', 'Notifications', '3 muted')}${row('S', '#e0457a', 'Sounds', 'Volume 40%')}${row('F', '#5856c9', 'Focus', 'Until 18:00')}${row('T', '#5856c9', 'Screen time', '2 h 14 min')}</div>
    <div class=b>${row('G', '#8a8f98', 'General', 'Update 12.3')}${row('D', '#2f7fe0', 'Dark mode', '', true)}${row('P', '#35b558', 'Battery saver', '', false)}</div>`);
}

async function images(out) {
  mkdirSync(out, { recursive: true });
  await shoot(smallText(), 1280, 800, path.join(out, 'small_text.png'));
  await shoot(chart(), 1000, 700, path.join(out, 'chart.png'));
  await shoot(wide(), 2560, 1080, path.join(out, 'wide.png'));
  await shoot(phone(), 390, 844, path.join(out, 'phone.png'), 2);
}

// ---------------------------------------------------------------- coords

// The same four pages at two sizes, five targets each. Every target has a neighbour that is easy to take by mistake.
const T = (name, question) => ` data-t="${name}" data-q="${question.replaceAll('"', '&quot;')}"`;
const glyph = d => `<svg width=18 height=18 viewBox="0 0 18 18" fill=none stroke=currentColor stroke-width=2>${d}</svg>`;
const coordCss = `html,body{height:100%} body{font-size:14px;display:flex;flex-direction:column;background:#f4f6f8} header{height:48px;background:#263b53;color:#fff;display:flex;align-items:center;gap:14px;padding:0 10px}
  main{flex:1;padding:16px 20px} footer{height:34px;display:flex;align-items:center;justify-content:space-between;padding:0 10px;background:#fff;border-top:1px solid #ccd3da} .c{background:#fff;border:1px solid #d3dae1;border-radius:6px;padding:14px}
  button{font:14px "Liberation Sans";padding:6px 12px;border:1px solid #9fb0c0;border-radius:4px;background:#fff;color:#1d2733} .p{background:#2563a8;color:#fff;border-color:#2563a8} a{color:#1a5fa0;text-decoration:underline} .i{padding:5px;border:0;background:none;color:inherit;line-height:0}
  .row{display:flex;gap:10px;align-items:center;flex-wrap:wrap} h2{font-size:16px;margin-bottom:10px} td,th{padding:8px 10px;border-bottom:1px solid #dfe5ea} label{display:inline-flex;gap:8px;align-items:center;margin:7px 0}`;
const coordPages = {
  reports: () => `<header><button class=i${T('menu', 'Click the menu icon (three lines) at the top left')}>${glyph('<path d="M2 4h14M2 9h14M2 14h14"/>')}</button><b>Lantern Works</b><span style="margin-left:auto">Mira Oakland</span><button class=i>${glyph('<circle cx=9 cy=6 r=3 /><path d="M3 16c0-7 12-7 12 0"/>')}</button></header>
    <main><div class=row style="margin-bottom:20px"><button>Save</button><button${T('save_as', 'Click the button "Save as"')}>Save as</button><button>Save all</button><button>Undo</button><button>Redo</button></div>
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:18px;height:70%">${['Reports', 'Invoices', 'Contacts'].map(c => `<div class=c style="display:flex;flex-direction:column"><h2>${c}</h2><p>${c} of the last 30 days. Updated at 08:15.</p><div class=row style="margin-top:auto"><button${c === 'Invoices' ? T('export_csv_invoices', 'Click the button "Export CSV" in the Invoices card') : ''}>Export CSV</button><button>Export PDF</button><button>Refresh</button></div></div>`).join('')}</div></main>
    <footer><span class=row><a${T('help', 'Click the link "Help" at the bottom of the page')}>Help</a><a>Privacy</a><a>Terms</a></span><button class=p style="padding:4px 14px"${T('open_chat', 'Click the button "Open chat" at the bottom right')}>Open chat</button></footer>`,
  preferences: () => `<header><b>Preferences</b><span style="margin-left:auto"></span><button class=i>${glyph('<circle cx=8 cy=8 r=5 /><path d="M12 12l4 4"/>')}</button><button class=i${T('bell', 'Click the bell icon at the top right')}>${glyph('<path d="M3 13h12l-2-3V7a4 4 0 0 0-8 0v3zM7 15h4"/>')}</button></header>
    <main style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px;align-items:start"><div class=c><h2>E-mail</h2>${['Daily summary', 'Weekly summary', 'Monthly summary', 'Late invoices', 'New contacts'].map((n, i) => `<div><label${n === 'Weekly summary' ? T('weekly_summary', 'Tick the checkbox "Weekly summary"') : ''}><input type=checkbox ${i % 3 ? '' : 'checked'}>${n}</label></div>`).join('')}</div>
    <div class=c><h2>Theme</h2>${['Light', 'Dark', 'Dark, high contrast', 'Same as the system'].map((n, i) => `<div><label${n === 'Dark' ? T('theme_dark', 'Select the radio button "Dark" under Theme') : ''}><input type=radio name=t ${i ? '' : 'checked'}>${n}</label></div>`).join('')}</div>
    <div class=c><h2>Reset</h2><p style="line-height:28px"><a>Reset password</a><br><a${T('reset_filters', 'Click the link "Reset filters"')}>Reset filters</a><br><a>Reset layout</a></p></div>
    <div class=c style="grid-column:span 3;height:30vh"><h2>Signature</h2><p>Kind regards, Mira</p></div></main>
    <footer style="height:56px"><span>Last change: 12 May 2031</span><span class=row><button>Cancel</button><button${T('apply', 'Click the button "Apply"')}>Apply</button><button class=p>Apply and close</button></span></footer>`,
  files: () => `<header><b>Files</b><span class=row style="margin-left:40px">${[['Upload', 'M9 13V3M5 7l4-4 4 4'], ['Download', 'M9 3v10M5 9l4 4 4-4'], ['Share', 'M3 9h10M9 5l4 4-4 4'], ['Delete', 'M4 5h10M6 5v10h6V5']].map(([n, d]) => `<button class=i style="font-size:11px;line-height:12px;text-align:center"${n === 'Download' ? T('download', 'Click the icon "Download" in the top bar') : ''}>${glyph(`<path d="${d}"/>`)}<br>${n}</button>`).join('')}</span></header>
    <main style="display:flex;flex-direction:column"><div class=c style="display:flex;justify-content:space-between;background:#fff6d8;padding:8px 14px"><span>Your storage is 91% full. <a>Buy more</a></span><button class=i style="line-height:14px;font-size:16px"${T('close_banner', 'Close the yellow storage banner with its x')}>&#10005;</button></div>
    <div style="display:grid;grid-template-columns:repeat(5,1fr);flex:1;margin-top:14px">${['Contracts', 'Invoices 2029', 'Invoices 2030', 'Invoices 2031', 'Invoices 2032', 'Photos', 'Photos (copy)', 'Price lists', 'Recipes', 'Roster', 'Scans', 'Tax 2030', 'Tax 2031', 'Templates', 'Trash'].map(n => `<div style="display:flex;align-items:center;justify-content:center"><div style="text-align:center;padding:6px 10px"${n === 'Invoices 2031' ? T('folder_2031', 'Open the folder "Invoices 2031"') : n === 'Price lists' ? T('folder_prices', 'Open the folder "Price lists"') : ''}><svg width=56 height=44><path d="M2 6h20l5 6h27v30H2z" fill=#e9b949 /></svg><br>${n}</div></div>`).join('')}</div></main>
    <footer><span>15 folders</span><span class=row><a>List view</a><a${T('details_view', 'Click the link "Details view" at the bottom right')}>Details view</a></span></footer>`,
  orders: () => `<header><b>Orders</b><span style="margin-left:auto" class=row><a style="color:#cfe0f2">Account</a><a style="color:#cfe0f2"${T('log_out', 'Click the link "Log out"')}>Log out</a></span></header>
    <main style="display:flex;gap:20px"><div style="width:22%;display:flex;flex-direction:column;gap:12px"><button class=p style="height:110px;font-size:20px"${T('create_order', 'Click the large button "Create order"')}>Create order</button><button>Import orders</button><button>Create label</button></div>
    <div class=c style="flex:1"><div class=row style="margin-bottom:8px"><b>Open</b> <a>Closed</a> <a>Archived</a></div><table><tr><th>Order</th><th>Customer</th><th>Total</th><th></th></tr>${[7311, 7316, 7331, 7361, 7613, 7631, 7136, 7163].map((n, i) => `<tr><td>${n}</td><td>${['Nordlys Tea', 'Pine and Co', 'Atelier Rook', 'Blue Door Cafe', 'Hill Bakery', 'Fern Studio', 'Oslo Yarn', 'Port Books'][i]}</td><td>${(n * 1.37 % 900).toFixed(2)}</td><td style="width:150px"><a${n === 7316 ? T('edit_7316', 'Click "Edit" in the row of order 7316') : ''}>Edit</a> &nbsp; <a${n === 7361 ? T('delete_7361', 'Click "Delete" in the row of order 7361') : ''}>Delete</a></td></tr>`).join('')}</table></div></main>
    <footer><span class=row>Page <a${T('page_3', 'Go to page 3 with the page numbers at the bottom left')}>&nbsp;3&nbsp;</a><a>&nbsp;4&nbsp;</a><a>&nbsp;5&nbsp;</a></span><span>8 of 41 orders</span></footer>`,
};

async function coords(out) {
  mkdirSync(out, { recursive: true });
  const targets = [];
  for (const [width, height] of [[1280, 800], [1920, 1200]])
    for (const [name, html] of Object.entries(coordPages)) {
      const image = `${name}_${width}x${height}.png`;
      const page = await shoot(document_(coordCss, html()), width, height, path.join(out, image));
      if (opt('all')) await page.evaluate(() => { // --all 1: every other control whose text is on the page only once
        const text = e => e.innerText.replaceAll('\u00a0', ' ').trim(), all = [...document.querySelectorAll('button,a,label')];
        for (const e of all) if (!e.dataset.t && text(e) && all.filter(o => text(o) === text(e)).length === 1) e.dataset.t = text(e), e.dataset.q = `Click "${text(e)}"`;
      });
      const found = await page.evaluate(() => [...document.querySelectorAll('[data-t]')].map(e => {
        const b = e.getBoundingClientRect();
        if (!e.contains(document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2))) throw Error('hidden: ' + e.dataset.t);
        return { name: e.dataset.t, question: e.dataset.q, rect: [b.x, b.y, b.width, b.height].map(v => Math.round(v * 10) / 10) };
      }));
      targets.push(...found.map(t => ({ image, width, height, ...t })));
      await page.close();
    }
  writeFileSync(path.join(out, 'targets.json'), JSON.stringify(targets, null, 1));
  console.log(`${targets.length} targets in ${out}/targets.json`);
}

// ---------------------------------------------------------------- drive

async function drive() {
  const jpeg = +opt('jpeg', 0);
  const pages = {};
  const app = fileURLToPath(new URL('backoffice.html', import.meta.url));
  const ops = {
    async open(page, c) {
      pages[c.page] = page = await browser.newPage({ viewport: { width: c.width, height: c.height } });
      await page.goto(`file://${app}?seed=${c.seed}&steps=${c.steps}`);
    },
    click: (page, c) => page.mouse.click(c.x, c.y),
    async type(page, c) { await page.keyboard.type(c.text); await page.evaluate(() => typed()); },
    scroll: (page, c) => page.evaluate(dy => scrolled(dy), c.dy),
  };
  for await (const line of createInterface({ input: process.stdin })) {
    const c = JSON.parse(line);
    let answer;
    try {
      await ops[c.op](pages[c.page], c);
      const page = pages[c.page];
      answer = { state: await page.evaluate(() => state()), text: await page.innerText('body'), shot: (await page.screenshot(jpeg ? { type: 'jpeg', quality: jpeg } : {})).toString('base64') };
    } catch (e) { answer = { error: String(e) }; }
    process.stdout.write(JSON.stringify(answer) + '\n');
  }
}

const out = opt('out', 'out');
if (mode === 'images') await images(out);
if (mode === 'coords') await coords(out);
if (mode === 'drive') await drive();
await browser.close();
