// The picture of the computer: two CPUs with four cards each, and a block over the cards of each model or hold.
import { el, number } from './el.js';

const KINDS = { hold: 'Held', script: 'Held by a script', program: 'In use without a hold', reserved: 'Reserved' };
const STATES = { working: 'Working', loading: 'Loading', quiet: 'Quiet', asleep: 'Asleep', free: 'Free', held: 'Held', still_in_use: 'Still in use',
  held_by_script: 'Held by a script', in_use_without_hold: 'In use without a hold', reserved: 'Reserved' };
export const clock = at => new Date(at * 1000).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
export const span = s => s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${number(s / 3600, 1)} h`;
export const cardsText = cards => cards.length === 8 ? 'all 8 cards' : (cards.length === 1 ? 'card ' : 'cards ') + (cards.length > 2 && cards.at(-1) - cards[0] === cards.length - 1
  ? `${cards[0]} to ${cards.at(-1)}` : cards.join(' and '));
const short = (title, room = 10) => title.length > room ? title.split(/[-_ ]/)[0] : title;
const breaks = title => title.split(/(?<=[-_.])/).flatMap((part, i) => i ? [el('wbr'), part] : [part]);  // A long name breaks after these characters.

/** The colour of a block or a card: each tone has one meaning on the whole site. */
const tone = (block, card) => block.kind === 'free' ? 'free' : block.kind !== 'model' ? 'other' : { working: 'work', loading: 'load', asleep: 'sleep' }[(card || block).state] || 'ready';
/** What happens in a block, in two or three words. */
export function blockText(b) {
  if (b.kind === 'free') return 'Free';
  if (b.state === 'still_in_use') return 'Hold is over, still in use';
  if (b.taken) return `Gives the cards back by ${clock(b.handoff)}`;
  if (b.kind !== 'model') return KINDS[b.kind] + (b.ends ? ` until ${clock(b.ends)}` : '');
  if (b.running) return b.running === 1 ? '1 answer' : `${b.running} answers`;
  return STATES[b.state];
}

const fill = c => el('span', { class: 'fill' + (c.used > .05 * c.total ? '' : ' empty'), style: `height: ${c.used === null ? 0 : Math.min(100, 100 * c.used / c.total)}%` });

function card(c, b) {
  const does = b.kind === 'model' ? STATES[c.state] : { working: 'Working', quiet: 'Quiet', asleep: 'Asleep' }[c.does] || { free: 'Free', reserved: 'Reserved', program: 'In use' }[b.kind] || 'Held';
  const old = Math.min(...[c.used_at, c.watts !== null && c.watts_at, c.temp !== null && c.temp_at].filter(Boolean));
  const active = c.does === 'working' || c.state === 'loading';
  return el('span', { class: `card ${tone(b, c)}${active ? ' active' : ''}` },
    el('span', { class: 'pins' }), el('span', { class: 'n' }, String(c.n)), el('span', { class: 'does' }, does),
    el('span', { class: 'tank' }, fill(c), c.used === null ? null : el('span', { class: 'gb' }, number(c.used, c.used < 10 && c.used > .05 ? 1 : 0), el('i', {}, ' GB')),
    el('span', { class: 'power' }, c.watts === null ? null : el('span', {}, `${number(c.watts)} W`), c.temp === null ? null : el('span', {}, `${number(c.temp)} °C`)),
    isFinite(old) && b.kind !== 'free' ? el('span', { class: 'at' }, clock(old)) : null));
}

function block(b, i, machine, first) {
  const cards = b.cards.map(n => machine.cards.find(c => c.n === n));
  return el('button', { type: 'button', class: `block ${b.kind === 'model' ? 'model' : b.kind === 'free' ? 'free' : 'other ' + b.kind} ${tone(b)}`, 'data-block': String(i),
    style: `grid-column: ${b.cards[0] - first + 1} / span ${b.cards.length}`, title: b.title },
  el('span', { class: 'head' }, el('b', {}, breaks(b.title)), el('span', {}, b.kind === 'free' ? cards.length > 1 ? 'Press to load a model' : '' : [b.text, blockText(b)].filter(Boolean).join(' · '))),
  el('span', { class: 'set', style: `--n: ${b.cards.length}` }, cards.map(c => card(c, b))));
}

/** The lines from a CPU to its cards. They carry light while a card works. */
function lanes(cards) {
  const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 400 26'); svg.setAttribute('preserveAspectRatio', 'none'); svg.setAttribute('class', 'lanes'); svg.setAttribute('aria-hidden', 'true');
  cards.forEach((c, i) => {
    const x = 50 + 100 * i, from = 188 + 8 * i, path = `M${from} 0 V${i === 0 || i === 3 ? 8 : 14} H${x} V26`;
    for (const kind of ['lane', ...(c && (c.does === 'working' || c.state === 'loading') ? ['light'] : [])]) {
      const line = document.createElementNS(ns, 'path');
      line.setAttribute('d', path); line.setAttribute('class', kind); line.setAttribute('pathLength', '100'); line.setAttribute('vector-effect', 'non-scaling-stroke');
      svg.append(line);
    }
  });
  return svg;
}

function cpu(n, cards, inside) {
  return el('section', { class: 'cpu', ariaLabel: `CPU ${n}` }, el('span', { class: 'chip' }, `CPU ${n}`), lanes(cards), el('div', { class: 'cards' }, inside));
}

/** The full picture. `machine` is null when the computer did not answer yet. */
export function board(machine, online) {
  if (!machine || !online) {
    return el('div', { class: 'board off' }, [0, 1].map(n => cpu(n, [null, null, null, null], [0, 1, 2, 3].map(i => el('span', { class: 'card' }, el('span', { class: 'pins' }), el('span', { class: 'n' }, String(4 * n + i)), el('span', { class: 'does' }, 'Offline'), el('span', { class: 'tank' }))))));
  }
  const cpus = [...new Set(machine.cards.map(c => c.cpu))].map(n => machine.cards.filter(c => c.cpu === n));
  const whole = machine.blocks.find(b => b.cards.length > 4);
  if (whole) {  // One model on both CPUs: its frame goes around all of them.
    return el('button', { type: 'button', class: `board whole block ${whole.kind === 'model' ? 'model' : 'other'} ${tone(whole)}`, 'data-block': String(machine.blocks.indexOf(whole)) },
      el('span', { class: 'head' }, el('b', {}, whole.title), el('span', {}, [whole.text, blockText(whole)].filter(Boolean).join(' · '))),
      cpus.map((cards, n) => cpu(n, cards, el('span', { class: 'set', style: '--n: 4; grid-column: 1 / span 4' }, cards.map(c => card(c, whole))))));
  }
  return el('div', { class: 'board' }, cpus.map((cards, n) => cpu(n, cards, machine.blocks.map((b, i) => cards.some(c => c.n === b.cards[0]) ? block(b, i, machine, cards[0].n) : null))));
}

const column = n => n + 1 + (n > 3);  // An empty column is between the two CPUs.

/** The small picture for the phone: eight bars, and a name under each block. */
export function strip(machine, online) {
  if (!machine || !online) return el('span', { class: 'bars off' }, [...Array(8)].map((_, n) => el('span', { class: 'bar', style: `grid-column: ${column(n)}` })));
  return el('span', { class: 'bars' }, machine.blocks.flatMap(b => [
    ...b.cards.map(n => {
      const c = machine.cards.find(c => c.n === n), active = c.does === 'working' || c.state === 'loading';
      return el('span', { class: `bar ${tone(b, c)}${active ? ' active' : ''}`, style: `grid-column: ${column(n)}` }, fill(c));
    }),
    el('span', { class: `label ${tone(b)}`, style: `grid-column: ${column(b.cards[0])} / ${column(b.cards.at(-1)) + 1}` }, el('b', {}, b.kind === 'free' ? 'Free' : b.cards.length > 2 ? b.title : short(b.title, b.cards.length > 1 ? 10 : 6)), b.kind === 'free' || b.cards.length < 2 ? null : el('span', {}, b.kind === 'model' ? blockText(b) : { still_in_use: 'Still in use', reserved: 'Reserved' }[b.state] || (b.cards.length > 2 ? blockText(b) : b.ends ? `until ${clock(b.ends)}` : 'In use'))),
  ]));
}

/** Changes `now` into `next` with as few steps as possible, so that a motion, a focus and a scroll position stay. */
export function patch(now, next) {
  if (now.nodeType !== next.nodeType || now.nodeName !== next.nodeName) return now.replaceWith(next);
  if (now.nodeType === 3) { if (now.data !== next.data) now.data = next.data; return; }
  for (const { name } of [...now.attributes]) if (!next.hasAttribute(name)) now.removeAttribute(name);
  for (const { name, value } of [...next.attributes]) if (now.getAttribute(name) !== value) name === 'style' ? now.style.cssText = value : now.setAttribute(name, value);
  const from = [...now.childNodes], to = [...next.childNodes];
  to.forEach((n, i) => from[i] ? patch(from[i], n) : now.append(n));
  from.slice(to.length).forEach(n => n.remove());
}
