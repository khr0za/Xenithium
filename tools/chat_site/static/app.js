import { markdown } from './markdown.js';

const $ = id => document.getElementById(id);
let state = { ok: true, models: [], cards: [], defaults: {} };
let chat = null;        // The open chat. null: a new one that is not on the server yet.
let draft = { model: null, options: {} };  // The settings of a new chat before its first message.
let pictures = [];      // Data URLs for the next message.
let live = null;        // The answer that is being written.
let editing = null;     // The id of the message that is being edited.

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name === 'class') node.className = value;
    else if (name.startsWith('data-')) node.setAttribute(name, value);
    else node[name] = value;
  }
  node.append(...children.flat().filter(c => c !== null && c !== undefined && c !== false));
  return node;
}

async function call(path, body) {
  let answer;
  try {
    answer = await fetch('/api/' + path, body && {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
  } catch {
    throw new Error('The site does not answer. Check your connection and Tailscale.');
  }
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) throw Object.assign(new Error(data.error || 'The site had an error. Try again.'), { kind: data.kind });
  return data;
}

function say(text, bad = false) {
  $('notice').textContent = text;
  $('notice').className = bad ? 'bad' : '';
  $('notice').hidden = !text;
}

/** Runs an action of a button, and shows its error. */
async function act(work) {
  try {
    say('');
    await work();
  } catch (e) {
    say(e.message, true);
  }
}

/** A question in a dialog. Gives null after Cancel, or else what `value` gives. */
function ask(title, content, yes, { bad = false, value = () => true } = {}) {
  return new Promise(done => {
    const form = el('form', { method: 'dialog' }, el('h2', { tabIndex: -1, autofocus: true }, title), content, el('div', { class: 'row' },
      el('button', { type: 'button', onclick: () => $('ask').close() }, 'Cancel'),
      el('button', { class: bad ? 'bad' : 'main' }, yes)));
    let result = null;
    form.onsubmit = () => { result = value(); };
    $('ask').onclose = () => done(result);
    $('ask').replaceChildren(form);
    $('ask').showModal();
  });
}

const number = (n, digits = 0) => n.toLocaleString('en-US', { maximumFractionDigits: digits });
const day = seconds => new Date(seconds * 1000).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
const cardsText = cards => (cards.length === 1 ? 'card ' : 'cards ') + (cards.length > 1 && cards.at(-1) - cards[0] === cards.length - 1
  ? `${cards[0]} to ${cards.at(-1)}` : cards.join(', '));
const SOURCES = { cards: ' on the cards', ram: ' in the computer’s memory', disk: ' on the disk' };
const STATES = { ready: 'Ready', loading: 'Loading', stopping: 'Unloading', unloaded: 'Not loaded' };
const stateText = m => m.progress?.waits_for_cards && m.state !== 'ready' ? 'Waits for cards' : STATES[m.state];
const modelOf = id => state.models.find(m => m.id === id);
const settings = () => chat || draft;
const chosen = () => modelOf(settings().model) || state.models.find(m => m.state === 'ready') || state.models.find(m => m.available);

// ---- chats

async function showChats() {
  const { chats } = await call('chats?q=' + encodeURIComponent($('search').value.trim()));
  $('chats').replaceChildren(...chats.map(c => el('div', { class: 'chat' + (chat?.id === c.id ? ' on' : '') },
    el('a', { href: '#chat/' + c.id }, el('b', {}, c.title), el('small', {}, c.busy ? 'Answer in progress' : cacheText(c))),
    el('button', { type: 'button', ariaLabel: `Rename or delete ${c.title}`, onclick: () => act(() => manage(c)) }, '⋯'))));
  if (!chats.length) $('chats').append(el('p', { class: 'soft' }, $('search').value ? 'No chat has these words.' : 'No chats yet.'));
}

function cacheText(c) {
  const at = day(c.updated), cache = c.cache;
  if (!cache || cache.state === 'unknown') return at;
  if (cache.state === 'none' || c.model && cache.model !== c.model) return `${at} · no cache, slower start`;
  return `${at} · cache ${cache.state === 'ready' ? 'ready' : 'saved'} until ${day(cache.until)}`;
}

async function manage(c) {
  const name = el('input', { value: c.title, ariaLabel: 'Name of the chat', required: true });
  let remove = false;
  const content = el('div', {}, name, el('p', {}, el('button', { type: 'button', class: 'bad', onclick: () => { remove = true; $('ask').close(); } }, 'Delete this chat')));
  const title = await ask('Rename or delete', content, 'Save the name', { value: () => name.value.trim() });
  if (remove) {
    if (!await ask('Delete this chat?', el('p', {}, `“${c.title}” and its images go away. You cannot undo this.`), 'Delete', { bad: true })) return;
    await call(`chats/${c.id}/delete`, {});
    if (chat?.id === c.id) location.hash = '';
  } else if (title) {
    const changed = await call('chats/' + c.id, { title });
    if (chat?.id === c.id) chat = changed;
  }
  await showChats();
}

async function open(id) {
  follow(null);
  editing = null;
  if (!id && chat) draft = { model: chat.model, options: { ...state.defaults } };
  chat = id ? await call('chats/' + id) : null;
  document.title = chat ? chat.title : 'Local chat';
  showLog();
  showSettings();
  $('log').scrollTop = $('log').scrollHeight;
  if (chat?.busy) follow(chat.id);
  showChats().catch(() => {});
}

/** Shows the chat that the server gave after a change. */
function update(changed) {
  const isNew = chat?.id !== changed.id;
  chat = changed;
  editing = null;
  if (isNew) history.replaceState(null, '', '#chat/' + chat.id);
  document.title = chat.title;
  showLog();
  $('log').scrollTop = $('log').scrollHeight;
  if (chat.busy) follow(chat.id);
  showSettings();
  showChats().catch(() => {});
}

// ---- the conversation

function showLog() {
  const messages = chat?.messages || [];
  $('log').replaceChildren(...messages.map(m => m.role === 'user' ? userMessage(m) : answer(m)));
  showBlind();
  if (!messages.length) $('log').append(el('h1', {}, 'What do you want to know?'));
}

function versions(m) {
  if (m.versions.length < 2) return [];
  const at = m.versions.indexOf(m.id);
  const go = step => () => act(async () => update(await call('chats/' + chat.id, { version: m.versions[at + step] })));
  return [el('button', { type: 'button', class: 'plain', disabled: at === 0, onclick: go(-1), ariaLabel: 'Version before' }, '‹'),
    el('span', { class: 'soft' }, `${at + 1} of ${m.versions.length}`),
    el('button', { type: 'button', class: 'plain', disabled: at === m.versions.length - 1, onclick: go(1), ariaLabel: 'Next version' }, '›')];
}

function userMessage(m) {
  const shown = m.images.length ? el('div', { class: 'pictures' }, m.images.map(i => el('img', { src: '/api/images/' + i, alt: 'Your image' }))) : null;
  if (editing === m.id) {
    const text = el('textarea', { value: m.text, ariaLabel: 'Edit your message', oninput: () => grow(text) });
    setTimeout(() => { grow(text); text.focus(); });
    return el('article', { class: 'user' }, shown, text, el('div', { class: 'row' },
      el('button', { type: 'button', onclick: () => { editing = null; showLog(); } }, 'Cancel'),
      el('button', { type: 'button', class: 'main', onclick: () => act(() => send(text.value, m.images, m.parent)) }, 'Send')));
  }
  return el('article', { class: 'user' }, shown, m.text && el('div', { class: 'text' }, m.text), el('div', { class: 'row' }, versions(m),
    el('button', { type: 'button', class: 'plain', onclick: () => { editing = m.id; showLog(); } }, 'Edit'),
    el('button', { type: 'button', class: 'plain', 'data-copy': m.text }, 'Copy')));
}

function thinking(text, seconds) {
  return el('details', { class: 'thinking', hidden: !text }, el('summary', {}, seconds ? `Thinking, ${duration(seconds)}` : 'Thinking'), el('div', {}, text));
}

const duration = s => s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60) % 60} s`;

/** An answer that ended before its text: says why, and gives the ways to get the text. */
function onlyThinking(m) {
  const press = (label, how) => el('button', { type: 'button', onclick: () => act(() => again(m, how)) }, label);
  const row = el('div', { class: 'row' }, press('Continue', { go_on: true, less: true }));
  const model = chosen();
  if (model) optionsOf(model).then(options => {
    if (options.some(o => o.key === 'thinking')) row.append(press('Ask again without thinking', { less: true }));
    else if (options.some(o => o.key === 'reasoning_effort')) row.append(press('Ask again with less thinking', { less: true }));
  }, () => {});  // Without the options, Continue is enough.
  return el('div', { class: 'cut' }, el('p', { class: 'wait' }, `The model used its whole limit of ${number(m.stats.tokens)} tokens for thinking and wrote no answer.`),
    el('p', {}, 'Continue gives the model its thoughts back and asks for the answer. The limit is “Maximum answer tokens” in Options.'), row);
}

function answer(m) {
  if (chat.busy && m === chat.messages.at(-1)) {
    live = { fold: thinking(''), text: el('div', { class: 'text' }), status: el('p', { class: 'status' }, 'The model reads your message.') };
    return el('article', { class: 'answer' }, live.fold, live.text, live.status);
  }
  const s = m.stats, stats = [];
  if (s.speed) stats.push(`${number(s.speed, 1)} tokens per second`);
  if (s.ttft_ms) stats.push(`${number(s.ttft_ms / 1000, 2)} s to the first token`);
  if (s.cached !== undefined) stats.push(`${number(s.cached)} of ${number(s.prompt)} tokens from the cache${s.cached && SOURCES[s.cache_source] || ''}`);
  if (s.stopped) stats.push('Stopped');
  if (s.finish === 'length') stats.push('Cut at the maximum tokens');
  const text = el('div', { class: 'text' });
  text.append(markdown(m.text));
  if (s.finish === 'length' && !m.text.trim()) text.append(onlyThinking(m));
  return el('article', { class: 'answer' }, m.thinking && thinking(m.thinking, s.thinking_s), text, m.error && el('p', { class: 'bad' }, m.error),
    el('div', { class: 'stats' }, stats.map(t => el('span', {}, t)), m.model && el('span', {}, modelOf(m.model)?.name || m.model)),
    el('div', { class: 'row' }, m.text && el('button', { type: 'button', class: 'plain', 'data-copy': m.text }, 'Copy'),
      el('button', { type: 'button', class: 'plain', onclick: () => act(() => again(m)) }, 'New answer'), versions(m)));
}

/** Follows the running answer of a chat. After a lost connection it continues at the next event. null: follow nothing. */
let follower = 0;
function follow(id) {
  const me = ++follower;
  showSendButton();
  if (!id) return;
  let seen = 0, text = '', thought = '', painted = 0, began = 0;  // `began`: when the thinking began.
  const here = live, log = $('log');
  const paint = () => {
    painted = 0;
    const low = log.scrollHeight - log.scrollTop - log.clientHeight < 90;
    here.fold.hidden = !thought;
    here.fold.lastChild.textContent = thought;
    here.text.replaceChildren(markdown(text));
    if (low) log.scrollTop = log.scrollHeight;
  };
  const clock = setInterval(() => {
    if (me !== follower || here !== live) return clearInterval(clock);
    if (began && !text) here.status.textContent = `The model thinks now: ${duration((performance.now() - began) / 1000)}`;
  }, 500);
  const connect = () => {
    const source = new EventSource(`/api/chats/${id}/events?from=${seen}`);
    const end = () => { source.close(); clearTimeout(painted); };
    source.onmessage = async ({ data }) => {
      if (me !== follower) return end();
      const event = JSON.parse(data);
      if (event.kind === 'message') return;
      seen++;
      if (event.kind === 'status') here.status.textContent = event.text;
      else if (event.kind === 'text' || event.kind === 'thinking') {
        if (event.kind === 'text') text += event.text; else {
          thought += event.text;
          began = performance.now() - event.seconds * 1000;
        }
        here.status.hidden = !!text;
        painted ||= setTimeout(paint, 60);
      } else {  // done or gone: the server has the whole answer.
        end();
        const low = log.scrollHeight - log.scrollTop - log.clientHeight < 90, top = log.scrollTop, unfolded = here.fold.open;
        chat = await call('chats/' + id).catch(() => chat);
        if (me !== follower) return;
        live = null;
        showLog();
        if (unfolded && $('log').lastChild.querySelector('details')) $('log').lastChild.querySelector('details').open = true;
        log.scrollTop = low ? log.scrollHeight : top;
        showSendButton();
        showChats().catch(() => {});
        poll();
      }
    };
    source.onerror = () => {
      end();
      if (me !== follower) return;
      here.status.hidden = false;
      began = 0;  // The next event gives it again.
      here.status.textContent = 'The connection stopped. The answer goes on, and this page connects again.';
      setTimeout(() => me === follower && connect(), 1500);
    };
    source.onopen = () => { if (text) here.status.hidden = true; };
  };
  connect();
}

const unloadsText = list => `This unloads ${list.map(m => m.name + (m.running ? ` after its ${m.running} running or waiting requests` : '')).join(' and ')}.`;

/** Starts a load. It asks first if other models must unload that the owner did not see yet. False after Cancel. */
async function startLoad(model, options, seen = [], wait_for_cards = false) {
  const first = await call('models/load', { model: model.id, options, wait_for_cards });
  if (first.result === 'confirm_needed') {
    const known = first.unloads.every(m => seen.includes(m.id));
    if (!known && !await ask(`Load ${model.name}?`, el('p', {}, unloadsText(first.unloads)), 'Load it')) return false;
    await call('models/load', { model: model.id, options, wait_for_cards, confirm: true });
  }
  poll();
  return true;
}

const loadOptions = async model => Object.fromEntries((await loadFields(model)).map(o => [o.key, settings().options[o.key]]).filter(([, v]) => v !== undefined));

/** Before a chat: loads its model. If no cards are free, the chat itself waits for them, and the answer shows why. */
async function mayLoad(model) {
  if (model.state !== 'unloaded') return true;
  try {
    return await startLoad(model, await loadOptions(model));
  } catch (e) {
    if (model.loads_on_request && ['slots_busy', 'gpus_locked'].includes(e.kind)) return true;
    throw e;
  }
}

async function send(text, images, parent) {
  if (!text.trim() && !images.length) return false;
  const model = chosen();
  if (!model) throw new Error(state.message || 'No model is available now. See Models.');
  if (!await mayLoad(model)) return false;
  let id = chat?.id;
  if (!id) id = (await call('chats', { model: model.id, options: draft.options })).id;
  else if (chat.model !== model.id) await call('chats/' + id, { model: model.id });
  update(await call(`chats/${id}/send`, { text, images, parent }));
  return true;
}

/** Another version of an answer. `how`: `less` thinking, or `go_on` from its thoughts. */
async function again(m, how = {}) {
  const model = chosen();
  if (!model) throw new Error('No model is available now. See Models.');
  if (!await mayLoad(model)) return;
  if (chat.model !== model.id) await call('chats/' + chat.id, { model: model.id });
  update(await call(`chats/${chat.id}/again`, { message: m.id, ...how }));
}

// ---- the composer

function grow(area) {
  area.style.height = 'auto';
  area.style.height = area.scrollHeight + 2 + 'px';
}

function showSendButton() {
  $('stop').hidden = !chat?.busy;
  $('send').hidden = !!chat?.busy;
}

function showPictures() {
  $('pictures').replaceChildren(...pictures.map((p, i) => el('figure', {}, el('img', { src: p, alt: 'Image to send' }),
    el('button', { type: 'button', class: 'plain', onclick: () => { pictures.splice(i, 1); showPictures(); } }, 'Remove'))));
}

/** Makes an image small enough for a model: 2,048 pixels on the long side. */
async function addPictures(files) {
  for (const file of files) {
    if (!file.type.startsWith('image/')) continue;
    const bitmap = await createImageBitmap(file).catch(() => { throw new Error(`The page cannot read ${file.name}.`); });
    const scale = Math.min(1, 2048 / Math.max(bitmap.width, bitmap.height));
    const canvas = el('canvas', { width: Math.round(bitmap.width * scale), height: Math.round(bitmap.height * scale) });
    const paper = canvas.getContext('2d');
    paper.fillStyle = '#fff';
    paper.fillRect(0, 0, canvas.width, canvas.height);
    paper.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    pictures.push(canvas.toDataURL('image/jpeg', .9));
  }
  showPictures();
}

$('composer').onsubmit = e => {
  e.preventDefault();
  if (chat?.busy) return;
  act(async () => {
    if (!await send($('text').value, pictures, chat?.messages.at(-1)?.id ?? null)) return;
    $('text').value = '';
    pictures = [];
    showPictures();
    grow($('text'));
  });
};
$('text').oninput = () => grow($('text'));
$('text').onkeydown = e => {  // On a phone, Enter makes a new line.
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && matchMedia('(hover: hover)').matches) {
    e.preventDefault();
    $('composer').requestSubmit();
  }
};
$('text').onpaste = e => {
  const files = [...e.clipboardData.files];
  if (files.length && chosen()?.images) {
    e.preventDefault();
    act(() => addPictures(files));
  }
};
const dropped = e => e.dataTransfer?.types.includes('Files');
document.ondragover = e => {
  if (!dropped(e)) return;
  e.preventDefault();  // Without this, the browser opens the file in place of the page.
  e.dataTransfer.dropEffect = chosen()?.images ? 'copy' : 'none';
  $('composer').classList.toggle('drop', !!chosen()?.images);
};
document.ondragleave = e => { if (!e.relatedTarget) $('composer').classList.remove('drop'); };
document.ondrop = e => {
  if (!dropped(e)) return;
  e.preventDefault();
  $('composer').classList.remove('drop');
  if (chosen()?.images) act(() => addPictures(e.dataTransfer.files));
};
$('attach').onclick = () => $('file').click();
$('file').onchange = () => act(async () => { await addPictures($('file').files); $('file').value = ''; });
$('stop').onclick = () => act(() => call(`chats/${chat.id}/stop`, {}));
$('model').onchange = () => act(async () => {
  if (chat) chat = await call('chats/' + chat.id, { model: $('model').value });
  else draft.model = $('model').value;
  showSettings();
});

// ---- the model bar and the models page

function facts(m) {
  const at = m.cards.map(n => state.cards.find(c => c.n === n)).filter(Boolean);
  const sum = name => at.length && at.every(c => c[name] !== null) ? at.reduce((t, c) => t + c[name], 0) : null;
  const rests = at.map(c => c.rest);
  return { vram: sum('vram_used'), watts: sum('watts'), rest: rests.length && rests.every(r => r) ? rests.find(r => r !== 'Asleep') || 'Asleep' : null };
}

function progressText(p) {
  if (!p) return '';
  const left = p.left_s === null ? '' : p.left_s > 90 ? `, about ${Math.round(p.left_s / 60)} minutes left` : `, about ${Math.max(1, Math.round(p.left_s))} seconds left`;
  return (p.percent === null ? p.text : `${Math.round(p.percent)} %`) + left;
}

function showBar() {
  const shown = state.ok ? state.models.filter(m => m.state !== 'unloaded') : [];
  $('bar').replaceChildren(...shown.map(m => {
    const { vram, watts, rest } = facts(m);
    return el('div', { class: 'loaded' }, el('b', {}, m.title), el('span', { class: 'kind' }, `${m.quant}, ${m.kv} cache`),
      m.state === 'ready' ? null : el('span', { class: 'wait now' }, m.progress?.waits_for_cards ? stateText(m) : `${STATES[m.state]} ${progressText(m.progress)}`),
      m.cards.length ? el('span', {}, cardsText(m.cards)) : null,
      vram === null ? null : el('span', {}, `${number(vram)} GB`),
      rest ? el('span', {}, rest.toLowerCase()) : watts === null ? null : el('span', {}, `${number(watts)} W`),
      m.live_speed ? el('span', {}, `${number(m.live_speed)} tokens/s now`) : m.state === 'ready' && (m.chat_speed || m.speed) ? el('span', {}, `${number(m.chat_speed || m.speed)} tokens/s`) : null);
  }));
  if (!shown.length) $('bar').append(el('span', { class: 'soft' }, state.ok ? 'No model is loaded' : 'The model server is not running'));
}

const cell = (name, value) => value === null || value === undefined ? el('td', { class: 'none' }, '–') : el('td', { 'data-name': name }, value);
const COLUMNS = ['Model', 'Weights', 'KV cache', 'Context, tokens', 'Long chats at once', 'KLD', 'Tokens per second', 'Cards needed', 'Memory now, GB', 'Watts now', ''];

function modelRow(m) {
  const waits = m.progress?.waits_for_cards;
  const buttons = waits && m.state !== 'ready' ? null : m.state === 'unloaded'
    ? el('button', { type: 'button', class: 'main', disabled: !m.available, onclick: () => act(() => load(m)), ariaLabel: `Load ${m.name}` }, 'Load')
    : el('button', { type: 'button', disabled: m.state === 'stopping', onclick: () => act(() => unload(m)), ariaLabel: `Unload ${m.name}` }, 'Unload');
  const { vram, watts, rest } = facts(m);
  const colour = { ready: 'good', loading: 'wait', stopping: 'wait' }[m.state] || 'soft';
  return el('tr', {},
    el('td', { class: 'name' }, el('b', {}, m.title), m.uncensored && el('span', { class: 'mark' }, ' Uncensored'),
      el('small', { class: colour }, m.available ? stateText(m) + (m.cards.length ? ` on ${cardsText(m.cards)}` : '') : `Not available: ${m.why}`),
      m.unload_in_s !== null && el('small', {}, `Unloads in ${Math.max(1, Math.round(m.unload_in_s / 60))} minutes without a request`),
      m.waiting > 0 && el('small', {}, m.waiting === 1 ? '1 request waits' : `${m.waiting} requests wait`), m.error && el('small', { class: 'bad' }, `The last load failed: ${m.error}`),
      waits && el('small', {}, `${m.state === 'ready' ? 'One more copy waits for cards. ' : ''}${m.progress.text}`),
      m.progress && !waits && el('small', {}, `${m.progress.text}. ${progressText(m.progress)}`), m.progress && !waits && m.progress.percent !== null && el('progress', { max: 100, value: m.progress.percent })),
    cell('Weights', m.quant), cell('KV cache', m.kv), cell('Context, tokens', m.context && number(m.context)),
    cell('Long chats at once', m.long_chats && el('span', {}, number(m.long_chats.count), el('small', {}, `of ${number(m.long_chats.tokens_each)} tokens`))),
    cell('KLD', m.kld === null ? null : String(m.kld)), cell('Tokens per second', (m.speed || m.chat_speed) && el('span', {}, m.speed ? number(m.speed) : '–', m.chat_speed && el('small', {}, `about ${number(m.chat_speed)} in a normal chat`))), cell('Cards needed', m.cards_needed),
    cell('Memory now, GB', vram && number(vram, 1)), cell('Watts now', rest || watts && number(watts)),
    el('td', { class: 'act' }, waits && el('button', { type: 'button', onclick: () => act(() => cancelLoad(m)), ariaLabel: `Cancel the load of ${m.name}` }, 'Cancel'), buttons));
}

function showModels() {
  const back = el('div', { class: 'row' }, el('h1', {}, 'Models'), el('span', { class: 'gap' }), el('button', { type: 'button', onclick: () => { location.hash = chat ? '#chat/' + chat.id : ''; } }, 'Back to the chat'));
  if (!state.ok) return $('models').replaceChildren(back, el('p', {}, 'The list of models comes from the model server, and it is not running now.'));
  const head = names => el('thead', {}, el('tr', {}, names.map(n => el('th', {}, n))));
  $('models').replaceChildren(
    back,
    el('div', { class: 'wide' }, el('table', {}, head(COLUMNS), el('tbody', {}, [true, false].flatMap(loaded => state.models.filter(m => (m.state !== 'unloaded') === loaded)).map(modelRow)))),
    el('p', { class: 'soft' }, 'KLD is the difference from the original model. Lower is better, and 0 is equal.'),
    el('p', { class: 'soft' }, 'Long chats at once: this many long chats can answer at the same time. More chats wait in the queue. Tokens per second is for one chat in a speed test. Everyday questions are slower.'),
    el('h2', {}, 'Cards'),
    el('div', { class: 'wide' }, el('table', {}, head(['Card', 'Model', 'Memory used, GB', 'Memory total, GB', 'Watts']), el('tbody', {}, state.cards.map(c => el('tr', {},
      el('td', { class: 'name' }, el('b', {}, `Card ${c.n}`)), cell('Model', modelOf(c.model)?.name || c.note || 'Free'),
      cell('Memory used, GB', c.vram_used === null ? null : number(c.vram_used, 1)), cell('Memory total, GB', c.vram_total === null ? null : number(c.vram_total, 1)),
      cell('Watts', c.rest || (c.watts === null ? null : number(c.watts)))))))),
    state.cards.some(c => c.watts === null) ? el('p', { class: 'soft' }, 'The watts show only while a model answers, because a measurement can wake a card. Asleep: the card is in its low power state.') : '');
}

async function load(m) {
  const values = await loadOptions(m), fields = await loadFields(m), text = el('p');
  let unloads = [];
  const check = () => call('models/load', { model: m.id, options: values, dry_run: true }).then(answer => {
    unloads = answer.unloads;
    text.className = unloads.length ? 'wait' : '';
    text.textContent = unloads.length ? unloadsText(unloads) : 'No other model must unload.';
  }, e => {
    unloads = [];
    const busy = ['slots_busy', 'gpus_locked'].includes(e.kind);
    text.className = busy ? 'wait' : 'bad';
    text.textContent = e.message + (busy ? '\n\nYou can press Load now. The model then waits, and it starts by itself when the other program releases the cards.' : '');
  });
  await check();
  if (!await ask(`Load ${m.name}?`, el('div', {}, text, el('details', {}, el('summary', {}, 'Context, drafter, cards, copies'), fields.map(o => option(o, values, check)))), 'Load')) return;
  await startLoad(m, values, unloads.map(u => u.id), true);
  $('models').scrollTop = 0;  // The model is at the top of the list now.
}

async function cancelLoad(m) {
  const { result } = await call('models/cancel', { model: m.id });
  await poll();
  if (result === 'not_waiting') say(`${m.name} does not wait now. If it loads, press Unload to stop it.`);
}

async function unload(m) {
  const first = await call('models/unload', { model: m.id });
  if (first.result === 'confirm_needed') {
    if (!await ask(`Unload ${m.name}?`, el('p', {}, 'Answers are in progress. The model unloads after them.'), 'Unload')) return;
    await call('models/unload', { model: m.id, confirm: true });
  }
  await poll();
}

// ---- options

const VARIANT = { kv_format: 'kv', weight_quant: 'quant' };  // These options select a variant, which is a model of its own here.
const optionLists = {};
const optionsOf = m => optionLists[m.id] ||= call('options?model=' + encodeURIComponent(m.id)).then(
  answer => answer.options.filter(o => o.type !== 'choice' || o.choices?.length),
  e => { delete optionLists[m.id]; throw e; });
const loadFields = async m => (await optionsOf(m)).filter(o => o.scope === 'load' && !VARIANT[o.key]);

/** The KV cache format or the weight format: the choice goes to that variant of the same model. */
function variantOption(o, model) {
  const field = VARIANT[o.key], same = Object.values(VARIANT).filter(f => f !== field);
  const others = state.models.filter(m => m.available && m.root === model.root && same.every(f => m[f] === model[f]));
  const input = el('select', { id: 'option-' + o.key, onchange: () => { $('model').value = input.value; $('model').onchange(); } },
    others.map(m => el('option', { value: m.id }, m[field])));
  input.value = model.id;
  return el('div', { class: 'option' }, el('div', { class: 'row' }, el('label', { htmlFor: input.id }, o.label)), el('p', {}, o.help), input);
}

/** One option with its help text and its reset. A value equal to the standard one is not kept. */
function option(o, values, changed) {
  const id = 'option-' + o.key, usual = o.default;
  const box = el('div', { class: 'option' });
  const set = value => {
    if (value === undefined || value === usual) delete values[o.key]; else values[o.key] = value;
    draw();
    changed();
  };
  const draw = () => {
    const value = values[o.key] ?? usual, common = { id, onchange: e => set(read(e.target)) };
    const read = input => {
      if (o.type === 'boolean') return input.value === '' ? undefined : input.value === 'true';
      if (o.type === 'choice') return (o.choices || []).find(c => String(c.value) === input.value)?.value;
      if (o.type === 'list') { const lines = input.value.split('\n').filter(Boolean); return lines.length ? lines : undefined; }
      if (o.type === 'text') return input.value || undefined;
      if (input.value === '' || !input.checkValidity()) return undefined;
      return Number(input.value);
    };
    let input;
    if (o.type === 'boolean' || o.type === 'choice') {
      const choices = o.type === 'choice' ? o.choices : [{ value: true, label: 'On' }, { value: false, label: 'Off' }];
      input = el('select', common, value === null || value === undefined ? el('option', { value: '' }, 'Standard') : null, choices.map(c => el('option', { value: String(c.value) }, c.label)));
      input.value = String(value ?? '');
    } else if (o.type === 'text' || o.type === 'list') input = el('textarea', { ...common, value: Array.isArray(value) ? value.join('\n') : value ?? '' });
    else input = el('input', { ...common, type: 'number', min: o.min ?? '', max: o.max ?? '', step: o.step ?? 'any', value: value ?? '', placeholder: 'Standard', inputMode: 'decimal' });
    const range = o.min !== null && o.min !== undefined && o.max !== null && o.max !== undefined ? ` From ${number(o.min, 3)} to ${number(o.max, 3)}.` : '';
    box.className = 'option' + (o.key in values ? ' changed' : '');
    box.replaceChildren(el('div', { class: 'row' }, el('label', { htmlFor: id }, o.label),
      o.key in values && el('button', { type: 'button', class: 'plain', onclick: () => set(undefined) }, 'Reset')),
    el('p', {}, o.help + range), o.warning ? el('p', { class: 'wait' }, o.warning) : '', input);
  };
  draw();
  return box;
}

async function showOptions() {
  const model = chosen(), values = settings().options;
  if (!model) return $('options').replaceChildren(el('p', {}, 'The options come from the model server, and it is not running now.'), el('button', { type: 'button', onclick: () => { $('options').hidden = true; } }, 'Close'));
  const shown = await optionsOf(model);
  const save = () => act(async () => { if (chat) await call('chats/' + chat.id, { options: values }); });
  const draw = o => VARIANT[o.key] ? variantOption(o, model) : option(o, values, save);
  const open = $('options').querySelector('details')?.open;
  const replace = async options => {
    settings().options = options;
    if (chat) await call('chats/' + chat.id, { options });
    await showOptions();
  };
  $('options').replaceChildren(
    el('div', { class: 'row' }, el('h2', {}, 'Options'), el('button', { type: 'button', onclick: () => { $('options').hidden = true; } }, 'Close')),
    el('p', { class: 'soft' }, chat ? 'For this chat only.' : 'For the new chat.'),
    ...shown.filter(o => o.common && o.scope === 'request').map(draw),
    el('details', { open: !!open }, el('summary', {}, 'More options'), shown.filter(o => !o.common && o.scope === 'request').map(draw),
      el('h3', {}, 'Used when the model loads'), shown.filter(o => o.scope === 'load').map(draw)),
    el('div', { class: 'row' },
      el('button', { type: 'button', onclick: () => act(() => replace({})) }, 'Reset all'),
      el('button', { type: 'button', onclick: () => act(async () => { await call('defaults', { options: values }); state.defaults = { ...values }; say('New chats now start with these options.'); }) }, 'Use for new chats')));
}

/** Under a chat with images: says that the chosen model gets only the text. */
function showBlind() {
  const model = chosen();
  $('blind').hidden = !model || model.images || !chat?.messages.some(m => m.images.length);
  $('blind').textContent = $('blind').hidden ? '' : `${model.name} cannot see images. It gets only the text of this chat, not the images.`;
}

/** Everything that shows the model or the options of the open chat. */
function showSettings() {
  const model = chosen();
  $('model').replaceChildren(...state.models.filter(m => m.available || m.id === settings().model).map(m =>
    el('option', { value: m.id }, (m.uncensored ? `${m.title} Uncensored ${m.quant} ${m.kv}` : m.name) + (m.state === 'ready' ? '' : ` (${m.state === 'unloaded' ? 'loads first' : stateText(m).toLowerCase()})`))));
  $('model').value = model?.id ?? '';
  $('attach').hidden = !model?.images;
  if (model && !model.images && pictures.length) {
    pictures = [];
    showPictures();
    say(`${model.name} cannot see images. The page removed the images that you added.`);
  }
  showBlind();
  showSendButton();
  if (!$('options').hidden) act(showOptions);
}

// ---- the page

let timer, last = '', pressed = false;  // A new list under a pressed finger would lose the click.
for (const [event, now] of [['pointerdown', true], ['pointerup', false], ['pointercancel', false]]) addEventListener(event, () => { pressed = now; });

async function poll() {
  clearTimeout(timer);
  try {
    const next = await call('state'), now = JSON.stringify(next);
    if (!next.ok) say(next.message, true);
    else if (!state.ok || $('notice').textContent.startsWith('The site does not answer')) say('');
    const first = !last;
    if (next.ok || !state.models.length) state = next; else state = { ...state, ok: false, message: next.message };
    if (now !== last && !pressed) {
      last = now;
      showBar();
      if (first) draft.options = { ...state.defaults };
      if (!$('models').hidden) showModels();
      if (document.activeElement !== $('model') && !$('options').contains(document.activeElement)) showSettings();
    }
  } catch (e) {
    say(e.message, true);
  }
  const quick = !$('models').hidden || state.models.some(m => m.state === 'loading' || m.state === 'stopping');
  timer = setTimeout(poll, quick ? 2000 : 10000);
}

async function route() {
  $('side').classList.remove('open');
  $('options').hidden = true;
  const [page, id] = location.hash.slice(1).split('/');
  const models = page === 'models';
  for (const name of ['log', 'composer']) $(name).hidden = models;
  $('models').hidden = !models;
  if (models) {
    showModels();
    showChats().catch(() => {});
    return poll();
  }
  if ((id || null) !== (chat?.id || null) || !$('log').childElementCount) await open(id);
}

document.addEventListener('click', async e => {
  const text = e.target.dataset?.copy;
  if (text === undefined) return;
  const label = e.target.textContent;
  await act(() => navigator.clipboard.writeText(text));
  e.target.textContent = 'Copied';
  setTimeout(() => { e.target.textContent = label; }, 1500);
});
document.addEventListener('visibilitychange', async () => {  // The other device can have a newer state.
  if (document.hidden) return clearTimeout(timer);
  poll();
  showChats().catch(() => {});
  if (!chat || chat.busy || editing) return;
  const newer = await call('chats/' + chat.id).catch(() => null);
  if (newer && newer.id === chat?.id && newer.updated !== chat.updated) update(newer);
});
$('new').onclick = () => { if (location.hash.length > 1) location.hash = ''; else $('side').classList.remove('open'); $('text').focus(); };
$('search').oninput = () => act(showChats);
$('side-open').onclick = () => $('side').classList.add('open');
$('side-close').onclick = () => $('side').classList.remove('open');
$('models-open').onclick = () => { location.hash = '#models'; };
$('options-open').onclick = () => { $('options').hidden = !$('options').hidden; if (!$('options').hidden) act(showOptions); };
$('ask').onclick = e => { if (e.target === $('ask')) $('ask').close(); };
window.onhashchange = () => act(route);

await act(poll);
await act(route);
