import { el, number } from './el.js';
import { blockText, board, cardsText, clock, patch, span, strip } from './machine.js';
import { markdown } from './markdown.js';

const $ = id => document.getElementById(id);
let state = { ok: true, models: [], machine: null, defaults: {}, computer: '' };
let chat = null;        // The open chat. null: a new one that is not on the server yet.
let draft = { model: null, options: {} };  // The settings of a new chat before its first message.
let pictures = [];      // Data URLs for the next message.
let live = null;        // The answer that is being written.
let editing = null;     // The id of the message that is being edited.

async function call(path, body, signal) {
  let answer;
  try {
    answer = await fetch('/api/' + path, !body ? { signal } : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
  } catch {
    throw new Error('The site does not answer. Check your connection and Tailscale.');
  }
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) throw Object.assign(new Error(data.error || 'The site had an error. Try again.'), { kind: data.kind, status: answer.status });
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
    say(state.ok ? '' : state.message);
    await work();
  } catch (e) {
    say(e.message, true);
  }
}

/** A question in a dialog. Gives null after Cancel, or else what `value` gives. Without `yes` it only shows something. */
function ask(title, content, yes, { bad = false, value = () => true } = {}) {
  return new Promise(done => {
    const form = el('form', { method: 'dialog' }, el('h2', { tabIndex: -1, autofocus: true }, title), content, el('div', { class: 'row' },
      el('button', { type: 'button', onclick: () => $('ask').close() }, yes ? 'Cancel' : 'Close'), yes && el('button', { class: bad ? 'bad' : 'main' }, yes)));
    let result = null;
    form.onsubmit = () => { result = value(); };
    $('ask').onclose = () => done(result);
    $('ask').replaceChildren(form);
    $('ask').showModal();
  });
}

const day = seconds => new Date(seconds * 1000).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
const SOURCES = { cards: ' on the cards', ram: ' in the computer’s memory', disk: ' on the disk' };
const STATES = { ready: 'Ready', loading: 'Loading', stopping: 'Unloading', unloaded: 'Not loaded' };
const stateText = m => m.progress?.waits_for_cards && m.state !== 'ready' ? 'Waits for cards' : STATES[m.state];
const modelOf = id => state.models.find(m => m.id === id) || state.models.find(m => m.aliases?.includes(id));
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
  if (cache.state === 'none' || c.model && cache.model !== (modelOf(c.model)?.id || c.model)) return `${at} · no cache, slower start`;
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
      localStorage.removeItem('unsent ' + c.id);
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
  $('text').value = localStorage.getItem(unsent()) || '';
  setTimeout(() => grow($('text')));
  document.title = chat ? chat.title : 'Local chat';
  $('title').textContent = chat ? chat.title : 'New chat';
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
  $('title').textContent = chat.title;
  showLog();
  $('log').scrollTop = $('log').scrollHeight;
  if (chat.busy) follow(chat.id);
  showSettings();
  showChats().catch(() => {});
  poll();
}

// ---- the conversation

function showLog() {
  const messages = chat?.messages || [];
  $('log').replaceChildren(...messages.map(m => m.role === 'user' ? userMessage(m) : answer(m)));
  showBlind();
  if (!messages.length) $('log').append(el('div', { class: 'home' }, el('h1', {}, 'What do you want to know?'), el('p', { id: 'ready' })));
  showReady();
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
        for (let whole; !whole;) {
          whole = await call('chats/' + id).catch(e => e);
          if (me !== follower) return;
          if (whole.id) chat = whole;
          else if (whole.status === 404) return location.hash = '#';  // Another page deleted it.
          else {
            whole = null;
            here.status.hidden = false;
            here.status.textContent = 'The answer is ready. The page gets it again in a moment.';
            began = 0;
            await new Promise(r => setTimeout(r, 1500));
            if (me !== follower) return;
          }
        }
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

/** A chat keeps its model. If the server does not have it now, the page asks before it takes another one. */
async function sameModel(model) {
  if (!chat?.model || modelOf(chat.model) || !state.ok) return true;
  return await ask(`Go on with ${menuName(model)}?`, el('p', {}, `This chat used ${chat.model}, and the model server does not offer it now.`), 'Go on');
}

async function send(text, images, parent) {
  if (!state.ok) throw new Error('Not sent. ' + state.message);
  if (!text.trim() && !images.length) return false;
  const model = chosen();
  if (!model) throw new Error(state.message || 'No model is available now. See Models.');
  if (!await sameModel(model) || !await mayLoad(model)) return false;
  let id = chat?.id;
  if (!id) id = (await call('chats', { model: model.id, options: draft.options })).id;
  else if (chat.model !== model.id) await call('chats/' + id, { model: model.id });
  update(await call(`chats/${id}/send`, { text, images, parent }));
  return true;
}

/** Another version of an answer. `how`: `less` thinking, or `go_on` from its thoughts. */
async function again(m, how = {}) {
  if (!state.ok) throw new Error(state.message);
  const model = chosen();
  if (!model) throw new Error('No model is available now. See Models.');
  if (!await sameModel(model) || !await mayLoad(model)) return;
  if (chat.model !== model.id) await call('chats/' + chat.id, { model: model.id });
  update(await call(`chats/${chat.id}/again`, { message: m.id, ...how }));
}

// ---- the composer

function grow(area) {
  area.style.height = 'auto';
  area.style.height = area.scrollHeight + 2 + 'px';
}

function showSendButton() {
  const off = !state.ok || lost;
  $('send').disabled = off;
  $('unsent').hidden = !off;
  $('unsent').textContent = !off ? '' : `${lost ? 'The site' : state.computer} does not answer, so you cannot send now. ` + ($('text').value.trim() ? 'Your text is not sent. It stays here on this device.' : 'A text that you write stays here on this device.');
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
  if (chat?.busy || $('send').disabled) return;
  act(async () => {
    const place = unsent();
    if (!await send($('text').value, pictures, chat?.messages.at(-1)?.id ?? null)) return;
    localStorage.removeItem(place);
    $('text').value = '';
    pictures = [];
    showPictures();
    grow($('text'));
  });
};
const unsent = () => 'unsent ' + (chat?.id || 'new');  // Where the browser keeps the text that is not sent, for each chat.
$('text').oninput = () => {
  grow($('text'));
  if ($('text').value) localStorage.setItem(unsent(), $('text').value); else localStorage.removeItem(unsent());
  if (!state.ok || lost) showSendButton();
};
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

// ---- the computer and its models

/** On the page of a new chat: can the chosen model answer now? */
function showReady() {
  const m = chosen();
  if (!$('ready')) return;
  const block = state.machine?.blocks.find(b => b.model === m?.id);
  $('ready').textContent = !state.ok || !last ? '' : !m ? 'No model is available now.' : m.state === 'ready' && block ? `${m.title} is ready on ${cardsText(block.cards)}.`
    : m.state === 'loading' ? `${m.title} loads now.` : `${m.title} is not loaded. ` + (state.machine?.blocks.some(b => b.kind === 'model' || b.kind === 'free' && b.cards.length > 1) ? 'It loads when you send the first message.' : 'All cards are in other use now, so your first message waits for them.');
}

const row = (name, ...content) => el('li', {}, el('span', { class: 'what' }, name), ...content);

/** What the computer does, in words: the answers, the queue, and who holds cards. */
function activity(c) {
  const others = c.blocks.map((b, i) => [b, i]).filter(([b]) => b.kind !== 'model' && b.kind !== 'free');
  const who = r => r.name ? el('a', { href: '#chat/' + r.chat }, r.name) : r.agent ? 'An agent' : r.kind === 'load' ? 'A load' : 'A chat';
  const some = c.queue.slice(0, 5), more = c.queue.length - some.length;
  return [
    c.active.length ? el('section', {}, el('h3', {}, 'Answers now'), el('ul', {}, c.active.slice(0, 5).map(r => row(who(r), el('span', {}, r.title), el('span', { class: 'num' }, span(r.seconds)))),
      c.active.length > 5 && row(`${c.active.length - 5} more`))) : null,
    c.queue.length ? el('section', {}, el('h3', {}, 'Queue'), el('ul', {}, some.map(r => row(who(r), el('span', {}, r.title), el('span', { class: 'num' }, `waits ${span(r.seconds || 0)}`))), more > 0 && row(`${more} more`))) : null,
    others.length ? el('section', {}, el('h3', {}, 'Cards in other use'), el('ul', {}, others.map(([b, i]) => el('li', { class: 'other' }, el('span', { class: 'what' }, b.title),
      el('span', {}, [cardsText(b.cards), blockText(b).replace(/^./, c => c.toLowerCase()), b.who].filter(Boolean).join(', ')),
      el('button', { type: 'button', class: 'plain', 'data-block': String(i), ariaLabel: `${mayTake(b) ? 'Take back' : 'Details of'} ${b.title}` }, mayTake(b) ? 'Take back' : 'Details'))))) : null,
    c.waiting_holds.length ? el('section', {}, el('h3', {}, 'Waits for cards'), el('ul', {}, c.waiting_holds.map(h => row(h.title, el('span', {}, h.cards.length ? cardsText(h.cards) : `${h.count} cards`), el('span', { class: 'num' }, h.ready ? `from ${clock(h.ready)}` : ''))))) : null,
  ];
}

let lost = false;

function summary(brief = false) {
  if (lost) return state.answered ? `Picture of ${clock(state.answered)}` : '';
  const c = state.machine;
  if (brief && !state.ok) return state.answered ? `Last answer ${clock(state.answered)}` : 'No answer now';
  if (brief && c?.queue.length) return `${c.running} now, ${c.queue.length} wait`;
  if (!state.ok) return state.answered ? `No answer since ${day(state.answered)}, ${clock(state.answered)}` : 'No answer now';
  if (!c) return '';
  const parts = [c.running ? `${c.running} ${c.running === 1 ? 'answer' : 'answers'} now` : 'No answers now'];
  if (c.queue.length) parts.push(`${c.queue.length} in the queue`);
  return parts.join(', ');
}

const online = () => el('span', { class: 'online' + (state.ok && !lost && last ? '' : ' off') }, !last && !lost ? 'Connecting' : lost ? 'Not connected' : state.ok ? 'Online' : 'Offline');
const computer = () => el('div', { class: 'computer' },
  el('div', { class: 'who' }, el('h2', {}, state.computer), online(), el('p', {}, summary())),
  board(state.machine, state.ok), state.ok && state.machine ? activity(state.machine) : null);

function showComputer() {
  const page = !$('models').hidden;
  patch($('panel').firstElementChild, computer());
  patch($('strip').firstElementChild, el('span', { class: 'mini' }, el('span', { class: 'who' }, el('b', {}, state.computer), online(), el('span', { class: 'sum' }, summary(true))), strip(state.machine, state.ok)));
  $('strip').ariaLabel = `${state.computer}: ${online().textContent}. ${summary()}. Open the picture.`;
  $('strip').hidden = page;
  $('panel-models').textContent = page ? 'Back to the chat' : 'Load a model';
  $('title').textContent = page ? 'Models' : chat ? chat.title : 'New chat';
  $('options-open').hidden = page;
  $('back').hidden = !page;
  $('panel-models').hidden = !state.ok && !page;
  document.querySelector('main').classList.toggle('start', !page && !chat);
}

const stat = (name, value, unit) => el('div', { class: 'stat' + (value === null || value === undefined ? ' none' : '') }, el('dt', {}, name), el('dd', {}, value ?? '–', unit && value !== null && value !== undefined ? el('small', {}, ' ' + unit) : null));

function variant(m) {
  const waits = m.progress?.waits_for_cards, colour = { ready: 'good', loading: 'wait', stopping: 'wait' }[m.state] || 'soft';
  const button = (act, label, more = {}) => el('button', { type: 'button', 'data-act': act, 'data-model': m.id, ariaLabel: `${label} ${m.name}`, ...more }, label);
  return el('div', { class: 'variant ' + m.state },
    el('div', { class: 'name' }, el('b', {}, `${m.quant} ${m.kv}`),
      el('small', { class: colour }, m.available ? stateText(m) + (m.cards.length ? ` on ${cardsText(m.cards)}` : '') : m.why),
      m.unload_in_s !== null && el('small', {}, `Unloads in ${Math.max(1, Math.round(m.unload_in_s / 60))} min without a request`),
      m.waiting > 0 && el('small', {}, m.waiting === 1 ? '1 request waits' : `${m.waiting} requests wait`),
      m.error && el('small', { class: 'bad' }, `The last load failed: ${m.error}`),
      m.progress && el('small', {}, waits ? `${m.state === 'ready' ? 'One more copy waits for cards. ' : ''}${m.progress.text}` : `${m.progress.text}. ${progressText(m.progress)}`),
      m.progress && !waits && m.progress.percent !== null && el('progress', { max: 100, value: m.progress.percent })),
    el('dl', {}, stat('Normal chat', m.chat_speed && number(m.chat_speed), 'tokens/s'), stat('Speed test', m.speed && number(m.speed), 'tokens/s'),
      stat('Long chats at once', m.long_chats && number(m.long_chats.count), m.long_chats && `of ${number(m.long_chats.tokens_each / 1000)}K`), stat('KLD', m.kld === null ? null : String(m.kld))),
    el('div', { class: 'act' }, waits && button('cancel', 'Cancel'),
      waits && m.state !== 'ready' ? null : m.state === 'unloaded' ? button('load', 'Load', { class: 'main', disabled: !m.available }) : button('unload', 'Unload', { disabled: m.state === 'stopping' })));
}

function showModels() {
  const families = new Map();
  for (const m of state.ok ? state.models : []) families.set(m.root, [...families.get(m.root) || [], m]);
  const list = [...families.values()].sort((a, b) => b.some(m => m.state !== 'unloaded') - a.some(m => m.state !== 'unloaded'));
  const page = el('div', {}, el('div', { class: 'only-narrow' }, computer()),
    !state.ok ? el('p', {}, 'The list of models comes from the model server, and it does not answer now.') : null,
    ...list.map(family => el('section', { class: 'family' },
      el('h2', {}, family[0].title, family[0].uncensored && el('span', { class: 'mark' }, 'Uncensored')),
      el('p', { class: 'soft' }, `${family[0].cards_needed === 8 ? 'All 8 cards' : `${family[0].cards_needed} cards`}, ${number(Math.max(...family.map(m => m.context || 0)))} tokens of context`),
      ...family.map(variant))),
    state.ok ? el('div', { class: 'notes soft' }, el('p', {}, 'Normal chat: about the speed that you see with everyday questions. Speed test: one chat with code and technical tasks.'),
      el('p', {}, 'Long chats at once: this many long chats can answer at the same time. More chats wait in the queue.'),
      el('p', {}, 'KLD: the difference from the original model. Lower is better, and 0 is equal.')) : null);
  if ($('models').firstElementChild) patch($('models').firstElementChild, page); else $('models').append(page);
}

const fact = (name, value) => value === null || value === undefined || value === '' ? null : [el('dt', {}, name), el('dd', {}, value)];

const mayTake = b => state.machine.take_back && b.hold && b.state === 'held' && !b.taken;

/** A press on a block of the picture: what it is, and what can be done with it. */
async function openBlock(b) {
  const cards = b.cards.map(n => state.machine.cards.find(c => c.n === n)), on = cardsText(b.cards);
  const each = (value, at, unit) => cards.filter(c => c[value] !== null).map(c => `${cards.length > 1 ? `Card ${c.n}: ` : ''}${number(c[value], 1)} ${unit}${c[at] ? ` at ${clock(c[at])}` : ''}`).join('\n');
  const measured = [fact('Memory', each('used', 'used_at', 'GB')), fact('Power', each('watts', 'watts_at', 'W')), fact('Temperature', each('temp', 'temp_at', '°C')), fact('Warning', [...new Set(cards.map(c => c.warning).filter(Boolean))].join(' '))];
  const facts = (...list) => el('dl', { class: 'facts' }, [...list, ...measured].flat());
  if (b.kind === 'free') return loadOn(b);
  if (b.kind === 'model') {
    const m = modelOf(b.model);
    let chatWith = false;
    const go = el('button', { type: 'button', onclick: () => { chatWith = true; $('ask').close(); } }, 'New chat with it');
    if (await ask(b.title, el('div', {}, facts(fact('Format', b.text), fact('Runs on', on), fact('Does', blockText(b) + (b.agents ? `, ${b.agents} for agents` : '')), fact('Speed now', b.speed && `${number(b.speed)} tokens/s`),
      fact('Unloads', b.unload_in_s && `in ${Math.max(1, Math.round(b.unload_in_s / 60))} min without a request`)), go), 'Unload')) return unload(m);
    if (chatWith) {
      await openNew();
      draft.model = m.id;
      showSettings();
      $('text').focus();
    }
    return;
  }
  const canTake = mayTake(b);
  if (!await ask(b.title, facts(fact('Runs on', on), fact('State', blockText(b)), fact('Who', b.who), fact('Note', b.kind === 'reserved' && b.note !== b.title ? b.note : null), fact('Must give back', b.handoff && `at ${clock(b.handoff)}`)), canTake ? 'Take the cards back' : null)) return;
  if (!await ask(`Take ${on} back from “${b.title}”?`, el('p', {}, 'Its program gets 60 seconds to stop. If it does not stop, the cards stay in use, and the picture shows it.'), 'Take back', { bad: true })) return;
  const { release_by } = await call('holds/take-back', { hold: b.hold });
  say(release_by ? `${b.title} must give ${on} back by ${clock(release_by)}.` : `${b.title} must give ${on} back now.`);
  await poll();
}

async function openNew() {
  history.replaceState(null, '', '#');
  await route();
}

/** Free cards: choose a model for them. */
async function loadOn(b) {
  if (b.cards.length < 2) return ask(`Card ${b.cards[0]} is free`, el('p', {}, 'A model needs both cards of a pair, and the other card is in use.'));
  const models = state.models.filter(m => m.available && m.cards_needed === 2);
  if (!models.length) throw new Error('No model is available for these cards.');
  const select = el('select', { ariaLabel: 'Model' }, models.map(m => el('option', { value: m.id }, menuName(m) + (m.state === 'ready' ? ' (one more copy)' : ''))));
  const id = await ask(`Load a model on ${cardsText(b.cards)}`, select, 'Next', { value: () => select.value });
  if (id) await load(modelOf(id), { slot: b.slot });
}

function progressText(p) {
  if (!p || p.percent === null) return '';
  return `${Math.round(p.percent)} %` + (p.left_s ? `, about ${Math.round(p.left_s)} seconds left` : '');
}

async function load(m, preset = {}) {
  const values = { ...await loadOptions(m), ...preset }, fields = await loadFields(m), text = el('p');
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

const menuName = m => m.uncensored ? `${m.title} Uncensored ${m.quant} ${m.kv}` : m.name;

/** Everything that shows the model or the options of the open chat. */
function showSettings() {
  const model = chosen();
  $('model').replaceChildren(...state.models.filter(m => m.available || m.id === settings().model).map(m =>
    el('option', { value: m.id }, menuName(m) + (m.state === 'ready' ? '' : ` (${m.state === 'unloaded' ? 'loads first' : stateText(m).toLowerCase()})`))));
  $('model').value = model?.id ?? '';
  $('model').hidden = !$('model').options.length;
  $('attach').hidden = !model?.images;
  if (model && !model.images && pictures.length) {
    pictures = [];
    showPictures();
    say(`${model.name} cannot see images. The page removed the images that you added.`);
  }
  showBlind();
  showReady();
  showSendButton();
  if (!$('options').hidden) act(showOptions);
}

// ---- the page

let timer, last = '', pressed = false;  // A new list under a pressed finger would lose the click.
for (const [event, now] of [['pointerdown', true], ['pointerup', false], ['pointercancel', false]]) addEventListener(event, () => { pressed = now; });

/** Without a connection to the site, the picture is old: it says so, and nothing in it moves. */
function lose(now) {
  if (now === lost) return;
  lost = now;
  document.body.classList.toggle('lost', lost);
  showComputer();
  showSendButton();
}

/** Reads the state each 2 seconds, as soon as the server can have a new one. */
async function poll() {
  clearTimeout(timer);
  let wait = 3;
  try {
    const { age, answered, ...next } = await call('state', null, AbortSignal.timeout(8000)), now = JSON.stringify(next);
    if (next.ok) wait = Math.max(.3, 2.1 - age);
    next.answered = answered;
    if (!next.ok) say(next.message);
    else if (!state.ok || $('notice').textContent.startsWith('The site does not answer')) say('');
    lose(false);
    const first = !last;
    if (next.ok || !state.models.length) state = next; else state = { ...state, ok: false, message: next.message };
    if (now !== last && !pressed) {
      last = now;
      showComputer();
      showSendButton();
      if (first) draft.options = { ...state.defaults };
      if (!$('models').hidden) showModels();
      if (document.activeElement !== $('model') && !$('options').contains(document.activeElement)) showSettings();
    }
  } catch (e) {
    say(e.message, true);
    lose(true);
  }
  clearTimeout(timer);  // A second call can run at the same moment.
  if (!document.hidden) timer = setTimeout(poll, wait * 1000);
}

async function route() {
  $('side').classList.remove('open');
  $('options').hidden = true;
  const [page, id] = location.hash.slice(1).split('/');
  const models = page === 'models';
  for (const name of ['log', 'composer']) $(name).hidden = models;
  $('models').hidden = !models;
  showComputer();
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
const toChat = () => { location.hash = chat ? '#chat/' + chat.id : ''; };
$('back').onclick = toChat;
$('strip').onclick = () => { location.hash = '#models'; };
$('panel-models').onclick = () => { if ($('models').hidden) location.hash = '#models'; else toChat(); };
document.addEventListener('click', e => {  // The picture and the list change under the finger, so their buttons have no functions of their own.
  const button = e.target.closest('[data-block], [data-act]');
  if (!button || button.disabled) return;
  if (button.dataset.block) return act(() => openBlock(state.machine.blocks[button.dataset.block]));
  act(() => ({ load, unload, cancel: cancelLoad })[button.dataset.act](modelOf(button.dataset.model)));
});
$('options-open').onclick = () => { $('options').hidden = !$('options').hidden; if (!$('options').hidden) act(showOptions); };
$('ask').onclick = e => { if (e.target === $('ask')) $('ask').close(); };
window.onhashchange = () => act(route);

await Promise.all([act(route), act(poll)]);  // The chats do not wait for the computer.
