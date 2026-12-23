// Markdown to DOM nodes. It never sets HTML from a string, so an answer cannot add a script or a request to the page.

const INLINE = new RegExp([
  /\\([\\`*_{}[\]()#+\-.!|~>])/,              // 1 escaped character
  /(`+)([\s\S]*?[^`])\2(?!`)/,                // 2, 3 code
  /\*\*(?!\s)([\s\S]+?)\*\*/,                 // 4 bold
  /\b__(?!\s)([\s\S]+?)__\b/,                 // 5 bold
  /\*(?![\s*])([^*\n]+?)\*/,                  // 6 italic
  /\b_(?![\s_])([^_\n]+?)_\b/,                // 7 italic
  /~~([^~]+?)~~/,                             // 8 struck
  /!?\[([^\]]*)\]\((\S+?)(?:\s+"[^"]*")?\)/,  // 9, 10 link. An image shows as a link.
  /(https?:\/\/[^\s<>()\]]+[^\s<>()\].,;:!?'"])/, // 11 bare link
].map(r => r.source).join('|'), 'g');

function node(tag, ...children) {
  const n = document.createElement(tag);
  n.append(...children);
  return n;
}

function link(label, href) {
  if (!/^(https?:|mailto:)/i.test(href)) return label;
  const a = node('a', label || href);
  a.href = href;
  a.target = '_blank';
  a.rel = 'noopener noreferrer';
  return a;
}

function inline(text) {
  const out = document.createDocumentFragment();
  let at = 0;
  for (const m of text.matchAll(INLINE)) {
    out.append(text.slice(at, m.index));
    at = m.index + m[0].length;
    if (m[1] !== undefined) out.append(m[1]);
    else if (m[3] !== undefined) out.append(node('code', m[3].trim() || m[3]));
    else if (m[4] ?? m[5]) out.append(node('strong', inline(m[4] ?? m[5])));
    else if (m[6] ?? m[7]) out.append(node('em', inline(m[6] ?? m[7])));
    else if (m[8]) out.append(node('s', inline(m[8])));
    else if (m[10]) out.append(link(m[9], m[10]));
    else out.append(link(m[11], m[11]));
  }
  out.append(text.slice(at));
  return out;
}

function codeBlock(text, language) {
  const copy = node('button', 'Copy code');
  copy.type = 'button';
  copy.dataset.copy = text;
  const box = node('div', node('div', node('span', language || 'code'), copy), node('pre', node('code', text)));
  box.className = 'code';
  return box;
}

const FENCE = /^(\s*)(`{3,}|~{3,})\s*([\w+#.-]*).*$/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const RULE = /^\s*([-*_])(\s*\1){2,}\s*$/;
const HEAD = /^(#{1,6})\s+(.*?)\s*#*$/;
const DIVIDER = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const cells = line => line.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'));

function list(lines, start) {
  const first = lines[start].match(ITEM), indent = first[1].length, ordered = /\d/.test(first[2]);
  const out = node(ordered ? 'ol' : 'ul');
  if (ordered) out.start = parseInt(first[2]);
  let i = start;
  while (i < lines.length) {
    const m = lines[i].match(ITEM);
    if (!m || m[1].length < indent || m[1].length > indent + 1 || /\d/.test(m[2]) !== ordered || RULE.test(lines[i])) break;
    const body = [m[3]], inner = m[0].length - m[3].length;
    for (i++; i < lines.length; i++) {
      const line = lines[i], deep = line.match(/^\s*/)[0].length;
      if (!line.trim()) {
        const next = lines.slice(i + 1).find(l => l.trim());
        if (!next || next.match(/^\s*/)[0].length <= indent && !ITEM.test(next)) break;
        body.push('');
      } else if (deep > indent + 1) body.push(line.slice(Math.min(deep, inner)));
      else if (ITEM.test(line) || !body.at(-1) || HEAD.test(line) || FENCE.test(line)) break;
      else body.push(line);
    }
    while (body.at(-1) === '') body.pop();
    out.append(node('li', blocks(body, !body.includes(''))));
    while (i < lines.length && !lines[i].trim() && ITEM.test(lines.slice(i).find(l => l.trim()) || '')) i++;
  }
  return [out, i];
}

function blocks(lines, tight) {
  const out = document.createDocumentFragment();
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    let m;
    if (!line.trim()) i++;
    else if (m = line.match(FENCE)) {
      const end = lines.findIndex((l, n) => n > i && l.trim().startsWith(m[2]) && !l.trim().replaceAll(m[2][0], ''));
      const body = lines.slice(i + 1, end < 0 ? undefined : end);  // The end is missing while the answer streams.
      out.append(codeBlock(body.map(l => l.startsWith(m[1]) ? l.slice(m[1].length) : l).join('\n'), m[3]));
      i = end < 0 ? lines.length : end + 1;
    } else if (m = line.match(HEAD)) {
      out.append(node('h' + Math.min(m[1].length + 1, 6), inline(m[2])));
      i++;
    } else if (RULE.test(line)) {
      out.append(node('hr'));
      i++;
    } else if (/^\s*>/.test(line)) {
      const body = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) body.push(lines[i++].replace(/^\s*> ?/, ''));
      out.append(node('blockquote', blocks(body)));
    } else if (ITEM.test(line)) {
      const [made, next] = list(lines, i);
      out.append(made);
      i = next;
    } else if (line.includes('|') && DIVIDER.test(lines[i + 1] || '') && lines[i + 1].includes('-')) {
      const table = node('table', node('thead', node('tr', ...cells(line).map(c => node('th', inline(c)))))), body = node('tbody');
      for (i += 2; i < lines.length && lines[i].includes('|'); i++) body.append(node('tr', ...cells(lines[i]).map(c => node('td', inline(c)))));
      table.append(body);
      const box = node('div', table);
      box.className = 'wide';
      out.append(box);
    } else {
      const body = [];
      do body.push(lines[i++]);
      while (i < lines.length && lines[i].trim() && ![FENCE, HEAD, RULE, ITEM, /^\s*>/].some(r => r.test(lines[i])));
      const content = document.createDocumentFragment();
      body.forEach((l, n) => content.append(inline(l.trim()), n < body.length - 1 ? node('br') : ''));
      out.append(tight ? content : node('p', content));
    }
  }
  return out;
}

export const markdown = text => blocks(text.replace(/\r\n?/g, '\n').replace(/\t/g, '    ').split('\n'));
