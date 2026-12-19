// ---------- Page elements ----------
const app = document.querySelector('.app');
const chat = document.getElementById('chat');
const messages = document.getElementById('messages');
const welcome = document.getElementById('welcome');
const form = document.getElementById('chatForm');
const question = document.getElementById('question');
const sendBtn = document.getElementById('sendBtn');
const trace = document.getElementById('trace');
const sourceUsed = document.getElementById('sourceUsed');
const responseTime = document.getElementById('responseTime');
const toggleTraceBtn = document.getElementById('toggleTrace');
const sidebar = document.getElementById('sidebar');
const sidebarBackdrop = document.getElementById('sidebarBackdrop');
const toast = document.getElementById('toast');

const BOT_ICON = '<svg viewBox="0 0 24 24"><path d="M4 5h16v11H10l-5 4v-4H4z"/></svg>';
const COPY_ICON = '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h8"/></svg>';

// Label and colour for each answer source
const SOURCES = {
  private_kb: { label: 'Company knowledge base', css: 'badge-kb' },
  private_kb_partial: { label: 'Company knowledge base (partial)', css: 'badge-weak' },
  web_search: { label: 'Web search', css: 'badge-web' },
  direct: { label: 'Direct reply', css: 'badge-direct' },
  blocked: { label: 'Blocked by safety check', css: 'badge-blocked' },
  insufficient_evidence: { label: 'Not enough evidence', css: 'badge-weak' },
};

let busy = false;

// ---------- Small helpers ----------
function escapeHtml(s = '') {
  return String(s).replace(/[&<>'"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[c]));
}

function scrollToBottom() {
  chat.scrollTop = chat.scrollHeight;
}

function showToast(text) {
  toast.textContent = text;
  toast.hidden = false;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => { toast.hidden = true; }, 2600);
}

// ---------- Turn the LLM's Markdown into safe HTML ----------
// Text is escaped first, so HTML inside an answer is never run.
function inlineMarkdown(text) {
  const codes = [];
  text = text.replace(/`([^`]+)`/g, (_, c) => { codes.push(c); return `\u0001${codes.length - 1}\u0001`; });

  text = text
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*\w])\*(?!\s)([^*]+?)\*(?!\w)/g, '$1<em>$2</em>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
    .replace(/(?:\[|【)([SWB]\d+)(?:\]|】)/g, '<span class="cite">$1</span>');

  return text.replace(/\u0001(\d+)\u0001/g, (_, i) => `<code>${codes[i]}</code>`);
}

function tableCells(line) {
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());
}

function renderTable(lines) {
  const rows = lines.map(tableCells).filter(cells => !cells.every(c => /^:?-{2,}:?$/.test(c)));
  if (!rows.length) return '';
  const head = rows[0].map(c => `<th>${inlineMarkdown(c)}</th>`).join('');
  const body = rows.slice(1).map(r => `<tr>${r.map(c => `<td>${inlineMarkdown(c)}</td>`).join('')}</tr>`).join('');
  return `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function renderList(items) {
  let html = '';
  const stack = [];
  items.forEach(item => {
    while (stack.length && item.indent < stack[stack.length - 1].indent) {
      html += `</li></${stack.pop().tag}>`;
    }
    const top = stack[stack.length - 1];
    if (!top || item.indent > top.indent) {
      const tag = item.number ? 'ol' : 'ul';
      const start = item.number && item.number !== 1 ? ` start="${item.number}"` : '';
      stack.push({ indent: item.indent, tag });
      html += `<${tag}${start}><li>${inlineMarkdown(item.text)}`;
    } else {
      html += `</li><li>${inlineMarkdown(item.text)}`;
    }
  });
  while (stack.length) html += `</li></${stack.pop().tag}>`;
  return html;
}

function renderMarkdown(source = '') {
  const blocks = [];
  source = source.replace(/```[\w-]*\n?([\s\S]*?)```/g, (_, code) => {
    blocks.push(code.replace(/\n$/, ''));
    return `\n\u0002${blocks.length - 1}\u0002\n`;
  });

  const lines = escapeHtml(source).split('\n');
  const listRe = /^(\s*)([-*•]|\d+[.)])\s+(.*)$/;
  let html = '';
  let paragraph = [];
  let i = 0;

  const flush = () => {
    if (paragraph.length) html += `<p>${paragraph.map(inlineMarkdown).join('<br>')}</p>`;
    paragraph = [];
  };

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    let match;

    if (!trimmed) { flush(); i++; continue; }

    if ((match = trimmed.match(/^\u0002(\d+)\u0002$/))) {
      flush();
      html += `<pre><code>${escapeHtml(blocks[match[1]])}</code></pre>`;
      i++;
    } else if ((match = trimmed.match(/^(#{1,6})\s+(.*)$/))) {
      flush();
      const tag = match[1].length <= 2 ? 'h3' : 'h4';
      html += `<${tag}>${inlineMarkdown(match[2])}</${tag}>`;
      i++;
    } else if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      flush();
      html += '<hr>';
      i++;
    } else if (trimmed.startsWith('|')) {
      flush();
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) rows.push(lines[i++]);
      html += renderTable(rows);
    } else if (trimmed.startsWith('&gt;')) {
      flush();
      const quote = [];
      while (i < lines.length && lines[i].trim().startsWith('&gt;')) quote.push(lines[i++].trim().replace(/^&gt;\s?/, ''));
      html += `<blockquote>${quote.map(inlineMarkdown).join('<br>')}</blockquote>`;
    } else if (listRe.test(line)) {
      flush();
      const items = [];
      while (i < lines.length) {
        const current = lines[i];
        const item = current.match(listRe);
        if (item) {
          const number = /\d/.test(item[2]) ? parseInt(item[2], 10) : 0;
          items.push({ indent: item[1].length, number, text: item[3] });
          i++;
        } else if (current.trim() && /^\s+/.test(current) && items.length) {
          items[items.length - 1].text += '<br>' + current.trim();
          i++;
        } else if (!current.trim()) {
          // A blank line inside a list: keep the list going if it continues
          let next = i + 1;
          while (next < lines.length && !lines[next].trim()) next++;
          if (next < lines.length && (listRe.test(lines[next]) || /^\s+\S/.test(lines[next]))) i = next;
          else break;
        } else {
          break;
        }
      }
      html += renderList(items);
    } else {
      paragraph.push(trimmed);
      i++;
    }
  }
  flush();
  return html;
}

// ---------- Messages ----------
function hideWelcome() {
  welcome.hidden = true;
}

function addUserMessage(text) {
  hideWelcome();
  const row = document.createElement('div');
  row.className = 'msg msg-user';
  row.innerHTML = `<div class="bubble">${escapeHtml(text)}</div>`;
  messages.appendChild(row);
  scrollToBottom();
}

function addTypingMessage() {
  const row = document.createElement('div');
  row.className = 'msg msg-bot';
  row.innerHTML = `
    <div class="avatar">${BOT_ICON}</div>
    <div class="content"><div class="typing"><span class="typing-dots"><i></i><i></i><i></i></span>Thinking…</div></div>`;
  messages.appendChild(row);
  scrollToBottom();
  return row;
}

function renderSources(citations = []) {
  if (!citations.length) return '';
  const chips = citations.map(c => {
    const parts = String(c.title || '').match(/^\[(\w+)\]\s*(.*)$/);
    const id = parts ? parts[1] : '';
    const name = parts ? parts[2] : c.title;
    const inner = `${id ? `<b>${escapeHtml(id)}</b>` : ''}<span>${escapeHtml(name)}</span>`;
    return c.url
      ? `<a class="source-chip" href="${escapeHtml(c.url)}" target="_blank" rel="noopener" title="${escapeHtml(c.url)}">${inner}</a>`
      : `<div class="source-chip" title="${escapeHtml(name)}">${inner}</div>`;
  }).join('');
  return `<div class="sources"><div class="sources-title">Sources</div><div class="source-list">${chips}</div></div>`;
}

// Show the exact text the agent retrieved, so each answer can be checked
function renderEvidence(evidence = []) {
  if (!evidence.length) return '';
  const cards = evidence.map(item => {
    const name = item.title || item.source;
    const kind = item.type === 'web' ? 'Web' : 'Knowledge base';
    return `
      <div class="evidence-card">
        <div class="evidence-head">
          <b>${escapeHtml(item.id)}</b>
          <span class="evidence-name" title="${escapeHtml(item.source)}">${escapeHtml(name)}</span>
          <span class="evidence-score">${kind} · score ${Number(item.score).toFixed(2)}</span>
        </div>
        <div class="evidence-query">Search query: ${escapeHtml(item.query)}</div>
        <pre class="evidence-text">${escapeHtml(item.text.trim())}</pre>
      </div>`;
  }).join('');
  return `<details class="evidence"><summary>Retrieved evidence (${evidence.length})</summary>${cards}</details>`;
}

function fillBotMessage(row, data, seconds) {
  const source = SOURCES[data.source_used] || { label: data.source_used, css: 'badge-direct' };
  const content = row.querySelector('.content');
  content.innerHTML = `
    <div class="answer">${renderMarkdown(data.answer)}</div>
    ${renderSources(data.citations)}
    ${renderEvidence(data.evidence)}
    <div class="meta">
      <span class="badge ${source.css}">${escapeHtml(source.label)}</span>
      <span class="meta-time">${seconds.toFixed(1)}s</span>
      <button class="copy-btn" type="button">${COPY_ICON}Copy</button>
    </div>`;
  content.querySelector('.copy-btn').addEventListener('click', () => copyText(data.answer));
  scrollToBottom();
}

function fillErrorMessage(row, text) {
  row.querySelector('.content').innerHTML = `<div class="error-box">${escapeHtml(text)}</div>`;
  scrollToBottom();
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const box = document.createElement('textarea');
    box.value = text;
    document.body.appendChild(box);
    box.select();
    document.execCommand('copy');
    box.remove();
  }
  showToast('Answer copied');
}

// ---------- Agent trace panel ----------
function stepStatus(text) {
  const t = text.toUpperCase();
  if (/BLOCKED|INSUFFICIENT|FAILED|EMPTY/.test(t)) return 'bad';
  if (/WEAK|PARTIAL|REWRITE|MASKED|FALLBACK/.test(t)) return 'warn';
  if (/GOOD|SAFE|PASSED|ANSWER GENERATION|DIRECT RESPONSE/.test(t)) return 'ok';
  return 'info';
}

function renderTrace(items = [], emptyText = 'Ask a question to see the steps.') {
  if (!items.length) {
    trace.innerHTML = `<li class="timeline-empty">${escapeHtml(emptyText)}</li>`;
    return;
  }
  trace.innerHTML = items.map((item, index) => {
    const [name, ...rest] = String(item).split('→');
    const value = rest.join('→').trim();
    return `
      <li class="${stepStatus(item)}" style="animation-delay:${index * 60}ms">
        <span class="marker"></span>
        <div class="step-name">${escapeHtml(name.trim())}</div>
        ${value ? `<div class="step-value">${escapeHtml(value)}</div>` : ''}
      </li>`;
  }).join('');
}

function setTraceVisible(visible) {
  app.classList.toggle('trace-hidden', !visible);
  toggleTraceBtn.setAttribute('aria-pressed', String(visible));
}

// ---------- Ask the agent ----------
async function askAgent(text) {
  if (busy || !text) return;
  busy = true;
  updateSendButton();

  addUserMessage(text);
  question.value = '';
  autoResize();

  const row = addTypingMessage();
  renderTrace([], 'Running the LangGraph workflow…');
  sourceUsed.textContent = 'Running…';
  responseTime.textContent = '—';
  const started = performance.now();

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: text }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = Array.isArray(data.detail) ? 'Please enter a longer question.' : data.detail;
      throw new Error(detail || `Request failed (${res.status})`);
    }

    const seconds = (performance.now() - started) / 1000;
    fillBotMessage(row, data, seconds);
    renderTrace(data.trace || []);
    sourceUsed.textContent = (SOURCES[data.source_used] || { label: data.source_used }).label;
    responseTime.textContent = `${seconds.toFixed(1)} s`;
  } catch (err) {
    fillErrorMessage(row, `Sorry, something went wrong. ${err.message}`);
    renderTrace(['Request failed'], '');
    sourceUsed.textContent = 'Error';
  } finally {
    busy = false;
    updateSendButton();
    question.focus();
  }
}

function newChat() {
  messages.innerHTML = '';
  welcome.hidden = false;
  renderTrace([]);
  sourceUsed.textContent = '—';
  responseTime.textContent = '—';
  closeSidebar();
  question.focus();
}

// ---------- Message box ----------
function autoResize() {
  question.style.height = 'auto';
  question.style.height = Math.min(question.scrollHeight, 180) + 'px';
}

function updateSendButton() {
  sendBtn.disabled = busy || question.value.trim().length < 2;
}

question.addEventListener('input', () => { autoResize(); updateSendButton(); });

question.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!sendBtn.disabled) askAgent(question.value.trim());
  }
});

form.addEventListener('submit', e => {
  e.preventDefault();
  if (!sendBtn.disabled) askAgent(question.value.trim());
});

document.querySelectorAll('.suggestion').forEach(btn => {
  btn.addEventListener('click', () => askAgent(btn.dataset.question));
});

document.getElementById('newChat').addEventListener('click', newChat);

// ---------- Panels ----------
toggleTraceBtn.addEventListener('click', () => setTraceVisible(app.classList.contains('trace-hidden')));
document.getElementById('closeTrace').addEventListener('click', () => setTraceVisible(false));

function openSidebar() { sidebar.classList.add('open'); sidebarBackdrop.hidden = false; }
function closeSidebar() { sidebar.classList.remove('open'); sidebarBackdrop.hidden = true; }

document.getElementById('openSidebar').addEventListener('click', openSidebar);
sidebarBackdrop.addEventListener('click', closeSidebar);

// The trace panel starts closed on smaller screens
setTraceVisible(window.innerWidth > 1180);

// ---------- Server status ----------
async function checkHealth() {
  const dot = document.getElementById('statusDot');
  const label = document.getElementById('statusText');
  try {
    const res = await fetch('/api/health');
    if (!res.ok) throw new Error();
    dot.className = 'dot online';
    label.textContent = 'Online';
  } catch {
    dot.className = 'dot offline';
    label.textContent = 'Offline';
  }
}

checkHealth();
setInterval(checkHealth, 30000);

// ---------- Upload dialog ----------
const modal = document.getElementById('uploadModal');
const fileInput = document.getElementById('fileInput');
const fileLabel = document.getElementById('fileLabel');
const dropZone = document.getElementById('dropZone');
const adminKey = document.getElementById('adminKey');
const uploadBtn = document.getElementById('uploadBtn');
const uploadStatus = document.getElementById('uploadStatus');

function setUploadStatus(text, type = '') {
  uploadStatus.textContent = text;
  uploadStatus.className = `upload-status ${type}`;
}

function showFileName() {
  const file = fileInput.files[0];
  fileLabel.textContent = file ? `${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)` : 'Drop a file here or click to choose';
}

function openUpload() {
  modal.hidden = false;
  setUploadStatus('');
  closeSidebar();
  adminKey.focus();
}

function closeUpload() {
  modal.hidden = true;
}

document.getElementById('openUpload').addEventListener('click', openUpload);
document.getElementById('closeUpload').addEventListener('click', closeUpload);
document.getElementById('cancelUpload').addEventListener('click', closeUpload);
modal.addEventListener('click', e => { if (e.target === modal) closeUpload(); });

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') { closeUpload(); closeSidebar(); }
});

fileInput.addEventListener('change', showFileName);

['dragenter', 'dragover'].forEach(name => dropZone.addEventListener(name, e => {
  e.preventDefault();
  dropZone.classList.add('dragging');
}));

['dragleave', 'drop'].forEach(name => dropZone.addEventListener(name, e => {
  e.preventDefault();
  dropZone.classList.remove('dragging');
}));

dropZone.addEventListener('drop', e => {
  if (e.dataTransfer.files.length) {
    fileInput.files = e.dataTransfer.files;
    showFileName();
  }
});

uploadBtn.addEventListener('click', async () => {
  const file = fileInput.files[0];
  if (!file) { setUploadStatus('Please choose a file first.', 'error'); return; }
  if (!adminKey.value) { setUploadStatus('Please enter the admin API key.', 'error'); return; }

  uploadBtn.disabled = true;
  setUploadStatus('Reading and indexing the document… This can take a moment.', 'loading');

  const body = new FormData();
  body.append('file', file);

  try {
    const res = await fetch('/api/ingest', { method: 'POST', headers: { 'X-Admin-Key': adminKey.value }, body });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || 'Upload failed');

    setUploadStatus(`Added ${data.file}: ${data.chunks} chunks are now searchable.`, 'success');
    showToast(`${data.file} added to the knowledge base`);
    fileInput.value = '';
    showFileName();
  } catch (err) {
    setUploadStatus(err.message, 'error');
  } finally {
    uploadBtn.disabled = false;
  }
});

question.focus();
