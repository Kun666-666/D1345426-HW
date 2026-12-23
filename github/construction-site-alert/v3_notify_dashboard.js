'use strict';
const el = id => document.getElementById(id);
let audioContext;
let soundEnabled = false;
let pageBefore;
let newestSeen;
let displayVersion = 0;
let inFlight = false;
let needsRefresh = false;
let lastReminder = 0;
let displayedRows = [];
let desktopEnabled = false;
const locale = new Intl.DateTimeFormat('zh-TW', {dateStyle:'short', timeStyle:'medium'});
const localTime = iso => locale.format(new Date(iso));
const labels = {
  learned_rule4:'危險人員辨識', image_proximity:'挖土機接近區', relation_risk:'人機危險關係',
  configured_zone:'自訂禁入區', distance:'人員進入機具距離範圍',
  model_alert:'模型告警', image_radius:'影像半徑告警', ground_radius:'地面半徑告警'
};

function chime() {
  if (!audioContext || audioContext.state !== 'running') return;
  const start = audioContext.currentTime;
  for (const [offset, hz] of [[0,587],[0.20,784]]) {
    const osc = audioContext.createOscillator();
    const gain = audioContext.createGain();
    osc.frequency.value = hz;
    gain.gain.setValueAtTime(0.001, start + offset);
    gain.gain.exponentialRampToValueAtTime(0.12, start + offset + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, start + offset + 0.16);
    osc.connect(gain); gain.connect(audioContext.destination);
    osc.start(start + offset); osc.stop(start + offset + 0.17);
  }
}

function remind(pending) {
  if (soundEnabled) chime();
  if (desktopEnabled && Notification.permission === 'granted') {
    const notice = new Notification('工地告警待確認', {
      body: pending + ' 件事件等待處理，請開啟值班台。',
      tag: 'construction-pending'
    });
    notice.onclick = () => { window.focus(); notice.close(); };
  }
  lastReminder = Date.now();
}

el('desktop').onclick = async () => {
  if (!('Notification' in window)) {
    el('msg').textContent = '此瀏覽器未支援桌面通知，可使用畫面與提示音。';
    return;
  }
  if (desktopEnabled) {
    desktopEnabled = false;
    el('desktop').textContent = '啟用桌面通知';
    return;
  }
  try {
    desktopEnabled = await Notification.requestPermission() === 'granted';
    el('desktop').textContent = desktopEnabled ? '關閉桌面通知' : '桌面通知權限未開啟';
    if (desktopEnabled) lastReminder = 0;
  } catch {
    el('msg').textContent = '桌面通知無法開啟，請查看瀏覽器權限設定。';
  }
};

el('export').onclick = () => {
  const fields = ['id','source_id','category','message','first_seen','first_second','samples','acknowledged_at'];
  const quote = value => {
    let text = String(value ?? '');
    if (/^[=+@\-\t\r]/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"', '""') + '"';
  };
  const content = [fields, ...displayedRows.map(row => fields.map(f => row[f]))]
    .map(row => row.map(quote).join(',')).join('\r\n');
  const url = URL.createObjectURL(new Blob(['\uFEFF', content], {type:'text/csv;charset=utf-8'}));
  const link = document.createElement('a');
  link.href = url; link.download = '工地告警事件.csv'; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

el('sound').onclick = async () => {
  try {
    if (!soundEnabled) {
      audioContext ||= new AudioContext();
      await audioContext.resume();
      if (audioContext.state !== 'running') throw Error('audio unavailable');
      chime();
    }
    soundEnabled = !soundEnabled;
    el('sound').textContent = soundEnabled ? '關閉提示音' : '開啟提示音並試聽';
    el('sound').setAttribute('aria-pressed', String(soundEnabled));
  } catch {
    el('msg').textContent = '此瀏覽器無法播放聲音，仍會顯示畫面通知。';
  }
};

function node(tag, className, text) {
  const item = document.createElement(tag);
  item.className = className;
  item.textContent = text;
  return item;
}

async function acknowledge(id, button) {
  button.disabled = true;
  try {
    const result = await fetch('/api/events/' + id + '/ack', {method:'POST',headers:{'Content-Type':'application/json'},body:'{}',signal:AbortSignal.timeout(8000)});
    if (!result.ok) throw Error('ack failed');
    el('msg').textContent = '';
    refresh();
  } catch {
    el('msg').textContent = '事件確認失敗，請檢查連線後再按一次。';
    button.disabled = false;
  }
}

function incident(row) {
  const item = node('li','event' + (row.acknowledged_at ? '' : ' open'),'');
  const top = node('div','top','');
  top.append(node('span','label','#' + row.id + '　' + (labels[row.category] || row.category)));
  if (row.acknowledged_at) {
    top.append(node('span','ack','已確認 ' + localTime(row.acknowledged_at)));
  } else {
    const btn = node('button','','確認已收到');
    btn.dataset.incident = row.id;
    btn.onclick = () => acknowledge(row.id, btn);
    top.append(btn);
  }
  const detail = ['來源 ' + row.source_id, '首次收到 ' + localTime(row.first_seen)];
  if (!row.acknowledged_at) {
    const minutes = Math.max(0, Math.floor((Date.now() - new Date(row.first_seen).getTime()) / 60000));
    detail.push(minutes ? '等待確認 ' + minutes + ' 分鐘' : '剛收到');
  }
  if (row.first_second !== null) detail.push('影片 ' + row.first_second.toFixed(1) + ' 秒');
  detail.push('合併 ' + row.samples + ' 筆');
  item.append(top, node('p','description',row.message), node('p','meta',detail.join('　｜　')));
  const link = node('a','integration','查看推播資料 JSON');
  link.href = '/api/events/' + row.id + '/integration';
  link.target = '_blank';
  link.rel = 'noopener';
  item.append(link);
  return item;
}

async function refresh() {
  if (inFlight) { needsRefresh = true; return; }
  inFlight = true;
  const version = displayVersion;
  const query = new URLSearchParams();
  if (el('pending').checked) query.set('pending','1');
  if (pageBefore !== undefined) query.set('before',String(pageBefore));
  try {
    const response = await fetch('/api/events?' + query, {cache:'no-store',signal:AbortSignal.timeout(8000)});
    if (!response.ok) throw Error('list failed');
    const data = await response.json();
    if (version !== displayVersion) return;
    const arrived = newestSeen !== undefined && data.newest > newestSeen;
    if (data.pending > 0 && (arrived || (el('remind').checked && Date.now() - lastReminder >= 30000))) remind(data.pending);
    newestSeen = data.newest;
    el('count').textContent = data.pending + ' 件待確認';
    el('count').classList.toggle('pending', data.pending > 0);
    document.title = (data.pending ? '(' + data.pending + ') ' : '') + '工地告警值班台';
    el('status').dataset.offline = 'false';
    el('status').textContent = '已連線　最近更新 ' + new Date().toLocaleTimeString('zh-TW');
    const currentFocus = document.activeElement;
    const focusedId = el('events').contains(currentFocus) ? currentFocus.dataset.incident : undefined;
    const nodes = data.items.map(incident);
    displayedRows = data.items;
    el('events').replaceChildren(...(nodes.length ? nodes : [node('li','empty',el('pending').checked ? '目前沒有待確認事件。' : '目前沒有事件紀錄。')]));
    if (focusedId) el('events').querySelector('button[data-incident="' + focusedId + '"]')?.focus({preventScroll:true});
    el('older').hidden = !data.more;
    el('latest').hidden = pageBefore === undefined;
    el('older').onclick = () => { pageBefore = data.items[data.items.length - 1].id; displayVersion++; refresh(); };
  } catch {
    el('status').dataset.offline = 'true';
    el('status').textContent = '連線中斷，畫面保留上次資料，兩秒後重試。';
  } finally {
    inFlight = false;
    if (needsRefresh) { needsRefresh = false; refresh(); }
  }
}

function firstPage() { pageBefore = undefined; displayVersion++; refresh(); }
el('pending').onchange = firstPage;
el('latest').onclick = firstPage;
refresh();
setInterval(refresh, 2000);
