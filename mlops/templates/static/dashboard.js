/* -- Constants & State -- */
const REFRESH = 15000;
const SVC_PORTS = {};
const COLORS = {
  up:'#16a34a', connected:'#16a34a',
  down:'#dc2626', disconnected:'#dc2626',
  error:'#d97706', unknown:'#94a3b8', empty:'#d97706'
};

var TRAINING_DATA = {};
var MODEL_CONFIGS = {};
var AVAILABLE_VERSIONS = [];
var VERSION_COLORS = [
  '#2563eb','#7c3aed','#059669','#d97706','#dc2626','#0891b2',
  '#be185d','#4f46e5','#65a30d','#c2410c','#0d9488','#9333ea'
];
var VERSION_COMPARE = null;   // /api/version-compare 캐시 (성능 비교·registry 확장 컬럼)

function parseModelSummary(text) {
  if (!text) return { layers: [], trainable: 0, non_trainable: 0 };
  var layers = [], trainable = 0, non_trainable = 0;
  var lines = text.split('\n');
  var inBody = false;
  for (var i = 0; i < lines.length; i++) {
    var line = lines[i];
    if (line.indexOf('=====') === 0 && !inBody) { inBody = true; continue; }
    if (line.indexOf('=====') === 0 && inBody) { inBody = false; continue; }
    if (inBody && line.trim().length > 0 && line.indexOf('---') !== 0) {
      // Keras summary는 열이 '2칸 이상 공백'으로 구분됨 — 공백을 합치지 말고 그대로 분할
      var parts = line.trim().split(/\s{2,}/);
      if (parts.length >= 3) {
        var nameType = parts[0];
        var shape = parts[1] || '';
        var p = parseInt((parts[2] || '0').replace(/,/g, ''), 10) || 0;
        var name = nameType.replace(/\s*\(.*$/, '').trim();
        layers.push({ name: name, shape: shape.replace(/[\[\]]/g, ''), params: p });
      }
    }
    var tm = line.match(/Trainable params:\s*([\d,]+)/);
    if (tm) trainable = parseInt(tm[1].replace(/,/g, ''), 10);
    var nm = line.match(/Non-trainable params:\s*([\d,]+)/);
    if (nm) non_trainable = parseInt(nm[1].replace(/,/g, ''), 10);
  }
  return { layers: layers, trainable: trainable, non_trainable: non_trainable };
}

function loadDynamicData() {
  return Promise.all([
    fetchJSON('/api/training-history'),
    fetchJSON('/api/model-config'),
  ]).then(function(results) {
    var histData = results[0], cfgData = results[1];
    if (histData && histData.versions) {
      Object.keys(histData.versions).forEach(function(ver) {
        var h = histData.versions[ver].history;
        if (h) TRAINING_DATA['v' + ver] = h;
      });
    }
    if (cfgData && cfgData.versions) {
      Object.keys(cfgData.versions).forEach(function(ver) {
       try {
        var c = cfgData.versions[ver];
        if (!c || !c.metadata) return;  // 학습 중(미완성) 버전은 건너뜀
        var meta = c.metadata || {};
        var mcfg = (meta.config || {}).model || {};
        var tcfg = (meta.config || {}).training || {};
        var parsed = parseModelSummary(c.model_summary);
        var fm = meta.final_metrics || {};
        MODEL_CONFIGS['v' + ver] = {
          variant: meta.model_variant || mcfg.variant || 'unknown',
          parameters: meta.parameters || 0,
          trainable: parsed.trainable || meta.parameters || 0,
          non_trainable: parsed.non_trainable || 0,
          convlstm_filters: mcfg.convlstm_filters || 0,
          num_heads: mcfg.num_heads || null,
          key_dim: mcfg.key_dim || null,
          epochs: fm.epochs_trained || tcfg.epochs || 0,
          batch_size: tcfg.batch_size || 0,
          learning_rate: mcfg.learning_rate || 0,
          loss_fn: mcfg.loss || 'mse',
          positive_weight: mcfg.positive_weight,
          false_positive_weight: mcfg.false_positive_weight,
          volume_weight: mcfg.volume_weight,
          validation_split: tcfg.validation_split || 0.2,
          seed: tcfg.seed || 42,
          gpus: tcfg.gpus || null,
          distributed: tcfg.distributed || false,
          train_samples: (meta.data_info || {}).train_samples || (meta.train_samples) || 0,
          val_samples: (meta.data_info || {}).val_samples || (meta.val_samples) || 0,
          final: { train_loss: fm.train_loss||0, train_mae: fm.train_mae||0, val_loss: fm.val_loss||0, val_mae: fm.val_mae||0 },
          layers: parsed.layers,
        };
       } catch (e) { console.error('model-config v' + ver, e); }
      });
    }
    AVAILABLE_VERSIONS = Object.keys(TRAINING_DATA).sort(function(a,b) {
      return parseInt(a.slice(1)) - parseInt(b.slice(1));
    });
  });
}

function vColor(idx) { return VERSION_COLORS[idx % VERSION_COLORS.length]; }

/* -- Utility functions -- */
function $(id) { return document.getElementById(id); }
function fmt(v, d) { d = d || 4; return v != null ? Number(v).toFixed(d) : '--'; }
function fmtK(v) { return v >= 1000 ? (v/1000).toFixed(1)+'K' : v.toLocaleString(); }

function openService(key) {
  var p = SVC_PORTS[key];
  if (p) window.open('http://' + location.hostname + ':' + p, '_blank');
}

function fetchJSON(url) {
  return fetch(url).then(function(r) { if (!r.ok) throw 0; return r.json(); }).catch(function() { return null; });
}

/* -- Tab switching -- */
function switchTab(tabId, btn) {
  document.querySelectorAll('.tab-panel').forEach(function(p) { p.classList.remove('active'); });
  document.querySelectorAll('.tab-btn').forEach(function(b) {
    b.classList.remove('active');
    b.setAttribute('aria-selected', 'false');
  });
  $('tab-' + tabId).classList.add('active');
  btn.classList.add('active');
  btn.setAttribute('aria-selected', 'true');

  if (tabId === 'training' && !window._chartsRendered) {
    window._chartsRendered = true;
    setTimeout(renderAllCharts, 50);
  }
  if (tabId === 'predict') {
    setTimeout(initPredTab, 50);
  }
}

/* 탭 좌우 화살표 키보드 내비게이션 */
document.addEventListener('keydown', function(e) {
  if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
  var focused = document.activeElement;
  if (!focused || !focused.classList || !focused.classList.contains('tab-btn')) return;
  var btns = Array.prototype.slice.call(document.querySelectorAll('.tab-btn'));
  var i = btns.indexOf(focused);
  var next = btns[(i + (e.key === 'ArrowRight' ? 1 : btns.length - 1)) % btns.length];
  next.focus();
  next.click();
  e.preventDefault();
});

/* ══════════════════════════════════════════════════════════
   TAB 1: Service Topology + Connection List
   ══════════════════════════════════════════════════════════ */
var SVC_ICONS = {
  api: '<svg viewBox="0 0 24 24" fill="none"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z" fill="white"/></svg>',
  prometheus: '<svg viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="9" stroke="white" stroke-width="2"/><path d="M12 7v5l3 3" stroke="white" stroke-width="2" stroke-linecap="round"/><circle cx="12" cy="5" r="1" fill="white"/></svg>',
  grafana: '<svg viewBox="0 0 24 24" fill="none"><rect x="3" y="12" width="4" height="8" rx="1" fill="white"/><rect x="10" y="6" width="4" height="14" rx="1" fill="white"/><rect x="17" y="9" width="4" height="11" rx="1" fill="white"/></svg>',
  mlflow: '<svg viewBox="0 0 24 24" fill="none"><path d="M12 3v18M3 12h18M7 7l10 10M17 7L7 17" stroke="white" stroke-width="2" stroke-linecap="round"/></svg>',
  portainer: '<svg viewBox="0 0 24 24" fill="none"><rect x="4" y="4" width="7" height="7" rx="1" fill="white"/><rect x="13" y="4" width="7" height="7" rx="1" fill="white" opacity=".6"/><rect x="4" y="13" width="7" height="7" rx="1" fill="white" opacity=".6"/><rect x="13" y="13" width="7" height="7" rx="1" fill="white" opacity=".3"/></svg>'
};

var SVC_FRAMEWORKS = {
  api: { name: 'API Server', framework: 'FastAPI + Uvicorn', desc: '모델 서빙 / 추론 엔드포인트' },
  prometheus: { name: 'Prometheus', framework: 'Prometheus v2.51', desc: '메트릭 수집 / 시계열 저장' },
  grafana: { name: 'Grafana', framework: 'Grafana v10.4', desc: '시각화 대시보드' },
  mlflow: { name: 'MLflow', framework: 'MLflow Tracking', desc: '실험 추적 / 모델 레지스트리' },
  portainer: { name: 'Portainer', framework: 'Portainer CE 2.21', desc: '컨테이너 관리 UI' }
};

function updateArch(data) {
  if (!data) return;
  var services = data.services;
  var connections = data.connections;
  var upCount = 0, totalSvc = 0, totalConn = 0, connOk = 0;

  for (var k in services) {
    SVC_PORTS[k] = services[k].ext_port;
    totalSvc++;
    if (services[k].status === 'up') upCount++;
  }
  for (var ci = 0; ci < connections.length; ci++) {
    totalConn++;
    if (connections[ci].status === 'connected') connOk++;
  }

  var sum = $('conn-summary');
  if (sum) {
    sum.textContent = upCount + '/' + totalSvc + ' UP';
    sum.className = 'badge ' + (upCount === totalSvc ? 'badge-green' : 'badge-amber');
  }
  var badge = $('conn-badge');
  if (badge) {
    badge.textContent = connOk + '/' + totalConn;
    badge.className = 'badge ' + (connOk === totalConn ? 'badge-green' : 'badge-amber');
  }

  renderServiceTopology(services);
  renderConnectionList(connections);
}

function renderServiceTopology(services) {
  var grid = $('svc-topo-grid');
  if (!grid) return;
  var html = '';
  for (var k in services) {
    var s = services[k];
    var info = SVC_FRAMEWORKS[k] || {};
    var isUp = s.status === 'up';
    var statusClass = isUp ? 'up' : s.status === 'down' ? 'down' : 'unknown';
    html += '<div class="svc-card" onclick="openService(\''+k+'\')">' +
      '<div class="svc-card-status"><span class="status-dot '+statusClass+'"></span></div>' +
      '<div class="svc-card-head">' +
        '<div class="svc-card-icon '+k+'">' + (SVC_ICONS[k] || '') + '</div>' +
        '<div>' +
          '<div class="svc-card-name">'+s.name+'</div>' +
          '<div class="svc-card-desc">'+(info.framework || '')+'</div>' +
        '</div>' +
      '</div>' +
      '<div class="svc-card-meta">' +
        '<span class="svc-card-port">:'+s.ext_port+'</span>' +
        '<span class="svc-card-latency">'+(isUp ? s.latency_ms+'ms' : (s.error || s.status))+'</span>' +
      '</div>' +
    '</div>';
  }
  grid.innerHTML = html;
}

function renderConnectionList(connections) {
  var list = $('conn-list');
  if (!list) return;
  var CONN_META = {
    'prom-api': { from: 'Prometheus', to: 'API Server', port: ':8080/metrics', protocol: 'HTTP scrape (15s)' },
    'grafana-prom': { from: 'Grafana', to: 'Prometheus', port: ':9090/api/v1', protocol: 'PromQL query' },
    'api-model': { from: 'API Server', to: 'Model Artifacts', port: 'filesystem', protocol: 'model.keras load' },
    'api-sqlite': { from: 'API Server', to: 'SQLite DB', port: 'filesystem', protocol: 'inference log write' },
    'mlflow-store': { from: 'MLflow', to: 'mlruns/', port: 'filesystem', protocol: 'experiment storage' }
  };
  var html = '';
  for (var i = 0; i < connections.length; i++) {
    var c = connections[i];
    var meta = CONN_META[c.id] || {};
    var dotColor = c.status === 'connected' ? 'var(--green)' : c.status === 'disconnected' ? 'var(--red)' : 'var(--gray-400)';
    html += '<div class="conn-row">' +
      '<span class="conn-status-dot" style="background:'+dotColor+'"></span>' +
      '<span class="conn-from">'+(meta.from || c.from)+'</span>' +
      '<span class="conn-arrow">→</span>' +
      '<span class="conn-to">'+(meta.to || c.to)+'</span>' +
      '<span class="conn-port">'+(meta.port || '')+'</span>' +
      '<span class="conn-label">'+c.label+'</span>' +
    '</div>';
  }
  list.innerHTML = html;
}

/* ══════════════════════════════════════════════════════════
   TAB 2: Metrics, Registry, Logs
   ══════════════════════════════════════════════════════════ */
function updateMetrics(data) {
  if (!data) return;
  $('mv').textContent = data.model_version != null ? 'v' + Math.round(data.model_version) : '--';
  $('ml').innerHTML = data.inference_latency_ms != null ? fmt(data.inference_latency_ms, 1) + '<span class="unit">ms</span>' : '--';
  $('mnz').textContent = data.nonzero_cells != null ? Math.round(data.nonzero_cells).toLocaleString() : '--';
  $('mpi').textContent = fmt(data.pred_inflow_mean, 6);
  $('mpo').textContent = fmt(data.pred_outflow_mean, 6);
  $('mii').textContent = fmt(data.mean_inflow, 6);
  $('mio').textContent = fmt(data.mean_outflow, 6);
}

function updateRegistry(data) {
  if (!data || !data.versions) return;
  var tb = $('reg-body');
  if (!data.versions.length) {
    tb.innerHTML = '<tr><td colspan="8" class="empty-msg">No versions</td></tr>';
    return;
  }
  // version-compare 캐시에서 홀드아웃 평가 지표 병합
  var evalByVer = {};
  if (VERSION_COMPARE && VERSION_COMPARE.versions) {
    VERSION_COMPARE.versions.forEach(function(v) { evalByVer[v.version] = v; });
  }
  tb.innerHTML = data.versions.map(function(v) {
    var fm = v.final_metrics || {};
    var ev = evalByVer[v.version] || {};
    var es = ev.eval_stats || {};
    var tagCls = v.stage === 'production' ? 'tag-prod' : v.stage === 'staging' ? 'tag-staging' : 'tag-archived';
    var rowCls = v.is_production ? ' class="row-production"' : '';
    var basisMark = ev.eval_basis === 'holdout' ? '' : ' <span class="vc-basis-note" title="val 기준 (홀드아웃 아님)">†</span>';
    return '<tr' + rowCls + '>' +
      '<td><strong>v' + v.version + '</strong>' + (v.is_production ? ' <span class="tag tag-prod">PROD</span>' : '') + '</td>' +
      '<td class="mono">' + v.model_variant + '</td>' +
      '<td><span class="tag ' + tagCls + '">' + v.stage + '</span></td>' +
      '<td class="text-right mono">' + (v.parameters != null ? v.parameters.toLocaleString() : '--') + '</td>' +
      '<td class="text-right mono">' + fmt(fm.val_loss, 6) + '</td>' +
      '<td class="text-right mono">' + fmt(fm.val_mae, 6) + '</td>' +
      '<td class="text-right mono">' + fmt(es.mean_r2, 4) + basisMark + '</td>' +
      '<td class="text-right mono">' + fmt(es.mean_f1, 4) + basisMark + '</td>' +
    '</tr>';
  }).join('');

  var prod = data.versions.find(function(v) { return v.is_production; });
  if (prod) {
    $('prod-version').textContent = 'v' + prod.version;
    $('prod-variant').textContent = prod.model_variant;
    $('prod-params').textContent = prod.parameters ? prod.parameters.toLocaleString() : '--';
    $('prod-val-loss').textContent = fmt((prod.final_metrics || {}).val_loss, 6);
    $('prod-val-mae').textContent = fmt((prod.final_metrics || {}).val_mae, 6);
  }
}

function updateLogs(data) {
  if (!data) return;
  var tb = $('log-body');
  var logs = data.logs || [];
  var total = (data.summary && data.summary.total_records) || logs.length;
  $('log-count').textContent = total + ' records';
  if (!logs.length) {
    tb.innerHTML = '<tr><td colspan="9" class="empty-msg">No inference logs</td></tr>';
    return;
  }
  tb.innerHTML = logs.map(function(l) {
    return '<tr>' +
    '<td class="mono">' + l.id + '</td>' +
    '<td class="mono">' + (l.timestamp || '--') + '</td>' +
    '<td>v' + (l.model_version != null ? l.model_version : '?') + '</td>' +
    '<td class="text-right mono">' + (l.latency_ms != null ? l.latency_ms.toFixed(1) + 'ms' : '--') + '</td>' +
    '<td class="text-right mono">' + (l.nonzero_cells != null ? l.nonzero_cells.toLocaleString() : '--') + '</td>' +
    '<td class="text-right mono">' + fmt(l.pred_inflow, 6) + '</td>' +
    '<td class="text-right mono">' + fmt(l.pred_outflow, 6) + '</td>' +
    '<td class="text-right mono">' + fmt(l.max_inflow, 4) + '</td>' +
    '<td class="text-right mono">' + fmt(l.max_outflow, 4) + '</td>' +
    '</tr>';
  }).join('');
}

/* ══════════════════════════════════════════════════════════
   TAB 3: Model Architecture
   ══════════════════════════════════════════════════════════ */
function renderModelArchTab() {
  var hp = $('hyperparam-grid');
  var params = [
    ['Grid Size', '66 x 66'], ['Channels', '2 (inflow / outflow)'],
    ['Sequence Length', '12 timesteps'], ['Prediction Step', '1 (next frame)'],
    ['Architecture', 'ConvLSTM + Temporal Attention'], ['Input Shape', '(12, 66, 66, 2)'],
    ['Output Shape', '(1, 66, 66, 2)'], ['Prediction Type', 'inflow + outflow grid'],
  ];
  hp.innerHTML = params.map(function(p) {
    return '<div class="config-item"><span class="config-label">' + p[0] + '</span><span class="config-value">' + p[1] + '</span></div>';
  }).join('');

  renderVariantComparison();
  renderLayerButtons();
  renderTrainingConfig();
}

function renderVariantComparison() {
  var wrap = $('variant-compare');
  var vers = Object.keys(MODEL_CONFIGS).sort(function(a,b) { return parseInt(a.slice(1)) - parseInt(b.slice(1)); });
  if (!vers.length) { wrap.innerHTML = '<div class="empty-msg">No model data</div>'; return; }

  function makeCard(cfg, ver, idx) {
    var stats = [
      ['Variant', cfg.variant],
      ['Total Parameters', cfg.parameters.toLocaleString()],
      ['Trainable', cfg.trainable.toLocaleString()],
      ['Non-trainable', cfg.non_trainable.toLocaleString()],
      ['ConvLSTM Filters', cfg.convlstm_filters],
    ];
    if (cfg.num_heads) stats.push(['Attention Heads', cfg.num_heads]);
    if (cfg.key_dim) stats.push(['Key Dim', cfg.key_dim]);
    stats.push(['Loss Function', cfg.loss_fn]);
    stats.push(['Epochs Trained', cfg.epochs]);
    stats.push(['Final val_loss', cfg.final.val_loss ? cfg.final.val_loss.toFixed(4) : '--']);
    stats.push(['Final val_mae', cfg.final.val_mae ? cfg.final.val_mae.toFixed(4) : '--']);
    return '<div class="card variant-card">' +
      '<div class="variant-header" style="background:' + vColor(idx) + ';">' + ver.toUpperCase() + ': ' + cfg.variant + '<span class="vtag">' + cfg.parameters.toLocaleString() + ' params</span></div>' +
      '<div class="variant-body">' +
        stats.map(function(s) { return '<div class="variant-stat"><span class="config-label">' + s[0] + '</span><span class="config-value">' + s[1] + '</span></div>'; }).join('') +
      '</div></div>';
  }

  wrap.innerHTML = vers.map(function(v, i) { return makeCard(MODEL_CONFIGS[v], v, i); }).join('');
}

function renderLayerButtons() {
  var wrap = $('layer-version-btns');
  var vers = Object.keys(MODEL_CONFIGS).sort(function(a,b) { return parseInt(a.slice(1)) - parseInt(b.slice(1)); });
  if (!vers.length) return;
  wrap.innerHTML = vers.map(function(v, i) {
    var num = parseInt(v.slice(1));
    return '<button class="btn-toggle' + (i === 0 ? ' active' : '') + '" data-ver="' + num + '" onclick="showLayerVersion(' + num + ')">' + v + '</button>';
  }).join('');
  showLayerVersion(parseInt(vers[0].slice(1)));
}

function showLayerVersion(ver) {
  var cfg = MODEL_CONFIGS['v' + ver];
  var wrap = $('layer-breakdown');
  if (!cfg || !cfg.layers || !cfg.layers.length) {
    wrap.innerHTML = '<div class="empty-msg">No layer data for v' + ver + '</div>';
    return;
  }

  document.querySelectorAll('#layer-version-btns .btn-toggle').forEach(function(b) {
    b.className = 'btn-toggle' + (parseInt(b.getAttribute('data-ver')) === ver ? ' active' : '');
  });

  wrap.innerHTML = cfg.layers.map(function(l, i) {
    return '<div class="layer-row">' +
      '<span class="layer-idx">' + (i + 1) + '</span>' +
      '<span class="layer-name">' + l.name + '</span>' +
      '<span class="layer-shape">' + l.shape + '</span>' +
      '<span class="layer-params">' + (l.params > 0 ? l.params.toLocaleString() : '-') + '</span>' +
    '</div>';
  }).join('') +
  '<div class="layer-row" style="background:var(--gray-100);font-size:13px;color:var(--sub);">' +
    '<span>Total: <strong>' + cfg.parameters.toLocaleString() + '</strong></span>' +
    '<span>Trainable: <strong>' + cfg.trainable.toLocaleString() + '</strong></span>' +
    '<span>Non-trainable: <strong>' + cfg.non_trainable.toLocaleString() + '</strong></span>' +
  '</div>';
}

function renderTrainingConfig() {
  var grid = $('training-config-grid');
  var vers = Object.keys(MODEL_CONFIGS).sort(function(a,b) { return parseInt(a.slice(1)) - parseInt(b.slice(1)); });
  if (!vers.length) return;
  var items = [];
  vers.forEach(function(v) {
    var c = MODEL_CONFIGS[v];
    items.push(['Epochs (' + v + ')', c.epochs]);
    items.push(['Loss (' + v + ')', c.loss_fn]);
  });
  var first = MODEL_CONFIGS[vers[0]];
  items.push(['Batch Size', first.batch_size]);
  items.push(['Learning Rate', first.learning_rate]);
  items.push(['Validation Split', (first.validation_split * 100) + '%']);
  items.push(['Seed', first.seed]);
  if (first.gpus) items.push(['GPUs', first.gpus]);
  items.push(['Train Samples', first.train_samples.toLocaleString()]);
  items.push(['Val Samples', first.val_samples.toLocaleString()]);
  grid.innerHTML = items.map(function(it) {
    return '<div class="config-item"><span class="config-label">' + it[0] + '</span><span class="config-value">' + it[1] + '</span></div>';
  }).join('');
}

/* ══════════════════════════════════════════════════════════
   TAB 4: Training Analysis Charts (Canvas 2D)
   ══════════════════════════════════════════════════════════ */
function drawChart(canvasId, legendId, datasets, opts) {
  var canvas = $(canvasId);
  if (!canvas) return;

  var rect = canvas.parentElement.getBoundingClientRect();
  var dpr = window.devicePixelRatio || 1;
  var W = rect.width;
  var H = opts.height || 260;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.width = W + 'px';
  canvas.style.height = H + 'px';

  var ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  var pad = { top: 20, right: 20, bottom: 36, left: 55 };
  var plotW = W - pad.left - pad.right;
  var plotH = H - pad.top - pad.bottom;

  var allVals = [];
  var maxLen = 0;
  datasets.forEach(function(ds) {
    allVals = allVals.concat(ds.data);
    maxLen = Math.max(maxLen, ds.data.length);
  });
  var minY = opts.minY != null ? opts.minY : Math.min.apply(null, allVals) * 0.95;
  var maxY = opts.maxY != null ? opts.maxY : Math.max.apply(null, allVals) * 1.05;

  ctx.strokeStyle = '#f1f5f9';
  ctx.lineWidth = 1;
  var gridLines = 5;
  for (var i = 0; i <= gridLines; i++) {
    var y = pad.top + (plotH / gridLines) * i;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();

    var val = maxY - (maxY - minY) * (i / gridLines);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(val.toFixed(opts.yDecimals || 2), pad.left - 8, y + 4);
  }

  ctx.textAlign = 'center';
  ctx.fillStyle = '#94a3b8';
  var xStep = Math.max(1, Math.floor(maxLen / 10));
  for (var xi = 0; xi < maxLen; xi += xStep) {
    var xx = pad.left + (xi / (maxLen - 1)) * plotW;
    ctx.fillText((xi + 1).toString(), xx, H - pad.bottom + 16);
  }
  ctx.fillText(opts.xLabel || 'Epoch', pad.left + plotW / 2, H - 4);

  datasets.forEach(function(ds) {
    ctx.strokeStyle = ds.color;
    ctx.lineWidth = ds.lineWidth || 2;
    if (ds.dash) ctx.setLineDash(ds.dash);
    else ctx.setLineDash([]);
    ctx.beginPath();
    ds.data.forEach(function(v, i) {
      var x = pad.left + (i / (maxLen - 1)) * plotW;
      var y = pad.top + plotH - ((v - minY) / (maxY - minY)) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    if (ds.data.length > 0) {
      var lastI = ds.data.length - 1;
      var lx = pad.left + (lastI / (maxLen - 1)) * plotW;
      var ly = pad.top + plotH - ((ds.data[lastI] - minY) / (maxY - minY)) * plotH;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(lx, ly, 3, 0, Math.PI * 2);
      ctx.fillStyle = ds.color;
      ctx.fill();

      ctx.fillStyle = ds.color;
      ctx.font = 'bold 10px -apple-system, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(ds.data[lastI].toFixed(4), lx + 6, ly + 4);
    }
  });
  ctx.setLineDash([]);

  var legendEl = $(legendId);
  if (legendEl) {
    legendEl.innerHTML = datasets.map(function(ds) {
      return '<div class="legend-item"><span class="legend-dot" style="background:' + ds.color + (ds.dash ? ';border:1px dashed '+ds.color+';background:transparent;' : '') + '"></span>' + ds.label + '</div>';
    }).join('');
  }
}

function renderAllCharts() {
  if (!AVAILABLE_VERSIONS.length) return;
  var prodVer = AVAILABLE_VERSIONS[0];
  var prodData = TRAINING_DATA[prodVer];
  if (!prodData) return;

  drawChart('chart-loss', 'legend-loss', [
    { data: prodData.loss, color: '#2563eb', label: prodVer + ' Train Loss', lineWidth: 2 },
    { data: prodData.val_loss, color: '#dc2626', label: prodVer + ' Val Loss', lineWidth: 2, dash: [4, 3] },
  ], { height: 260, yDecimals: 2 });

  drawChart('chart-mae', 'legend-mae', [
    { data: prodData.mae, color: '#2563eb', label: prodVer + ' Train MAE', lineWidth: 2 },
    { data: prodData.val_mae, color: '#dc2626', label: prodVer + ' Val MAE', lineWidth: 2, dash: [4, 3] },
  ], { height: 260, yDecimals: 3 });

  var compareTitle = AVAILABLE_VERSIONS.join(' vs ');
  var ct = $('compare-loss-title'); if (ct) ct.textContent = compareTitle + ': Validation Loss';
  var mt = $('compare-mae-title'); if (mt) mt.textContent = compareTitle + ': Validation MAE';

  var lossDs = [], maeDs = [];
  AVAILABLE_VERSIONS.forEach(function(v, i) {
    var d = TRAINING_DATA[v];
    if (!d) return;
    var ep = d.val_loss.length;
    lossDs.push({ data: d.val_loss, color: vColor(i), label: v + ' val_loss (' + ep + 'ep)', lineWidth: 2 });
    maeDs.push({ data: d.val_mae, color: vColor(i), label: v + ' val_mae (' + ep + 'ep)', lineWidth: 2 });
  });

  drawChart('chart-compare-loss', 'legend-compare-loss', lossDs, { height: 240, yDecimals: 2 });
  drawChart('chart-compare-mae', 'legend-compare-mae', maeDs, { height: 240, yDecimals: 3 });

  renderAccuracyMetrics();
  renderConvergenceIndicators();
  renderEpochButtons();
  renderTrainingSummary();
}

/* 배열에 실제 신호가 있는지 (초기 버전은 지표 미기록 → 전부 0으로 저장돼 있음) */
function hasSignal(arr) {
  return Array.isArray(arr) && arr.some(function(x) { return x !== 0 && x != null; });
}

function renderAccuracyMetrics() {
  var card = $('accuracy-metrics-card');
  var verLabel = $('accuracy-metrics-ver');
  // 실제 값이 기록된(전부 0이 아닌) 지표를 가진 최신 버전 선택
  var target = null;
  for (var i = AVAILABLE_VERSIONS.length - 1; i >= 0; i--) {
    var d = TRAINING_DATA[AVAILABLE_VERSIONS[i]];
    if (d && (hasSignal(d.val_r_squared) || hasSignal(d.val_ssim) || hasSignal(d.val_occupancy_f1))) {
      target = AVAILABLE_VERSIONS[i]; break;
    }
  }
  if (!target) {
    if (card) card.style.display = 'none';
    return;
  }
  if (card) card.style.display = '';
  var d = TRAINING_DATA[target];
  if (verLabel) verLabel.textContent = target + ' (val)';

  var ds = [];
  if (hasSignal(d.val_r_squared)) ds.push({ data: d.val_r_squared, color: '#0f62fe', label: 'R² (val)', lineWidth: 2 });
  if (hasSignal(d.val_ssim)) ds.push({ data: d.val_ssim, color: '#198038', label: 'SSIM (val)', lineWidth: 2 });
  if (hasSignal(d.val_occupancy_f1)) ds.push({ data: d.val_occupancy_f1, color: '#8a3ffc', label: 'Occupancy F1 (val)', lineWidth: 2 });
  drawChart('chart-accuracy', 'legend-accuracy', ds, { height: 260, yDecimals: 3 });
}

function renderConvergenceIndicators() {
  var wrap = $('convergence-indicators');
  var html = '';
  AVAILABLE_VERSIONS.forEach(function(v) {
    var d = TRAINING_DATA[v];
    if (!d || !d.val_loss.length) return;
    var last10 = d.val_loss.slice(-10);
    var delta = Math.abs(last10[last10.length - 1] - last10[0]);
    var converged = delta < 0.02;
    var bestMae = Math.min.apply(null, d.val_mae);
    var bestEp = d.val_mae.indexOf(bestMae) + 1;
    if (d.val_loss.length >= 10) {
      html += '<div class="convergence-box ' + (converged ? 'good' : 'warn') + '">' + v + ': ' + (converged ? 'Converged' : 'Improving') + ' (last 10ep delta: ' + delta.toFixed(4) + ')</div>';
    } else {
      var decreasing = d.val_loss[d.val_loss.length - 1] < d.val_loss[0];
      html += '<div class="convergence-box ' + (decreasing ? 'warn' : 'good') + '">' + v + ': ' + (decreasing ? 'Still Decreasing (' + d.val_loss.length + 'ep)' : 'Plateaued') + '</div>';
    }
    html += '<div class="convergence-box good">' + v + ' Best val_mae: ' + bestMae.toFixed(4) + ' (epoch ' + bestEp + ')</div>';
  });
  wrap.innerHTML = html;
}

function renderEpochButtons() {
  var wrap = $('epoch-version-btns');
  if (!AVAILABLE_VERSIONS.length) return;
  wrap.innerHTML = AVAILABLE_VERSIONS.map(function(v, i) {
    var num = parseInt(v.slice(1));
    var d = TRAINING_DATA[v];
    var ep = d ? d.loss.length : 0;
    return '<button class="btn-toggle' + (i === 0 ? ' active' : '') + '" data-ver="' + num + '" onclick="showEpochTable(' + num + ')">' + v + ' (' + ep + 'ep)</button>';
  }).join('');
  showEpochTable(parseInt(AVAILABLE_VERSIONS[0].slice(1)));
}

function showEpochTable(ver) {
  var data = TRAINING_DATA['v' + ver];
  var tb = $('epoch-body');
  if (!data) { tb.innerHTML = '<tr><td colspan="5" class="empty-msg">No data</td></tr>'; return; }

  document.querySelectorAll('#epoch-version-btns .btn-toggle').forEach(function(b) {
    b.className = 'btn-toggle' + (parseInt(b.getAttribute('data-ver')) === ver ? ' active' : '');
  });

  var bestMae = Math.min.apply(null, data.val_mae);
  tb.innerHTML = data.loss.map(function(_, i) {
    var isBest = data.val_mae[i] === bestMae;
    return '<tr' + (isBest ? ' class="row-production"' : '') + '>' +
      '<td><strong>' + (i + 1) + '</strong>' + (isBest ? ' <span class="tag tag-prod">BEST</span>' : '') + '</td>' +
      '<td class="text-right mono">' + data.loss[i].toFixed(4) + '</td>' +
      '<td class="text-right mono">' + data.mae[i].toFixed(4) + '</td>' +
      '<td class="text-right mono">' + data.val_loss[i].toFixed(4) + '</td>' +
      '<td class="text-right mono">' + data.val_mae[i].toFixed(4) + '</td>' +
    '</tr>';
  }).join('');
}

function renderTrainingSummary() {
  var grid = $('training-summary-grid');
  var items = [];
  AVAILABLE_VERSIONS.forEach(function(v, i) {
    var cfg = MODEL_CONFIGS[v];
    var d = TRAINING_DATA[v];
    if (!cfg || !d) return;
    var color = vColor(i);
    items.push({ label: v + ' Final Val Loss', value: cfg.final.val_loss ? cfg.final.val_loss.toFixed(4) : '--', color: color });
    items.push({ label: v + ' Final Val MAE', value: cfg.final.val_mae ? cfg.final.val_mae.toFixed(4) : '--', color: color });
    if (d.val_mae && d.val_mae.length) {
      items.push({ label: v + ' Best Val MAE', value: Math.min.apply(null, d.val_mae).toFixed(4), color: color });
    }
    if (d.loss && d.loss.length > 1) {
      var reduction = ((1 - d.loss[d.loss.length - 1] / d.loss[0]) * 100).toFixed(1);
      items.push({ label: v + ' Loss Reduction', value: reduction + '%', color: color });
    }
  });

  grid.innerHTML = items.map(function(it) {
    return '<div class="summary-stat m-card" style="border-top:3px solid '+it.color+';">' +
      '<div class="sval" style="color:'+it.color+';">' + it.value + '</div>' +
      '<div class="slbl">' + it.label + '</div>' +
    '</div>';
  }).join('');
}

/* ══════════════════════════════════════════════════════════
   Main Refresh Loop
   ══════════════════════════════════════════════════════════ */
function refreshAll() {
  var dot = $('refresh-dot');
  dot.classList.add('loading');

  Promise.all([
    fetchJSON('/api/status'),
    fetchJSON('/api/registry'),
    fetchJSON('/api/metrics'),
    fetchJSON('/api/inference-logs?limit=30'),
    fetchJSON('/api/version-compare'),
    fetchJSON('/api/training-status'),
  ]).then(function(results) {
    VERSION_COMPARE = results[4];
    updateArch(results[0]);
    updateRegistry(results[1]);
    updateMetrics(results[2]);
    updateLogs(results[3]);
    renderVersionCompare(results[4]);
    renderTrainingMonitor(results[5]);
    $('last-update').textContent = new Date().toLocaleTimeString('ko-KR');
    dot.classList.remove('loading');
  });
}

/* ══════════════════════════════════════════════════════════
   학습 진행 모니터 (모델 관리 탭 상단, 학습 중일 때만 표시)
   ══════════════════════════════════════════════════════════ */
function renderTrainingMonitor(data) {
  var card = $('training-monitor');
  if (!card) return;
  var runs = (data && data.runs || []).filter(function(r) { return !r.stale; });
  if (!runs.length) { card.style.display = 'none'; return; }
  card.style.display = '';

  var html = runs.map(function(r) {
    var m = r.metrics || {};
    var pct = (r.epoch && r.epochs_total) ? Math.round(r.epoch / r.epochs_total * 100) : null;
    var elapsed = '';
    if (r.started_at) {
      var mins = Math.floor((Date.now() / 1000 - r.started_at) / 60);
      elapsed = mins >= 60 ? Math.floor(mins / 60) + 'h ' + (mins % 60) + 'm' : mins + 'm';
    }
    var bar = pct != null
      ? '<div class="tm-bar"><div class="tm-bar-fill" style="width:' + pct + '%"></div></div>' +
        '<div class="tm-bar-label mono">Epoch ' + r.epoch + ' / ' + r.epochs_total + ' (' + pct + '%)</div>'
      : '<div class="tm-bar indeterminate"><div class="tm-bar-fill"></div></div>' +
        '<div class="tm-bar-label">진행 정보 수집 전 (progress.json 대기)</div>';
    var metricsHtml = '';
    if (m.val_loss != null || m.val_r_squared != null) {
      metricsHtml = '<div class="tm-metrics">' +
        '<span>val_loss <strong class="mono">' + fmt(m.val_loss, 4) + '</strong></span>' +
        '<span>R² <strong class="mono">' + fmt(m.val_r_squared, 3) + '</strong></span>' +
        '<span>SSIM <strong class="mono">' + fmt(m.val_ssim, 3) + '</strong></span>' +
        '<span>F1 <strong class="mono">' + fmt(m.val_occupancy_f1, 3) + '</strong></span>' +
      '</div>';
    }
    return '<div class="tm-run">' +
      '<div class="tm-head">' +
        '<span class="tm-pulse" aria-hidden="true"></span>' +
        '<strong>v' + r.version + '</strong>' +
        '<span class="mono tm-variant">' + (r.variant || 'unknown') + '</span>' +
        (elapsed ? '<span class="tm-elapsed">경과 ' + elapsed + '</span>' : '') +
      '</div>' + bar + metricsHtml +
    '</div>';
  }).join('');
  $('training-monitor-body').innerHTML = html;
}

/* ══════════════════════════════════════════════════════════
   버전 성능 비교 (예측 비교 탭 상단) — 지표별 최고치 하이라이트 + 미니바
   ══════════════════════════════════════════════════════════ */
var VC_METRICS = [
  { key: 'mean_r2',          label: 'R²',       higher: true  },
  { key: 'mean_ssim',        label: 'SSIM',     higher: true  },
  { key: 'mean_f1',          label: 'F1(점유)', higher: true  },
  { key: 'mean_corr_inflow', label: 'Corr In',  higher: true  },
  { key: 'mean_corr_outflow',label: 'Corr Out', higher: true  },
  { key: 'mean_mae_inflow',  label: 'MAE In',   higher: false },
  { key: 'mean_mae_outflow', label: 'MAE Out',  higher: false },
];

function renderVersionCompare(data) {
  var tb = $('vc-body');
  if (!tb) return;
  var rows = (data && data.versions || []).filter(function(v) { return v.eval_stats; });
  if (!rows.length) {
    tb.innerHTML = '<tr><td colspan="' + (VC_METRICS.length + 3) + '" class="empty-msg">평가 데이터가 없습니다 — eval_compare.py를 실행하세요</td></tr>';
    return;
  }

  // 지표별 best 값과 미니바 범위 계산
  var best = {}, range = {};
  VC_METRICS.forEach(function(mt) {
    var vals = rows.map(function(r) { return r.eval_stats[mt.key]; }).filter(function(x) { return x != null; });
    if (!vals.length) return;
    best[mt.key] = mt.higher ? Math.max.apply(null, vals) : Math.min.apply(null, vals);
    range[mt.key] = { min: Math.min.apply(null, vals), max: Math.max.apply(null, vals) };
  });

  tb.innerHTML = rows.map(function(r) {
    var basisBadge = r.eval_basis === 'holdout'
      ? '<span class="tag tag-holdout" title="학습에 쓰이지 않은 홀드아웃 테스트셋 기준">홀드아웃</span>'
      : '<span class="tag tag-valset" title="학습 중 검증셋 기준 (낙관적일 수 있음)">val</span>';
    var cells = VC_METRICS.map(function(mt) {
      var v = r.eval_stats[mt.key];
      if (v == null) return '<td class="text-right mono">--</td>';
      var isBest = best[mt.key] != null && Math.abs(v - best[mt.key]) < 1e-12;
      var rg = range[mt.key];
      var frac = (rg && rg.max > rg.min) ? (v - rg.min) / (rg.max - rg.min) : 1;
      if (!mt.higher) frac = 1 - frac;  // 낮을수록 좋은 지표는 반전
      var barW = Math.round(20 + frac * 80);
      return '<td class="text-right mono vc-cell' + (isBest ? ' vc-best' : '') + '">' +
        '<span class="vc-bar" style="width:' + barW + '%"></span>' +
        '<span class="vc-val">' + fmt(v, 4) + (isBest ? ' ★' : '') + '</span>' +
      '</td>';
    }).join('');
    return '<tr' + (r.is_production ? ' class="row-production"' : '') + '>' +
      '<td><strong>v' + r.version + '</strong>' + (r.is_production ? ' <span class="tag tag-prod">PROD</span>' : '') + '</td>' +
      '<td class="mono vc-variant">' + r.model_variant + '</td>' +
      '<td>' + basisBadge + '</td>' + cells +
    '</tr>';
  }).join('');
}

/* Window resize handler for charts */
var resizeTimer;
window.addEventListener('resize', function() {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(function() {
    if (window._chartsRendered) renderAllCharts();
  }, 200);
});

/* ══════════════════════════════════════════════════════════
   TAB 5: Prediction Comparison
   ══════════════════════════════════════════════════════════ */
var PRED_DATA = {};
var PRED_GRIDS = {};
var PRED_VERSIONS = [];
var PRED_LOADED_VERSIONS = null;  // 로드 시점의 버전 목록 (신규 버전 감지용)

function initPredTab(force) {
  // 이미 로드했고 버전 목록도 그대로면 재사용; 새 버전 등장 시 자동 재로드
  var currentVers = (VERSION_COMPARE && VERSION_COMPARE.versions || [])
    .map(function(v) { return v.version; }).join(',');
  if (!force && PRED_LOADED_VERSIONS !== null && PRED_LOADED_VERSIONS === currentVers) return;
  PRED_LOADED_VERSIONS = currentVers;

  fetchJSON('/api/eval-compare').then(function(data) {
    if (!data || !data.versions) { PRED_LOADED_VERSIONS = null; return; }
    PRED_DATA = data.versions;
    PRED_VERSIONS = Object.keys(data.versions).sort(function(a, b) {
      return parseInt(a.slice(1), 10) - parseInt(b.slice(1), 10);  // v10 > v3 숫자 정렬
    });
    if (!PRED_VERSIONS.length) return;

    var indices = data.versions[PRED_VERSIONS[0]].sample_indices || [];
    var sel = $('pred-sample-select');
    var prev = sel.value;
    sel.innerHTML = indices.map(function(idx) {
      return '<option value="'+idx+'">Sample #'+idx+'</option>';
    }).join('');
    if (prev && indices.indexOf(parseInt(prev, 10)) >= 0) sel.value = prev;

    renderOverallStats();
    renderPredStatsTable();
    loadPredSample();
  });
}

function refreshPredTab() { initPredTab(true); }



function renderOverallStats() {
  var wrap = $('pred-overall-stats');
  var html = '';
  for (var vi = 0; vi < PRED_VERSIONS.length; vi++) {
    var vk = PRED_VERSIONS[vi];
    var vd = PRED_DATA[vk];
    var os = vd.overall_stats;
    var color = vColor(vi);
    html += '<div class="m-card" style="border-top:3px solid '+color+';min-width:150px;">' +
      '<div class="label" style="font-weight:700;color:'+color+';font-size:13px;">'+vk.toUpperCase()+'</div>' +
      '<div style="margin-top:6px;font-size:11px;line-height:1.7;">' +
        '<div>MAE In/Out: <strong>'+os.mean_mae_inflow.toFixed(4)+' / '+os.mean_mae_outflow.toFixed(4)+'</strong></div>' +
        '<div>Corr In/Out: <strong>'+os.mean_corr_inflow.toFixed(4)+' / '+os.mean_corr_outflow.toFixed(4)+'</strong></div>' +
        '<div style="border-top:1px solid var(--border);margin-top:4px;padding-top:4px;">R²: <strong style="color:var(--blue);">'+fmt(os.mean_r2, 4)+'</strong></div>' +
        '<div>SSIM: <strong style="color:var(--green);">'+fmt(os.mean_ssim, 4)+'</strong></div>' +
        '<div>Occupancy F1: <strong style="color:var(--purple);">'+fmt(os.mean_f1, 4)+'</strong></div>' +
      '</div></div>';
  }
  wrap.innerHTML = html;
}

function renderPredStatsTable() {
  var tb = $('pred-stats-body');
  var rows = [];
  var allSamples = PRED_DATA[PRED_VERSIONS[0]].samples_summary || [];
  for (var si = 0; si < allSamples.length; si++) {
    var sampleIdx = allSamples[si].index;
    for (var vi = 0; vi < PRED_VERSIONS.length; vi++) {
      var vk = PRED_VERSIONS[vi];
      var vs = (PRED_DATA[vk].samples_summary || [])[si];
      if (!vs) continue;
      var st = vs.stats;
      var color = vColor(vi);
      rows.push('<tr>' +
        (vi === 0 ? '<td rowspan="'+PRED_VERSIONS.length+'"><strong>#'+sampleIdx+'</strong></td>' : '') +
        '<td><span style="color:'+color+';font-weight:700;">'+vk.toUpperCase()+'</span></td>' +
        '<td class="text-right mono">'+st.mae_inflow.toFixed(4)+'</td>' +
        '<td class="text-right mono">'+st.mae_outflow.toFixed(4)+'</td>' +
        '<td class="text-right mono">'+st.rmse_inflow.toFixed(4)+'</td>' +
        '<td class="text-right mono">'+st.rmse_outflow.toFixed(4)+'</td>' +
        '<td class="text-right mono">'+st.corr_inflow.toFixed(4)+'</td>' +
        '<td class="text-right mono">'+st.corr_outflow.toFixed(4)+'</td>' +
        '<td class="text-right mono">'+st.nonzero_actual+' / '+st.nonzero_pred+'</td>' +
      '</tr>');
    }
  }
  tb.innerHTML = rows.join('');
}

function loadPredSample() {
  var sampleIdx = parseInt($('pred-sample-select').value);
  PRED_GRIDS = {};
  var loaded = 0;
  for (var vi = 0; vi < PRED_VERSIONS.length; vi++) {
    (function(vk) {
      var vnum = vk.replace('v','');
      fetchJSON('/api/eval-compare/grid?version='+vnum+'&sample='+sampleIdx).then(function(data) {
        if (data && data.sample) {
          PRED_GRIDS[vk] = data.sample;
        }
        loaded++;
        if (loaded === PRED_VERSIONS.length) {
          renderPredGrids();
        }
      });
    })(PRED_VERSIONS[vi]);
  }
}

function drawHeatmap(canvasId, grid, maxVal, colorFn) {
  var canvas = $(canvasId);
  if (!canvas || !grid) return;
  var size = 264;
  var cellSize = size / 66;
  canvas.width = size;
  canvas.height = size;
  canvas.style.width = size + 'px';
  canvas.style.height = size + 'px';
  var ctx = canvas.getContext('2d');

  for (var r = 0; r < 66; r++) {
    for (var c = 0; c < 66; c++) {
      var val = grid[r][c];
      var norm = maxVal > 0 ? Math.min(val / maxVal, 1.0) : 0;
      ctx.fillStyle = colorFn(norm);
      ctx.fillRect(c * cellSize, r * cellSize, cellSize, cellSize);
    }
  }
}

function blueColormap(t) {
  if (t <= 0) return 'rgb(248,250,252)';
  var r = Math.round(248 - t * 210);
  var g = Math.round(250 - t * 150);
  var b = Math.round(252 - t * 20);
  return 'rgb('+r+','+g+','+b+')';
}
function greenColormap(t) {
  if (t <= 0) return 'rgb(248,250,252)';
  var r = Math.round(248 - t * 220);
  var g = Math.round(250 - t * 50);
  var b = Math.round(252 - t * 200);
  return 'rgb('+r+','+g+','+b+')';
}
function redColormap(t) {
  if (t <= 0) return 'rgb(248,250,252)';
  var r = Math.round(248 + t * 7);
  var g = Math.round(250 - t * 210);
  var b = Math.round(252 - t * 215);
  return 'rgb('+r+','+g+','+b+')';
}

function drawColorbar(canvasId, colorFn, minLabel, maxLabel) {
  var canvas = $(canvasId);
  if (!canvas) return;
  canvas.width = 200;
  canvas.height = 12;
  var ctx = canvas.getContext('2d');
  for (var x = 0; x < 200; x++) {
    ctx.fillStyle = colorFn(x / 199);
    ctx.fillRect(x, 0, 1, 12);
  }
}

function renderPredGrids() {
  var wrap = $('pred-grids-wrap');
  var channel = $('pred-channel-select').value;
  var actKey = 'actual_' + channel;
  var predKey = 'pred_' + channel;

  var globalMax = 0;
  for (var vk in PRED_GRIDS) {
    var s = PRED_GRIDS[vk];
    if (!s) continue;
    var aGrid = s[actKey];
    var pGrid = s[predKey];
    for (var r = 0; r < 66; r++) {
      for (var c = 0; c < 66; c++) {
        globalMax = Math.max(globalMax, aGrid[r][c], pGrid[r][c]);
      }
    }
  }
  if (globalMax === 0) globalMax = 1;
  var errMax = globalMax * 0.3;

  var html = '';
  for (var vi = 0; vi < PRED_VERSIONS.length; vi++) {
    var vk = PRED_VERSIONS[vi];
    var s = PRED_GRIDS[vk];
    if (!s) continue;
    var vcol = vColor(vi);  // 버전별 고유색 (v10+ 포함 모든 버전 동작)
    var st = s.stats;
    var maeKey = 'mae_' + channel;
    var rmseKey = 'rmse_' + channel;
    var corrKey = 'corr_' + channel;
    var r2Key = 'r2_' + channel;
    var ssimKey = 'ssim_' + channel;
    var f1Key = 'f1_' + channel;

    var aid = 'hm-actual-'+vk;
    var pid = 'hm-pred-'+vk;
    var did = 'hm-diff-'+vk;
    var cbaid = 'cb-actual-'+vk;
    var cbpid = 'cb-pred-'+vk;
    var cbdid = 'cb-diff-'+vk;

    html += '<div class="pred-model-section card section-gap">' +
      '<div class="pred-model-header" style="border-left:4px solid '+vcol+';">' +
        '<span style="color:'+vcol+';">'+vk.toUpperCase()+': '+channel.charAt(0).toUpperCase()+channel.slice(1)+' Grid (66x66)</span>' +
        '<span class="badge" style="font-size:11px;background:'+vcol+'1a;color:'+vcol+';">MAE '+fmt(st[maeKey],4)+' | RMSE '+fmt(st[rmseKey],4)+' | Corr '+fmt(st[corrKey],4)+'</span>' +
      '</div>' +
      '<div class="card-body">' +
        '<div class="pred-stats-row">' +
          '<div class="pred-stat-card"><div class="ps-val" style="color:var(--blue);">'+st[maeKey].toFixed(4)+'</div><div class="ps-lbl">MAE</div></div>' +
          '<div class="pred-stat-card"><div class="ps-val" style="color:var(--amber);">'+st[rmseKey].toFixed(4)+'</div><div class="ps-lbl">RMSE</div></div>' +
          '<div class="pred-stat-card"><div class="ps-val" style="color:var(--green);">'+st[corrKey].toFixed(4)+'</div><div class="ps-lbl">Correlation</div></div>' +
          '<div class="pred-stat-card"><div class="ps-val" style="color:var(--blue);">'+fmt(st[r2Key],4)+'</div><div class="ps-lbl">R²</div></div>' +
          '<div class="pred-stat-card"><div class="ps-val" style="color:var(--green);">'+fmt(st[ssimKey],4)+'</div><div class="ps-lbl">SSIM</div></div>' +
          '<div class="pred-stat-card"><div class="ps-val" style="color:var(--purple);">'+fmt(st[f1Key],4)+'</div><div class="ps-lbl">Occupancy F1</div></div>' +
          '<div class="pred-stat-card"><div class="ps-val">'+st.nonzero_actual+'</div><div class="ps-lbl">NonZero Actual</div></div>' +
          '<div class="pred-stat-card"><div class="ps-val">'+st.nonzero_pred+'</div><div class="ps-lbl">NonZero Pred</div></div>' +
        '</div>' +
        '<div class="heatmap-row">' +
          '<div class="heatmap-panel">' +
            '<div class="hm-title actual">Actual (실제값)</div>' +
            '<canvas id="'+aid+'"></canvas>' +
            '<div class="hm-colorbar"><span>0</span><canvas id="'+cbaid+'" width="200" height="12"></canvas><span>'+globalMax.toFixed(2)+'</span></div>' +
          '</div>' +
          '<div class="heatmap-panel">' +
            '<div class="hm-title pred">Predicted (예측값)</div>' +
            '<canvas id="'+pid+'"></canvas>' +
            '<div class="hm-colorbar"><span>0</span><canvas id="'+cbpid+'" width="200" height="12"></canvas><span>'+globalMax.toFixed(2)+'</span></div>' +
          '</div>' +
          '<div class="heatmap-panel">' +
            '<div class="hm-title diff">|Error| (오차)</div>' +
            '<canvas id="'+did+'"></canvas>' +
            '<div class="hm-colorbar"><span>0</span><canvas id="'+cbdid+'" width="200" height="12"></canvas><span>'+errMax.toFixed(2)+'</span></div>' +
          '</div>' +
        '</div>' +
      '</div>' +
    '</div>';
  }
  wrap.innerHTML = html;

  for (var vi = 0; vi < PRED_VERSIONS.length; vi++) {
    var vk = PRED_VERSIONS[vi];
    var s = PRED_GRIDS[vk];
    if (!s) continue;
    var aGrid = s[actKey];
    var pGrid = s[predKey];

    var diffGrid = [];
    for (var r = 0; r < 66; r++) {
      diffGrid[r] = [];
      for (var c = 0; c < 66; c++) {
        diffGrid[r][c] = Math.abs(aGrid[r][c] - pGrid[r][c]);
      }
    }

    drawHeatmap('hm-actual-'+vk, aGrid, globalMax, blueColormap);
    drawHeatmap('hm-pred-'+vk, pGrid, globalMax, greenColormap);
    drawHeatmap('hm-diff-'+vk, diffGrid, errMax, redColormap);
    drawColorbar('cb-actual-'+vk, blueColormap);
    drawColorbar('cb-pred-'+vk, greenColormap);
    drawColorbar('cb-diff-'+vk, redColormap);
  }
}

/* Init */
function _safe(fn, label) { try { fn(); } catch (e) { console.error(label, e); } }

// 키 지표/레지스트리/서비스 상태는 동적 데이터 로드와 독립적으로 항상 갱신
refreshAll();
setInterval(refreshAll, REFRESH);

// 모델 구성/학습 분석은 동적 데이터 로드 후 렌더 (실패해도 위 갱신엔 영향 없음)
loadDynamicData()
  .catch(function(e) { console.error('loadDynamicData', e); })
  .then(function() { _safe(renderModelArchTab, 'renderModelArchTab'); });
