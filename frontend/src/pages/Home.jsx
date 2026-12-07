import { useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useAppStore } from '../store/appStore';

const baseName = (p) => String(p).replace(/\\/g, '/').split('/').pop();
const fmtDate = (iso) => {
  if (!iso) return '-';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? '-' : d.toLocaleDateString([], { month: 'short', day: 'numeric', year: 'numeric' });
};

// Arc diagram of the import links between the largest files. All numbers come from GET /stats.
// Files run left to right from "imports others" to "imported by others". The selected file's
// links are coloured (teal = it imports, copper = imports it); every other link stays faint.
const C_OUT = '#0f766e';
const C_IN = '#b45309';

function DependencyMap({ files, edges, selected, onSelect }) {
  const W = 1000;
  const baseY = 195;
  const maxChunks = Math.max(...files.map((f) => f.chunks), 1);
  const names = files.map((f) => f.file_path);
  const shown = edges.filter((e) => e.source !== e.target && names.includes(e.source) && names.includes(e.target));

  const importers = Object.fromEntries(names.map((p) => [p, []]));
  shown.forEach((e) => importers[e.target].push(e.source));
  const layer = {};
  const depth = (p, seen) => {
    if (layer[p] !== undefined) return layer[p];
    const parents = importers[p].filter((q) => !seen.includes(q));
    const d = parents.length ? 1 + Math.max(...parents.map((q) => depth(q, [...seen, p]))) : 0;
    layer[p] = d;
    return d;
  };
  names.forEach((p) => depth(p, []));
  const order = [...files].sort((f, g) => layer[f.file_path] - layer[g.file_path] || g.chunks - f.chunks);

  const pad = 70;
  const pos = {};
  order.forEach((f, i) => {
    pos[f.file_path] = {
      x: order.length === 1 ? W / 2 : pad + (i * (W - 2 * pad)) / (order.length - 1),
      r: 6 + 13 * Math.sqrt(f.chunks / maxChunks),
    };
  });

  const list = shown.map((e, i) => ({ s: e.source, t: e.target, i }));
  const outOff = {};
  const inOff = {};
  order.forEach((f) => {
    const p = f.file_path;
    const step = Math.min(6, pos[p].r * 0.7);
    const outs = list.filter((x) => x.s === p).sort((a, b) => pos[a.t].x - pos[b.t].x);
    const ins = list.filter((x) => x.t === p).sort((a, b) => pos[a.s].x - pos[b.s].x);
    outs.forEach((x, k) => { outOff[x.i] = (k - (outs.length - 1) / 2) * step; });
    ins.forEach((x, k) => { inOff[x.i] = (k - (ins.length - 1) / 2) * step; });
  });

  const outSet = new Set();
  const inSet = new Set();
  shown.forEach((e) => {
    if (e.source === selected) outSet.add(e.target);
    if (e.target === selected) inSet.add(e.source);
  });

  const arcs = list
    .map((x) => {
      const x0 = pos[x.s].x + outOff[x.i];
      const x1 = pos[x.t].x + inOff[x.i];
      const y0 = baseY - pos[x.s].r;
      const y1 = baseY - pos[x.t].r - 3;
      const dist = Math.abs(x1 - x0);
      const ry = Math.min(150, 14 + dist * 0.22);
      const on = x.s === selected || x.t === selected;
      const d = `M${x0.toFixed(1)},${y0.toFixed(1)} A${(dist / 2).toFixed(1)},${ry.toFixed(1)} 0 0 ${x1 > x0 ? 1 : 0} ${x1.toFixed(1)},${y1.toFixed(1)}`;
      return { on, key: x.i, d, out: x.s === selected };
    })
    .sort((a, b) => a.on - b.on);

  return (
    <svg viewBox={`0 0 ${W} 265`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="Import links between files">
      <defs>
        <marker id="ah-out" viewBox="0 0 8 8" refX="6" refY="4" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto">
          <path d="M0,0 L8,4 L0,8 z" fill={C_OUT} />
        </marker>
        <marker id="ah-in" viewBox="0 0 8 8" refX="6" refY="4" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto">
          <path d="M0,0 L8,4 L0,8 z" fill={C_IN} />
        </marker>
      </defs>
      <line x1="40" y1={baseY} x2={W - 40} y2={baseY} stroke="#E2DFD7" strokeWidth="1" />
      {arcs.map((a) =>
        a.on ? (
          <path key={a.key} d={a.d} fill="none" stroke={a.out ? C_OUT : C_IN} strokeWidth="2" markerEnd={`url(#${a.out ? 'ah-out' : 'ah-in'})`} />
        ) : (
          <path key={a.key} d={a.d} fill="none" stroke="#E7E4DC" strokeWidth="0.9" opacity="0.8" />
        )
      )}
      {order.map((f) => {
        const { x, r } = pos[f.file_path];
        const p = f.file_path;
        const sel = p === selected;
        const near = outSet.has(p) || inSet.has(p);
        const fill = sel ? '#18181B' : outSet.has(p) ? C_OUT : inSet.has(p) ? C_IN : '#DDDAD0';
        const lab = sel ? '#18181B' : near ? '#3F3F46' : '#8A8A93';
        const label = baseName(p);
        return (
          <g key={p} style={{ cursor: 'pointer' }} onClick={() => onSelect(p)}>
            <title>{`${p} (${f.chunks} chunks)`}</title>
            <rect x={x - 60} y={baseY - 30} width="120" height="100" fill="transparent" />
            <circle cx={x} cy={baseY} r={r} fill={fill} />
            {sel && <circle cx={x} cy={baseY} r={r + 4} fill="none" stroke="#18181B" strokeWidth="1.3" opacity="0.5" />}
            <text x={x} y={baseY + r + 18} textAnchor="middle" fontSize="11.5" fontFamily="ui-monospace, Menlo, Consolas, monospace" fill={lab} fontWeight={sel ? 700 : 500}>
              {label.length > 16 ? `${label.slice(0, 15)}…` : label}
            </text>
            <text x={x} y={baseY + r + 33} textAnchor="middle" fontSize="10.5" fill={lab}>{`${f.chunks} chunks`}</text>
          </g>
        );
      })}
    </svg>
  );
}

export default function Home() {
  const { currentRepo, repos, server, stats, statsError, refreshStats, publicIndexing } = useAppStore();
  const navigate = useNavigate();
  const [picked, setPicked] = useState('');

  const files = useMemo(() => (currentRepo ? currentRepo.chunks_per_file || [] : []), [currentRepo]);
  const edges = useMemo(() => (currentRepo ? currentRepo.import_edges || [] : []), [currentRepo]);
  const external = currentRepo ? currentRepo.top_external_imports || [] : [];

  const sorted = useMemo(() => [...files].sort((a, b) => b.chunks - a.chunks), [files]);
  const mapFiles = sorted.slice(0, 8);
  const barFiles = sorted.slice(0, 6);
  const total = currentRepo ? currentRepo.chunks : 0;
  const restChunks = total - barFiles.reduce((s, f) => s + f.chunks, 0);
  const restFiles = currentRepo ? currentRepo.files - barFiles.length : 0;

  const selected = files.some((f) => f.file_path === picked) ? picked : mapFiles[0] ? mapFiles[0].file_path : '';
  const selFile = files.find((f) => f.file_path === selected);
  const imports = edges.filter((e) => e.source === selected).map((e) => e.target);
  const importedBy = edges.filter((e) => e.target === selected).map((e) => e.source);
  const list = (arr) => (arr.length ? arr.map(baseName).join(', ') : 'No other indexed file');

  if (!stats && statsError) {
    return (
      <div className="pg">
        <div className="notice notice-red">
          <div style={{ flex: 1 }}>
            <div className="notice-title">Could not load the repository data</div>
            <div className="notice-text">{statsError}</div>
          </div>
          <button type="button" className="notice-x" onClick={refreshStats}>Try again</button>
        </div>
      </div>
    );
  }

  if (!stats) {
    return <div className="pg"><div className="card muted" style={{ fontSize: 12.5 }}>Loading repository data…</div></div>;
  }

  if (!currentRepo) {
    return (
      <div className="pg">
        <div className="card" style={{ textAlign: 'center', padding: '40px 20px' }}>
          <h2 style={{ fontSize: 15, fontWeight: 700, marginBottom: 6 }}>No repository is indexed yet</h2>
          <p className="muted" style={{ fontSize: 12.5, marginBottom: 14 }}>Index a public GitHub repository to see its statistics and ask questions about it.</p>
          <Link to="/index-repo" className="btn btn-primary" style={{ textDecoration: 'none' }}>Index a repository</Link>
        </div>
      </div>
    );
  }

  const askAbout = (path) => {
    navigate('/ask', { state: { prefill: `Explain the role of ${path.replace(/\\/g, '/')} and how it is used` } });
  };

  return (
    <div className="pg">
      <div className="card">
        <div className="row-between">
          <div>
            <div className="row">
              <span className="mono" style={{ fontSize: 15, fontWeight: 700 }}>{currentRepo.repo}</span>
              {currentRepo.ref && <span className="badge badge-gray">{currentRepo.ref}</span>}
              {currentRepo.is_demo && <span className="badge badge-purple">Demo repository</span>}
            </div>
            <div className="sub">
              {currentRepo.is_demo
                ? 'Indexed ahead of time, so you can start asking questions right away.'
                : 'Indexed on this server. Visitor repositories can be removed to make room for others.'}
            </div>
          </div>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12, marginTop: 14, paddingTop: 12, borderTop: '1px solid #E2DFD7' }}>
          <div className="stat-pill"><div className="stat-num">{currentRepo.files}</div><div className="stat-lbl">Files</div></div>
          <div className="stat-pill"><div className="stat-num">{currentRepo.chunks.toLocaleString()}</div><div className="stat-lbl">Code chunks</div></div>
          <div className="stat-pill"><div className="stat-num">{fmtDate(currentRepo.last_synced)}</div><div className="stat-lbl">Last synced</div></div>
          <div className="stat-pill"><div className="stat-num mono">{currentRepo.commit ? currentRepo.commit.slice(0, 7) : '-'}</div><div className="stat-lbl">Commit</div></div>
        </div>
      </div>

      <div className="card">
        <div className="row-between">
          <div>
            <div className="h-section">Import links</div>
            <div className="sub">Arrows point from the importing file to the file it imports. Circle size follows chunk count. The 8 largest files are shown.</div>
          </div>
          <span className="pill">
            {edges.filter((e) => mapFiles.some((f) => f.file_path === e.source) && mapFiles.some((f) => f.file_path === e.target)).length} of {currentRepo.import_edge_count ?? edges.length} import links shown
          </span>
        </div>
        {mapFiles.length ? (
          <>
            <DependencyMap files={mapFiles} edges={edges} selected={selected} onSelect={setPicked} />
            <div className="legend">
              <span><i className="legend-line" style={{ borderColor: '#0f766e' }} />Imports</span>
              <span><i className="legend-line" style={{ borderColor: '#b45309' }} />Imported by</span>
              <span><i className="legend-line" style={{ borderColor: '#E7E4DC' }} />Other links</span>
            </div>
            {!currentRepo.is_demo && (currentRepo.files >= ((publicIndexing && publicIndexing.max_files) || 10) || edges.length === 0) && (
              <div className="notice notice-amber" style={{ marginTop: 8 }}>
                <div className="notice-text">
                  {edges.length === 0
                    ? 'No import links were found between the indexed files. '
                    : 'Only the first files of this repository are indexed, so many imports point to files that are not in the index and show no arrows. '}
                  To see more links, index a single folder that holds the core code (the Folder box on the Index a Repo page).
                </div>
              </div>
            )}
            {external.length > 0 && (
              <p className="sub">Most-used outside packages: {external.map((e) => `${e.name} (${e.files} files)`).join(', ')}</p>
            )}
            {selFile && (
              <div className="step-card" style={{ marginTop: 10 }}>
                <div className="row-between" style={{ alignItems: 'flex-start' }}>
                  <div style={{ minWidth: 0 }}>
                    <div className="mono" style={{ fontSize: 12, fontWeight: 700, marginBottom: 6 }}>{selFile.file_path.replace(/\\/g, '/')}</div>
                    <div className="kv">
                      <span>Chunks</span><span className="mono">{selFile.chunks}</span>
                      <span><i className="legend-line" style={{ borderColor: '#0f766e', width: 10 }} />Imports</span><span className="mono">{list(imports)}</span>
                      <span><i className="legend-line" style={{ borderColor: '#b45309', width: 10 }} />Imported by</span><span className="mono">{list(importedBy)}</span>
                    </div>
                  </div>
                  <button type="button" className="link-btn" onClick={() => askAbout(selFile.file_path)}>Ask about this file →</button>
                </div>
              </div>
            )}
          </>
        ) : (
          <p className="sub" style={{ marginTop: 10 }}>No file data for this repository.</p>
        )}
      </div>

      <div className="card">
        <div className="h-section">Chunks per file</div>
        <div className="sub">Share of indexed chunks in the largest files; the rest are grouped.</div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 9, marginTop: 12 }}>
          {barFiles.map((f) => (
            <div key={f.file_path}>
              <div className="row-between" style={{ fontSize: 11.5, marginBottom: 3 }}>
                <span className="mono">{baseName(f.file_path)}</span>
                <span className="muted">{f.chunks} chunks · {Math.round((f.chunks / total) * 100)}%</span>
              </div>
              <div className="bar-track"><div className="bar-fill" style={{ width: `${(f.chunks / total) * 100}%` }} /></div>
            </div>
          ))}
          {restChunks > 0 && restFiles > 0 && (
            <div>
              <div className="row-between" style={{ fontSize: 11.5, marginBottom: 3 }}>
                <span className="mono">{restFiles} other file{restFiles === 1 ? '' : 's'}</span>
                <span className="muted">{restChunks} chunks · {Math.round((restChunks / total) * 100)}%</span>
              </div>
              <div className="bar-track"><div className="bar-fill" style={{ width: `${(restChunks / total) * 100}%`, background: '#CCC8BD' }} /></div>
            </div>
          )}
        </div>
        <div className="sub" style={{ marginTop: 10 }}>{total.toLocaleString()} chunks in total · {repos.length} repositor{repos.length === 1 ? 'y' : 'ies'} indexed</div>
      </div>

      {server === 'ready' && publicIndexing && publicIndexing.enabled && (
        <div className="row-between">
          <span className="sub">Want to try another project?</span>
          <Link to="/index-repo" className="link-btn" style={{ textDecoration: 'none' }}>Index a repository →</Link>
        </div>
      )}
    </div>
  );
}
