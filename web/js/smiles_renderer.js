/**
 * Pure JavaScript SMILES Parser, Molecular Descriptor Calculator & 2D SVG Renderer.
 * Zero external dependencies — runs completely offline in the browser.
 */

const ATOMIC_WEIGHTS = {
  H: 1.008, B: 10.81, C: 12.011, N: 14.007, O: 15.999,
  F: 18.998, P: 30.974, S: 32.06, Cl: 35.45, Br: 79.904, I: 126.904,
};

const DEFAULT_VALENCE = {
  B: 3, C: 4, N: 3, O: 2, F: 1, P: 3, S: 2, Cl: 1, Br: 1, I: 1,
};

const ELEMENT_COLORS = {
  C: "#cbd5e1",
  N: "#38bdf8",
  O: "#f43f5e",
  S: "#facc15",
  P: "#fb923c",
  F: "#4ade80",
  Cl: "#22c55e",
  Br: "#a16207",
  I: "#c084fc",
  B: "#f472b6",
  H: "#94a3b8",
};

/**
 * Parse a SMILES string into an atom/bond graph.
 * Returns { valid, error, atoms, bonds }
 */
export function parseSmiles(smiles) {
  const s = (smiles || "").trim();
  if (!s) {
    return { valid: false, error: "Empty SMILES string", atoms: [], bonds: [] };
  }

  const atoms = [];
  const bonds = [];
  const stack = [];
  const ringClosures = new Map(); // ringId -> { atomIdx, order }

  let prevAtom = -1;
  let pendingBondOrder = null;
  let i = 0;

  const addBond = (a, b, order, aromatic) => {
    if (a === b) return;
    // Avoid duplicate bonds
    for (const existing of bonds) {
      if ((existing.a === a && existing.b === b) || (existing.a === b && existing.b === a)) {
        return;
      }
    }
    bonds.push({ a, b, order, aromatic });
  };

  while (i < s.length) {
    const ch = s[i];

    // Whitespace ends SMILES if trailing metadata exists, or invalid
    if (ch === " " || ch === "\t") {
      break;
    }

    // Disconnected component '.'
    if (ch === ".") {
      prevAtom = -1;
      pendingBondOrder = null;
      i++;
      continue;
    }

    // Branching
    if (ch === "(") {
      stack.push({ prevAtom, pendingBondOrder });
      pendingBondOrder = null;
      i++;
      continue;
    }
    if (ch === ")") {
      if (stack.length === 0) {
        return { valid: false, error: `Unmatched ')' at position ${i}`, atoms: [], bonds: [] };
      }
      const state = stack.pop();
      prevAtom = state.prevAtom;
      pendingBondOrder = state.pendingBondOrder;
      i++;
      continue;
    }

    // Bond symbols
    if (ch === "-" || ch === "=" || ch === "#" || ch === ":" || ch === "/" || ch === "\\") {
      if (ch === "=") pendingBondOrder = 2;
      else if (ch === "#") pendingBondOrder = 3;
      else if (ch === ":") pendingBondOrder = 1.5;
      else pendingBondOrder = 1;
      i++;
      continue;
    }

    // Ring closure digits
    if ((ch >= "0" && ch <= "9") || ch === "%") {
      let ringId = "";
      if (ch === "%") {
        if (i + 2 >= s.length) {
          return { valid: false, error: `Incomplete %ring at position ${i}`, atoms: [], bonds: [] };
        }
        ringId = s.slice(i + 1, i + 3);
        if (!/^\d\d$/.test(ringId)) {
          return { valid: false, error: `Invalid %ring '${ringId}' at position ${i}`, atoms: [], bonds: [] };
        }
        i += 3;
      } else {
        ringId = ch;
        i++;
      }

      if (prevAtom < 0) {
        return { valid: false, error: `Ring closure '${ringId}' without preceding atom`, atoms: [], bonds: [] };
      }

      if (ringClosures.has(ringId)) {
        const open = ringClosures.get(ringId);
        ringClosures.delete(ringId);
        let order = pendingBondOrder ?? open.order;
        let aromatic = false;
        if (order === null) {
          if (atoms[open.atomIdx].aromatic && atoms[prevAtom].aromatic) {
            order = 1.5;
            aromatic = true;
          } else {
            order = 1;
          }
        }
        addBond(open.atomIdx, prevAtom, order, aromatic);
        pendingBondOrder = null;
      } else {
        ringClosures.set(ringId, { atomIdx: prevAtom, order: pendingBondOrder });
        pendingBondOrder = null;
      }
      continue;
    }

    // Bracket atom [...]
    if (ch === "[") {
      const closeIdx = s.indexOf("]", i + 1);
      if (closeIdx === -1) {
        return { valid: false, error: `Unclosed '[' at position ${i}`, atoms: [], bonds: [] };
      }
      const inside = s.slice(i + 1, closeIdx);
      const parsed = parseBracketAtom(inside);
      if (!parsed) {
        return { valid: false, error: `Invalid bracket atom '[${inside}]'`, atoms: [], bonds: [] };
      }
      const idx = atoms.length;
      atoms.push({
        id: idx,
        element: parsed.element,
        aromatic: parsed.aromatic,
        charge: parsed.charge,
        explicitH: parsed.explicitH,
        bracket: true,
        neighbors: [],
      });

      if (prevAtom >= 0) {
        let order = pendingBondOrder;
        let aromatic = false;
        if (order === null) {
          if (atoms[prevAtom].aromatic && parsed.aromatic) {
            order = 1.5;
            aromatic = true;
          } else {
            order = 1;
          }
        }
        addBond(prevAtom, idx, order, aromatic);
      }
      prevAtom = idx;
      pendingBondOrder = null;
      i = closeIdx + 1;
      continue;
    }

    // Organic subset atom
    let element = null;
    let aromatic = false;
    if (ch === "C" && s[i + 1] === "l") {
      element = "Cl";
      i += 2;
    } else if (ch === "B" && s[i + 1] === "r") {
      element = "Br";
      i += 2;
    } else if ("BCNOPSFI".includes(ch)) {
      element = ch;
      i++;
    } else if ("bcnops".includes(ch)) {
      element = ch.toUpperCase();
      aromatic = true;
      i++;
    } else {
      return { valid: false, error: `Unexpected character '${ch}' at position ${i}`, atoms: [], bonds: [] };
    }

    const idx = atoms.length;
    atoms.push({
      id: idx,
      element,
      aromatic,
      charge: 0,
      explicitH: null,
      bracket: false,
      neighbors: [],
    });

    if (prevAtom >= 0) {
      let order = pendingBondOrder;
      let isAromBond = false;
      if (order === null) {
        if (atoms[prevAtom].aromatic && aromatic) {
          order = 1.5;
          isAromBond = true;
        } else {
          order = 1;
        }
      }
      addBond(prevAtom, idx, order, isAromBond);
    }

    prevAtom = idx;
    pendingBondOrder = null;
  }

  if (stack.length > 0) {
    return { valid: false, error: "Unclosed '(' branch", atoms: [], bonds: [] };
  }
  if (ringClosures.size > 0) {
    const unclosed = Array.from(ringClosures.keys()).join(", ");
    return { valid: false, error: `Unclosed ring(s): ${unclosed}`, atoms: [], bonds: [] };
  }
  if (atoms.length === 0) {
    return { valid: false, error: "No atoms parsed", atoms: [], bonds: [] };
  }

  // Build adjacency & compute implicit hydrogens
  for (const b of bonds) {
    atoms[b.a].neighbors.push({ id: b.b, order: b.order });
    atoms[b.b].neighbors.push({ id: b.a, order: b.order });
  }

  for (const atom of atoms) {
    if (atom.explicitH !== null) {
      atom.hCount = atom.explicitH;
    } else if (atom.bracket) {
      atom.hCount = 0;
    } else {
      const bondSum = atom.neighbors.reduce((acc, n) => acc + (n.order === 1.5 ? 1.5 : n.order), 0);
      const val = DEFAULT_VALENCE[atom.element] ?? 0;
      const diff = val - Math.ceil(bondSum);
      atom.hCount = Math.max(0, diff);
    }
  }

  return { valid: true, error: null, atoms, bonds };
}

function parseBracketAtom(inside) {
  // Match optional isotope, element symbol, optional chirality, optional H count, optional charge
  const m = inside.match(/^\d*([A-Z][a-z]?|[bcnops])(?:@{1,2})?(?:H(\d*))?([+-]\d*|\+{1,2}|-{1,2})?(?::\d+)?$/);
  if (!m) return null;
  const rawEl = m[1];
  const aromatic = rawEl === rawEl.toLowerCase();
  const element = aromatic ? rawEl.toUpperCase() : rawEl;
  const explicitH = m[2] !== undefined ? (m[2] === "" ? 1 : parseInt(m[2], 10)) : 0;
  let charge = 0;
  if (m[3]) {
    const cStr = m[3];
    if (cStr === "+") charge = 1;
    else if (cStr === "-") charge = -1;
    else if (cStr === "++") charge = 2;
    else if (cStr === "--") charge = -2;
    else charge = parseInt(cStr, 10) || 0;
  }
  return { element, aromatic, explicitH, charge };
}

/**
 * Compute molecular descriptors from a parsed SMILES graph.
 */
export function computeDescriptors(parsed) {
  if (!parsed || !parsed.valid) {
    return null;
  }
  const { atoms, bonds } = parsed;
  const counts = {};
  let heavyAtoms = 0;
  let totalH = 0;
  let hbd = 0;
  let hba = 0;
  let aromaticAtoms = 0;

  for (const a of atoms) {
    if (a.element !== "H") {
      heavyAtoms++;
      counts[a.element] = (counts[a.element] || 0) + 1;
    }
    totalH += a.hCount;
    if (a.aromatic) aromaticAtoms++;
    if ((a.element === "N" || a.element === "O") && a.hCount > 0) {
      hbd++;
    }
    if (a.element === "N" || a.element === "O") {
      hba++;
    }
  }
  if (totalH > 0) {
    counts.H = (counts.H || 0) + totalH;
  }

  let mw = 0;
  for (const [el, cnt] of Object.entries(counts)) {
    mw += (ATOMIC_WEIGHTS[el] || 12.011) * cnt;
  }

  // Connected components for cyclomatic ring count: R = E - V + C
  const visited = new Uint8Array(atoms.length);
  let components = 0;
  for (let i = 0; i < atoms.length; i++) {
    if (!visited[i]) {
      components++;
      const q = [i];
      visited[i] = 1;
      while (q.length > 0) {
        const cur = q.pop();
        for (const nb of atoms[cur].neighbors) {
          if (!visited[nb.id]) {
            visited[nb.id] = 1;
            q.push(nb.id);
          }
        }
      }
    }
  }
  const rings = Math.max(0, bonds.length - atoms.length + components);

  // Hill system formula
  const parts = [];
  if (counts.C) {
    parts.push(`C${counts.C > 1 ? counts.C : ""}`);
    if (counts.H) parts.push(`H${counts.H > 1 ? counts.H : ""}`);
  }
  for (const el of Object.keys(counts).sort()) {
    if (el === "C" || el === "H") continue;
    parts.push(`${el}${counts[el] > 1 ? counts[el] : ""}`);
  }
  if (!counts.C && counts.H) {
    parts.unshift(`H${counts.H > 1 ? counts.H : ""}`);
  }

  const lipinskiViolations =
    (mw > 500 ? 1 : 0) + (hbd > 5 ? 1 : 0) + (hba > 10 ? 1 : 0);

  return {
    formula: parts.join(""),
    mw: mw.toFixed(1),
    heavyAtoms,
    rings,
    aromaticAtoms,
    hbd,
    hba,
    lipinskiOk: lipinskiViolations === 0,
    lipinskiViolations,
  };
}

/**
 * Find small rings (cycles of size 3..8) for 2D layout & aromatic ring rendering.
 */
function findRings(atoms) {
  const n = atoms.length;
  const rings = [];
  const seenKeys = new Set();

  // BFS shortest cycle through each edge
  for (let start = 0; start < n; start++) {
    for (const nb of atoms[start].neighbors) {
      const target = nb.id;
      if (target < start) continue;
      // BFS from start to target without using direct edge (start, target)
      const parent = new Int32Array(n).fill(-1);
      const dist = new Int32Array(n).fill(-1);
      const q = [start];
      dist[start] = 0;
      let found = false;
      while (q.length > 0 && !found) {
        const u = q.shift();
        if (dist[u] >= 7) break;
        for (const e of atoms[u].neighbors) {
          const v = e.id;
          if ((u === start && v === target) || (u === target && v === start)) continue;
          if (dist[v] === -1) {
            dist[v] = dist[u] + 1;
            parent[v] = u;
            if (v === target) {
              found = true;
              break;
            }
            q.push(v);
          }
        }
      }
      if (found) {
        const cycle = [];
        let cur = target;
        while (cur !== -1) {
          cycle.push(cur);
          cur = parent[cur];
        }
        if (cycle.length >= 3 && cycle.length <= 8) {
          const key = [...cycle].sort((a, b) => a - b).join(",");
          if (!seenKeys.has(key)) {
            seenKeys.add(key);
            rings.push(cycle);
          }
        }
      }
    }
  }
  return rings;
}

/**
 * Compute 2D coordinates for a molecular graph using ring-aware placement + force relaxation.
 */
function layoutMolecule(atoms, bonds) {
  const n = atoms.length;
  const coords = new Array(n).fill(null);
  const bondLen = 30;
  const rings = findRings(atoms);

  // Map atom -> rings containing it
  const atomRings = Array.from({ length: n }, () => []);
  rings.forEach((r, rIdx) => {
    for (const a of r) atomRings[a].push(rIdx);
  });

  const placed = new Uint8Array(n);

  const placeRing = (rIdx, anchorAtom = -1, anchorAngle = 0) => {
    const ring = rings[rIdx];
    const k = ring.length;
    const radius = bondLen / (2 * Math.sin(Math.PI / k));

    let cx = 0;
    let cy = 0;
    let startPos = 0;
    let baseAngle = anchorAngle;

    // Check if any atoms in this ring are already placed (e.g., fused or spiro ring)
    const already = [];
    for (let i = 0; i < k; i++) {
      if (placed[ring[i]]) already.push(i);
    }

    if (already.length >= 2) {
      // Fused ring: reflect across the shared bond
      const i0 = already[0];
      const i1 = already[1];
      const p0 = coords[ring[i0]];
      const p1 = coords[ring[i1]];
      const mx = (p0.x + p1.x) / 2;
      const my = (p0.y + p1.y) / 2;
      const dx = p1.x - p0.x;
      const dy = p1.y - p0.y;
      const len = Math.hypot(dx, dy) || bondLen;
      const nx = -dy / len;
      const ny = dx / len;
      const apothem = radius * Math.cos(Math.PI / k);

      // Pick side away from average of placed neighbors
      let sumX = 0;
      let sumY = 0;
      let cnt = 0;
      for (let i = 0; i < n; i++) {
        if (placed[i]) {
          sumX += coords[i].x;
          sumY += coords[i].y;
          cnt++;
        }
      }
      const avgX = cnt ? sumX / cnt : 0;
      const avgY = cnt ? sumY / cnt : 0;
      const c1x = mx + nx * apothem;
      const c1y = my + ny * apothem;
      const c2x = mx - nx * apothem;
      const c2y = my - ny * apothem;
      const d1 = Math.hypot(c1x - avgX, c1y - avgY);
      const d2 = Math.hypot(c2x - avgX, c2y - avgY);
      cx = d1 >= d2 ? c1x : c2x;
      cy = d1 >= d2 ? c1y : c2y;

      const a0 = Math.atan2(p0.y - cy, p0.x - cx);
      const a1 = Math.atan2(p1.y - cy, p1.x - cx);
      let step = (2 * Math.PI) / k;
      // Determine direction (clockwise or ccw)
      let diff = ((a1 - a0 + Math.PI * 3) % (Math.PI * 2)) - Math.PI;
      if ((i1 - i0 + k) % k !== 1) {
        diff = -diff;
      }
      if (diff < 0) step = -step;

      for (let offset = 0; offset < k; offset++) {
        const idx = (i0 + offset) % k;
        const atomId = ring[idx];
        if (!placed[atomId]) {
          const ang = a0 + offset * step;
          coords[atomId] = { x: cx + radius * Math.cos(ang), y: cy + radius * Math.sin(ang) };
          placed[atomId] = 1;
        }
      }
      return;
    } else if (already.length === 1) {
      startPos = already[0];
      const p = coords[ring[startPos]];
      cx = p.x + radius * Math.cos(anchorAngle);
      cy = p.y + radius * Math.sin(anchorAngle);
      baseAngle = anchorAngle + Math.PI;
    } else if (anchorAtom >= 0 && placed[anchorAtom]) {
      const p = coords[anchorAtom];
      cx = p.x + (bondLen + radius) * Math.cos(anchorAngle);
      cy = p.y + (bondLen + radius) * Math.sin(anchorAngle);
      baseAngle = anchorAngle + Math.PI;
    }

    const step = (2 * Math.PI) / k;
    for (let offset = 0; offset < k; offset++) {
      const idx = (startPos + offset) % k;
      const atomId = ring[idx];
      if (!placed[atomId]) {
        const ang = baseAngle + offset * step;
        coords[atomId] = { x: cx + radius * Math.cos(ang), y: cy + radius * Math.sin(ang) };
        placed[atomId] = 1;
      }
    }
  };

  // BFS traversal to place all connected components
  let compOffsetX = 0;
  for (let root = 0; root < n; root++) {
    if (placed[root]) continue;

    if (atomRings[root].length > 0) {
      placeRing(atomRings[root][0]);
    } else {
      coords[root] = { x: compOffsetX, y: 0 };
      placed[root] = 1;
    }

    const queue = [root];
    // Ensure all atoms of initial ring are in queue
    for (let i = 0; i < n; i++) {
      if (placed[i] && i !== root) queue.push(i);
    }

    while (queue.length > 0) {
      const u = queue.shift();
      const unplacedNeighbors = atoms[u].neighbors.filter((nb) => !placed[nb.id]);
      if (unplacedNeighbors.length === 0) continue;

      // Compute outgoing base angle away from already-placed neighbors
      const placedNeighbors = atoms[u].neighbors.filter((nb) => placed[nb.id]);
      let outAngle = 0;
      if (placedNeighbors.length === 1) {
        const pnb = coords[placedNeighbors[0].id];
        const dx = coords[u].x - pnb.x;
        const dy = coords[u].y - pnb.y;
        const inAng = Math.atan2(dy, dx);
        // Zig-zag 60 deg alternates
        outAngle = inAng + (u % 2 === 0 ? Math.PI / 3 : -Math.PI / 3);
      } else if (placedNeighbors.length >= 2) {
        let sx = 0;
        let sy = 0;
        for (const p of placedNeighbors) {
          sx += coords[u].x - coords[p.id].x;
          sy += coords[u].y - coords[p.id].y;
        }
        outAngle = Math.atan2(sy, sx);
      }

      const spread = (2 * Math.PI) / Math.max(3, unplacedNeighbors.length + placedNeighbors.length);
      unplacedNeighbors.forEach((nb, idx) => {
        if (placed[nb.id]) return;
        const ang = outAngle + (idx - (unplacedNeighbors.length - 1) / 2) * spread;
        if (atomRings[nb.id].length > 0) {
          coords[nb.id] = {
            x: coords[u].x + bondLen * Math.cos(ang),
            y: coords[u].y + bondLen * Math.sin(ang),
          };
          placed[nb.id] = 1;
          for (const rIdx of atomRings[nb.id]) {
            placeRing(rIdx, nb.id, ang);
            for (const ra of rings[rIdx]) {
              if (!queue.includes(ra)) queue.push(ra);
            }
          }
        } else {
          coords[nb.id] = {
            x: coords[u].x + bondLen * Math.cos(ang),
            y: coords[u].y + bondLen * Math.sin(ang),
          };
          placed[nb.id] = 1;
        }
        queue.push(nb.id);
      });
    }

    // Shift next disconnected component
    let maxX = compOffsetX;
    for (let i = 0; i < n; i++) {
      if (placed[i] && coords[i].x > maxX) maxX = coords[i].x;
    }
    compOffsetX = maxX + 70;
  }

  // Light spring relaxation to resolve overlaps while preserving bond lengths
  for (let iter = 0; iter < 35; iter++) {
    const fx = new Float64Array(n);
    const fy = new Float64Array(n);

    // Bond length spring
    for (const b of bonds) {
      const dx = coords[b.b].x - coords[b.a].x;
      const dy = coords[b.b].y - coords[b.a].y;
      const d = Math.hypot(dx, dy) || 0.01;
      const diff = (d - bondLen) * 0.18;
      const ux = (dx / d) * diff;
      const uy = (dy / d) * diff;
      fx[b.a] += ux;
      fy[b.a] += uy;
      fx[b.b] -= ux;
      fy[b.b] -= uy;
    }

    // Non-bonded repulsion
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = coords[j].x - coords[i].x;
        const dy = coords[j].y - coords[i].y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bondLen * bondLen * 1.4 && d2 > 0.01) {
          const d = Math.sqrt(d2);
          const rep = ((bondLen * 1.15 - d) / d) * 0.14;
          fx[i] -= dx * rep;
          fy[i] -= dy * rep;
          fx[j] += dx * rep;
          fy[j] += dy * rep;
        }
      }
    }

    for (let i = 0; i < n; i++) {
      coords[i].x += Math.max(-6, Math.min(6, fx[i]));
      coords[i].y += Math.max(-6, Math.min(6, fy[i]));
    }
  }

  return { coords, rings };
}

/**
 * Render a parsed SMILES molecule to an inline SVG string.
 */
export function renderSmilesSvg(smiles, { width = 360, height = 220 } = {}) {
  const parsed = parseSmiles(smiles);
  if (!parsed.valid) {
    return `<svg viewBox="0 0 ${width} ${height}" class="mol-svg" xmlns="http://www.w3.org/2000/svg">
      <text x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="#f43f5e" font-size="13" font-family="monospace">${escapeXml(parsed.error)}</text>
    </svg>`;
  }

  const { atoms, bonds } = parsed;
  const { coords, rings } = layoutMolecule(atoms, bonds);

  // Bounding box
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const c of coords) {
    if (c.x < minX) minX = c.x;
    if (c.x > maxX) maxX = c.x;
    if (c.y < minY) minY = c.y;
    if (c.y > maxY) maxY = c.y;
  }

  const pad = 28;
  const spanX = Math.max(40, maxX - minX);
  const spanY = Math.max(40, maxY - minY);
  const scale = Math.min((width - pad * 2) / spanX, (height - pad * 2) / spanY, 1.45);
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;

  const tx = (x) => width / 2 + (x - cx) * scale;
  const ty = (y) => height / 2 + (y - cy) * scale;

  const lines = [];

  // Aromatic ring inner circles
  for (const ring of rings) {
    const allAromatic = ring.every((a) => atoms[a].aromatic);
    if (allAromatic && ring.length >= 5) {
      let rx = 0, ry = 0;
      for (const a of ring) {
        rx += tx(coords[a].x);
        ry += ty(coords[a].y);
      }
      rx /= ring.length;
      ry /= ring.length;
      const rDist = Math.hypot(tx(coords[ring[0]].x) - rx, ty(coords[ring[0]].y) - ry) * 0.6;
      lines.push(
        `<circle cx="${rx.toFixed(1)}" cy="${ry.toFixed(1)}" r="${rDist.toFixed(1)}" fill="none" stroke="#64748b" stroke-width="1.4" stroke-dasharray="3 2" />`
      );
    }
  }

  // Bonds
  for (const b of bonds) {
    const x1 = tx(coords[b.a].x);
    const y1 = ty(coords[b.a].y);
    const x2 = tx(coords[b.b].x);
    const y2 = ty(coords[b.b].y);
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy) || 1;
    const nx = (-dy / len) * 2.4;
    const ny = (dx / len) * 2.4;

    if (b.order === 2) {
      lines.push(`<line x1="${(x1 + nx).toFixed(1)}" y1="${(y1 + ny).toFixed(1)}" x2="${(x2 + nx).toFixed(1)}" y2="${(y2 + ny).toFixed(1)}" stroke="#94a3b8" stroke-width="1.6" stroke-linecap="round"/>`);
      lines.push(`<line x1="${(x1 - nx).toFixed(1)}" y1="${(y1 - ny).toFixed(1)}" x2="${(x2 - nx).toFixed(1)}" y2="${(y2 - ny).toFixed(1)}" stroke="#94a3b8" stroke-width="1.6" stroke-linecap="round"/>`);
    } else if (b.order === 3) {
      lines.push(`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#94a3b8" stroke-width="1.6" stroke-linecap="round"/>`);
      lines.push(`<line x1="${(x1 + nx * 1.3).toFixed(1)}" y1="${(y1 + ny * 1.3).toFixed(1)}" x2="${(x2 + nx * 1.3).toFixed(1)}" y2="${(y2 + ny * 1.3).toFixed(1)}" stroke="#94a3b8" stroke-width="1.4" stroke-linecap="round"/>`);
      lines.push(`<line x1="${(x1 - nx * 1.3).toFixed(1)}" y1="${(y1 - ny * 1.3).toFixed(1)}" x2="${(x2 - nx * 1.3).toFixed(1)}" y2="${(y2 - ny * 1.3).toFixed(1)}" stroke="#94a3b8" stroke-width="1.4" stroke-linecap="round"/>`);
    } else {
      lines.push(`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#94a3b8" stroke-width="1.7" stroke-linecap="round"/>`);
    }
  }

  // Heteroatoms & terminal carbons
  for (let i = 0; i < atoms.length; i++) {
    const a = atoms[i];
    const showLabel = a.element !== "C" || a.charge !== 0 || atoms.length <= 2;
    if (!showLabel) continue;
    const x = tx(coords[i].x);
    const y = ty(coords[i].y);
    const color = ELEMENT_COLORS[a.element] || "#e2e8f0";
    let label = a.element;
    if (a.hCount > 0) {
      label += a.hCount === 1 ? "H" : `H${a.hCount}`;
    }
    if (a.charge > 0) label += a.charge === 1 ? "+" : `+${a.charge}`;
    if (a.charge < 0) label += a.charge === -1 ? "-" : `${a.charge}`;

    const boxW = label.length * 7.2 + 4;
    lines.push(`<rect x="${(x - boxW / 2).toFixed(1)}" y="${(y - 7).toFixed(1)}" width="${boxW.toFixed(1)}" height="14" rx="3" fill="#0b1120" />`);
    lines.push(`<text x="${x.toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="middle" fill="${color}" font-size="11" font-weight="600" font-family="ui-monospace, SFMono-Regular, monospace">${escapeXml(label)}</text>`);
  }

  return `<svg viewBox="0 0 ${width} ${height}" class="mol-svg" xmlns="http://www.w3.org/2000/svg">${lines.join("")}</svg>`;
}

function escapeXml(str) {
  return String(str).replace(/[<>&"']/g, (c) => ({
    "<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;", "'": "&apos;",
  }[c]));
}
