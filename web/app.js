/* VN Vector Map — deck.gl OrthographicView atlas */

const NEON_PALETTE = [
  [0, 240, 255], [255, 64, 160], [120, 255, 100], [255, 200, 40],
  [170, 100, 255], [255, 110, 60], [60, 180, 255], [255, 255, 110],
];

const state = {
  points: [],
  filtered: [],
  byId: new Map(),
  neighbors: {},
  clusters: [],
  selected: null,
  zoom: 8.2,
  viewState: { target: [0, 0, 0], zoom: 8.2, minZoom: 5, maxZoom: 16 },
};

function clusterColor(cid) {
  if (cid < 0) return [90, 98, 120, 110];
  const c = NEON_PALETTE[cid % NEON_PALETTE.length];
  return [c[0], c[1], c[2], 210];
}

let deckgl = null;

async function init() {
  const [pts, nbrs, cls] = await Promise.all([
    fetch("data/points.json").then((r) => r.json()),
    fetch("data/neighbors.json").then((r) => r.json()),
    fetch("data/clusters.json").then((r) => r.json()),
  ]);

  state.points = pts;
  state.neighbors = nbrs;
  state.clusters = cls;
  pts.forEach((p) => state.byId.set(p.id, p));

  deckgl = new deck.DeckGL({
    container: "map-container",
    views: new deck.OrthographicView({ id: "ortho" }),
    initialViewState: state.viewState,
    controller: { dragRotate: false, touchRotate: false },
    onViewStateChange: ({ viewState }) => {
      state.viewState = viewState;
      state.zoom = viewState.zoom;
      renderLayers();
    },
    getTooltip: ({ object }) =>
      object && object.title
        ? { text: `${object.title} (${object.year || "?"}) • ${object.olang || "?"}` }
        : null,
  });

  bindControls();
  applyFilters();
}

function applyFilters() {
  const lang = document.getElementById("filter-lang").value;
  const len = document.getElementById("filter-length").value;
  const yMin = parseInt(document.getElementById("filter-year-min").value || "1980", 10);
  const yMax = parseInt(document.getElementById("filter-year-max").value || "2026", 10);
  const minRating = parseFloat(document.getElementById("filter-rating").value || "0");
  const showAdult = document.getElementById("toggle-adult").checked;

  state.filtered = state.points.filter((p) => {
    if (!showAdult && p.adult_flag) return false;
    if (lang && p.olang !== lang) return false;
    if (len && String(p.length) !== len) return false;
    if (p.year && (p.year < yMin || p.year > yMax)) return false;
    if (minRating > 0 && (p.rating === null || p.rating < minRating)) return false;
    return true;
  });

  document.getElementById("counter").textContent =
    `${state.filtered.length.toLocaleString()} / ${state.points.length.toLocaleString()}`;
  renderLayers();
}

function selectVN(vn) {
  state.selected = vn;
  state.viewState = {
    ...state.viewState,
    target: [vn.x, vn.y, 0],
    zoom: Math.max(state.zoom, 11.5),
    transitionDuration: 500,
  };
  deckgl.setProps({ initialViewState: state.viewState });
  renderDetail(vn);
  renderLayers();
}

function renderDetail(vn) {
  const panel = document.getElementById("right-panel");
  panel.classList.remove("hidden");

  const showAdult = document.getElementById("toggle-adult").checked;
  const cover = document.getElementById("detail-cover");
  if (vn.image_url) {
    cover.src = vn.image_url;
    cover.style.display = "block";
    const isExplicit = (vn.image_sexual || 0) > 1.0 || (vn.image_violence || 0) > 1.0;
    cover.classList.toggle("blurred", isExplicit && !showAdult);
  } else {
    cover.style.display = "none";
  }

  document.getElementById("detail-title").textContent = vn.title;
  const devs = (vn.developers || []).join(", ") || "Unknown";
  document.getElementById("detail-meta").textContent =
    `${vn.year || "?"} • ${vn.olang || "?"} • Rating: ${vn.rating ?? "N/A"} (${vn.votecount} votes) • Dev: ${devs}`;

  const tagsEl = document.getElementById("detail-tags");
  tagsEl.innerHTML = "";
  (vn.tags || []).forEach((t) => {
    const span = document.createElement("span");
    span.className = "tag";
    span.textContent = t;
    tagsEl.appendChild(span);
  });

  document.getElementById("detail-desc").textContent = vn.description || "No description available.";

  const nbrList = document.getElementById("neighbor-list");
  nbrList.innerHTML = "";
  (state.neighbors[vn.id] || []).forEach((nid) => {
    const n = state.byId.get(nid);
    if (!n) return;
    const li = document.createElement("li");
    li.textContent = `${n.title} (${n.year || "?"})`;
    li.onclick = () => selectVN(n);
    nbrList.appendChild(li);
  });
}

function renderLayers() {
  if (!deckgl) return;
  const layers = [
    new deck.ScatterplotLayer({
      id: "vns",
      data: state.filtered,
      getPosition: (d) => [d.x, d.y],
      getFillColor: (d) => clusterColor(d.cluster),
      getRadius: (d) => (state.selected && state.selected.id === d.id ? 0.012 : 0.0045),
      radiusUnits: "common",
      radiusMinPixels: 2.2,
      radiusMaxPixels: 14,
      pickable: true,
      onClick: ({ object }) => object && selectVN(object),
    }),
  ];

  if (state.selected) {
    const nbrIds = state.neighbors[state.selected.id] || [];
    const lines = nbrIds
      .map((id) => state.byId.get(id))
      .filter(Boolean)
      .map((n) => ({ src: [state.selected.x, state.selected.y], dst: [n.x, n.y] }));

    layers.push(
      new deck.LineLayer({
        id: "neighbor-lines",
        data: lines,
        getSourcePosition: (d) => d.src,
        getTargetPosition: (d) => d.dst,
        getColor: [0, 240, 255, 160],
        getWidth: 1.5,
      })
    );
  }

  if (state.zoom < 10.5) {
    layers.push(
      new deck.TextLayer({
        id: "cluster-labels",
        data: state.clusters,
        getPosition: (d) => [d.centroid[0], d.centroid[1]],
        getText: (d) => d.label,
        getColor: [235, 240, 255, 200],
        getSize: 12,
        sizeUnits: "pixels",
        outlineWidth: 2,
        outlineColor: [5, 6, 10, 220],
      })
    );
  } else {
    layers.push(
      new deck.TextLayer({
        id: "vn-titles",
        data: state.filtered.slice(0, 600),
        getPosition: (d) => [d.x, d.y],
        getText: (d) => d.title,
        getColor: [220, 230, 245, 210],
        getSize: 11,
        sizeUnits: "pixels",
        getPixelOffset: [0, -10],
      })
    );
  }

  deckgl.setProps({ layers });
}

function bindControls() {
  ["filter-lang", "filter-length", "filter-year-min", "filter-year-max", "toggle-adult"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => {
      applyFilters();
      if (state.selected) renderDetail(state.selected);
    });
  });

  const ratingInput = document.getElementById("filter-rating");
  ratingInput.addEventListener("input", () => {
    document.getElementById("rating-val").textContent = parseFloat(ratingInput.value).toFixed(1);
    applyFilters();
  });

  document.getElementById("close-detail").addEventListener("click", () => {
    document.getElementById("right-panel").classList.add("hidden");
    state.selected = null;
    renderLayers();
  });

  const searchInput = document.getElementById("search-input");
  const acList = document.getElementById("autocomplete-list");
  searchInput.addEventListener("input", () => {
    const q = searchInput.value.trim().toLowerCase();
    acList.innerHTML = "";
    if (!q) {
      acList.classList.add("hidden");
      return;
    }
    const matches = state.filtered
      .filter((p) => p.title.toLowerCase().includes(q) || String(p.year || "").includes(q) || (p.olang || "").includes(q))
      .slice(0, 12);
    if (!matches.length) {
      acList.classList.add("hidden");
      return;
    }
    matches.forEach((m) => {
      const li = document.createElement("li");
      li.textContent = `${m.title} (${m.year || "?"}, ${m.olang || "?"})`;
      li.onclick = () => {
        acList.classList.add("hidden");
        searchInput.value = m.title;
        selectVN(m);
      };
      acList.appendChild(li);
    });
    acList.classList.remove("hidden");
  });
}

init();
