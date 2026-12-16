(() => {
  "use strict";
  const select = id => document.getElementById(id);
  const range = select("step");
  const play = select("play");
  const frame = select("frame");
  const status = select("load-status");
  const retry = select("retry");
  const sensors = select("modality");
  const options = [...sensors.querySelectorAll("input")];
  const views = ["front", "side"];
  const manifestUrl = new URL("frames/manifest.json", document.baseURI);
  const images = new Map();
  let modalities = new Map();
  let modality;
  let target = 0;
  let revision = 0;
  let playing = false;
  let timer;
  let urlTimer;

  if (new URLSearchParams(location.search).get("embed") === "1") {
    document.documentElement.classList.add("embedded");
    if (window.parent !== window && "ResizeObserver" in window) {
      const resize = () => window.parent.postMessage({
        type: "repoint-trajectory-size", height: Math.ceil(document.body.getBoundingClientRect().height)
      }, "*");
      new ResizeObserver(resize).observe(document.body);
    }
  }

  function saveLocation() {
    clearTimeout(urlTimer);
    if (!modality) return;
    const url = new URL(location.href);
    url.searchParams.set("modality", modality.id);
    url.searchParams.set("step", target);
    if (url.href !== location.href) history.replaceState(null, "", url);
  }

  function loadImage(item, view, sensorLabel) {
    const path = item[view];
    if (images.has(path)) return images.get(path);
    const image = new Image();
    image.alt = `${sensorLabel}, ${view} view at diffusion step ${item.step}, over the reference SMPL mesh.`;
    image.decoding = "async";
    image.src = new URL(path, manifestUrl).href;
    const loaded = image.decode().then(() => image).catch(error => {
      if (images.get(path) === loaded) images.delete(path);
      throw error;
    });
    images.set(path, loaded);
    // Bound decoded imagery on small devices. Browsers may reuse their on-disk image cache.
    if (images.size > 28) images.delete(images.keys().next().value);
    return loaded;
  }

  function setPlaying(value) {
    clearTimeout(timer);
    playing = value;
    play.classList.toggle("playing", value);
    select("play-label").textContent = value ? "Pause" : "Play";
    play.setAttribute("aria-label", value ? "Pause trajectory" : "Play trajectory");
  }

  function warmNext(step) {
    if (navigator.connection?.saveData) return;
    const next = modality.frames[step + 1];
    if (next) for (const view of views) loadImage(next, view, modality.label).catch(() => {});
  }

  async function show(step) {
    target = step;
    const requested = ++revision;
    const item = modality.frames[step];
    const last = modality.frames.length - 1;
    range.value = step;
    range.setAttribute("aria-valuetext", `Step ${step} of ${last}`);
    range.style.setProperty("--progress", `${100 * step / last}%`);
    select("step-now").textContent = step;
    frame.setAttribute("aria-busy", "true");
    retry.hidden = true;
    status.hidden = true;
    const pending = setTimeout(() => {
      if (requested === revision) {
        frame.classList.add("pending");
        status.textContent = `Loading ${modality.label}, step ${step}…`;
        status.hidden = false;
      }
    }, 150);
    try {
      const pair = await Promise.all(views.map(view => loadImage(item, view, modality.label)));
      if (requested !== revision) return;
      // Commit both projections before the browser paints the new step.
      views.forEach((view, i) => select(view).replaceChildren(pair[i]));
      frame.dataset.modality = modality.id;
      frame.dataset.step = step;
      frame.classList.remove("pending");
      frame.setAttribute("aria-busy", "false");
      status.hidden = true;
      warmNext(step);
      if (playing && step < last) timer = setTimeout(() => show(step + 1), 120);
      else if (playing) { setPlaying(false); saveLocation(); }
    } catch {
      if (requested !== revision) return;
      setPlaying(false);
      frame.classList.add("pending");
      frame.setAttribute("aria-busy", "false");
      status.textContent = `Could not load ${modality.label}, step ${step}.`;
      status.hidden = false;
      retry.hidden = false;
    } finally {
      clearTimeout(pending);
    }
  }

  function choose(id) {
    modality = modalities.get(id);
    options.find(option => option.value === id).checked = true;
    const points = Number(range.dataset.points).toLocaleString("en-US");
    const count = modality.unique_returns;
    let support = `${points} simulated points`;
    if (count < Number(range.dataset.points)) {
      support = `${count.toLocaleString("en-US")} distinct returns · ${points} input points`;
    }
    if (modality.scattering_cells) {
      support += ` · ${modality.scattering_cells.toLocaleString("en-US")} scattering cells`;
    }
    select("support").textContent = support;
    // A new sensor selection must never be shown above the old sensor's images.
    for (const view of views) select(view).replaceChildren();
  }

  function readLocation() {
    const params = new URLSearchParams(location.search);
    const id = params.get("modality");
    choose(modalities.has(id) ? id : "depth");
    const raw = params.get("step");
    const index = raw !== null && /^\d+$/.test(raw) ? Number(raw) : 0;
    return show(Math.min(index, modality.frames.length - 1));
  }

  async function initialize() {
    retry.hidden = true;
    status.hidden = false;
    status.textContent = "Loading trajectories…";
    try {
      const response = await fetch(manifestUrl);
      if (!response.ok) throw new Error("Trajectory request failed");
      const data = await response.json();
      if (data.steps !== 50 || data.points !== 3000 || !Array.isArray(data.modalities)) {
        throw new Error("Invalid trajectory manifest");
      }
      const lookup = new Map(data.modalities.map(sensor => [sensor.id, sensor]));
      for (const option of options) {
        const sensor = lookup.get(option.value);
        if (!sensor || !Number.isInteger(sensor.unique_returns) || sensor.unique_returns < 1 ||
            sensor.unique_returns > data.points || !Array.isArray(sensor.frames) || sensor.frames.length !== data.steps + 1 ||
            !sensor.frames.every((item, i) => item.step === i && views.every(view => typeof item[view] === "string" && item[view]))) {
          throw new Error("Incomplete trajectory");
        }
      }
      modalities = lookup;
      range.max = data.steps;
      range.dataset.points = data.points;
      select("step-end").textContent = data.steps;
      sensors.disabled = false;
      range.disabled = false;
      play.disabled = false;
      setPlaying(false);
      await readLocation();
    } catch {
      status.textContent = "Could not load the trajectories.";
      status.hidden = false;
      retry.hidden = false;
    }
  }

  sensors.addEventListener("change", event => {
    setPlaying(false);
    choose(event.target.value);
    show(target);
    saveLocation();
  });
  range.addEventListener("input", () => {
    setPlaying(false);
    show(Number(range.value));
    clearTimeout(urlTimer);
    urlTimer = setTimeout(saveLocation, 180);
  });
  range.addEventListener("change", saveLocation);
  play.addEventListener("click", () => {
    if (playing) {
      setPlaying(false);
      saveLocation();
    } else {
      setPlaying(true);
      show(target === modality.frames.length - 1 ? 0 : target + 1);
    }
  });
  retry.addEventListener("click", () => modality ? show(target) : initialize());
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && playing) { setPlaying(false); saveLocation(); }
  });
  window.addEventListener("popstate", () => {
    if (modalities.size) { setPlaying(false); readLocation(); }
  });
  initialize();
})();
