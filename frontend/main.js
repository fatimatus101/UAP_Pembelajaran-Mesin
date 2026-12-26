/* TomatoGuard — frontend logic (vanilla JS) */
(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const state = { model: "ensemble", file: null, previewUrl: null, classes: [], samples: [], metrics: null, result: null, camKey: null, charts: {} };
  const SEVERITY = { aman: "Sehat", sedang: "Waspada", tinggi: "Serius" };
  const MODEL_HINT = {
    cnn: "CNN 4 blok yang dirancang & dilatih dari nol (±1,2 juta parameter) sebagai pembanding.",
    mobilenetv2: "Ringan dan cepat (±2,3 juta parameter), cocok untuk perangkat mobile.",
    resnet50: "Lebih dalam (±24 juta parameter) dengan residual connection.",
    inceptionv3: "Modul Inception memproses beberapa ukuran filter sekaligus (±22 juta parameter).",
    ensemble: "Rata-rata probabilitas semua model, biasanya paling stabil.",
  };
  const MODEL_ORDER = ["cnn", "mobilenetv2", "resnet50", "inceptionv3", "ensemble"];
  const COLORS = { cnn: "#7c3aed", mobilenetv2: "#15803d", resnet50: "#e4572e", inceptionv3: "#0284c7", ensemble: "#64748b" };

  /* ---------------- navbar & reveal ---------------- */
  const nav = $("#nav");
  addEventListener("scroll", () => nav.classList.toggle("is-scrolled", scrollY > 8), { passive: true });
  $("#navToggle").addEventListener("click", () => $("#navLinks").classList.toggle("is-open"));
  $$("#navLinks a").forEach((a) => a.addEventListener("click", () => $("#navLinks").classList.remove("is-open")));

  /* ---------------- halaman (view) ----------------
   * Setiap menu tampil sebagai halaman sendiri: #beranda, #diagnosis, #model, #dataset, #panduan.
   * Halaman dipilih dari hash URL, jadi tombol back/forward browser tetap berfungsi. */
  const VIEWS = ["beranda", "diagnosis", "model", "dataset", "panduan"];
  const currentView = () => {
    const h = decodeURIComponent(location.hash.replace("#", ""));
    return VIEWS.includes(h) ? h : "beranda";
  };
  function showView(view, { scroll = true } = {}) {
    $$("main [data-view]").forEach((el) => {
      const on = el.dataset.view === view;
      el.hidden = !on;
      if (on) { el.classList.remove("view-enter"); void el.offsetWidth; el.classList.add("view-enter"); }
    });
    $$(".nav__link").forEach((l) => l.classList.toggle("is-active", l.getAttribute("href") === `#${view}`));
    document.title = view === "beranda" ? BASE_TITLE : `${VIEW_TITLE[view]} · TomatoGuard`;
    if (scroll) { window.scrollTo(0, 0); document.body.scrollTop = 0; document.documentElement.scrollTop = 0; }
    // grafik yang dibuat saat halaman tersembunyi perlu diukur ulang
    requestAnimationFrame(() => Object.values(state.charts || {}).forEach((c) => c && c.resize && c.resize()));
    $$(".reveal").forEach((el) => el.closest("[data-view]")?.dataset.view === view && el.classList.add("is-in"));
  }
  const BASE_TITLE = document.title;
  const VIEW_TITLE = { diagnosis: "Diagnosis", model: "Perbandingan Model", dataset: "Dataset", panduan: "Panduan Penyakit" };
  addEventListener("hashchange", () => showView(currentView()));
  // klik link ke halaman yang sama tetap kembali ke atas
  document.addEventListener("click", (e) => {
    const a = e.target.closest('a[href^="#"]');
    if (!a) return;
    const target = a.getAttribute("href").slice(1);
    if (VIEWS.includes(target) && target === currentView()) { e.preventDefault(); showView(target); }
  });
  showView(currentView(), { scroll: false });

  const revealObs = new IntersectionObserver((entries) => entries.forEach((e) => e.isIntersecting && e.target.classList.add("is-in")), { threshold: 0.1 });
  $$(".reveal").forEach((el) => revealObs.observe(el));

  function countUp(el, target, { decimals = 0, suffix = "" } = {}) {
    const start = performance.now(), dur = 1200;
    const step = (t) => {
      const k = Math.min(1, (t - start) / dur), v = target * (1 - Math.pow(1 - k, 3));
      el.textContent = v.toLocaleString("id-ID", { minimumFractionDigits: decimals, maximumFractionDigits: decimals }) + suffix;
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  /* ---------------- data loading ---------------- */
  const shortOf = (cls) => (infoOf(cls).nama || cls).replace(/\s*\(.*?\)\s*/g, "").trim();
  const infoOf = (cls) => state.classes.find((c) => c.class === cls) || { nama: cls, latin: "-", penyebab: "-", tingkat: "sedang", gejala: [], penanganan: [] };
  const sampleOf = (cls) => state.samples.find((s) => s.class === cls);

  async function init() {
    const data = await window.Bridge.ready;          // dari backend (lihat bridge.js)
    state.classes = data.classes || [];
    state.samples = data.samples || [];
    renderMosaic();
    renderChips();
    renderGuide();
    countUp($("#statClasses"), state.classes.length || 10);
    applyAvailableModels(data.models);

    if (data.metrics) {
      state.metrics = data.metrics;
      renderMetrics();
    } else {
      countUp($("#statImages"), 11000);
    }
  }

  // Sembunyikan tombol model yang file-nya belum ada di server
  function applyAvailableModels(models) {
    if (!Array.isArray(models) || !models.length) return;
    $$(".seg__btn").forEach((b) => {
      const k = b.dataset.model;
      b.hidden = k === "ensemble" ? models.length < 2 : !models.includes(k);
    });
    if (models.length < 2) $$(".seg__btn:not([hidden])")[0]?.click();
    $("#statModels").textContent = models.length;
  }

  /* ---------------- hero mosaic ---------------- */
  function renderMosaic() {
    const box = $("#mosaic");
    const items = state.samples.slice(0, 9);
    box.innerHTML = items.length
      ? items.map((s) => `<figure><img src="${s.url}" alt="" loading="lazy"><figcaption>${esc(s.class)}</figcaption></figure>`).join("")
      : Array.from({ length: 9 }, () => `<figure class="ph"></figure>`).join("");
  }

  /* ---------------- diagnosis: input ---------------- */
  function renderChips() {
    const box = $("#sampleChips");
    if (!state.samples.length) { box.closest(".chips__wrap").hidden = true; return; }
    box.innerHTML = state.samples.map((s, i) =>
      `<button class="chip" data-i="${i}" title="${esc(s.nama)} (${esc(s.class)})"><img src="${s.url}" alt="${esc(s.nama)}"></button>`).join("");
    box.addEventListener("click", async (e) => {
      const btn = e.target.closest(".chip");
      if (!btn) return;
      const s = state.samples[+btn.dataset.i];
      $$(".chip").forEach((c) => c.classList.toggle("is-active", c === btn));
      const blob = await (await fetch(s.url)).blob();
      setFile(new File([blob], s.url.split("/").pop(), { type: blob.type || "image/jpeg" }));
    });
  }

  $$(".seg__btn").forEach((b) => b.addEventListener("click", () => {
    $$(".seg__btn").forEach((x) => { x.classList.toggle("is-active", x === b); x.setAttribute("aria-checked", x === b); });
    state.model = b.dataset.model;
    $("#segHint").textContent = MODEL_HINT[state.model];
  }));

  const drop = $("#drop"), fileInput = $("#fileInput");
  fileInput.addEventListener("change", () => fileInput.files[0] && (clearChip(), setFile(fileInput.files[0])));
  drop.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), fileInput.click()));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("is-over"); }));
  drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) { clearChip(); setFile(f); } });
  document.addEventListener("paste", (e) => {
    const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
    if (f) { clearChip(); setFile(f); }
  });
  const clearChip = () => $$(".chip").forEach((c) => c.classList.remove("is-active"));

  function setFile(f) {
    if (!f.type.startsWith("image/")) return showError("File harus berupa gambar.");
    if (f.size > 8 * 1024 * 1024) return showError("Ukuran file maksimal 8 MB.");
    state.file = f;
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = URL.createObjectURL(f);
    $("#preview").src = state.previewUrl;
    $("#preview").hidden = false;
    $("#dropEmpty").hidden = true;
    $("#analyzeBtn").disabled = false;
    $("#resetBtn").hidden = false;
    showError(null);
  }

  $("#resetBtn").addEventListener("click", () => {
    state.file = null; fileInput.value = ""; clearChip();
    $("#preview").hidden = true; $("#dropEmpty").hidden = false;
    $("#analyzeBtn").disabled = true; $("#resetBtn").hidden = true;
    $("#resultBody").hidden = true; $("#resultEmpty").hidden = false;
    showError(null);
  });

  function showError(msg) {
    $("#errorMsg").hidden = !msg;
    $("#errorMsg").textContent = msg || "";
  }

  /* ---------------- kamera ---------------- */
  const webcam = { stream: null, facing: "environment" };
  const wcModal = $("#webcamModal"), wcVideo = $("#webcamVideo");
  const cameraInput = $("#cameraInput");

  cameraInput.addEventListener("change", () => {
    if (cameraInput.files[0]) { clearChip(); setFile(cameraInput.files[0]); closeWebcam(); }
    cameraInput.value = "";
  });

  function webcamError(msg, offerNative = true) {
    $("#webcamError").hidden = !msg;
    $("#webcamError").textContent = msg || "";
    $("#webcamNative").hidden = !msg || !offerNative;
    $("#webcamStatus").hidden = true;
  }

  function stopWebcam() {
    if (webcam.stream) webcam.stream.getTracks().forEach((t) => t.stop());
    webcam.stream = null;
    wcVideo.srcObject = null;
  }

  async function startWebcam() {
    stopWebcam();
    $("#webcamShoot").disabled = true;
    $("#webcamStatus").hidden = false;
    $("#webcamStatus").textContent = "Menyalakan kamera…";
    webcamError(null);
    try {
      webcam.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: webcam.facing }, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      wcVideo.srcObject = webcam.stream;
      await wcVideo.play().catch(() => {});
      const track = webcam.stream.getVideoTracks()[0];
      const facing = track && track.getSettings ? track.getSettings().facingMode : null;
      wcVideo.classList.toggle("is-mirrored", facing === "user" || (!facing && webcam.facing === "user"));
      $("#webcamStatus").hidden = true;
      $("#webcamShoot").disabled = false;
      const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
      $("#webcamSwitch").hidden = devices.filter((d) => d.kind === "videoinput").length < 2;
    } catch (err) {
      const msg = {
        NotAllowedError: "Izin kamera ditolak. Klik ikon kamera/gembok di address bar untuk mengizinkan, atau pakai aplikasi kamera.",
        SecurityError: "Browser memblokir kamera di halaman ini. Pakai aplikasi kamera atau unggah file.",
        NotFoundError: "Kamera tidak ditemukan di perangkat ini.",
        NotReadableError: "Kamera sedang dipakai aplikasi lain. Tutup aplikasi tersebut lalu coba lagi.",
        OverconstrainedError: "Kamera tidak mendukung pengaturan ini.",
      }[err && err.name] || "Kamera tidak bisa dibuka.";
      webcamError(msg);
    }
  }

  function openWebcam() {
    // Browser tanpa getUserMedia (atau bukan HTTPS/localhost): langsung buka aplikasi kamera bawaan
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.isSecureContext) {
      cameraInput.click();
      return;
    }
    wcModal.hidden = false;
    document.body.style.overflow = "hidden";
    startWebcam();
  }

  function closeWebcam() {
    stopWebcam();
    if (wcModal.hidden) return;
    wcModal.hidden = true;
    document.body.style.overflow = "";
  }

  function shootWebcam() {
    const w = wcVideo.videoWidth, h = wcVideo.videoHeight;
    if (!w || !h) return;
    // Potong persegi di tengah (sesuai kotak panduan) supaya tidak gepeng saat di-resize ke 224x224
    const side = Math.min(w, h), size = Math.min(side, 1024);
    const c = document.createElement("canvas");
    c.width = c.height = size;
    const ctx = c.getContext("2d");
    if (wcVideo.classList.contains("is-mirrored")) { ctx.translate(size, 0); ctx.scale(-1, 1); }
    ctx.drawImage(wcVideo, (w - side) / 2, (h - side) / 2, side, side, 0, 0, size, size);
    c.toBlob((blob) => {
      if (!blob) return webcamError("Gagal mengambil foto, coba lagi.", false);
      clearChip();
      setFile(new File([blob], `kamera-${Date.now()}.jpg`, { type: "image/jpeg" }));
      closeWebcam();
    }, "image/jpeg", 0.92);
  }

  $("#webcamBtn").addEventListener("click", openWebcam);
  $("#webcamClose").addEventListener("click", closeWebcam);
  $("#webcamShoot").addEventListener("click", shootWebcam);
  $("#webcamNative").addEventListener("click", () => cameraInput.click());
  $("#webcamSwitch").addEventListener("click", () => {
    webcam.facing = webcam.facing === "environment" ? "user" : "environment";
    startWebcam();
  });
  wcModal.addEventListener("click", (e) => e.target === wcModal && closeWebcam());
  addEventListener("keydown", (e) => e.key === "Escape" && !wcModal.hidden && closeWebcam());
  document.addEventListener("visibilitychange", () => document.hidden && closeWebcam());

  /* ---------------- diagnosis: predict ---------------- */
  $("#analyzeBtn").addEventListener("click", async () => {
    if (!state.file) return;
    const btn = $("#analyzeBtn");
    btn.disabled = true; btn.classList.add("is-loading"); $(".btn__label", btn).textContent = "Menganalisis…";
    showError(null);
    try {
      const data = await window.Bridge.predict(state.file, state.model);
      state.result = data;
      renderResult(data);
      addHistory(data);
      if (innerWidth < 1024) $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showError(err.message);
    } finally {
      btn.disabled = false; btn.classList.remove("is-loading"); $(".btn__label", btn).textContent = "Analisis daun";
    }
  });

  function fillList(ul, items) {
    ul.innerHTML = items.length ? items.map((x) => `<li>${esc(x)}</li>`).join("") : "<li>—</li>";
  }

  function renderResult(d) {
    const p = d.prediction;
    $("#resultEmpty").hidden = true;
    const body = $("#resultBody");
    body.hidden = false;
    body.style.animation = "none"; body.offsetHeight; body.style.animation = "";

    const sev = $("#resSeverity");
    sev.className = `badge badge--${p.tingkat}`;
    sev.textContent = SEVERITY[p.tingkat] || p.tingkat;
    $("#resName").textContent = p.nama;
    $("#resLatin").textContent = p.latin;
    $("#resCause").textContent = p.penyebab;

    const ring = $("#resRing");
    ring.style.setProperty("--c", p.confidence >= 0.8 ? "#15803d" : p.confidence >= 0.5 ? "#d97706" : "#e4572e");
    ring.style.setProperty("--p", 0);
    requestAnimationFrame(() => ring.style.setProperty("--p", (p.confidence * 100).toFixed(1)));
    $("#resConf").textContent = pct(p.confidence, 0);
    $("#lowConf").hidden = !d.low_confidence;
    $("#resMeta").textContent = `model: ${d.model_display} · kelas dataset: ${p.class} · waktu proses: ${d.inference_ms} ms`;

    // Grad-CAM
    const keys = Object.keys(d.gradcam);
    $("#camTabs").innerHTML = keys.map((k, i) => `<button class="tab${i === 0 ? " is-active" : ""}" data-k="${k}">${esc(d.gradcam[k].display)}</button>`).join("");
    $("#camOriginal").src = d.original;
    showCam(keys[0]);

    // top-5
    $("#topList").innerHTML = d.top.map((t) =>
      `<li><span title="${esc(t.class)}">${esc(t.nama)}</span><span class="bar"><i data-w="${(t.prob * 100).toFixed(1)}"></i></span><span class="pct">${pct(t.prob)}</span></li>`).join("");
    requestAnimationFrame(() => $$("#topList i").forEach((i) => (i.style.width = `${i.dataset.w}%`)));

    fillList($("#resSymptoms"), p.gejala);
    fillList($("#resActions"), p.penanganan);
  }

  function showCam(k) {
    const g = state.result.gradcam[k];
    state.camKey = k;
    $("#camHeat").src = g.heatmap;
    $$("#camTabs .tab").forEach((t) => t.classList.toggle("is-active", t.dataset.k === k));
    const agree = g.prediction === state.result.prediction.class ? "" : ` (model ini sendiri memprediksi “${infoOf(g.prediction).nama}”)`;
    $("#camNote").textContent = `${g.display}: ${pct(g.confidence)} yakin${agree}. Area fokus kuat ≈ ${pct(g.focus, 0)} gambar. Merah = paling berpengaruh.`;
  }
  $("#camTabs").addEventListener("click", (e) => { const t = e.target.closest(".tab"); if (t) showCam(t.dataset.k); });
  $("#camOpacity").addEventListener("input", (e) => ($("#camHeat").style.opacity = e.target.value / 100));

  function addHistory(d) {
    $("#historyWrap").hidden = false;
    const li = document.createElement("li");
    li.innerHTML = `<img src="${d.original}" alt=""><div><b>${esc(d.prediction.nama)}</b>${pct(d.prediction.confidence)} · ${esc(d.model_display)}</div>`;
    const ul = $("#historyList");
    ul.prepend(li);
    while (ul.children.length > 5) ul.lastElementChild.remove();
  }

  /* ---------------- guide & modal ---------------- */
  function renderGuide() {
    const grid = $("#guideGrid");
    grid.innerHTML = state.classes.map((c, i) => {
      const s = sampleOf(c.class);
      return `<button class="gcard" data-i="${i}">
        ${s ? `<img src="${s.url}" alt="${esc(c.nama)}" loading="lazy">` : `<img alt="">`}
        <div><span class="badge badge--${c.tingkat}">${SEVERITY[c.tingkat] || ""}</span><h3>${esc(c.nama)}</h3><p>${esc(c.latin)}</p></div>
      </button>`;
    }).join("");
    grid.addEventListener("click", (e) => {
      const b = e.target.closest(".gcard");
      if (b) openModal(state.classes[+b.dataset.i]);
    });
  }

  const modal = $("#guideModal");
  function openModal(c) {
    const s = sampleOf(c.class);
    $("#modalImg").src = s ? s.url : "";
    $("#modalImg").hidden = !s;
    const sev = $("#modalSeverity");
    sev.className = `badge badge--${c.tingkat}`; sev.textContent = SEVERITY[c.tingkat] || "";
    $("#modalTitle").textContent = c.nama;
    $("#modalLatin").textContent = c.latin;
    $("#modalCause").textContent = c.penyebab;
    fillList($("#modalSymptoms"), c.gejala);
    fillList($("#modalActions"), c.penanganan);
    modal.hidden = false;
    document.body.style.overflow = "hidden";
    $("#modalClose").focus();
  }
  const closeModal = () => { modal.hidden = true; document.body.style.overflow = ""; };
  $("#modalClose").addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => e.target === modal && closeModal());
  addEventListener("keydown", (e) => e.key === "Escape" && !modal.hidden && closeModal());

  /* ---------------- metrics ---------------- */
  function renderMetrics() {
    const m = state.metrics;
    const order = (m.model_order || MODEL_ORDER).filter((k) => m.models[k]);
    const singles = order.filter((k) => k !== "ensemble");
    const bestKey = order.reduce((a, b) => (m.models[b].f1_macro > m.models[a].f1_macro ? b : a));

    // stats
    countUp($("#statImages"), m.dataset.total_images);
    countUp($("#statClasses"), m.class_names.length);
    countUp($("#statAcc"), m.models[bestKey].accuracy * 100, { decimals: 1, suffix: "%" });
    $("#splitInfo").textContent = `${m.dataset.split.train.toLocaleString("id-ID")} train · ${m.dataset.split.val.toLocaleString("id-ID")} validasi · ${m.dataset.split.test.toLocaleString("id-ID")} test (stratified 70/15/15)`;

    // table
    const cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro"];
    const maxOf = Object.fromEntries(cols.map((c) => [c, Math.max(...order.map((k) => m.models[k][c]))]));
    $("#metricsTable tbody").innerHTML = order.map((k) => {
      const v = m.models[k];
      return `<tr class="${k === bestKey ? "is-best" : ""}"><td><b>${esc(v.display)}</b></td>
        ${cols.map((c) => `<td class="${v[c] === maxOf[c] ? "hi" : ""}">${(v[c] * 100).toFixed(2)}%</td>`).join("")}
        <td>${v.inference_ms_per_image.toFixed(2)} ms</td>
        <td>${v.params_million ? v.params_million.toFixed(2) + " M" : "—"}</td>
        <td>${v.size_mb ? v.size_mb.toFixed(1) + " MB" : "—"}</td></tr>`;
    }).join("");

    $("#metricsEmpty").hidden = true;
    $("#metricsBody").hidden = false;

    const shortName = shortOf;
    whenChart(() => {
      Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
      Chart.defaults.color = "#475569";
      const allVals = order.flatMap((k) => cols.map((c) => m.models[k][c]));
      const yMin = Math.max(0, Math.floor((Math.min(...allVals) - 0.03) * 20) / 20);

      state.charts.overall = new Chart($("#chartOverall"), {
        type: "bar",
        data: {
          labels: ["Accuracy", "Precision", "Recall", "F1 (macro)"],
          datasets: order.map((k) => ({ label: m.models[k].display, data: cols.map((c) => m.models[k][c]), backgroundColor: COLORS[k], borderRadius: 6 })),
        },
        options: { maintainAspectRatio: false, scales: { y: { min: yMin, max: 1, ticks: { callback: (v) => pct(v, 0) } } },
          plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${pct(c.raw, 2)}` } }, legend: { position: "bottom" } } },
      });

      state.charts.perClass = new Chart($("#chartPerClass"), {
        type: "bar",
        data: {
          labels: m.class_names.map(shortName),
          datasets: order.map((k) => ({ label: m.models[k].display, data: m.class_names.map((c) => m.models[k].per_class[c].f1), backgroundColor: COLORS[k], borderRadius: 4 })),
        },
        options: { indexAxis: "y", maintainAspectRatio: false,
          scales: { x: { min: Math.max(0, yMin - 0.05), max: 1, ticks: { callback: (v) => pct(v, 0) } } },
          plugins: { legend: { position: "bottom" }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${pct(c.raw, 2)}` } } } },
      });

      if (m.history) {
        const n = Math.max(...singles.map((k) => m.history[k].val_accuracy.length));
        state.charts.history = new Chart($("#chartHistory"), {
          type: "line",
          data: {
            labels: Array.from({ length: n }, (_, i) => i + 1),
            datasets: singles.flatMap((k) => [
              { label: `${m.models[k].display} (val)`, data: m.history[k].val_accuracy, borderColor: COLORS[k], backgroundColor: COLORS[k], tension: 0.3, pointRadius: 2 },
              { label: `${m.models[k].display} (train)`, data: m.history[k].accuracy, borderColor: COLORS[k], borderDash: [5, 4], pointRadius: 0, tension: 0.3, hidden: true },
            ]),
          },
          options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
            scales: { x: { title: { display: true, text: "epoch" } }, y: { ticks: { callback: (v) => pct(v, 0) } } },
            plugins: { legend: { position: "bottom", labels: { boxWidth: 18 } } } },
        });
      } else {
        $("#chartHistory").closest(".chart-panel").hidden = true;
      }

      const counts = m.dataset.class_counts;
      state.charts.dist = new Chart($("#chartDist"), {
        type: "bar",
        data: { labels: Object.keys(counts).map(shortName), datasets: [{ label: "Jumlah gambar", data: Object.values(counts), backgroundColor: "#15803d", borderRadius: 5 }] },
        options: { indexAxis: "y", maintainAspectRatio: false, plugins: { legend: { display: false } } },
      });
    });

    $("#cmTabs").innerHTML = order.map((k, i) => `<button class="tab${i === 0 ? " is-active" : ""}" data-cm="${k}">${esc(k === "ensemble" ? "Ensemble" : m.models[k].display)}</button>`).join("");
    renderCM(order[0]);
    $("#cmTabs").addEventListener("click", (e) => {
      const t = e.target.closest(".tab");
      if (!t) return;
      $$("#cmTabs .tab").forEach((x) => x.classList.toggle("is-active", x === t));
      renderCM(t.dataset.cm);
    });

    renderAnalysis(order, bestKey);
  }

  function whenChart(fn) {
    if (window.Chart) return fn();
    const t = setInterval(() => window.Chart && (clearInterval(t), fn()), 100);
  }

  function renderCM(key) {
    const m = state.metrics, cm = m.models[key].confusion_matrix, names = m.class_names, n = names.length;
    const grid = $("#cmGrid");
    grid.style.gridTemplateColumns = `minmax(96px, 128px) repeat(${n}, minmax(22px, 1fr))`;
    const short = shortOf;
    let html = `<div class="cm__axis">aktual ↓ / prediksi →</div>` + names.map((c) => `<div class="cm__lbl cm__top" title="${esc(c)}">${esc(short(c))}</div>`).join("");
    cm.forEach((row, i) => {
      const total = row.reduce((a, b) => a + b, 0) || 1;
      html += `<div class="cm__lbl" title="${esc(names[i])}">${esc(short(names[i]))}</div>`;
      row.forEach((v, j) => {
        const r = v / total;
        const bg = i === j ? `rgba(21,128,61,${0.12 + 0.88 * r})` : v ? `rgba(228,87,46,${0.15 + 0.85 * Math.min(1, r * 4)})` : "#f6f8f7";
        const fg = (i === j && r > 0.5) || (i !== j && r > 0.15) ? "#fff" : "#334155";
        html += `<div class="cm__cell" style="background:${bg};color:${fg}" title="Aktual: ${esc(names[i])}\nPrediksi: ${esc(names[j])}\n${v} gambar (${pct(r)})">${v || ""}</div>`;
      });
    });
    grid.innerHTML = html;
  }

  function renderAnalysis(order, bestKey) {
    const m = state.metrics.models;
    const singles = order.filter((k) => k !== "ensemble");
    if (!singles.length) return;
    const byF1 = [...singles].sort((a, b) => m[b].f1_macro - m[a].f1_macro);
    const win = m[byF1[0]], runner = byF1[1] ? m[byF1[1]] : null;
    const fastest = [...singles].sort((a, b) => m[a].inference_ms_per_image - m[b].inference_ms_per_image)[0];
    const smallest = [...singles].filter((k) => m[k].size_mb).sort((a, b) => m[a].size_mb - m[b].size_mb)[0];
    const en = m.ensemble;
    const weakest = Object.entries(m[bestKey].per_class).sort((a, b) => a[1].f1 - b[1].f1)[0];
    const gaps = singles.filter((k) => m[k].error_analysis && m[k].error_analysis.gap != null)
      .sort((a, b) => m[b].error_analysis.gap - m[a].error_analysis.gap);
    const cnn = m.cnn, bestTransfer = byF1.find((k) => k !== "cnn");
    const ranking = byF1.map((k, i) => `${i + 1}. ${esc(m[k].display)} (${pct(m[k].f1_macro, 2)})`).join(" · ");

    let html = `<h4>Ringkasan analisis</h4>
      <p><b>Peringkat F1 macro:</b> ${ranking}.</p>
      <p><b>${esc(win.display)}</b> unggul dengan F1 macro ${pct(win.f1_macro, 2)}${runner ? `, selisih ${((win.f1_macro - runner.f1_macro) * 100).toFixed(2)} poin dari ${esc(runner.display)}` : ""}.</p>`;
    if (cnn && bestTransfer) {
      const d = (m[bestTransfer].f1_macro - cnn.f1_macro) * 100;
      html += `<p>Transfer learning ${d >= 0 ? `unggul ${d.toFixed(2)} poin` : `tertinggal ${(-d).toFixed(2)} poin`} dibanding Custom CNN yang dilatih dari nol (${esc(m[bestTransfer].display)} vs Custom CNN). ${d >= 0 ? "Fitur hasil pre-training ImageNet membantu mengenali tekstur bercak." : "Data daun yang seragam sudah cukup untuk dipelajari dari nol."}</p>`;
    }
    html += `<p>Model tercepat adalah <b>${esc(m[fastest].display)}</b> (${m[fastest].inference_ms_per_image.toFixed(2)} ms/gambar)${smallest ? `, dan yang terkecil adalah <b>${esc(m[smallest].display)}</b> (${m[smallest].size_mb.toFixed(1)} MB)` : ""}. Keduanya cocok untuk deployment ringan.</p>`;
    if (en) {
      const g = (en.f1_macro - win.f1_macro) * 100;
      html += `<p>Ensemble memberi F1 ${pct(en.f1_macro, 2)} (${g >= 0 ? "+" : ""}${g.toFixed(2)} poin dari model tunggal terbaik), dengan biaya waktu inferensi gabungan semua model.</p>`;
    }
    if (gaps.length) {
      const k = gaps[0];
      html += `<p>Gap confidence (benar vs salah) terbesar dimiliki <b>${esc(m[k].display)}</b> (${m[k].error_analysis.gap.toFixed(3)}), artinya model ini paling "tahu saat ia ragu".</p>`;
    }
    html += `<p>Kelas tersulit untuk model terbaik adalah <b>${esc(infoOf(weakest[0]).nama)}</b> (F1 ${pct(weakest[1].f1, 1)}). Lihat confusion matrix untuk kelas yang paling sering tertukar dengannya.</p>`;
    $("#analysisText").innerHTML = html;
  }

  init();
})();