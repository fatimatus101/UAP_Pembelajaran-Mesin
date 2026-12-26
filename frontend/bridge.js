/* Penghubung halaman web dengan Streamlit (app.py) lewat protokol custom component.
 *
 * Python mengirim data lewat "args":
 *   args.data   = { classes, samples, metrics, models }
 *   args.result = hasil prediksi terakhir ({ id, ... } atau { id, error })
 * Halaman mengirim permintaan prediksi lewat setComponentValue:
 *   { id, image: <data URL>, model: "cnn" | "mobilenetv2" | "resnet50" | "inceptionv3" | "ensemble" }
 *
 * main.js cukup memakai: Bridge.ready (Promise data) dan Bridge.predict(file, model).
 */
window.Bridge = (() => {
  /* Streamlit memasang scrolling="no" pada iframe component, sehingga dokumen di dalamnya
   * tidak bisa di-scroll dengan mouse/touchpad. Solusinya: <body> dijadikan area scroll
   * sendiri. Navbar sticky, link #anchor, dan animasi tetap bekerja seperti website biasa. */
  const style = document.createElement("style");
  style.textContent = `
    html { height: 100%; overflow: hidden; }
    body { height: 100%; overflow-y: auto; overflow-x: hidden; scroll-behavior: smooth;
           scroll-padding-top: 76px; -webkit-overflow-scrolling: touch; overscroll-behavior: contain; }`;
  document.head.appendChild(style);
  // main.js mendengarkan event scroll di window: teruskan scroll dari <body>
  const forwardScroll = () => {
    document.getElementById("nav")?.classList.toggle("is-scrolled", document.body.scrollTop > 8);
  };
  if (document.body) document.body.addEventListener("scroll", forwardScroll, { passive: true });
  else addEventListener("DOMContentLoaded", () => document.body.addEventListener("scroll", forwardScroll, { passive: true }));

  const send = (type, extra = {}) =>
    window.parent.postMessage({ isStreamlitMessage: true, type, ...extra }, "*");

  let resolveReady;
  const ready = new Promise((r) => (resolveReady = r));
  const pending = new Map();
  let lastResultId = null;

  window.addEventListener("message", (event) => {
    const msg = event.data;
    if (!msg || msg.type !== "streamlit:render") return;
    const args = msg.args || {};
    resolveReady(args.data || {});
    const res = args.result;
    if (res && res.id && res.id !== lastResultId && pending.has(res.id)) {
      lastResultId = res.id;
      const { resolve, reject } = pending.get(res.id);
      pending.delete(res.id);
      res.error ? reject(new Error(res.error)) : resolve(res);
    }
  });

  // Tinggi iframe = tinggi layar, supaya halaman di-scroll di dalam iframe
  // persis seperti website biasa (navbar sticky tetap berfungsi).
  const fitHeight = () => {
    let h = 900;
    try { h = window.parent.innerHeight || h; } catch (_) { /* beda origin */ }
    send("streamlit:setFrameHeight", { height: h });
  };
  try { window.parent.addEventListener("resize", fitHeight); } catch (_) { addEventListener("resize", fitHeight); }

  send("streamlit:componentReady", { apiVersion: 1 });
  fitHeight();

  // Perkecil gambar besar sebelum dikirim (model hanya butuh 224x224)
  const toDataURL = (file, maxSide = 1024) =>
    new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        const k = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
        const c = document.createElement("canvas");
        c.width = Math.round(img.naturalWidth * k);
        c.height = Math.round(img.naturalHeight * k);
        c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
        URL.revokeObjectURL(url);
        resolve(c.toDataURL("image/jpeg", 0.92));
      };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("File bukan gambar yang valid.")); };
      img.src = url;
    });

  async function predict(file, model, timeoutMs = 180000) {
    const image = await toDataURL(file);
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        pending.delete(id);
        reject(new Error("Server terlalu lama merespons. Coba lagi sebentar."));
      }, timeoutMs);
      pending.set(id, {
        resolve: (r) => { clearTimeout(timer); resolve(r); },
        reject: (e) => { clearTimeout(timer); reject(e); },
      });
      send("streamlit:setComponentValue", { value: { id, image, model }, dataType: "json" });
    });
  }

  return { ready, predict };
})();