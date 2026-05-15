/* ═══════════════════════════════════════════════════════════════════
   INCLUDE – Sign Language Recognition  •  Client-side Application
   ═══════════════════════════════════════════════════════════════════ */

(function () {
  "use strict";

  // ── DOM refs ────────────────────────────────────────────────────
  const uploadZone      = document.getElementById("upload-zone");
  const videoInput      = document.getElementById("video-input");
  const filePreview     = document.getElementById("file-preview");
  const previewVideo    = document.getElementById("preview-video");
  const fileName        = document.getElementById("file-name");
  const fileSize        = document.getElementById("file-size");
  const btnRemove       = document.getElementById("btn-remove");
  const configRow       = document.getElementById("config-row");
  const btnAnalyze      = document.getElementById("btn-analyze");
  const modelSelect     = document.getElementById("model-select");
  const datasetSelect   = document.getElementById("dataset-select");

  const uploadSection     = document.getElementById("upload-section");
  const processingSection = document.getElementById("processing-section");
  const resultsSection    = document.getElementById("results-section");
  const errorSection      = document.getElementById("error-section");
  const heroSection       = document.getElementById("hero-section");

  const progressFill    = document.getElementById("progress-fill");
  const progressPct     = document.getElementById("progress-pct");
  const progressMessage = document.getElementById("progress-message");
  const processingTitle = document.getElementById("processing-title");
  const statFrames      = document.getElementById("stat-frames");
  const statStatus      = document.getElementById("stat-status");

  const resultLabel     = document.getElementById("result-label");
  const ringFill        = document.getElementById("ring-fill");
  const ringPct         = document.getElementById("ring-pct");
  const predList        = document.getElementById("pred-list");
  const resultMeta      = document.getElementById("result-meta");
  const lastFrameWrap   = document.getElementById("last-frame-wrapper");
  const lastFrameImg    = document.getElementById("last-frame-img");

  const errorMessage    = document.getElementById("error-message");
  const btnNew          = document.getElementById("btn-new");
  const btnRetry        = document.getElementById("btn-retry");

  let selectedFile = null;

  // ── helpers ─────────────────────────────────────────────────────
  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1048576).toFixed(1) + " MB";
  }

  function showSection(section) {
    [uploadSection, processingSection, resultsSection, errorSection].forEach(s => s.classList.add("hidden"));
    section.classList.remove("hidden");
    section.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function resetToUpload() {
    selectedFile = null;
    videoInput.value = "";
    uploadZone.classList.remove("hidden");
    filePreview.classList.add("hidden");
    configRow.classList.add("hidden");
    btnAnalyze.classList.add("hidden");
    heroSection.classList.remove("hidden");
    lastFrameWrap.classList.add("hidden");
    showSection(uploadSection);
  }

  // ── drag & drop ────────────────────────────────────────────────
  uploadZone.addEventListener("click", () => videoInput.click());
  uploadZone.addEventListener("dragover", e => { e.preventDefault(); uploadZone.classList.add("drag-over"); });
  uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
  uploadZone.addEventListener("drop", e => {
    e.preventDefault();
    uploadZone.classList.remove("drag-over");
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });
  videoInput.addEventListener("change", () => { if (videoInput.files.length) handleFile(videoInput.files[0]); });

  function handleFile(file) {
    const allowed = ["video/mp4", "video/avi", "video/x-msvideo", "video/quicktime", "video/x-matroska", "video/webm"];
    if (!allowed.includes(file.type) && !file.name.match(/\.(mp4|avi|mov|mkv|webm)$/i)) {
      alert("Unsupported video format. Please upload MP4, AVI, MOV, MKV, or WebM.");
      return;
    }
    selectedFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = formatBytes(file.size);
    previewVideo.src = URL.createObjectURL(file);

    uploadZone.classList.add("hidden");
    filePreview.classList.remove("hidden");
    configRow.classList.remove("hidden");
    btnAnalyze.classList.remove("hidden");
  }

  btnRemove.addEventListener("click", () => {
    URL.revokeObjectURL(previewVideo.src);
    previewVideo.src = "";
    resetToUpload();
  });

  // ── analyze ─────────────────────────────────────────────────────
  btnAnalyze.addEventListener("click", () => {
    if (!selectedFile) return;
    startProcessing();
  });

  function startProcessing() {
    const formData = new FormData();
    formData.append("video", selectedFile);
    formData.append("model_path", modelSelect.value);
    formData.append("dataset", datasetSelect.value);

    btnAnalyze.disabled = true;
    heroSection.classList.add("hidden");
    showSection(processingSection);
    processingTitle.textContent = "Uploading Video…";
    progressFill.style.width = "2%";
    progressPct.textContent = "2%";
    progressMessage.textContent = "Uploading…";
    statStatus.textContent = "Uploading";
    statFrames.textContent = "0 / 0";

    fetch("/upload", { method: "POST", body: formData })
      .then(res => {
        if (!res.ok) return res.json().then(d => { throw new Error(d.error || "Upload failed"); });
        return res.json();
      })
      .then(data => {
        processingTitle.textContent = "Processing Video…";
        statStatus.textContent = "Processing";
        listenForProgress(data.job_id);
      })
      .catch(err => {
        showError(err.message);
      });
  }

  function listenForProgress(jobId) {
    const evtSource = new EventSource(`/status/${jobId}`);

    evtSource.onmessage = (event) => {
      const d = JSON.parse(event.data);

      if (d.error) {
        evtSource.close();
        showError(d.error);
        return;
      }

      // Update progress
      progressFill.style.width = d.progress + "%";
      progressPct.textContent = d.progress + "%";
      progressMessage.textContent = d.message;
      statFrames.textContent = `${d.current_frame} / ${d.total_frames}`;

      const statusMap = {
        queued: "Queued",
        loading_model: "Loading Model",
        opening_video: "Opening Video",
        processing: "Processing",
      };
      statStatus.textContent = statusMap[d.status] || d.status;

      if (d.status === "done") {
        evtSource.close();
        showResults(d.result);
      } else if (d.status === "error") {
        evtSource.close();
        showError(d.message);
      }
    };

    evtSource.onerror = () => {
      evtSource.close();
      showError("Connection lost. Please try again.");
    };
  }

  // ── results ─────────────────────────────────────────────────────
  function showResults(result) {
    resultLabel.textContent = result.final_label;

    // Show last frame with prediction overlay
    if (result.last_frame_url) {
      lastFrameImg.src = result.last_frame_url;
      lastFrameWrap.classList.remove("hidden");
    } else {
      lastFrameWrap.classList.add("hidden");
    }

    // Confidence ring (SVG circle has circumference ≈ 339.292)
    const circumference = 339.292;
    const pct = result.final_confidence;
    ringFill.style.strokeDashoffset = circumference - (circumference * pct / 100);
    ringPct.textContent = pct.toFixed(1) + "%";

    // Add SVG gradient definition if not present
    let svgEl = document.querySelector(".confidence-ring svg");
    if (!svgEl.querySelector("defs")) {
      const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
      const grad = document.createElementNS("http://www.w3.org/2000/svg", "linearGradient");
      grad.id = "grad";
      grad.setAttribute("x1", "0%"); grad.setAttribute("y1", "0%");
      grad.setAttribute("x2", "100%"); grad.setAttribute("y2", "0%");
      const s1 = document.createElementNS("http://www.w3.org/2000/svg", "stop");
      s1.setAttribute("offset", "0%"); s1.setAttribute("stop-color", "#6c5ce7");
      const s2 = document.createElementNS("http://www.w3.org/2000/svg", "stop");
      s2.setAttribute("offset", "100%"); s2.setAttribute("stop-color", "#00cec9");
      grad.appendChild(s1); grad.appendChild(s2);
      defs.appendChild(grad); svgEl.prepend(defs);
    }

    // Top predictions
    predList.innerHTML = "";
    result.top_predictions.forEach((p, i) => {
      const item = document.createElement("div");
      item.className = "pred-item";
      item.innerHTML = `
        <span class="pred-rank">#${i + 1}</span>
        <span class="pred-name">${p.label}</span>
        <div class="pred-bar-wrapper">
          <div class="pred-bar" style="width: 0%"></div>
        </div>
        <span class="pred-conf">${p.confidence.toFixed(1)}%</span>
      `;
      predList.appendChild(item);
      // Animate bar after append
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          item.querySelector(".pred-bar").style.width = p.confidence + "%";
        });
      });
    });

    // Meta tags
    resultMeta.innerHTML = "";
    const metaTags = [
      `Model: ${result.model_type.toUpperCase()}`,
      `Frames: ${result.total_frames_processed}`,
      `Duration: ${result.video_duration}s`,
    ];
    metaTags.forEach(txt => {
      const tag = document.createElement("span");
      tag.className = "meta-tag";
      tag.textContent = txt;
      resultMeta.appendChild(tag);
    });

    showSection(resultsSection);
  }

  // ── error ───────────────────────────────────────────────────────
  function showError(msg) {
    errorMessage.textContent = msg;
    showSection(errorSection);
  }

  // ── reset buttons ───────────────────────────────────────────────
  btnNew.addEventListener("click", resetToUpload);
  btnRetry.addEventListener("click", resetToUpload);
})();
