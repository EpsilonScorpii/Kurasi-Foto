(() => {
  "use strict";

  const SIM_PRESETS = {
    strict: {
      threshold: 0.82,
      linkage: "complete",
      hint: "Hanya mengelompokkan foto yang hampir identik atau hasil kompresi ulang.",
    },
    balanced: {
      threshold: 0.70,
      linkage: "average",
      hint: "Cocok untuk foto duplikat dan jepretan beruntun dengan sedikit pergeseran sudut.",
    },
    loose: {
      threshold: 0.58,
      linkage: "average",
      hint: "Lebih longgar terhadap pergeseran kamera, potongan ringan, atau perubahan cahaya.",
    },
  };

  const QUAL_PRESETS = {
    balanced: { sharpness: 35, exposure: 20, noise: 15, contrast: 15, resolution_compression: 15 },
    sharpness: { sharpness: 50, exposure: 15, noise: 15, contrast: 10, resolution_compression: 10 },
    resolution: { sharpness: 25, exposure: 15, noise: 15, contrast: 10, resolution_compression: 35 },
  };

  const appState = {
    workspace: null,
    selectedFiles: [],
    activeTab: "similar",
    advancedMode: false,
    presetKey: "balanced",
    qualPresetKey: "balanced",
    threshold: 0.70,
    linkageMethod: "average",
    weights: { ...QUAL_PRESETS.balanced },
    compare: {
      open: false,
      groupId: null,
      idA: null,
      idB: null,
      activeTab: "summary",
      viewMode: "side",
      splitPct: 50,
      loadedTabs: new Set(),
    },
  };

  let reclusterTimer = null;

  // --- DOM refs ---
  const el = (id) => document.getElementById(id);

  const landingView = el("landingView");
  const workspaceView = el("workspaceView");
  const topStats = el("topStats");
  const btnSettings = el("btnSettings");
  const btnChangeSource = el("btnChangeSource");
  const btnOpenExport = el("btnOpenExport");
  const advancedToggle = el("advancedToggle");
  const modalAdvancedToggle = el("modalAdvancedToggle");

  const dropZone = el("dropZone");
  const fileInput = el("fileInput");
  const uploadSummary = el("uploadSummary");
  const uploadCountText = el("uploadCountText");
  const folderPathInput = el("folderPathInput");
  const recursiveCheck = el("recursiveCheck");
  const landingError = el("landingError");

  const loadingOverlay = el("loadingOverlay");
  const loadingText = el("loadingText");

  const skippedBanner = el("skippedBanner");
  const skippedText = el("skippedText");
  const skippedList = el("skippedList");
  const countSimilar = el("countSimilar");
  const countUnique = el("countUnique");
  const redundancyText = el("redundancyText");
  const similarContainer = el("similarContainer");
  const uniqueContainer = el("uniqueContainer");

  const drawerBackdrop = el("drawerBackdrop");
  const settingsDrawer = el("settingsDrawer");
  const advancedSettingsBlock = el("advancedSettingsBlock");
  const thresholdSlider = el("thresholdSlider");
  const thresholdValue = el("thresholdValue");
  const simPresetHint = el("simPresetHint");
  const reclusterStatus = el("reclusterStatus");

  const compareBackdrop = el("compareBackdrop");
  const compareTitle = el("compareTitle");
  const compareMeta = el("compareMeta");
  const selectPhotoA = el("selectPhotoA");
  const selectPhotoB = el("selectPhotoB");
  const compareAdvTabs = el("compareAdvTabs");
  const advancedSummaryBlock = el("advancedSummaryBlock");

  const exportBackdrop = el("exportBackdrop");
  const exportSummaryText = el("exportSummaryText");
  const exportIncludeUnique = el("exportIncludeUnique");
  const exportFolderInput = el("exportFolderInput");
  const exportFolderResult = el("exportFolderResult");
  const exportFolderError = el("exportFolderError");

  // --- Formatting Helpers ---
  function formatBytes(bytes) {
    if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MB`;
    return `${Math.round(bytes / 1024)} KB`;
  }

  function formatDec(n, digits = 2) {
    return Number(n).toFixed(digits).replace(".", ",");
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showLoading(msg) {
    loadingText.textContent = msg;
    loadingOverlay.classList.remove("hidden");
  }

  function hideLoading() {
    loadingOverlay.classList.add("hidden");
  }

  function showLandingError(msg) {
    if (!msg) {
      landingError.classList.add("hidden");
      landingError.textContent = "";
      return;
    }
    landingError.textContent = msg;
    landingError.classList.remove("hidden");
  }

  // --- Advanced Mode Sync ---
  function setAdvancedMode(enabled) {
    appState.advancedMode = Boolean(enabled);
    advancedToggle.checked = appState.advancedMode;
    modalAdvancedToggle.checked = appState.advancedMode;

    advancedSettingsBlock.classList.toggle("hidden", !appState.advancedMode);
    compareAdvTabs.classList.toggle("hidden", !appState.advancedMode);
    advancedSummaryBlock.classList.toggle("hidden", !appState.advancedMode);

    if (!appState.advancedMode && appState.compare.activeTab !== "summary") {
      switchCompareTab("summary");
    }

    if (appState.workspace && appState.workspace.loaded) {
      renderTopStats();
      renderSimilarGroups();
      if (appState.compare.open) {
        renderCompareSummary();
      }
    }
  }

  // --- Workspace Rendering ---
  function applyWorkspace(data) {
    appState.workspace = data;
    if (!data || !data.loaded) {
      landingView.classList.remove("hidden");
      workspaceView.classList.add("hidden");
      topStats.classList.add("hidden");
      btnSettings.classList.add("hidden");
      btnChangeSource.classList.add("hidden");
      btnOpenExport.classList.add("hidden");
      return;
    }

    landingView.classList.add("hidden");
    workspaceView.classList.remove("hidden");
    topStats.classList.remove("hidden");
    btnSettings.classList.remove("hidden");
    btnChangeSource.classList.remove("hidden");
    btnOpenExport.classList.remove("hidden");

    if (data.config) {
      appState.presetKey = data.config.preset_key;
      appState.threshold = data.config.threshold;
      appState.linkageMethod = data.config.linkage_method;
      syncSettingsUI();
    }

    if (!exportFolderInput.dataset.userEdited || exportFolderInput.dataset.token !== String(data.session_token)) {
      exportFolderInput.value = data.default_export_dir || "exports\\pilihan_foto";
      exportFolderInput.dataset.token = String(data.session_token);
      delete exportFolderInput.dataset.userEdited;
    }

    renderTopStats();
    renderSkippedNotice();
    renderSimilarGroups();
    renderUniquePhotos();

    // Auto-switch tab if there are no similar groups on first load
    if (data.similar_groups.length === 0 && data.unique_groups.length > 0 && appState.activeTab === "similar") {
      switchGalleryTab("unique");
    }

    if (appState.compare.open) {
      refreshCompareAfterStateChange();
    }
  }

  function renderTopStats() {
    const ws = appState.workspace;
    if (!ws || !ws.loaded) return;
    const s = ws.stats;
    const parts = [
      `${s.total_valid} foto`,
      `${s.similar_group_count} grup serupa`,
      `${s.unique_count} tunggal`,
    ];
    if (appState.advancedMode) {
      parts.push(`${formatDec(ws.elapsed_seconds, 2)} dtk`);
    }
    topStats.textContent = parts.join(" · ");

    countSimilar.textContent = String(s.similar_group_count);
    countUnique.textContent = String(s.unique_count);

    if (s.redundant_count > 0) {
      redundancyText.textContent = `${s.redundant_count} duplikat disisihkan (${formatBytes(s.redundant_bytes)})`;
    } else {
      redundancyText.textContent = "Semua foto berdiri sendiri";
    }
  }

  function renderSkippedNotice() {
    const ws = appState.workspace;
    if (!ws.skipped_files || ws.skipped_files.length === 0) {
      skippedBanner.classList.add("hidden");
      skippedList.classList.add("hidden");
      return;
    }
    skippedText.textContent = `${ws.skipped_files.length} file dilewati karena format tidak didukung atau rusak.`;
    skippedBanner.classList.remove("hidden");
    const items = ws.skipped_files
      .map((f) => `<li><strong>${escapeHtml(f.filename)}</strong> — ${escapeHtml(f.reason)}</li>`)
      .join("");
    skippedList.innerHTML = `<ul>${items}</ul>`;
  }

  function renderSimilarGroups() {
    const ws = appState.workspace;
    if (!ws || !ws.loaded) return;

    if (ws.similar_groups.length === 0) {
      similarContainer.innerHTML = `
        <div class="empty-state-inline">
          Tidak ditemukan foto yang serupa pada tingkat kemiripan saat ini. Coba ubah ke <strong>Longgar</strong> di Pengaturan.
        </div>`;
      return;
    }

    const html = ws.similar_groups
      .map((grp, idx) => {
        const groupNum = idx + 1;
        const advMeta = appState.advancedMode
          ? ` · kemiripan ${formatDec(grp.avg_intra_similarity, 2)} (min ${formatDec(grp.min_intra_similarity, 2)})`
          : "";

        const resetBtn = grp.is_overridden
          ? `<button class="btn btn-ghost btn-sm" type="button" data-action="reset-group" data-group="${grp.group_id}">Kembalikan pilihan</button>`
          : "";

        const tieHtml = grp.tie_breaker_used && grp.tie_breaker_reason
          ? `<p class="tie-note">${escapeHtml(grp.tie_breaker_reason)}</p>`
          : "";

        const cards = grp.image_ids
          .map((iid) => {
            const rec = ws.records[iid];
            const isSelected = iid === grp.selected_id;
            const isManual = isSelected && grp.is_overridden;
            const cardClass = isManual
              ? "photo-card is-override"
              : isSelected
              ? "photo-card is-selected"
              : "photo-card";

            const badge = isManual
              ? `<span class="pick-badge pick-badge-manual">Pilihan manual</span>`
              : isSelected
              ? `<span class="pick-badge pick-badge-auto">Terpilih</span>`
              : "";

            const compareHoverBtn = !isSelected
              ? `<button class="card-compare-btn" type="button" data-action="compare-pair" data-group="${grp.group_id}" data-a="${grp.selected_id}" data-b="${iid}">Bandingkan</button>`
              : "";

            const scoreClass = isSelected ? "photo-score" : "photo-score photo-score-muted";

            return `
              <article class="${cardClass}" data-action="select-photo" data-group="${grp.group_id}" data-image="${iid}">
                <div class="photo-frame">
                  <img src="${rec.thumb_url}" alt="${escapeHtml(rec.filename)}" loading="lazy" />
                  ${badge}
                  ${compareHoverBtn}
                </div>
                <div class="photo-meta">
                  <div class="meta-row-top">
                    <span class="photo-name" title="${escapeHtml(rec.filename)}">${escapeHtml(rec.filename)}</span>
                    <span class="${scoreClass}">${Math.round(rec.scores.total)}</span>
                  </div>
                  <div class="meta-row-bottom">
                    <span>${rec.width} × ${rec.height}</span>
                    <span>${formatBytes(rec.file_size_bytes)}</span>
                  </div>
                </div>
              </article>`;
          })
          .join("");

        return `
          <section class="group-section" data-group-id="${grp.group_id}">
            <div class="group-header">
              <div class="group-title-row">
                <h3 class="group-title">Grup ${groupNum}</h3>
                <span class="group-sub">${grp.image_ids.length} foto serupa${advMeta}</span>
              </div>
              <div class="group-actions">
                ${resetBtn}
                <button class="btn btn-secondary btn-sm" type="button" data-action="open-compare" data-group="${grp.group_id}">
                  Bandingkan
                </button>
              </div>
            </div>
            ${tieHtml}
            <div class="photo-grid">${cards}</div>
          </section>`;
      })
      .join("");

    similarContainer.innerHTML = html;
  }

  function renderUniquePhotos() {
    const ws = appState.workspace;
    if (!ws || !ws.loaded) return;

    if (ws.unique_groups.length === 0) {
      uniqueContainer.innerHTML = `
        <div class="empty-state-inline" style="grid-column: 1 / -1;">
          Semua foto masuk ke dalam grup serupa.
        </div>`;
      return;
    }

    uniqueContainer.innerHTML = ws.unique_groups
      .map((grp) => {
        const rec = ws.records[grp.selected_id];
        return `
          <article class="photo-card">
            <div class="photo-frame">
              <img src="${rec.thumb_url}" alt="${escapeHtml(rec.filename)}" loading="lazy" />
            </div>
            <div class="photo-meta">
              <div class="meta-row-top">
                <span class="photo-name" title="${escapeHtml(rec.filename)}">${escapeHtml(rec.filename)}</span>
                <span class="photo-score photo-score-muted">${Math.round(rec.scores.total)}</span>
              </div>
              <div class="meta-row-bottom">
                <span>${rec.width} × ${rec.height}</span>
                <span>${formatBytes(rec.file_size_bytes)}</span>
              </div>
            </div>
          </article>`;
      })
      .join("");
  }

  function switchGalleryTab(tab) {
    appState.activeTab = tab;
    el("viewTabSimilar").classList.toggle("active", tab === "similar");
    el("viewTabUnique").classList.toggle("active", tab === "unique");
    similarContainer.classList.toggle("hidden", tab !== "similar");
    uniqueContainer.classList.toggle("hidden", tab !== "unique");
  }

  // --- API Calls ---
  async function analyzeUploadedFiles() {
    if (appState.selectedFiles.length === 0) return;
    showLandingError("");
    showLoading(`Menganalisis ${appState.selectedFiles.length} foto...`);
    try {
      const form = new FormData();
      for (const file of appState.selectedFiles) {
        form.append("files", file, file.name);
      }
      form.append("preset_key", appState.presetKey);
      form.append("threshold", String(appState.threshold));
      form.append("linkage_method", appState.linkageMethod);
      form.append("weights_json", JSON.stringify(appState.weights));

      const resp = await fetch("/api/analyze/upload", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Gagal memproses foto.");
      appState.activeTab = "similar";
      applyWorkspace(data);
    } catch (err) {
      showLandingError(err.message);
    } finally {
      hideLoading();
    }
  }

  async function analyzeLocalFolder() {
    const folderPath = folderPathInput.value.trim();
    if (!folderPath) {
      showLandingError("Masukkan lokasi folder terlebih dahulu.");
      return;
    }
    showLandingError("");
    showLoading("Memindai folder dan menilai kualitas foto...");
    try {
      const resp = await fetch("/api/analyze/folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          folder_path: folderPath,
          recursive: recursiveCheck.checked,
          preset_key: appState.presetKey,
          threshold: appState.threshold,
          linkage_method: appState.linkageMethod,
          weights: appState.weights,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Gagal memindai folder.");
      appState.activeTab = "similar";
      applyWorkspace(data);
    } catch (err) {
      showLandingError(err.message);
    } finally {
      hideLoading();
    }
  }

  function scheduleRecluster() {
    if (!appState.workspace || !appState.workspace.loaded) return;
    reclusterStatus.textContent = "Memperbarui...";
    clearTimeout(reclusterTimer);
    reclusterTimer = setTimeout(async () => {
      try {
        const resp = await fetch("/api/recluster", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            preset_key: appState.presetKey,
            threshold: appState.threshold,
            linkage_method: appState.linkageMethod,
            weights: appState.weights,
          }),
        });
        const data = await resp.json();
        if (resp.ok) {
          applyWorkspace(data);
          reclusterStatus.textContent = "Diperbarui";
        }
      } catch (_) {
        reclusterStatus.textContent = "Gagal memperbarui";
      }
    }, 120);
  }

  async function setOverride(groupId, imageId) {
    try {
      const resp = await fetch("/api/override", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ group_id: groupId, image_id: imageId }),
      });
      const data = await resp.json();
      if (resp.ok) {
        applyWorkspace(data);
      }
    } catch (_) {
      // silent fail
    }
  }

  // --- Settings Drawer ---
  function syncSettingsUI() {
    document.querySelectorAll("[data-sim-preset]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.simPreset === appState.presetKey);
    });
    const presetInfo = SIM_PRESETS[appState.presetKey] || SIM_PRESETS.balanced;
    simPresetHint.textContent = presetInfo.hint;

    thresholdSlider.value = appState.threshold.toFixed(2);
    thresholdValue.textContent = formatDec(appState.threshold, 2);

    document.querySelectorAll("[data-linkage]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.linkage === appState.linkageMethod);
    });

    document.querySelectorAll("[data-qual-preset]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.qualPreset === appState.qualPresetKey);
    });

    updateWeightLabels();
  }

  function updateWeightLabels() {
    const w = appState.weights;
    const total = w.sharpness + w.exposure + w.noise + w.contrast + w.resolution_compression || 1;
    el("wSharpness").value = w.sharpness;
    el("wExposure").value = w.exposure;
    el("wNoise").value = w.noise;
    el("wContrast").value = w.contrast;
    el("wResComp").value = w.resolution_compression;

    el("wSharpnessVal").textContent = `${Math.round((w.sharpness / total) * 100)}%`;
    el("wExposureVal").textContent = `${Math.round((w.exposure / total) * 100)}%`;
    el("wNoiseVal").textContent = `${Math.round((w.noise / total) * 100)}%`;
    el("wContrastVal").textContent = `${Math.round((w.contrast / total) * 100)}%`;
    el("wResCompVal").textContent = `${Math.round((w.resolution_compression / total) * 100)}%`;
  }

  function openDrawer() {
    drawerBackdrop.classList.remove("hidden");
    settingsDrawer.classList.remove("hidden");
  }

  function closeDrawer() {
    drawerBackdrop.classList.add("hidden");
    settingsDrawer.classList.add("hidden");
  }

  // --- Comparison Modal ---
  function openCompareModal(groupId, explicitA = null, explicitB = null) {
    const ws = appState.workspace;
    const grp = ws.similar_groups.find((g) => g.group_id === groupId);
    if (!grp || grp.image_ids.length < 2) return;

    const grpIdx = ws.similar_groups.indexOf(grp) + 1;
    const idA = explicitA && grp.image_ids.includes(explicitA) ? explicitA : grp.selected_id;
    const idB =
      explicitB && grp.image_ids.includes(explicitB) && explicitB !== idA
        ? explicitB
        : grp.image_ids.find((id) => id !== idA);

    appState.compare.open = true;
    appState.compare.groupId = groupId;
    appState.compare.idA = idA;
    appState.compare.idB = idB;
    appState.compare.activeTab = "summary";
    appState.compare.loadedTabs.clear();

    compareTitle.textContent = `Perbandingan · Grup ${grpIdx}`;
    compareMeta.textContent = `${grp.image_ids.length} foto serupa`;

    populateCompareDropdowns(grp);
    compareAdvTabs.classList.toggle("hidden", !appState.advancedMode);
    advancedSummaryBlock.classList.toggle("hidden", !appState.advancedMode);
    switchCompareTab("summary");
    renderCompareSummary();

    compareBackdrop.classList.remove("hidden");
  }

  function refreshCompareAfterStateChange() {
    const ws = appState.workspace;
    const grp = ws.similar_groups.find((g) => g.group_id === appState.compare.groupId);
    if (!grp) {
      closeCompareModal();
      return;
    }
    populateCompareDropdowns(grp);
    renderCompareSummary();
  }

  function populateCompareDropdowns(grp) {
    const ws = appState.workspace;
    const opts = grp.image_ids
      .map((iid) => {
        const r = ws.records[iid];
        const tag = iid === grp.selected_id ? " [Terpilih]" : "";
        return `<option value="${iid}">${escapeHtml(r.filename)} — skor ${Math.round(r.scores.total)}${tag}</option>`;
      })
      .join("");
    selectPhotoA.innerHTML = opts;
    selectPhotoB.innerHTML = opts;
    selectPhotoA.value = appState.compare.idA;
    selectPhotoB.value = appState.compare.idB;
  }

  function closeCompareModal() {
    appState.compare.open = false;
    compareBackdrop.classList.add("hidden");
  }

  function switchCompareTab(tab) {
    appState.compare.activeTab = tab;
    compareAdvTabs.querySelectorAll("[data-ctab]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.ctab === tab);
    });
    el("ctabSummary").classList.toggle("hidden", tab !== "summary");
    el("ctabHeatmap").classList.toggle("hidden", tab !== "heatmap");
    el("ctabHistogram").classList.toggle("hidden", tab !== "histogram");
    el("ctabFeatures").classList.toggle("hidden", tab !== "features");

    if (tab !== "summary") {
      loadAdvancedCompareTab(tab);
    }
  }

  function setViewerMode(mode) {
    appState.compare.viewMode = mode;
    el("viewerModeGroup").querySelectorAll("[data-vmode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.vmode === mode);
    });
    el("sideBySideViewer").classList.toggle("hidden", mode !== "side");
    el("splitViewer").classList.toggle("hidden", mode !== "split");
  }

  function updateSplitPosition(pct) {
    const clamped = Math.max(2, Math.min(98, pct));
    appState.compare.splitPct = clamped;
    el("splitOverlay").style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    el("splitHandle").style.left = `${clamped}%`;
  }

  async function renderCompareSummary() {
    const ws = appState.workspace;
    const grp = ws.similar_groups.find((g) => g.group_id === appState.compare.groupId);
    if (!grp) return;

    const recA = ws.records[appState.compare.idA];
    const recB = ws.records[appState.compare.idB];
    if (!recA || !recB) return;

    el("imgCompareA").src = recA.full_url;
    el("imgCompareB").src = recB.full_url;
    el("capCompareA").textContent = `${recA.filename} · Skor ${formatDec(recA.scores.total, 1)} · ${recA.width} × ${recA.height} · ${formatBytes(recA.file_size_bytes)}`;
    el("capCompareB").textContent = `${recB.filename} · Skor ${formatDec(recB.scores.total, 1)} · ${recB.width} × ${recB.height} · ${formatBytes(recB.file_size_bytes)}`;

    el("splitImgA").src = recA.full_url;
    el("splitImgB").src = recB.full_url;
    el("splitLabelA").textContent = `${recA.filename} (${Math.round(recA.scores.total)})`;
    el("splitLabelB").textContent = `${recB.filename} (${Math.round(recB.scores.total)})`;

    // Pick buttons state
    const btnL = el("btnPickLeft");
    const btnR = el("btnPickRight");
    const leftSelected = grp.selected_id === recA.id;
    const rightSelected = grp.selected_id === recB.id;
    btnL.textContent = leftSelected ? "Kiri terpilih" : "Pilih kiri";
    btnL.disabled = leftSelected;
    btnL.className = leftSelected ? "btn btn-sm btn-selected-state" : "btn btn-sm btn-ghost";
    btnR.textContent = rightSelected ? "Kanan terpilih" : "Pilih kanan";
    btnR.disabled = rightSelected;
    btnR.className = rightSelected ? "btn btn-sm btn-selected-state" : "btn btn-sm btn-ghost";

    // Legend + 5-pillar comparison bars
    el("legNameA").textContent = recA.filename;
    el("legNameB").textContent = recB.filename;

    const adv = appState.advancedMode;
    const rows = [
      { label: "Ketajaman", a: recA.scores.sharpness, b: recB.scores.sharpness },
      { label: "Pencahayaan", a: recA.scores.exposure, b: recB.scores.exposure },
      { label: adv ? "Kebersihan noise" : "Kebersihan", a: recA.scores.noise, b: recB.scores.noise },
      { label: "Kontras", a: recA.scores.contrast, b: recB.scores.contrast },
      { label: adv ? "Resolusi & JPEG" : "Resolusi", a: recA.scores.resolution_compression, b: recB.scores.resolution_compression },
    ];

    el("pillarBars").innerHTML = rows
      .map((row) => {
        const aWins = row.a >= row.b;
        return `
          <div class="pillar-row">
            <span class="pillar-label">${row.label}</span>
            <div class="pillar-tracks">
              <div class="bar-track"><div class="bar-fill-a" style="width:${Math.min(100, row.a)}%"></div></div>
              <div class="bar-track"><div class="bar-fill-b" style="width:${Math.min(100, row.b)}%"></div></div>
            </div>
            <div class="pillar-nums">
              ${aWins ? `<strong>${formatDec(row.a, 1)}</strong>` : formatDec(row.a, 1)} /
              ${!aWins ? `<strong>${formatDec(row.b, 1)}</strong>` : formatDec(row.b, 1)}
            </div>
          </div>`;
      })
      .join("");

    // Advanced raw table & pairwise evidence
    if (appState.advancedMode) {
      el("thPhotoA").textContent = recA.filename;
      el("thPhotoB").textContent = recB.filename;

      const diagRows = [
        ["Skor total", formatDec(recA.scores.total, 1), formatDec(recB.scores.total, 1)],
        ["Tenengrad Top-30% patch", formatDec(recA.raw.tenengrad_top30, 1), formatDec(recB.raw.tenengrad_top30, 1)],
        ["Laplacian Top-30% patch", formatDec(recA.raw.laplacian_top30, 1), formatDec(recB.raw.laplacian_top30, 1)],
        ["Estimasi noise σ (Immerkaer)", formatDec(recA.raw.noise_sigma, 2), formatDec(recB.raw.noise_sigma, 2)],
        ["Mean luminance (ideal 110–145)", formatDec(recA.raw.mean_luminance, 1), formatDec(recB.raw.mean_luminance, 1)],
        ["Clipping gelap / terang", `${formatDec(recA.raw.dark_clip_pct, 1)}% / ${formatDec(recA.raw.bright_clip_pct, 1)}%`, `${formatDec(recB.raw.dark_clip_pct, 1)}% / ${formatDec(recB.raw.bright_clip_pct, 1)}%`],
        ["RMS kontras / P95–P5 / Entropi", `${formatDec(recA.raw.rms_contrast, 1)} / ${recA.raw.dynamic_range} / ${formatDec(recA.raw.entropy, 2)} bit`, `${formatDec(recB.raw.rms_contrast, 1)} / ${recB.raw.dynamic_range} / ${formatDec(recB.raw.entropy, 2)} bit`],
        ["Rasio blok JPEG 8×8 (ideal ~1,00)", formatDec(recA.raw.blockiness, 3), formatDec(recB.raw.blockiness, 3)],
        ["Resolusi asli", `${recA.width} × ${recA.height} (${formatDec(recA.megapixels, 2)} MP)`, `${recB.width} × ${recB.height} (${formatDec(recB.megapixels, 2)} MP)`],
      ];
      el("diagTableBody").innerHTML = diagRows
        .map(([k, va, vb]) => `<tr><td>${k}</td><td>${va}</td><td>${vb}</td></tr>`)
        .join("");

      try {
        const resp = await fetch(`/api/inspect/pair?id_a=${encodeURIComponent(recA.id)}&id_b=${encodeURIComponent(recB.id)}`);
        if (resp.ok) {
          const info = await resp.json();
          if (info.pair) {
            const p = info.pair;
            el("pairEvidenceStrip").innerHTML = `
              <div class="ev-item"><span class="ev-label">Kemiripan akhir</span><span class="ev-val">${formatDec(p.final_similarity, 3)}</span></div>
              <div class="ev-item"><span class="ev-label">pHash (2D-DCT)</span><span class="ev-val">${formatDec(p.phash_sim, 3)}</span></div>
              <div class="ev-item"><span class="ev-label">HSV histogram</span><span class="ev-val">${formatDec(p.hsv_sim, 3)}</span></div>
              <div class="ev-item"><span class="ev-label">SSIM struktur</span><span class="ev-val">${formatDec(p.ssim_sim, 3)}</span></div>
              <div class="ev-item"><span class="ev-label">ORB RANSAC inliers</span><span class="ev-val">${p.orb_inliers} / ${p.orb_good_matches}</span></div>
              <div class="ev-item"><span class="ev-label">Jalur kecocokan</span><span class="ev-val" style="font-size:12px;font-weight:500;">${escapeHtml(p.match_reason)}</span></div>
            `;
          }
        }
      } catch (_) {
        // ignore network hiccup
      }
    }
  }

  function loadAdvancedCompareTab(tab) {
    const { idA, idB } = appState.compare;
    const ws = appState.workspace;
    if (!idA || !idB || !ws) return;
    const cacheKey = `${tab}:${idA}:${idB}:${ws.session_token}`;
    if (appState.compare.loadedTabs.has(cacheKey)) return;
    appState.compare.loadedTabs.add(cacheKey);

    const recA = ws.records[idA];
    const recB = ws.records[idB];
    const tok = ws.session_token;

    if (tab === "heatmap") {
      el("imgHeatA").src = `/api/inspect/heatmap/${idA}?v=${tok}`;
      el("imgHeatB").src = `/api/inspect/heatmap/${idB}?v=${tok}`;
      el("capHeatA").textContent = `${recA.filename} · Ketajaman ${formatDec(recA.scores.sharpness, 1)}`;
      el("capHeatB").textContent = `${recB.filename} · Ketajaman ${formatDec(recB.scores.sharpness, 1)}`;
    } else if (tab === "histogram") {
      el("imgHistA").src = `/api/inspect/histogram/${idA}?v=${tok}`;
      el("imgHistB").src = `/api/inspect/histogram/${idB}?v=${tok}`;
      el("capHistA").textContent = `${recA.filename} · Pencahayaan ${formatDec(recA.scores.exposure, 1)}`;
      el("capHistB").textContent = `${recB.filename} · Pencahayaan ${formatDec(recB.scores.exposure, 1)}`;
    } else if (tab === "features") {
      el("imgOrbMatch").src = `/api/inspect/orb?id_a=${encodeURIComponent(idA)}&id_b=${encodeURIComponent(idB)}&v=${tok}`;
      el("imgDctA").src = `/api/inspect/dct/${idA}?v=${tok}`;
      el("imgDctB").src = `/api/inspect/dct/${idB}?v=${tok}`;
    }
  }

  // --- Export Modal ---
  function updateExportSummary() {
    const ws = appState.workspace;
    if (!ws || !ws.loaded) return;
    const simCnt = ws.similar_groups.length;
    const uniqCnt = exportIncludeUnique.checked ? ws.unique_groups.length : 0;
    const total = simCnt + uniqCnt;
    exportSummaryText.textContent = `${total} foto akan disimpan (${simCnt} pemenang grup serupa` +
      (exportIncludeUnique.checked ? `, ${uniqCnt} foto tunggal` : `, tanpa foto tunggal`) +
      ").";
  }

  function openExportModal() {
    exportFolderResult.classList.add("hidden");
    exportFolderError.classList.add("hidden");
    updateExportSummary();
    exportBackdrop.classList.remove("hidden");
  }

  function closeExportModal() {
    exportBackdrop.classList.add("hidden");
  }

  // --- Event Bindings ---
  // Source tabs on landing
  document.querySelectorAll("[data-source]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.source;
      document.querySelectorAll("[data-source]").forEach((b) => b.classList.toggle("active", b === btn));
      el("paneUpload").classList.toggle("hidden", mode !== "upload");
      el("paneFolder").classList.toggle("hidden", mode !== "folder");
      showLandingError("");
    });
  });

  // Upload drag & drop
  function addFiles(fileList) {
    const incoming = Array.from(fileList || []);
    if (incoming.length === 0) return;
    appState.selectedFiles = incoming;
    uploadCountText.textContent = `${incoming.length} file dipilih`;
    uploadSummary.classList.remove("hidden");
    showLandingError("");
  }

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => addFiles(fileInput.files));
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    addFiles(e.dataTransfer.files);
  });

  el("btnClearFiles").addEventListener("click", () => {
    appState.selectedFiles = [];
    fileInput.value = "";
    uploadSummary.classList.add("hidden");
  });
  el("btnStartUpload").addEventListener("click", analyzeUploadedFiles);
  el("btnStartFolder").addEventListener("click", analyzeLocalFolder);
  folderPathInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") analyzeLocalFolder();
  });

  // Top bar buttons
  advancedToggle.addEventListener("change", () => setAdvancedMode(advancedToggle.checked));
  modalAdvancedToggle.addEventListener("change", () => setAdvancedMode(modalAdvancedToggle.checked));
  btnSettings.addEventListener("click", openDrawer);
  el("btnCloseDrawer").addEventListener("click", closeDrawer);
  drawerBackdrop.addEventListener("click", closeDrawer);

  btnChangeSource.addEventListener("click", async () => {
    await fetch("/api/reset", { method: "POST" });
    appState.selectedFiles = [];
    fileInput.value = "";
    uploadSummary.classList.add("hidden");
    applyWorkspace({ loaded: false });
  });

  el("btnToggleSkipped").addEventListener("click", () => {
    skippedList.classList.toggle("hidden");
  });

  // Gallery tabs
  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchGalleryTab(btn.dataset.view));
  });

  // Delegated gallery clicks (select photo, reset group, open compare)
  similarContainer.addEventListener("click", (e) => {
    const actionEl = e.target.closest("[data-action]");
    if (!actionEl) return;
    const action = actionEl.dataset.action;

    if (action === "compare-pair") {
      e.stopPropagation();
      openCompareModal(actionEl.dataset.group, actionEl.dataset.a, actionEl.dataset.b);
    } else if (action === "open-compare") {
      e.stopPropagation();
      openCompareModal(actionEl.dataset.group);
    } else if (action === "reset-group") {
      e.stopPropagation();
      setOverride(actionEl.dataset.group, null);
    } else if (action === "select-photo") {
      setOverride(actionEl.dataset.group, actionEl.dataset.image);
    }
  });

  // Settings drawer controls
  document.querySelectorAll("[data-sim-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.simPreset;
      const p = SIM_PRESETS[key];
      appState.presetKey = key;
      appState.threshold = p.threshold;
      appState.linkageMethod = p.linkage;
      syncSettingsUI();
      scheduleRecluster();
    });
  });

  document.querySelectorAll("[data-qual-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.qualPreset;
      appState.qualPresetKey = key;
      appState.weights = { ...QUAL_PRESETS[key] };
      syncSettingsUI();
      scheduleRecluster();
    });
  });

  thresholdSlider.addEventListener("input", () => {
    appState.threshold = parseFloat(thresholdSlider.value);
    thresholdValue.textContent = formatDec(appState.threshold, 2);
    scheduleRecluster();
  });

  document.querySelectorAll("[data-linkage]").forEach((btn) => {
    btn.addEventListener("click", () => {
      appState.linkageMethod = btn.dataset.linkage;
      syncSettingsUI();
      scheduleRecluster();
    });
  });

  [
    ["wSharpness", "sharpness"],
    ["wExposure", "exposure"],
    ["wNoise", "noise"],
    ["wContrast", "contrast"],
    ["wResComp", "resolution_compression"],
  ].forEach(([inputId, key]) => {
    el(inputId).addEventListener("input", () => {
      appState.weights[key] = parseFloat(el(inputId).value);
      appState.qualPresetKey = "";
      updateWeightLabels();
      document.querySelectorAll("[data-qual-preset]").forEach((b) => b.classList.remove("active"));
      scheduleRecluster();
    });
  });

  // Comparison modal events
  el("btnCloseCompare").addEventListener("click", closeCompareModal);
  compareBackdrop.addEventListener("click", (e) => {
    if (e.target === compareBackdrop) closeCompareModal();
  });

  selectPhotoA.addEventListener("change", () => {
    if (selectPhotoA.value === appState.compare.idB) {
      appState.compare.idB = appState.compare.idA;
      selectPhotoB.value = appState.compare.idB;
    }
    appState.compare.idA = selectPhotoA.value;
    appState.compare.loadedTabs.clear();
    renderCompareSummary();
    if (appState.compare.activeTab !== "summary") loadAdvancedCompareTab(appState.compare.activeTab);
  });

  selectPhotoB.addEventListener("change", () => {
    if (selectPhotoB.value === appState.compare.idA) {
      appState.compare.idA = appState.compare.idB;
      selectPhotoA.value = appState.compare.idA;
    }
    appState.compare.idB = selectPhotoB.value;
    appState.compare.loadedTabs.clear();
    renderCompareSummary();
    if (appState.compare.activeTab !== "summary") loadAdvancedCompareTab(appState.compare.activeTab);
  });

  compareAdvTabs.querySelectorAll("[data-ctab]").forEach((btn) => {
    btn.addEventListener("click", () => switchCompareTab(btn.dataset.ctab));
  });

  el("viewerModeGroup").querySelectorAll("[data-vmode]").forEach((btn) => {
    btn.addEventListener("click", () => setViewerMode(btn.dataset.vmode));
  });

  el("btnPickLeft").addEventListener("click", () => {
    setOverride(appState.compare.groupId, appState.compare.idA);
  });
  el("btnPickRight").addEventListener("click", () => {
    setOverride(appState.compare.groupId, appState.compare.idB);
  });

  // Split-curtain drag interaction
  const splitStage = el("splitStage");
  let draggingSplit = false;

  function moveSplitFromPointer(clientX) {
    const rect = splitStage.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    updateSplitPosition(pct);
  }

  splitStage.addEventListener("pointerdown", (e) => {
    draggingSplit = true;
    splitStage.setPointerCapture(e.pointerId);
    moveSplitFromPointer(e.clientX);
  });
  splitStage.addEventListener("pointermove", (e) => {
    if (draggingSplit) moveSplitFromPointer(e.clientX);
  });
  splitStage.addEventListener("pointerup", () => {
    draggingSplit = false;
  });

  // Export modal events
  btnOpenExport.addEventListener("click", openExportModal);
  el("btnCloseExport").addEventListener("click", closeExportModal);
  exportBackdrop.addEventListener("click", (e) => {
    if (e.target === exportBackdrop) closeExportModal();
  });
  exportIncludeUnique.addEventListener("change", updateExportSummary);
  exportFolderInput.addEventListener("input", () => {
    exportFolderInput.dataset.userEdited = "true";
  });

  el("btnDownloadZip").addEventListener("click", () => {
    const inc = exportIncludeUnique.checked ? "true" : "false";
    window.location.href = `/api/export/zip?include_unique=${inc}`;
  });
  el("btnDownloadCsv").addEventListener("click", () => {
    const inc = exportIncludeUnique.checked ? "true" : "false";
    window.location.href = `/api/export/csv?include_unique=${inc}`;
  });

  el("btnExportFolder").addEventListener("click", async () => {
    exportFolderResult.classList.add("hidden");
    exportFolderError.classList.add("hidden");
    const outDir = exportFolderInput.value.trim();
    if (!outDir) {
      exportFolderError.textContent = "Isi path folder tujuan terlebih dahulu.";
      exportFolderError.classList.remove("hidden");
      return;
    }
    try {
      const resp = await fetch("/api/export/folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          output_dir: outDir,
          include_unique: exportIncludeUnique.checked,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Gagal menyalin file.");
      exportFolderResult.textContent = `${data.exported_count} foto asli dan ${data.report_filename} tersimpan di ${data.output_location}`;
      exportFolderResult.classList.remove("hidden");
    } catch (err) {
      exportFolderError.textContent = err.message;
      exportFolderError.classList.remove("hidden");
    }
  });

  // Escape key closes overlays cleanly
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (appState.compare.open) closeCompareModal();
      else if (!exportBackdrop.classList.contains("hidden")) closeExportModal();
      else if (!settingsDrawer.classList.contains("hidden")) closeDrawer();
    }
  });

  // Restore existing backend session if user refreshes page
  (async function bootstrap() {
    syncSettingsUI();
    try {
      const resp = await fetch("/api/state");
      if (resp.ok) {
        const data = await resp.json();
        if (data.loaded) applyWorkspace(data);
      }
    } catch (_) {
      // fresh landing view
    }
  })();
})();
