/* MusicQuiz Game Controller — all 7 modes, classic cover-art UI, offline pack support */

(function () {
  "use strict";

  const MODE_LABELS = {
    classic: "Classic",
    split_ears: "Split Ears",
    dual_blend: "Dual Blend",
    eq_filter: "EQ Filter",
    shrink_streak: "Shrink Streak",
    reverse: "Backwards",
    warp: "Pitch Warp",
  };

  const LENS_LABELS = {
    hybrid: "Hybrid",
    pitch: "Pitch & Key",
    treble: "Treble & Tone",
    vibe: "Neural Vibe",
  };

  const DIFFICULTY_BANDS = {
    easy: [12, 24],
    medium: [4, 14],
    hard: [1, 8],
    brutal: [0, 5],
  };

  const SHRINK_SCHEDULE = [4.0, 3.0, 2.0, 1.2, 0.8, 0.5];

  const storage = new window.MusicStorage();
  const audio = new window.MusicAudioEngine(storage);

  const state = {
    library: null,
    mode: "classic",
    roundNum: 0,
    score: 0,
    streak: 0,
    lives: 3,
    bestStreak: Number(localStorage.getItem("mq_best_streak") || "0"),
    bestScore: Number(localStorage.getItem("mq_best_score") || "0"),
    recentTrackIds: [],
    currentRound: null,
    answered: false,
    gameOver: false,
    selectedIds: new Set(),       // For Dual Blend / Split Ears (Name Both)
    earAssignments: new Map(),    // trackIdx -> "L" | "R"
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  const els = {
    topbar: document.querySelector(".topbar"),
    headerTitle: $("header-title"),
    btnBack: $("btn-back"),
    btnEarTest: $("btn-ear-test"),
    btnSettings: $("btn-settings"),
    statusBanner: $("status-banner"),
    viewHome: $("view-home"),
    viewPlay: $("view-play"),
    libraryStats: $("library-stats"),
    sourceBadge: $("source-badge"),
    btnHomeAnalyze: $("btn-home-analyze"),
    noLibraryBox: $("no-library-box"),
    homeSettings: $("home-settings"),
    modesSection: $("modes-section"),
    homeAudioInput: $("home-audio-input"),
    homeFolderInput: $("home-folder-input"),
    homeZipInput: $("home-zip-input"),
    homeImportProgress: $("home-import-progress"),
    homeImportBar: $("home-import-bar"),
    homeImportText: $("home-import-text"),
    noLibraryDesc: $("no-library-desc"),
    optLens: $("opt-lens"),
    optDifficulty: $("opt-difficulty"),
    optDuration: $("opt-duration"),
    optChoices: $("opt-choices"),
    optArtistCap: $("opt-artist-cap"),
    optSplitRule: $("opt-split-rule"),
    optEqType: $("opt-eq-type"),
    optLives: $("opt-lives"),
    optWarpType: $("opt-warp-type"),
    bestStreakHome: $("best-streak-home"),
    earTestStatus: $("ear-test-status"),

    hudMode: $("hud-mode"),
    hudRound: $("hud-round"),
    hudScore: $("hud-score"),
    hudExtraLabel: $("hud-extra-label"),
    hudExtra: $("hud-extra"),
    btnPlay: $("btn-play"),
    btnStop: $("btn-stop"),
    effectBadge: $("effect-badge"),
    instructionText: $("instruction-text"),
    audioProgress: $("audio-progress"),
    clipTiming: $("clip-timing"),
    clipLensTag: $("clip-lens-tag"),
    pickHelper: $("pick-helper"),
    choicesGrid: $("choices-grid"),
    submitRow: $("submit-row"),
    btnSubmit: $("btn-submit"),
    btnClearSelection: $("btn-clear-selection"),
    revealPanel: $("reveal-panel"),
    revealVerdict: $("reveal-verdict"),
    revealDetails: $("reveal-details"),
    revealAudioActions: $("reveal-audio-actions"),
    btnNext: $("btn-next"),

    modalSettings: $("modal-settings"),
    modalBackdrop: $("modal-backdrop"),
    btnCloseModal: $("btn-close-modal"),
    modalSourceInfo: $("modal-source-info"),
    modalAnalyzeDesc: $("modal-analyze-desc"),
    modalAudioInput: $("modal-audio-input"),
    modalFolderInput: $("modal-folder-input"),
    forceBrowserRow: $("force-browser-row"),
    optForceBrowser: $("opt-force-browser"),
    serverSyncBlock: $("server-sync-block"),
    btnSyncOffline: $("btn-sync-offline"),
    modalZipInput: $("modal-zip-input"),
    modalImportProgress: $("modal-import-progress"),
    modalImportBar: $("modal-import-bar"),
    modalImportText: $("modal-import-text"),
    downloadPackRow: $("download-pack-row"),
    btnThemeSystem: $("btn-theme-system"),
    btnThemeLight: $("btn-theme-light"),
    btnThemeDark: $("btn-theme-dark"),
    btnClearOffline: $("btn-clear-offline"),
    btnResetScores: $("btn-reset-scores"),
  };

  function showBanner(msg) {
    if (!msg) {
      els.statusBanner.classList.add("hidden");
      els.statusBanner.textContent = "";
      return;
    }
    els.statusBanner.textContent = msg;
    els.statusBanner.classList.remove("hidden");
  }

  function applyTheme(theme) {
    if (theme === "light" || theme === "dark") {
      document.documentElement.setAttribute("data-theme", theme);
      localStorage.setItem("mq_theme", theme);
    } else {
      document.documentElement.removeAttribute("data-theme");
      localStorage.removeItem("mq_theme");
    }
  }

  function shuffle(arr) {
    const out = arr.slice();
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }

  function normArtist(str) {
    return (str || "").toLowerCase().trim();
  }

  function randomOffsetForClip(clipDur, playDur, rate) {
    const needed = playDur * (rate || 1.0);
    const maxStart = Math.max(0, clipDur - needed - 0.15);
    return maxStart > 0.2 ? Math.random() * maxStart : 0;
  }

  function pickQueryClip(excludeTrackSet) {
    const tracks = state.library.tracks;
    const recent = new Set(state.recentTrackIds);
    let pool = [];
    for (let t = 0; t < tracks.length; t++) {
      if (excludeTrackSet && excludeTrackSet.has(t)) continue;
      if (!recent.has(t)) pool.push(t);
    }
    if (pool.length === 0) {
      pool = [];
      for (let t = 0; t < tracks.length; t++) {
        if (!excludeTrackSet || !excludeTrackSet.has(t)) pool.push(t);
      }
    }
    const trackIdx = pool[Math.floor(Math.random() * pool.length)];
    const track = tracks[trackIdx];
    const clipIdx = track.clips[Math.floor(Math.random() * track.clips.length)];
    return { trackIdx, clipIdx, track, clip: state.library.clips[clipIdx] };
  }

  function pickSimilarDistractors(anchorClip, lens, difficulty, neededCount, excludedTracks, respectArtistCap, seedArtists) {
    const neighbors = (anchorClip.neighbors && anchorClip.neighbors[lens]) || [];
    const [bandLo, bandHi] = DIFFICULTY_BANDS[difficulty] || DIFFICULTY_BANDS.medium;
    const artistCount = new Map(seedArtists || []);
    const picked = [];
    const used = new Set(excludedTracks);

    const canTake = (tIdx) => {
      if (used.has(tIdx)) return false;
      if (!respectArtistCap) return true;
      const a = normArtist(state.library.tracks[tIdx].artist);
      return (artistCount.get(a) || 0) < 2;
    };

    const take = (tIdx, clipIdx, simScore) => {
      used.add(tIdx);
      const a = normArtist(state.library.tracks[tIdx].artist);
      artistCount.set(a, (artistCount.get(a) || 0) + 1);
      picked.push({ trackIdx: tIdx, clipIdx, simScore });
    };

    // Pass 1: pull shuffled candidates from the target difficulty rank band
    const bandSlice = shuffle(neighbors.slice(bandLo, Math.min(neighbors.length, bandHi + 1)));
    for (const [ot, oc, sc] of bandSlice) {
      if (picked.length >= neededCount) break;
      if (canTake(ot)) take(ot, oc, sc);
    }

    // Pass 2: expand to any remaining neighbors in order of closeness
    if (picked.length < neededCount) {
      for (const [ot, oc, sc] of neighbors) {
        if (picked.length >= neededCount) break;
        if (canTake(ot)) take(ot, oc, sc);
      }
    }

    // Pass 3: relax artist cap and pull from neighbors or full library
    if (picked.length < neededCount) {
      const rest = shuffle([...Array(state.library.tracks.length).keys()]);
      for (const tIdx of rest) {
        if (picked.length >= neededCount) break;
        if (!used.has(tIdx)) {
          const tr = state.library.tracks[tIdx];
          take(tIdx, tr.clips[0], 0);
        }
      }
    }

    return picked;
  }

  function updateLibraryUI() {
    els.bestStreakHome.textContent = `Best: ${state.bestStreak}`;
    if (els.forceBrowserRow) {
      els.forceBrowserRow.classList.toggle("hidden", !storage.canServerAnalyze);
    }
    if (els.modalAnalyzeDesc) {
      els.modalAnalyzeDesc.textContent = storage.canServerAnalyze
        ? "Uploads to your local PC server for full CLAP + MERT ONNX + DSP analysis (or tick browser-only below)."
        : "Runs local pitch, treble, key & BPM analysis right in this browser and saves to IndexedDB (nothing uploaded).";
    }
    if (els.noLibraryDesc) {
      els.noLibraryDesc.textContent = storage.canServerAnalyze
        ? "Select audio files or a music folder to analyze with CLAP + MERT ONNX on your PC, or import a musicquiz-pack.zip."
        : "Pick audio files or a music folder right here to analyze locally in your browser, or import a pre-analyzed musicquiz-pack.zip.";
    }
    if (!state.library) {
      els.libraryStats.textContent = "No pack loaded";
      els.sourceBadge.textContent = "EMPTY";
      els.noLibraryBox.classList.remove("hidden");
      if (els.btnHomeAnalyze) els.btnHomeAnalyze.classList.add("hidden");
      els.homeSettings.classList.add("hidden");
      els.modesSection.classList.add("hidden");
      els.modalSourceInfo.textContent = "No library loaded";
      els.serverSyncBlock.classList.add("hidden");
      els.downloadPackRow.classList.add("hidden");
      return;
    }

    const nTracks = state.library.tracks.length;
    const nClips = state.library.clips.length;
    const modelTag = state.library.hasMert ? "CLAP+MERT" : state.library.source === "browser-dsp" ? "BROWSER DSP" : "CLAP";
    els.libraryStats.textContent = `${nTracks} songs · ${nClips} clips · ${modelTag}`;
    els.sourceBadge.textContent = storage.mode === "server" ? "PC SERVER" : "OFFLINE";
    els.noLibraryBox.classList.add("hidden");
    if (els.btnHomeAnalyze) els.btnHomeAnalyze.classList.remove("hidden");
    els.homeSettings.classList.remove("hidden");
    els.modesSection.classList.remove("hidden");

    els.modalSourceInfo.textContent =
      storage.mode === "server"
        ? `PC Server (${nTracks} songs, ${nClips} clips)`
        : `Offline IndexedDB (${nTracks} songs, ${nClips} clips · ${modelTag})`;

    els.serverSyncBlock.classList.toggle("hidden", !storage.serverAvailable);
    els.downloadPackRow.classList.toggle("hidden", !storage.packZipAvailable);
  }

  function switchView(viewName) {
    audio.stop();
    if (viewName === "play") {
      els.viewHome.classList.add("hidden");
      els.viewPlay.classList.remove("hidden");
      els.btnBack.classList.remove("hidden");
      els.topbar.classList.add("has-back");
      els.headerTitle.textContent = MODE_LABELS[state.mode] || "MusicQuiz";
    } else {
      els.viewPlay.classList.add("hidden");
      els.viewHome.classList.remove("hidden");
      els.btnBack.classList.add("hidden");
      els.topbar.classList.remove("has-back");
      els.headerTitle.textContent = "MusicQuiz";
      updateLibraryUI();
    }
  }

  function startMode(mode) {
    if (!state.library || state.library.tracks.length < 4) {
      showBanner("Need at least 4 songs in the library to play.");
      return;
    }
    showBanner("");
    audio.ensureContext();

    state.mode = mode;
    state.roundNum = 0;
    state.score = 0;
    state.streak = 0;
    state.lives = Number(els.optLives.value) || 3;
    state.recentTrackIds = [];
    state.gameOver = false;

    switchView("play");
    nextRound();
  }

  function buildRound() {
    const mode = state.mode;
    let lens = els.optLens.value;
    let difficulty = els.optDifficulty.value;
    let duration = Number(els.optDuration.value) || 5;
    let numChoices = Number(els.optChoices.value) || 4;
    const respectArtistCap = els.optArtistCap.checked;

    if (mode === "split_ears" || mode === "dual_blend") {
      numChoices = Math.max(numChoices, 6);
    }

    let badge = "STEREO";
    let instruction = "Listen and pick the matching song.";
    let eq = null;
    let reversed = false;
    let playbackRate = 1.0;

    if (mode === "eq_filter") {
      let eqType = els.optEqType.value;
      if (eqType === "random") {
        const pool = ["treble", "bass", "telephone"];
        eqType = pool[Math.floor(Math.random() * pool.length)];
      }
      eq = eqType;
      if (eqType === "treble") {
        badge = "TREBLE ONLY >3.2kHz";
        lens = "treble";
        instruction = "Only high frequencies play. Pick the song.";
      } else if (eqType === "bass") {
        badge = "BASS ONLY <320Hz";
        instruction = "Only low bass plays. Pick the song.";
      } else {
        badge = "TELEPHONE BANDPASS";
        instruction = "Mid-range only. Pick the song.";
      }
    } else if (mode === "shrink_streak") {
      const idx = Math.min(state.streak, SHRINK_SCHEDULE.length - 1);
      duration = SHRINK_SCHEDULE[idx];
      if (state.streak >= 4) difficulty = "brutal";
      else if (state.streak >= 2) difficulty = "hard";
      badge = `${duration.toFixed(duration < 1 ? 1 : 0)}s BLITZ`;
      instruction = `Clip shrinks with your streak (${duration}s).`;
    } else if (mode === "reverse") {
      reversed = true;
      badge = "BACKWARDS";
      instruction = "Clip plays in reverse. Pick the song.";
    } else if (mode === "warp") {
      let wt = els.optWarpType.value;
      if (wt === "random") wt = Math.random() < 0.5 ? "slow" : "fast";
      if (wt === "slow") {
        playbackRate = 0.78;
        badge = "SLOWED 0.78×";
        instruction = "Slowed & pitched down. Pick the song.";
      } else {
        playbackRate = 1.26;
        badge = "SPED UP 1.26×";
        instruction = "Sped up & pitched up. Pick the song.";
      }
    }

    const q = pickQueryClip();
    const recent = state.recentTrackIds;
    recent.push(q.trackIdx);
    if (recent.length > Math.min(14, Math.floor(state.library.tracks.length / 2))) {
      recent.shift();
    }

    const seedArtists = new Map([[normArtist(q.track.artist), 1]]);
    const excluded = new Set([q.trackIdx]);

    if (mode === "split_ears" || mode === "dual_blend") {
      const pairPool = pickSimilarDistractors(q.clip, lens, difficulty, 1, excluded, false, seedArtists);
      const p = pairPool[0];
      const partnerTrack = state.library.tracks[p.trackIdx];
      const partnerClip = state.library.clips[p.clipIdx];
      excluded.add(p.trackIdx);
      const pa = normArtist(partnerTrack.artist);
      seedArtists.set(pa, (seedArtists.get(pa) || 0) + 1);

      const distractors = pickSimilarDistractors(q.clip, lens, difficulty, numChoices - 2, excluded, respectArtistCap, seedArtists);

      // Randomly assign left vs right for split_ears
      const firstIsLeft = Math.random() < 0.5;
      const leftEntry = firstIsLeft ? { trackIdx: q.trackIdx, clip: q.clip, simScore: 100 } : { trackIdx: p.trackIdx, clip: partnerClip, simScore: p.simScore };
      const rightEntry = firstIsLeft ? { trackIdx: p.trackIdx, clip: partnerClip, simScore: p.simScore } : { trackIdx: q.trackIdx, clip: q.clip, simScore: 100 };

      const splitRule = els.optSplitRule.value;
      if (mode === "split_ears") {
        badge = "L + R STEREO";
        instruction =
          splitRule === "which_ear"
            ? "Assign which song played in LEFT (L) and RIGHT (R) ear."
            : "Two songs played (one per ear). Pick BOTH.";
      } else {
        badge = "DUAL BLEND";
        instruction = "Two songs mixed together in both ears. Pick BOTH.";
      }

      const options = shuffle([
        { trackIdx: leftEntry.trackIdx, clip: leftEntry.clip, isTarget: true, ear: "L", simScore: leftEntry.simScore },
        { trackIdx: rightEntry.trackIdx, clip: rightEntry.clip, isTarget: true, ear: "R", simScore: rightEntry.simScore },
        ...distractors.map((d) => ({
          trackIdx: d.trackIdx,
          clip: state.library.clips[d.clipIdx],
          isTarget: false,
          ear: null,
          simScore: d.simScore,
        })),
      ]);

      const specs = [
        {
          file: leftEntry.clip.file,
          fileOffset: leftEntry.clip.fileOffset || 0,
          clipDuration: leftEntry.clip.duration,
          rmsDb: leftEntry.clip.rms_db,
          offset: randomOffsetForClip(leftEntry.clip.duration, duration, 1.0),
          duration,
          pan: mode === "split_ears" ? -1.0 : 0.0,
        },
        {
          file: rightEntry.clip.file,
          fileOffset: rightEntry.clip.fileOffset || 0,
          clipDuration: rightEntry.clip.duration,
          rmsDb: rightEntry.clip.rms_db,
          offset: randomOffsetForClip(rightEntry.clip.duration, duration, 1.0),
          duration,
          pan: mode === "split_ears" ? 1.0 : 0.0,
        },
      ];

      return {
        mode,
        splitRule,
        lens,
        difficulty,
        duration,
        badge,
        instruction,
        eq: null,
        reversed: false,
        playbackRate: 1.0,
        leftTrackIdx: leftEntry.trackIdx,
        rightTrackIdx: rightEntry.trackIdx,
        targetTrackIds: [leftEntry.trackIdx, rightEntry.trackIdx],
        options,
        specs,
        primaryClip: q.clip,
        pairSim: p.simScore,
      };
    }

    // Single-song modes
    const distractors = pickSimilarDistractors(q.clip, lens, difficulty, numChoices - 1, excluded, respectArtistCap, seedArtists);
    const options = shuffle([
      { trackIdx: q.trackIdx, clip: q.clip, isTarget: true, simScore: 100 },
      ...distractors.map((d) => ({
        trackIdx: d.trackIdx,
        clip: state.library.clips[d.clipIdx],
        isTarget: false,
        simScore: d.simScore,
      })),
    ]);

    const offset = randomOffsetForClip(q.clip.duration, duration, playbackRate);
    const specs = [
      {
        file: q.clip.file,
        fileOffset: q.clip.fileOffset || 0,
        clipDuration: q.clip.duration,
        rmsDb: q.clip.rms_db,
        offset,
        duration,
        pan: 0.0,
        eq,
        reversed,
        playbackRate,
      },
    ];

    return {
      mode,
      lens,
      difficulty,
      duration,
      badge,
      instruction,
      eq,
      reversed,
      playbackRate,
      targetTrackIds: [q.trackIdx],
      options,
      specs,
      primaryClip: q.clip,
    };
  }

  function updateHud() {
    els.hudMode.textContent = MODE_LABELS[state.mode] || state.mode;
    els.hudRound.textContent = String(state.roundNum);
    els.hudScore.textContent = String(state.score);
    if (state.mode === "shrink_streak") {
      els.hudExtraLabel.textContent = "LIVES / STREAK";
      els.hudExtra.textContent = `${state.lives}♥ / ${state.streak}`;
    } else {
      els.hudExtraLabel.textContent = "STREAK";
      els.hudExtra.textContent = String(state.streak);
    }
  }

  async function renderChoices() {
    const r = state.currentRound;
    els.choicesGrid.innerHTML = "";
    const isWhichEar = r.mode === "split_ears" && r.splitRule === "which_ear";
    const isPickTwo = r.mode === "dual_blend" || (r.mode === "split_ears" && r.splitRule === "name_both");

    els.submitRow.classList.toggle("hidden", !(isWhichEar || isPickTwo));
    els.pickHelper.classList.toggle("hidden", !(isWhichEar || isPickTwo));
    updateSelectionHelper();

    for (const opt of r.options) {
      const tr = state.library.tracks[opt.trackIdx];
      const card = document.createElement("div");
      card.className = "choice-card";
      card.dataset.trackIdx = String(opt.trackIdx);

      const coverWrap = document.createElement("div");
      coverWrap.className = "choice-cover-wrap";

      const img = document.createElement("img");
      img.className = "choice-cover";
      img.alt = tr.title;
      img.loading = "eager";
      storage.getCoverUrl(tr.cover).then((url) => {
        if (url) img.src = url;
      });
      coverWrap.appendChild(img);

      const tag = document.createElement("span");
      tag.className = "choice-tag hidden";
      coverWrap.appendChild(tag);

      const prevBtn = document.createElement("button");
      prevBtn.type = "button";
      prevBtn.className = "preview-btn hidden";
      prevBtn.title = "Preview this clip";
      prevBtn.textContent = "▶";
      prevBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        playPreview(opt.clip);
      });
      coverWrap.appendChild(prevBtn);

      const info = document.createElement("div");
      info.className = "choice-info";

      const titleEl = document.createElement("div");
      titleEl.className = "choice-title";
      titleEl.textContent = tr.title;

      const artistEl = document.createElement("div");
      artistEl.className = "choice-artist";
      artistEl.textContent = tr.artist;

      const metaEl = document.createElement("div");
      metaEl.className = "choice-meta hidden";
      const matchText = opt.isTarget ? "TARGET" : `${opt.simScore}% match`;
      metaEl.textContent = `${matchText} · ${opt.clip.key} · T${opt.clip.treble}`;

      info.appendChild(titleEl);
      info.appendChild(artistEl);
      info.appendChild(metaEl);

      card.appendChild(coverWrap);
      card.appendChild(info);

      if (isWhichEar) {
        const actions = document.createElement("div");
        actions.className = "choice-actions";
        const btnL = document.createElement("button");
        btnL.type = "button";
        btnL.className = "lr-btn";
        btnL.dataset.ear = "L";
        btnL.textContent = "L";
        btnL.addEventListener("click", (e) => {
          e.stopPropagation();
          assignEar(opt.trackIdx, "L");
        });
        const btnR = document.createElement("button");
        btnR.type = "button";
        btnR.className = "lr-btn";
        btnR.dataset.ear = "R";
        btnR.textContent = "R";
        btnR.addEventListener("click", (e) => {
          e.stopPropagation();
          assignEar(opt.trackIdx, "R");
        });
        actions.appendChild(btnL);
        actions.appendChild(btnR);
        card.appendChild(actions);
      } else {
        card.classList.add("clickable");
        card.addEventListener("click", () => onCardClick(opt.trackIdx));
      }

      els.choicesGrid.appendChild(card);
    }
  }

  function updateSelectionHelper() {
    const r = state.currentRound;
    if (!r) return;
    if (r.mode === "split_ears" && r.splitRule === "which_ear") {
      let lName = "—";
      let rName = "—";
      for (const [tIdx, ear] of state.earAssignments.entries()) {
        if (ear === "L") lName = state.library.tracks[tIdx].title;
        if (ear === "R") rName = state.library.tracks[tIdx].title;
      }
      els.pickHelper.textContent = `L: ${lName}   |   R: ${rName}`;
      els.btnSubmit.disabled = state.answered || state.earAssignments.size !== 2;
    } else if (r.mode === "dual_blend" || (r.mode === "split_ears" && r.splitRule === "name_both")) {
      els.pickHelper.textContent = `Selected ${state.selectedIds.size} / 2 songs`;
      els.btnSubmit.disabled = state.answered || state.selectedIds.size !== 2;
    }
  }

  function assignEar(trackIdx, ear) {
    if (state.answered) return;
    // Remove previous holder of that ear
    for (const [k, v] of state.earAssignments.entries()) {
      if (v === ear) state.earAssignments.delete(k);
    }
    if (state.earAssignments.get(trackIdx) === ear) {
      state.earAssignments.delete(trackIdx);
    } else {
      state.earAssignments.set(trackIdx, ear);
    }
    syncCardSelectionStyles();
    updateSelectionHelper();
  }

  function onCardClick(trackIdx) {
    if (state.answered) return;
    const r = state.currentRound;
    const isPickTwo = r.mode === "dual_blend" || (r.mode === "split_ears" && r.splitRule === "name_both");
    if (!isPickTwo) {
      submitSingleGuess(trackIdx);
      return;
    }
    if (state.selectedIds.has(trackIdx)) {
      state.selectedIds.delete(trackIdx);
    } else if (state.selectedIds.size < 2) {
      state.selectedIds.add(trackIdx);
    }
    syncCardSelectionStyles();
    updateSelectionHelper();
  }

  function syncCardSelectionStyles() {
    const r = state.currentRound;
    const isWhichEar = r.mode === "split_ears" && r.splitRule === "which_ear";
    for (const card of els.choicesGrid.querySelectorAll(".choice-card")) {
      const tIdx = Number(card.dataset.trackIdx);
      const tag = card.querySelector(".choice-tag");
      if (isWhichEar) {
        const ear = state.earAssignments.get(tIdx);
        card.classList.toggle("selected", Boolean(ear));
        const btnL = card.querySelector('.lr-btn[data-ear="L"]');
        const btnR = card.querySelector('.lr-btn[data-ear="R"]');
        if (btnL) btnL.classList.toggle("active-l", ear === "L");
        if (btnR) btnR.classList.toggle("active-r", ear === "R");
        tag.classList.remove("tag-l", "tag-r");
        if (ear === "L") {
          tag.textContent = "L";
          tag.classList.add("tag-l");
          tag.classList.remove("hidden");
        } else if (ear === "R") {
          tag.textContent = "R";
          tag.classList.add("tag-r");
          tag.classList.remove("hidden");
        } else {
          tag.classList.add("hidden");
        }
      } else {
        const sel = state.selectedIds.has(tIdx);
        card.classList.toggle("selected", sel);
        if (sel) {
          tag.textContent = "PICKED";
          tag.classList.remove("hidden", "tag-l", "tag-r");
        } else {
          tag.classList.add("hidden");
        }
      }
    }
  }

  function submitSingleGuess(trackIdx) {
    state.answered = true;
    const r = state.currentRound;
    const correct = trackIdx === r.targetTrackIds[0];
    const pts = correct ? Math.max(1, 4 - (r.difficulty === "easy" ? 2 : r.difficulty === "medium" ? 1 : 0)) : 0;

    if (correct) {
      state.score += pts;
      state.streak += 1;
      if (state.streak > state.bestStreak) {
        state.bestStreak = state.streak;
        localStorage.setItem("mq_best_streak", String(state.bestStreak));
      }
    } else {
      if (state.mode === "shrink_streak") {
        state.lives -= 1;
        if (state.lives <= 0) state.gameOver = true;
      }
      state.streak = 0;
    }

    finishReveal(correct, new Set([trackIdx]), r.targetTrackIds, pts);
  }

  function submitMultiGuess() {
    if (state.answered) return;
    const r = state.currentRound;
    const isWhichEar = r.mode === "split_ears" && r.splitRule === "which_ear";
    let correct = false;
    let pts = 0;
    let verdictText = "";

    if (isWhichEar) {
      let lPick = null;
      let rPick = null;
      for (const [k, v] of state.earAssignments.entries()) {
        if (v === "L") lPick = k;
        if (v === "R") rPick = k;
      }
      const lOk = lPick === r.leftTrackIdx;
      const rOk = rPick === r.rightTrackIdx;
      const swapped = lPick === r.rightTrackIdx && rPick === r.leftTrackIdx;
      if (lOk && rOk) {
        correct = true;
        pts = 3;
        state.score += pts;
        state.streak += 1;
        verdictText = "Both ears exact! (+3)";
      } else if (swapped) {
        pts = 1;
        state.score += pts;
        state.streak = 0;
        verdictText = "Both songs right, ears swapped! (+1)";
      } else if (lOk || rOk) {
        pts = 1;
        state.score += pts;
        state.streak = 0;
        verdictText = `1 ear right (${lOk ? "L" : "R"}) (+1)`;
      } else {
        state.streak = 0;
        verdictText = "Missed both ears.";
      }
      state.answered = true;
      finishReveal(correct, new Set([lPick, rPick].filter((x) => x !== null)), r.targetTrackIds, pts, verdictText);
    } else {
      const targetSet = new Set(r.targetTrackIds);
      const hits = [...state.selectedIds].filter((id) => targetSet.has(id)).length;
      if (hits === 2) {
        correct = true;
        pts = 3;
        state.score += pts;
        state.streak += 1;
        verdictText = "Both songs correct! (+3)";
      } else if (hits === 1) {
        pts = 1;
        state.score += pts;
        state.streak = 0;
        verdictText = "1 of 2 correct. (+1)";
      } else {
        state.streak = 0;
        verdictText = "0 of 2 correct.";
      }
      state.answered = true;
      finishReveal(correct, new Set(state.selectedIds), r.targetTrackIds, pts, verdictText);
    }

    if (state.streak > state.bestStreak) {
      state.bestStreak = state.streak;
      localStorage.setItem("mq_best_streak", String(state.bestStreak));
    }
  }

  function finishReveal(isCorrect, pickedSet, targetIds, pts, customVerdict) {
    const r = state.currentRound;
    const targetSet = new Set(targetIds);
    updateHud();

    // Disable submit row
    els.submitRow.classList.add("hidden");
    els.pickHelper.classList.add("hidden");

    for (const card of els.choicesGrid.querySelectorAll(".choice-card")) {
      const tIdx = Number(card.dataset.trackIdx);
      const isT = targetSet.has(tIdx);
      const isPicked = pickedSet.has(tIdx);
      card.classList.remove("clickable", "selected");
      const meta = card.querySelector(".choice-meta");
      const prev = card.querySelector(".preview-btn");
      const tag = card.querySelector(".choice-tag");
      if (meta) meta.classList.remove("hidden");
      if (prev) prev.classList.remove("hidden");
      for (const b of card.querySelectorAll(".lr-btn")) b.disabled = true;

      if (isT) {
        card.classList.add("correct");
        if (r.mode === "split_ears") {
          const ear = tIdx === r.leftTrackIdx ? "L" : "R";
          tag.textContent = ear;
          tag.classList.remove("hidden", "tag-l", "tag-r");
          tag.classList.add(ear === "L" ? "tag-l" : "tag-r");
        } else {
          tag.textContent = "ANSWER";
          tag.classList.remove("hidden", "tag-l", "tag-r");
        }
      } else if (isPicked) {
        card.classList.add("wrong");
      } else {
        card.classList.add("dimmed");
      }
    }

    const answerNames = targetIds
      .map((id) => {
        const tr = state.library.tracks[id];
        if (r.mode === "split_ears") {
          const ear = id === r.leftTrackIdx ? "L" : "R";
          return `[${ear}] ${tr.artist} — ${tr.title}`;
        }
        return `${tr.artist} — ${tr.title}`;
      })
      .join(" & ");

    els.revealVerdict.className = `reveal-verdict ${isCorrect ? "ok" : "bad"}`;
    if (customVerdict) {
      els.revealVerdict.textContent = customVerdict;
    } else if (state.gameOver) {
      els.revealVerdict.textContent = `Game Over — Final Score: ${state.score}`;
    } else {
      els.revealVerdict.textContent = isCorrect ? `Correct! (+${pts})` : "Wrong.";
    }

    const cl = r.primaryClip;
    els.revealDetails.textContent = `${answerNames} · Clip @ ${cl.start}s · Key ${cl.key} · ${Math.round(cl.bpm)} BPM · Treble ${cl.treble}/100`;

    // Build post-guess audio actions (Hear Forward / Hear Original / Separate L & R)
    els.revealAudioActions.innerHTML = "";
    if (r.reversed || r.playbackRate !== 1.0 || r.eq) {
      const btnOrig = document.createElement("button");
      btnOrig.type = "button";
      btnOrig.className = "btn btn-sm";
      btnOrig.textContent = r.reversed ? "▶ Play Forward" : "▶ Play Original";
      btnOrig.addEventListener("click", () => {
        audio.playTracks([
          {
            file: r.specs[0].file,
            fileOffset: r.specs[0].fileOffset || 0,
            clipDuration: r.specs[0].clipDuration || r.primaryClip.duration,
            rmsDb: r.specs[0].rmsDb,
            offset: 0,
            duration: Math.min(8, r.primaryClip.duration),
            pan: 0,
            eq: null,
            reversed: false,
            playbackRate: 1.0,
          },
        ]);
      });
      els.revealAudioActions.appendChild(btnOrig);
    }
    if (r.mode === "split_ears" || r.mode === "dual_blend") {
      const lTr = state.library.tracks[r.leftTrackIdx];
      const rTr = state.library.tracks[r.rightTrackIdx];
      const bL = document.createElement("button");
      bL.type = "button";
      bL.className = "btn btn-sm";
      bL.textContent = `▶ ${r.mode === "split_ears" ? "L: " : ""}${lTr.title.slice(0, 18)}`;
      bL.addEventListener("click", () => audio.playTracks([{ ...r.specs[0], pan: 0, duration: 5 }]));
      const bR = document.createElement("button");
      bR.type = "button";
      bR.className = "btn btn-sm";
      bR.textContent = `▶ ${r.mode === "split_ears" ? "R: " : ""}${rTr.title.slice(0, 18)}`;
      bR.addEventListener("click", () => audio.playTracks([{ ...r.specs[1], pan: 0, duration: 5 }]));
      els.revealAudioActions.appendChild(bL);
      els.revealAudioActions.appendChild(bR);
    }

    els.btnNext.textContent = state.gameOver ? "Play Again" : "Next Round →";
    els.revealPanel.classList.remove("hidden");
  }

  function playCurrentRound() {
    if (!state.currentRound) return;
    audio.playTracks(state.currentRound.specs).catch((err) => {
      showBanner(`Audio error: ${err.message}`);
    });
  }

  function playPreview(clip) {
    audio.playTracks([
      {
        file: clip.file,
        fileOffset: clip.fileOffset || 0,
        clipDuration: clip.duration,
        rmsDb: clip.rms_db,
        offset: 0,
        duration: Math.min(5, clip.duration),
        pan: 0,
        eq: null,
        reversed: false,
        playbackRate: 1.0,
      },
    ]).catch((err) => showBanner(`Audio error: ${err.message}`));
  }

  function nextRound() {
    if (state.gameOver) {
      startMode(state.mode);
      return;
    }
    audio.stop();
    state.roundNum += 1;
    state.answered = false;
    state.selectedIds.clear();
    state.earAssignments.clear();
    els.revealPanel.classList.add("hidden");

    const r = buildRound();
    state.currentRound = r;
    updateHud();

    els.effectBadge.textContent = r.badge;
    els.instructionText.textContent = r.instruction;
    els.clipTiming.textContent = `0.0s / ${r.duration.toFixed(1)}s`;
    els.clipLensTag.textContent = `${LENS_LABELS[r.lens] || r.lens} · ${r.difficulty}`;
    els.audioProgress.style.width = "0%";
    els.btnPlay.textContent = "▶ Play";

    renderChoices();
    // Prefetch round audio buffers right away so tap-to-play is instantaneous
    audio.prefetch(r.specs.map((s) => s.file));
  }

  async function handleZipImport(file, progressWrap, barEl, textEl) {
    if (!file) return;
    progressWrap.classList.remove("hidden");
    barEl.style.width = "0%";
    textEl.textContent = "Reading ZIP directory…";
    try {
      const lib = await storage.importZipPack(file, (done, total, name) => {
        const pct = total > 0 ? Math.round((done / total) * 100) : 0;
        barEl.style.width = `${pct}%`;
        textEl.textContent = `Importing ${done} / ${total} (${pct}%) — ${name}`;
      });
      state.library = lib;
      updateLibraryUI();
      showBanner(`Imported ${lib.tracks.length} songs (${lib.clips.length} clips) for offline play.`);
      els.modalSettings.classList.add("hidden");
    } catch (err) {
      textEl.textContent = `Error: ${err.message}`;
    }
  }

  async function handleAnalyzeFiles(fileList, progressWrap, barEl, textEl) {
    const allowedExt = /\.(mp3|m4a|flac|wav|ogg|opus|aac)$/i;
    const files = Array.from(fileList || []).filter((f) => allowedExt.test(f.name || ""));
    if (files.length === 0) {
      textEl.textContent = "No supported audio files found in selection.";
      progressWrap.classList.remove("hidden");
      return;
    }

    progressWrap.classList.remove("hidden");
    barEl.style.width = "0%";

    const forceBrowser = Boolean(els.optForceBrowser && els.optForceBrowser.checked);
    const useServer = storage.canServerAnalyze && !forceBrowser;

    try {
      if (useServer) {
        const sessionId = `ui_${Date.now().toString(36)}`;
        for (let i = 0; i < files.length; i++) {
          const f = files[i];
          const pct = Math.round(((i + 1) / files.length) * 35);
          barEl.style.width = `${pct}%`;
          textEl.textContent = `Uploading ${i + 1} / ${files.length}: ${f.name}`;
          const url = `./api/upload-file?session=${encodeURIComponent(sessionId)}&name=${encodeURIComponent(f.name)}`;
          const upRes = await fetch(url, { method: "POST", body: f });
          if (!upRes.ok) {
            const errData = await upRes.json().catch(() => ({}));
            throw new Error(errData.error || `Upload failed for ${f.name}`);
          }
        }

        textEl.textContent = "Starting CLAP + MERT ONNX analysis…";
        const startRes = await fetch("./api/start-analysis", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session: sessionId, mert_precision: "uint8", build_zip: false }),
        });
        if (!startRes.ok) {
          const errData = await startRes.json().catch(() => ({}));
          throw new Error(errData.error || "Could not start server analysis.");
        }

        while (true) {
          await new Promise((r) => setTimeout(r, 800));
          const stRes = await fetch("./api/analysis-status", { cache: "no-store" });
          const st = await stRes.json();
          if (st.error) throw new Error(st.error);
          if (st.total > 0) {
            const innerPct = Math.round((st.done / st.total) * 65);
            barEl.style.width = `${Math.min(100, 35 + innerPct)}%`;
          }
          textEl.textContent = `${st.phase}: ${st.done}/${st.total} ${st.current || ""}`.trim();
          if (!st.running && st.completed) break;
        }

        const lib = await storage.reloadServerLibrary();
        barEl.style.width = "100%";
        state.library = lib;
        updateLibraryUI();
        showBanner(`Analyzed ${lib.tracks.length} songs (${lib.clips.length} clips) with CLAP + MERT ONNX.`);
        els.modalSettings.classList.add("hidden");
      } else {
        const lib = await window.BrowserAnalyzer.analyzeFiles(files, storage, (done, total, label) => {
          const pct = total > 0 ? Math.round((done / total) * 100) : 0;
          barEl.style.width = `${pct}%`;
          textEl.textContent = `${done} / ${total} (${pct}%) — ${label}`;
        });
        state.library = lib;
        updateLibraryUI();
        showBanner(`Analyzed ${lib.tracks.length} songs (${lib.clips.length} clips) locally in browser.`);
        els.modalSettings.classList.add("hidden");
      }
    } catch (err) {
      textEl.textContent = `Error: ${err.message}`;
    }
  }

  function wireEvents() {
    // Audio progress updates
    audio.onProgress = (elapsed, total) => {
      if (total > 0) {
        const pct = Math.min(100, (elapsed / total) * 100);
        els.audioProgress.style.width = `${pct}%`;
        els.clipTiming.textContent = `${elapsed.toFixed(1)}s / ${total.toFixed(1)}s`;
        els.btnPlay.textContent = "↻ Replay";
      } else {
        els.audioProgress.style.width = "0%";
      }
    };
    audio.onEnded = () => {
      els.audioProgress.style.width = "100%";
    };

    // Start buttons
    document.querySelectorAll("[data-start]").forEach((btn) => {
      btn.addEventListener("click", () => startMode(btn.dataset.start));
    });

    els.btnBack.addEventListener("click", () => switchView("home"));
    els.btnPlay.addEventListener("click", playCurrentRound);
    els.btnStop.addEventListener("click", () => audio.stop());
    els.btnSubmit.addEventListener("click", submitMultiGuess);
    els.btnClearSelection.addEventListener("click", () => {
      if (state.answered) return;
      state.selectedIds.clear();
      state.earAssignments.clear();
      syncCardSelectionStyles();
      updateSelectionHelper();
    });
    els.btnNext.addEventListener("click", nextRound);

    els.btnEarTest.addEventListener("click", () => {
      audio.playStereoTest((msg) => {
        els.earTestStatus.textContent = msg;
        if (!els.viewPlay.classList.contains("hidden")) {
          showBanner(msg);
          if (msg.includes("complete")) setTimeout(() => showBanner(""), 1500);
        }
      });
    });

    // Modal
    els.btnSettings.addEventListener("click", () => els.modalSettings.classList.remove("hidden"));
    if (els.btnHomeAnalyze) {
      els.btnHomeAnalyze.addEventListener("click", () => els.modalSettings.classList.remove("hidden"));
    }
    els.btnCloseModal.addEventListener("click", () => els.modalSettings.classList.add("hidden"));
    els.modalBackdrop.addEventListener("click", () => els.modalSettings.classList.add("hidden"));

    els.homeAudioInput.addEventListener("change", (e) => {
      handleAnalyzeFiles(e.target.files, els.homeImportProgress, els.homeImportBar, els.homeImportText);
      e.target.value = "";
    });
    els.homeFolderInput.addEventListener("change", (e) => {
      handleAnalyzeFiles(e.target.files, els.homeImportProgress, els.homeImportBar, els.homeImportText);
      e.target.value = "";
    });
    els.modalAudioInput.addEventListener("change", (e) => {
      handleAnalyzeFiles(e.target.files, els.modalImportProgress, els.modalImportBar, els.modalImportText);
      e.target.value = "";
    });
    els.modalFolderInput.addEventListener("change", (e) => {
      handleAnalyzeFiles(e.target.files, els.modalImportProgress, els.modalImportBar, els.modalImportText);
      e.target.value = "";
    });
    els.homeZipInput.addEventListener("change", (e) => {
      handleZipImport(e.target.files[0], els.homeImportProgress, els.homeImportBar, els.homeImportText);
      e.target.value = "";
    });
    els.modalZipInput.addEventListener("change", (e) => {
      handleZipImport(e.target.files[0], els.modalImportProgress, els.modalImportBar, els.modalImportText);
      e.target.value = "";
    });

    els.btnSyncOffline.addEventListener("click", async () => {
      els.modalImportProgress.classList.remove("hidden");
      els.modalImportBar.style.width = "0%";
      els.modalImportText.textContent = "Caching library for offline play…";
      els.btnSyncOffline.disabled = true;
      try {
        await storage.syncFromServer((done, total) => {
          const pct = Math.round((done / total) * 100);
          els.modalImportBar.style.width = `${pct}%`;
          els.modalImportText.textContent = `Saved ${done} / ${total} (${pct}%)`;
        });
        showBanner("Saved entire library to offline storage.");
      } catch (err) {
        els.modalImportText.textContent = `Error: ${err.message}`;
      } finally {
        els.btnSyncOffline.disabled = false;
      }
    });

    els.btnClearOffline.addEventListener("click", async () => {
      await storage.clearOffline();
      state.library = storage.library;
      updateLibraryUI();
      showBanner("Cleared offline pack from browser storage.");
    });

    els.btnResetScores.addEventListener("click", () => {
      state.bestStreak = 0;
      localStorage.removeItem("mq_best_streak");
      localStorage.removeItem("mq_best_score");
      updateLibraryUI();
      showBanner("Best scores reset.");
    });

    els.btnThemeSystem.addEventListener("click", () => applyTheme("system"));
    els.btnThemeLight.addEventListener("click", () => applyTheme("light"));
    els.btnThemeDark.addEventListener("click", () => applyTheme("dark"));
  }

  async function init() {
    applyTheme(localStorage.getItem("mq_theme") || "system");
    wireEvents();

    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    }

    const res = await storage.init();
    state.library = res.library;
    updateLibraryUI();
  }

  init();
})();
