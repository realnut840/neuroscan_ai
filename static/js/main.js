(function () {
  'use strict';

  const dropZone   = document.getElementById('drop-zone');
  const fileInput  = document.getElementById('file-input');
  const dropIdle   = document.getElementById('drop-idle');
  const dropPrev   = document.getElementById('drop-preview');
  const prevImg    = document.getElementById('preview-img');
  const prevName   = document.getElementById('preview-name');
  const browseBtn  = document.getElementById('browse-btn');
  const removeBtn  = document.getElementById('remove-btn');
  const analyzeBtn = document.getElementById('analyze-btn');
  const uploadForm = document.getElementById('upload-form');
  const btnText    = document.getElementById('btn-text');
  const btnLoading = document.getElementById('btn-loading');

  if (!dropZone) return; // not on the upload page

  // ── Open file picker ───────────────────────────────────────────────────
  browseBtn.addEventListener('click', () => fileInput.click());
  dropZone.addEventListener('click', (e) => {
    if (!e.target.closest('#drop-preview')) fileInput.click();
  });

  // ── Drag-and-drop ──────────────────────────────────────────────────────
  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });

  ['dragleave', 'dragend'].forEach((ev) =>
    dropZone.addEventListener(ev, () => dropZone.classList.remove('drag-over'))
  );

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) applyFile(file);
  });

  // ── File input change ──────────────────────────────────────────────────
  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) applyFile(fileInput.files[0]);
  });

  // ── Remove file ────────────────────────────────────────────────────────
  removeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    clearFile();
  });

  // ── Form submit loading state ──────────────────────────────────────────
  uploadForm.addEventListener('submit', () => {
    btnText.classList.add('hidden');
    btnLoading.classList.remove('hidden');
    analyzeBtn.disabled = true;
  });

  // ── Helpers ────────────────────────────────────────────────────────────
  function applyFile(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
      prevImg.src = e.target.result;
      prevName.textContent = file.name;
      dropIdle.classList.add('hidden');
      dropPrev.classList.remove('hidden');
      analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);

    // Sync dropped file to the <input> so the form submits it correctly
    try {
      const dt = new DataTransfer();
      dt.items.add(file);
      fileInput.files = dt.files;
    } catch (_) {
      // DataTransfer not supported in all browsers — fallback is native <input>
    }
  }

  function clearFile() {
    fileInput.value = '';
    prevImg.src = '';
    prevName.textContent = '';
    dropIdle.classList.remove('hidden');
    dropPrev.classList.add('hidden');
    analyzeBtn.disabled = true;
  }
}());
