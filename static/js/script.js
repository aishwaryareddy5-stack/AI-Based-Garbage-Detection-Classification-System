/* ═══════════════════════════════════════════════════════════
   Garbage Detection & Classification System – Scripts
   ═══════════════════════════════════════════════════════════ */

/* ── Drag-and-Drop Upload ─────────────────────────────────── */
(function initUpload() {
  const dropZone   = document.getElementById('drop-zone');
  const fileInput  = document.getElementById('file-input');
  const previewBox = document.getElementById('preview-box');
  const previewImg = document.getElementById('preview-img');
  const removeBtn  = document.getElementById('remove-btn');
  const uploadForm = document.getElementById('upload-form');
  const predictBtn = document.getElementById('predict-btn');
  const overlay    = document.getElementById('loading-overlay');
  const fileNameEl = document.getElementById('file-name');

  if (!dropZone) return;

  // Click to select
  dropZone.addEventListener('click', () => fileInput.click());

  // Drag events
  ['dragenter','dragover'].forEach(evt =>
    dropZone.addEventListener(evt, e => {
      e.preventDefault(); dropZone.classList.add('drag-over');
    })
  );
  ['dragleave','dragend'].forEach(evt =>
    dropZone.addEventListener(evt, () => dropZone.classList.remove('drag-over'))
  );
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  // Input change
  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  // Remove preview
  if (removeBtn) {
    removeBtn.addEventListener('click', e => {
      e.stopPropagation();
      previewBox.style.display = 'none';
      previewImg.src = '';
      fileInput.value = '';
      predictBtn.disabled = true;
      dropZone.style.display = 'block';
      if (fileNameEl) fileNameEl.textContent = '';
    });
  }

  function handleFile(file) {
    const validTypes = ['image/jpeg','image/png','image/webp','image/bmp','image/gif'];
    const maxMB = 10;

    if (!validTypes.includes(file.type)) {
      showToast('❌ Invalid file type. Please upload JPG, PNG, or WEBP.', 'error');
      return;
    }
    if (file.size > maxMB * 1024 * 1024) {
      showToast(`❌ File too large. Maximum size is ${maxMB} MB.`, 'error');
      return;
    }

    const reader = new FileReader();
    reader.onload = ev => {
      previewImg.src = ev.target.result;
      previewBox.style.display = 'block';
      dropZone.style.display = 'none';
      predictBtn.disabled = false;
      if (fileNameEl) fileNameEl.textContent = file.name;

      // Transfer file to real input
      const dt = new DataTransfer();
      dt.items.add(file);
      fileInput.files = dt.files;
    };
    reader.readAsDataURL(file);
  }

  // Submit with loading
  if (uploadForm) {
    uploadForm.addEventListener('submit', () => {
      if (!fileInput.files[0]) return;
      if (overlay) overlay.classList.add('active');
      predictBtn.disabled = true;
      predictBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing…';
    });
  }
})();

/* ── Result Page Animations ────────────────────────────────── */
(function initResult() {
  // Animate progress bars
  document.querySelectorAll('.prob-bar-fill').forEach(bar => {
    const target = bar.getAttribute('data-width') || '0';
    bar.style.width = '0%';
    setTimeout(() => { bar.style.width = target + '%'; }, 300);
  });

  // SVG confidence ring
  const circle = document.getElementById('conf-circle');
  if (circle) {
    const r = parseFloat(circle.getAttribute('r'));
    const circumference = 2 * Math.PI * r;
    const pct = parseFloat(circle.getAttribute('data-pct') || 0);
    circle.style.strokeDasharray  = circumference;
    circle.style.strokeDashoffset = circumference;
    setTimeout(() => {
      circle.style.strokeDashoffset = circumference - (pct / 100) * circumference;
    }, 400);
  }

  // Counter animation for confidence text
  const counterEl = document.querySelector('.conf-counter');
  if (counterEl) {
    const target = parseFloat(counterEl.getAttribute('data-target') || 0);
    animateCounter(counterEl, 0, target, 1000);
  }
})();

function animateCounter(el, start, end, duration) {
  const step = (end - start) / (duration / 16);
  let current = start;
  const timer = setInterval(() => {
    current += step;
    if (current >= end) { current = end; clearInterval(timer); }
    el.textContent = current.toFixed(1) + '%';
  }, 16);
}

/* ── Toast Notifications ────────────────────────────────────── */
function showToast(message, type = 'info') {
  const existing = document.getElementById('gc-toast');
  if (existing) existing.remove();

  const colors = { error: '#F44336', success: '#4CAF50', info: '#2196F3', warn: '#FF9800' };
  const toast  = document.createElement('div');
  toast.id = 'gc-toast';
  toast.style.cssText = `
    position:fixed; bottom:1.5rem; right:1.5rem; z-index:9999;
    background:${colors[type] || colors.info}; color:#fff;
    padding:0.85rem 1.25rem; border-radius:0.75rem;
    font-family:'Inter',sans-serif; font-size:0.9rem; font-weight:500;
    box-shadow:0 8px 24px rgba(0,0,0,0.4); max-width:360px;
    animation:fadeUp 0.3s ease forwards;
  `;
  toast.textContent = message;
  document.body.appendChild(toast);
  setTimeout(() => { toast.style.opacity = '0'; toast.style.transition = '0.4s'; setTimeout(() => toast.remove(), 400); }, 3500);
}

/* ── Smooth scroll for anchor links ────────────────────────── */
document.querySelectorAll('a[href^="#"]').forEach(a => {
  a.addEventListener('click', e => {
    const target = document.querySelector(a.getAttribute('href'));
    if (target) { e.preventDefault(); target.scrollIntoView({ behavior: 'smooth', block: 'start' }); }
  });
});

/* ── Stat counter animation on scroll ──────────────────────── */
(function initCounters() {
  const els = document.querySelectorAll('.stat-number[data-target]');
  if (!els.length) return;
  const obs = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        const el = entry.target;
        animateCounter(el, 0, parseFloat(el.getAttribute('data-target')), 800);
        obs.unobserve(el);
      }
    });
  }, { threshold: 0.5 });
  els.forEach(el => obs.observe(el));
})();

/* ── Copy result ID ─────────────────────────────────────────── */
function copyResultId(id) {
  navigator.clipboard.writeText(id).then(() => showToast('✅ Result ID copied!', 'success'));
}

/* ── Navbar active state ────────────────────────────────────── */
(function setActiveNav() {
  const path = window.location.pathname;
  document.querySelectorAll('.nav-link').forEach(link => {
    if (link.getAttribute('href') === path) link.classList.add('active');
  });
})();
