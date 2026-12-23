"use strict";
(() => {
  const form = document.querySelector('#search-form');
  if (!form) return;
  const input = document.querySelector('#image-input');
  const dropZone = document.querySelector('#drop-zone');
  const preview = document.querySelector('#image-preview');
  const previewImage = document.querySelector('#preview-image');
  const prompt = document.querySelector('#upload-prompt');
  const modeButtons = document.querySelectorAll('.mode-button[data-mode]');
  const outfitModeLink = document.querySelector('[data-outfit-mode-link]');
  const imageExamples = document.querySelectorAll('[data-example-mode]');
  const imageExampleButtons = document.querySelectorAll('.image-example');
  const description = document.querySelector('#description');
  const resultPanel = document.querySelector('#results-panel');
  const stateElement = document.querySelector('#results-state');
  const resultsGrid = document.querySelector('#results-grid');
  let imageFile = null;
  let referenceId = form.dataset.referenceId || null;
  let objectUrl = null;
  let uploadVersion = 0;
  let mode = form.dataset.mode;
  let activeRequest = null;
  const states = {
    empty: ['Một bức ảnh, nhiều cảm hứng', 'Chọn ảnh tham chiếu và chế độ tìm kiếm. Những trang phục phù hợp sẽ xuất hiện tại đây.', 'Sẵn sàng để khám phá'],
    loading: ['Đang tìm kiếm trang phục…', 'VisFit đang xử lý ảnh của bạn. Lượt đầu cần nạp model.', 'Đang xử lý'],
    error: ['Chưa thể tìm kiếm', 'Vui lòng kiểm tra ảnh và thông tin đã nhập.', 'Kiểm tra thông tin'],
    model_error: ['Chưa thể chạy tìm kiếm', 'Kiểm tra model và chỉ mục trong README.', 'Lỗi tìm kiếm'],
    no_results: ['Chưa tìm thấy trang phục phù hợp', 'Hãy thử một ảnh khác hoặc thay đổi mô tả của bạn.', '0 kết quả'],
  };

  function fieldError(field, message) {
    const target = document.querySelector(`#${field}-error`);
    target.textContent = message;
    target.hidden = !message;
    (field === 'image' ? input : description).setAttribute('aria-invalid', String(Boolean(message)));
  }

  function setState(state, message) {
    if (state !== 'loading' && activeRequest) {
      activeRequest.abort();
      activeRequest = null;
    }
    const content = states[state] || states.error;
    stateElement.dataset.state = state;
    stateElement.hidden = false;
    resultsGrid.hidden = true;
    resultsGrid.replaceChildren();
    document.querySelector('#state-title').textContent = content[0];
    document.querySelector('#state-message').textContent = message || content[1];
    document.querySelector('#state-tag').textContent = content[2];
    document.querySelector('#result-count').textContent = 'Chưa có kết quả';
    const loading = state === 'loading';
    resultPanel.setAttribute('aria-busy', String(loading));
    document.querySelector('#search-button').disabled = loading;
  }

  function updateExampleSelection() {
    imageExampleButtons.forEach(button => {
      const sampleDescription = button.dataset.description;
      const selected = button.dataset.referenceId === referenceId
        && (sampleDescription === undefined || sampleDescription === description.value);
      button.setAttribute('aria-pressed', String(selected));
    });
  }

  function setImageSource({file = null, id = null, url = null, name = '', alt = name} = {}) {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = file ? url : null;
    imageFile = file;
    referenceId = id;
    if (id) form.dataset.referenceId = id;
    else delete form.dataset.referenceId;
    const outfitUrl = new URL(outfitModeLink.href);
    if (id) outfitUrl.searchParams.set('reference_id', id);
    else outfitUrl.searchParams.delete('reference_id');
    outfitModeLink.href = outfitUrl;
    input.value = '';
    if (url) {
      previewImage.src = url;
      previewImage.alt = alt;
    } else {
      previewImage.removeAttribute('src');
    }
    preview.hidden = !url;
    prompt.hidden = Boolean(url);
    document.querySelector('#file-name').textContent = name;
    updateExampleSelection();
    fieldError('image', '');
    setState('empty');
  }

  function acceptFile(file) {
    const version = ++uploadVersion;
    // Keep the current reference until the replacement is decoded.
    input.value = '';
    setState('empty');
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      fieldError('image', 'Vui lòng chọn ảnh JPG, PNG hoặc WEBP.');
      setState('error', 'Định dạng ảnh chưa được hỗ trợ.');
      return;
    }
    if (!file.size || file.size > 10 * 1024 * 1024) {
      fieldError('image', 'Ảnh cần có dung lượng lớn hơn 0 và không quá 10 MB.');
      setState('error', 'Vui lòng chọn ảnh có dung lượng phù hợp.');
      return;
    }
    const candidateUrl = URL.createObjectURL(file);
    const probe = new Image();
    probe.onload = () => {
      if (version !== uploadVersion) { URL.revokeObjectURL(candidateUrl); return; }
      setImageSource({file, url: candidateUrl, name: file.name, alt: 'Ảnh tham chiếu đã chọn'});
    };
    probe.onerror = () => {
      URL.revokeObjectURL(candidateUrl);
      if (version !== uploadVersion) return;
      fieldError('image', 'Không thể đọc ảnh này. Vui lòng chọn ảnh khác.');
      setState('error', 'Tệp đã chọn không phải ảnh hợp lệ hoặc đã bị hỏng.');
    };
    probe.src = candidateUrl;
  }

  function changeMode(nextMode) {
    mode = nextMode;
    form.dataset.mode = mode;
    modeButtons.forEach(button => {
      const selected = button.dataset.mode === mode;
      button.classList.toggle('selected', selected);
      button.setAttribute('aria-pressed', String(selected));
    });
    document.querySelector('#description-group').hidden = mode !== 'b';
    imageExamples.forEach(group => { group.hidden = group.dataset.exampleMode !== mode; });
    description.required = mode === 'b';
    document.querySelector('#mode-help').textContent = mode === 'b'
      ? 'Kết hợp ảnh tham chiếu với điều bạn muốn thay đổi.'
      : 'Chọn ảnh để tìm trang phục có phong cách tương tự.';
    fieldError('description', '');
    setState('empty');
  }

  modeButtons.forEach(button => button.addEventListener('click', () => changeMode(button.dataset.mode)));
  document.querySelectorAll('button.sample-button').forEach(button => button.addEventListener('click', () => {
    description.value = button.textContent.trim();
    fieldError('description', '');
    updateExampleSelection();
    setState('empty');
    description.focus();
  }));
  imageExampleButtons.forEach(button => button.addEventListener('click', () => {
    uploadVersion++;
    if (button.dataset.description !== undefined) {
      description.value = button.dataset.description;
      fieldError('description', '');
    }
    setImageSource({
      id: button.dataset.referenceId,
      url: button.querySelector('img').src,
      name: button.dataset.name,
    });
  }));
  description.addEventListener('input', () => {
    fieldError('description', '');
    updateExampleSelection();
    setState('empty');
  });
  document.querySelector('#top-k').addEventListener('change', () => setState('empty'));
  input.addEventListener('change', () => { if (input.files[0]) acceptFile(input.files[0]); });
  document.querySelector('#change-image').addEventListener('click', () => input.click());
  document.querySelector('#remove-image').addEventListener('click', () => {
    uploadVersion++;
    setImageSource();
    input.focus();
  });
  let dragDepth = 0;
  dropZone.addEventListener('dragenter', event => { event.preventDefault(); dragDepth++; dropZone.classList.add('dragging'); });
  dropZone.addEventListener('dragover', event => event.preventDefault());
  dropZone.addEventListener('dragleave', event => { event.preventDefault(); if (--dragDepth <= 0) { dragDepth = 0; dropZone.classList.remove('dragging'); } });
  dropZone.addEventListener('drop', event => {
    event.preventDefault();
    dragDepth = 0;
    dropZone.classList.remove('dragging');
    const files = event.dataTransfer.files;
    if (files.length !== 1) {
      fieldError('image', 'Vui lòng kéo thả một ảnh mỗi lần.');
      setState('error', 'Vui lòng chọn một ảnh tham chiếu.');
      return;
    }
    acceptFile(files[0]);
  });
  // Prevent the browser from navigating away if a file is dropped outside the zone.
  document.addEventListener('dragover', event => { if (event.dataTransfer.types.includes('Files')) event.preventDefault(); });
  document.addEventListener('drop', event => { if (event.dataTransfer.types.includes('Files')) event.preventDefault(); });

  form.addEventListener('submit', async event => {
    event.preventDefault();
    const missingImage = !imageFile && !referenceId;
    const missingDescription = mode === 'b' && !description.value.trim();
    fieldError('image', missingImage ? 'Vui lòng chọn một ảnh tham chiếu.' : '');
    fieldError('description', missingDescription ? 'Vui lòng mô tả thay đổi bạn mong muốn.' : '');
    if (missingImage || missingDescription) {
      setState('error');
      (missingImage ? input : description).focus();
      return;
    }
    if (activeRequest) return;
    const controller = new AbortController();
    activeRequest = controller;
    setState('loading');
    if (window.matchMedia('(max-width: 767px)').matches) resultPanel.scrollIntoView({block: 'start'});
    const url = new URL(form.dataset.searchUrl);
    url.searchParams.set('mode', mode);
    url.searchParams.set('top_k', document.querySelector('#top-k').value);
    if (mode === 'b') url.searchParams.set('description', description.value.trim());
    if (referenceId) url.searchParams.set('reference_id', referenceId);
    try {
      const response = await fetch(url, {
        method: 'POST', body: imageFile, signal: controller.signal,
      });
      const payload = await response.json();
      if (activeRequest !== controller) return;
      activeRequest = null;
      if (!response.ok) {
        setState(response.status >= 500 ? 'model_error' : 'error', payload.error);
        return;
      }
      renderResults(payload.results, payload.elapsed_ms);
    } catch (error) {
      if (activeRequest !== controller) return;
      activeRequest = null;
      setState('error', 'Không thể liên hệ máy chủ VisFit. Hãy thử lại.');
    }
  });

  function renderResults(items, elapsedMs) {
    if (!Array.isArray(items) || !items.length) { setState('no_results'); return; }
    resultsGrid.replaceChildren();
    const template = document.querySelector('#result-card-template');
    const formatScore = new Intl.NumberFormat('vi-VN', {minimumFractionDigits: 3, maximumFractionDigits: 3});
    for (const [index, item] of items.entries()) {
      const card = template.content.cloneNode(true);
      card.querySelector('[data-product-link]').href = item.detail_url;
      const image = card.querySelector('[data-product-image]');
      image.src = item.image_url;
      image.alt = item.display_name;
      card.querySelector('[data-product-name]').textContent = item.display_name;
      card.querySelector('[data-product-id]').textContent = item.id;
      card.querySelector('[data-product-rank]').textContent = `Hạng ${index + 1}`;
      card.querySelector('[data-product-score]').textContent = `Độ tương đồng: ${formatScore.format(item.score)}`;
      resultsGrid.append(card);
    }
    stateElement.dataset.state = 'success';
    stateElement.hidden = true;
    resultsGrid.hidden = false;
    resultPanel.setAttribute('aria-busy', 'false');
    document.querySelector('#search-button').disabled = false;
    const elapsed = Number.isFinite(elapsedMs)
      ? ` · ${Math.round(elapsedMs).toLocaleString('vi-VN')} ms` : '';
    document.querySelector('#result-count').textContent = `${items.length} kết quả${elapsed}`;
  }
  window.VisFitSearch = Object.freeze({setState, renderResults});
  window.addEventListener('pagehide', event => {
    if (!event.persisted && objectUrl) URL.revokeObjectURL(objectUrl);
  });
})();
